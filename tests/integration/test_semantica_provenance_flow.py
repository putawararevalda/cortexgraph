"""Integration tests for W3C PROV-O provenance, hybrid LangGraph routing, and Langfuse metadata."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from src.graph.builder import build_graph
from src.graph.nodes import (
    IntentClassification,
    decompose_hybrid_query,
    hybrid_query_node,
    intent_router,
    mcp_sql_node,
)
from src.graph.state import (
    PolicyVerdict,
    RetrievedChunk,
    SemanticaProvenanceRef,
    SqlArtifact,
    create_initial_state,
)
from src.observability.langfuse_client import (
    attach_provenance_metadata,
    get_langfuse_runnable_config,
)
from src.semantica_layer.provenance import ProvenanceManager


class _MockMcpClient:
    """Deterministic offline Auto-Ontology MCP mock recording the SQL query received."""

    def __init__(
        self,
        *,
        is_answerable: bool = True,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.is_answerable = is_answerable
        self.payload = payload or {}
        self.recorded_queries: list[str] = []

    async def check_answerable(self, _query: str) -> bool:
        return self.is_answerable

    async def ask_question(self, query: str) -> dict[str, Any]:
        self.recorded_queries.append(query)
        return dict(self.payload)


def _mock_router_llm(
    intent: str,
    *,
    rag_query: str | None = None,
    sql_query: str | None = None,
) -> MagicMock:
    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    mock_structured.invoke.return_value = IntentClassification(
        intent=intent,  # type: ignore[arg-type]
        reasoning=f"Classified as {intent} for deterministic integration test.",
        rag_query=rag_query,
        sql_query=sql_query,
    )
    return mock_llm


class TestProvenanceManagerUnitAndW3C:
    """Verify W3C PROV-O tracking, SHA-256 chain verification, and prov:Invalidation."""

    def test_provenance_chain_and_turtle_export(self) -> None:
        pm = ProvenanceManager()
        chunk = RetrievedChunk(
            chunk_id="sop-cold-01",
            content="Cold-chain stock items must remain <= 5.0C.",
            source_path="data/wwi_sops/wwi_cold_chain_sop.md",
            heading_path="Cold-Chain Policy",
            score=0.92,
        )
        sql_art = SqlArtifact(
            query="Find cold room temperatures above 5C",
            generated_sql="SELECT ColdRoomSensorNumber, Temperature FROM warehouse.ColdRoomTemperatures WHERE Temperature > 5.0;",
            row_count=1,
            data_preview=[{"ColdRoomSensorNumber": 3, "Temperature": 6.8, "IsChillerStock": 1}],
            execution_time_ms=14.2,
        )
        verdict = PolicyVerdict(
            is_compliant=False,
            shacl_valid=True,
            violated_rules=["H1_COLD_CHAIN_5C"],
            temporal_conflicts=[],
            inferred_facts=["cold_chain_excursion(sensor_3)"],
        )

        ref = pm.record_execution_provenance(
            query="Which cold-room sensors exceeded 5.0C?",
            response_text="Sensor 3 exceeded 5.0C at 6.8C.",
            retrieved_docs=[chunk],
            sql_artifact=sql_art,
            policy_verdict=verdict,
            trace_id="trace-prov-001",
        )

        assert isinstance(ref, SemanticaProvenanceRef)
        assert ref.provenance_id == "prov-trace-prov-001"
        assert ref.chain_valid is True
        assert len(ref.sha256_checksum) == 64
        assert ref.sha256_chain_head == ref.sha256_checksum
        assert len(ref.was_derived_from) == 3

        verification = pm.verify_chain()
        assert verification["valid"] is True
        assert verification["total_entries"] >= 4

        turtle = pm.export_prov(fmt="turtle")
        assert "prov:" in turtle or "Entity" in turtle

    def test_q43_post_invoice_edit_records_prov_invalidation(self) -> None:
        pm = ProvenanceManager()
        sql_art = SqlArtifact(
            query="Check post-invoice edits for customer 101",
            generated_sql="SELECT InvoiceID, CustomerID, InvoiceDate, LastEditedWhen FROM sales.Invoices;",
            row_count=1,
            data_preview=[
                {
                    "InvoiceID": 5501,
                    "CustomerID": 101,
                    "InvoiceDate": "2026-10-01T10:00:00Z",
                    "LastEditedWhen": "2026-10-05T14:30:00Z",
                }
            ],
            execution_time_ms=9.5,
        )
        verdict = PolicyVerdict(
            is_compliant=False,
            shacl_valid=True,
            violated_rules=["H2_POINT_IN_TIME_CREDIT"],
            temporal_conflicts=["post_invoice_edit: LastEditedWhen > InvoiceDate for InvoiceID=5501"],
            inferred_facts=[],
        )

        ref = pm.record_execution_provenance(
            query="Were any customer records edited after InvoiceDate?",
            response_text="Invoice 5501 had a post-invoice edit.",
            sql_artifact=sql_art,
            policy_verdict=verdict,
            trace_id="trace-q43-001",
        )

        assert ref.chain_valid is True
        assert len(ref.invalidation_ids) >= 1
        assert len(ref.invalidated_entities) >= 1
        assert pm.verify_chain()["valid"] is True


class TestHybridDecompositionAndGraphFlow:
    """Verify hybrid dual-path LangGraph execution, SQL grounding, and Langfuse metadata."""

    def test_decompose_hybrid_query_strips_sop_clauses(self) -> None:
        q31 = (
            "Which stock items are below ReorderLevel, and per our internal supplier risk SOP, "
            "how should we escalate chiller items?"
        )
        decomposed = decompose_hybrid_query(q31)
        assert decomposed["rag_query"] == q31
        assert "internal supplier risk SOP" not in decomposed["sql_query"]
        assert "escalate" not in decomposed["sql_query"].lower()
        assert "ReorderLevel" in decomposed["sql_query"]

    @pytest.mark.asyncio
    async def test_hybrid_query_dual_path_end_to_end(self) -> None:
        sop_chunk = RetrievedChunk(
            chunk_id="wwi-cold-sop-1",
            content="All chiller stock (IsChillerStock = 1) must stay <= 5.0C. Escalate excursions immediately.",
            source_path="data/wwi_sops/wwi_cold_chain_sop.md",
            heading_path="Cold-Chain Excursion Policy",
            score=0.95,
        )
        mock_mcp = _MockMcpClient(
            payload={
                "answer": "Sensor 2 recorded 6.4C for chilled stock.",
                "sql": "SELECT ColdRoomSensorNumber, Temperature, IsChillerStock FROM warehouse.ColdRoomTemperatures WHERE Temperature > 5.0;",
                "rows": [{"ColdRoomSensorNumber": 2, "Temperature": 6.4, "IsChillerStock": 1}],
                "row_count": 1,
                "latency_ms": 11.0,
            }
        )
        mock_llm = _mock_router_llm("hybrid_query")

        def custom_router(state: Any) -> Any:
            return intent_router(state, llm=mock_llm)

        def mock_retriever(_state: Any) -> dict[str, Any]:
            return {"retrieved_docs": [sop_chunk]}

        async def custom_hybrid(state: Any) -> Any:
            return await hybrid_query_node(state, client=mock_mcp, retriever_fn=mock_retriever)

        graph = build_graph(
            checkpointer=MemorySaver(),
            node_overrides={
                "intent_router": custom_router,
                "hybrid_query_node": custom_hybrid,
            },
        )

        query = (
            "Which cold-room sensors exceeded 5.0C, and according to our internal cold-chain SOP "
            "how should we escalate?"
        )
        initial_state = create_initial_state(
            original_query=query,
            messages=[HumanMessage(content=query)],
        )
        final_state = await graph.ainvoke(
            initial_state, config={"configurable": {"thread_id": "test-hybrid-001"}}
        )

        assert final_state["intent"] == "hybrid_query"
        assert len(final_state["retrieved_docs"]) == 1
        assert final_state["sql_artifact"] is not None
        assert final_state["sql_artifact"].row_count == 1
        assert len(mock_mcp.recorded_queries) == 1
        assert "cold-chain SOP" not in mock_mcp.recorded_queries[0]

        verdict: PolicyVerdict | None = final_state.get("policy_verdict")
        assert verdict is not None
        assert verdict.is_compliant is False
        assert any("COLD_CHAIN_EXCURSION_H1" in r for r in verdict.violated_rules)

        prov_ref: SemanticaProvenanceRef | None = final_state.get("provenance_ref")
        assert prov_ref is not None
        assert prov_ref.chain_valid is True
        assert len(prov_ref.sha256_chain_head) == 64

        citations = final_state.get("citations", [])
        source_paths = {c.source_path for c in citations}
        assert "data/wwi_sops/wwi_cold_chain_sop.md" in source_paths
        assert "db://wideworldimporters" in source_paths

        last_msg = final_state["messages"][-1]
        assert isinstance(last_msg, AIMessage)
        assert final_state["is_grounded"] is True

        # Verify Langfuse metadata attachment
        lf_config = get_langfuse_runnable_config(
            thread_id="test-hybrid-001",
            user_id="tester",
            trace_id="trace-hybrid-001",
            phase_tag="eval",
            provenance_id=prov_ref.provenance_id,
            sha256_chain_head=prov_ref.sha256_chain_head,
        )
        assert lf_config["metadata"]["provenance_id"] == prov_ref.provenance_id
        assert lf_config["metadata"]["sha256_chain_head"] == prov_ref.sha256_chain_head

        attached = attach_provenance_metadata(
            {"metadata": {"existing": 1}},
            prov_ref.provenance_id,
            prov_ref.sha256_chain_head,
        )
        assert attached["metadata"]["provenance_id"] == prov_ref.provenance_id
        assert attached["metadata"]["existing"] == 1

    @pytest.mark.asyncio
    async def test_mcp_sql_node_unanswerable_sets_is_grounded_false(self) -> None:
        mock_mcp = _MockMcpClient(is_answerable=False)
        mock_llm = _mock_router_llm("structured_data_query")

        def custom_router(state: Any) -> Any:
            return intent_router(state, llm=mock_llm)

        async def custom_sql(state: Any) -> Any:
            return await mcp_sql_node(state, client=mock_mcp)

        graph = build_graph(
            checkpointer=MemorySaver(),
            node_overrides={
                "intent_router": custom_router,
                "mcp_sql_node": custom_sql,
            },
        )
        initial_state = create_initial_state(
            original_query="What is the secret pie recipe?",
            messages=[HumanMessage(content="What is the secret pie recipe?")],
        )
        final_state = await graph.ainvoke(
            initial_state, config={"configurable": {"thread_id": "test-sql-ungrounded-001"}}
        )

        assert final_state["is_grounded"] is False
        assert final_state["sql_artifact"] is None
        assert "not covered by the current semantic layer" in final_state["messages"][-1].content

    @pytest.mark.asyncio
    async def test_hybrid_query_q32_uses_intent_router_rewritten_sub_queries(self) -> None:
        """Q3.2: hybrid_query_node uses intent_router's rewritten sql_query preserving supplier join."""
        sop_chunk = RetrievedChunk(
            chunk_id="wwi-supplier-sop-1",
            content="High-risk watchlist suppliers: Fabrikam, Inc. Require dual-approval for open POs.",
            source_path="data/wwi_sops/wwi_supplier_risk_reorder_sop.md",
            heading_path="High-Risk Supplier Watchlist",
            score=0.94,
        )
        mock_mcp = _MockMcpClient(
            payload={
                "answer": "Open purchase order 412 is with Fabrikam, Inc.",
                "sql": (
                    "SELECT po.PurchaseOrderID, s.SupplierName "
                    "FROM Purchasing.PurchaseOrders po "
                    "JOIN Purchasing.Suppliers s ON po.SupplierID = s.SupplierID "
                    "WHERE po.IsOrderFinalized = 0;"
                ),
                "rows": [{"PurchaseOrderID": 412, "SupplierName": "Fabrikam, Inc."}],
                "row_count": 1,
                "latency_ms": 12.5,
            }
        )
        rewritten_rag = "Which suppliers are flagged as high-risk in our internal supplier risk SOP?"
        rewritten_sql = "Which open purchase orders are there, along with their suppliers?"
        mock_llm = _mock_router_llm(
            "hybrid_query",
            rag_query=rewritten_rag,
            sql_query=rewritten_sql,
        )

        def custom_router(state: Any) -> Any:
            return intent_router(state, llm=mock_llm)

        recorded_rag_queries: list[str] = []

        def mock_retriever(state: Any) -> dict[str, Any]:
            recorded_rag_queries.append(state.get("original_query", ""))
            return {"retrieved_docs": [sop_chunk]}

        async def custom_hybrid(state: Any) -> Any:
            return await hybrid_query_node(state, client=mock_mcp, retriever_fn=mock_retriever)

        graph = build_graph(
            checkpointer=MemorySaver(),
            node_overrides={
                "intent_router": custom_router,
                "hybrid_query_node": custom_hybrid,
            },
        )

        q32 = "Which open purchase orders are with high-risk suppliers flagged in our internal supplier risk SOP?"
        initial_state = create_initial_state(
            original_query=q32,
            messages=[HumanMessage(content=q32)],
        )
        final_state = await graph.ainvoke(
            initial_state, config={"configurable": {"thread_id": "test-hybrid-q32"}}
        )

        assert final_state["intent"] == "hybrid_query"
        assert final_state["sub_queries"] == {
            "rag_query": rewritten_rag,
            "sql_query": rewritten_sql,
        }
        assert recorded_rag_queries == [rewritten_rag]
        assert mock_mcp.recorded_queries == [rewritten_sql]
        assert "internal supplier risk SOP" not in mock_mcp.recorded_queries[0]
        assert "suppliers" in mock_mcp.recorded_queries[0].lower()
        assert final_state["policy_verdict"] is not None
        assert final_state["provenance_ref"] is not None
        assert final_state["provenance_ref"].chain_valid is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "qid,query",
        [
            (
                "Q4.1",
                "Trace the W3C PROV-O order-to-cash lineage from Sales.Orders to Sales.Invoices and StockItemTransactions.",
            ),
            (
                "Q4.2",
                "Verify cryptographic SHA-256 provenance integrity for the generated invoice audit report.",
            ),
        ],
    )
    async def test_q41_q42_route_to_mcp_sql_node_with_verdict_and_provenance(
        self, qid: str, query: str
    ) -> None:
        """Q4.1/Q4.2: structured_data_query routes to mcp_sql_node and emits PolicyVerdict + SemanticaProvenanceRef."""
        mock_mcp = _MockMcpClient(
            payload={
                "answer": f"Verified {qid} order-to-cash audit lineage.",
                "sql": "SELECT TOP 5 o.OrderID, i.InvoiceID FROM Sales.Orders o JOIN Sales.Invoices i ON o.OrderID = i.OrderID;",
                "rows": [{"OrderID": 1001, "InvoiceID": 5501}],
                "row_count": 1,
                "latency_ms": 9.0,
            }
        )
        mock_llm = _mock_router_llm("structured_data_query")

        def custom_router(state: Any) -> Any:
            return intent_router(state, llm=mock_llm)

        async def custom_sql(state: Any) -> Any:
            return await mcp_sql_node(state, client=mock_mcp)

        graph = build_graph(
            checkpointer=MemorySaver(),
            node_overrides={
                "intent_router": custom_router,
                "mcp_sql_node": custom_sql,
            },
        )
        initial_state = create_initial_state(
            original_query=query,
            messages=[HumanMessage(content=query)],
        )
        final_state = await graph.ainvoke(
            initial_state, config={"configurable": {"thread_id": f"test-{qid.lower()}"}}
        )

        assert final_state["intent"] == "structured_data_query"
        assert mock_mcp.recorded_queries == [query]
        assert final_state["sql_artifact"] is not None
        assert final_state["policy_verdict"] is not None
        assert final_state["provenance_ref"] is not None
        assert final_state["provenance_ref"].chain_valid is True


class TestSemanticaGoldenEvalsQ11ToQ43:
    """Deterministic offline evaluation of Q1.1-Q4.3 from evals/golden_dataset.json."""

    @pytest.mark.asyncio
    async def test_golden_eval_q11_to_q43_meets_all_targets(self) -> None:
        import json
        from pathlib import Path

        from evals.run_evals import compute_scorecard, execute_test_case

        dataset_path = Path("evals/golden_dataset.json")
        dataset: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
        semantica_cases = [item for item in dataset if str(item.get("id", "")).startswith("Q")]
        assert len(semantica_cases) == 12

        sop_map = {
            "Q1.3": RetrievedChunk(
                chunk_id="sop-cold-1",
                content="Cold-chain stock items (IsChillerStock=1) must stay <= 5.0C. Escalate excursions immediately.",
                source_path="data/wwi_sops/wwi_cold_chain_sop.md",
                heading_path="Cold-Chain Excursion Policy",
                score=0.95,
            ),
            "Q3.1": RetrievedChunk(
                chunk_id="sop-supplier-1",
                content="Escalate low-stock chiller items (QuantityOnHand < ReorderLevel and IsChillerStock=1).",
                source_path="data/wwi_sops/wwi_supplier_risk_reorder_sop.md",
                heading_path="Reorder Escalation",
                score=0.94,
            ),
            "Q3.2": RetrievedChunk(
                chunk_id="sop-supplier-2",
                content="Fabrikam, Inc. is flagged on the internal high-risk supplier watchlist.",
                source_path="data/wwi_sops/wwi_supplier_risk_reorder_sop.md",
                heading_path="High-Risk Watchlist",
                score=0.96,
            ),
        }

        payload_map: dict[str, dict[str, Any]] = {
            "Q1.1": {
                "answer": "Sensor 3 exceeded 5.0C at 6.8C in Warehouse.ColdRoomTemperatures.",
                "sql": "SELECT ColdRoomSensorNumber, Temperature FROM warehouse.ColdRoomTemperatures WHERE Temperature > 5.0;",
                "rows": [{"ColdRoomSensorNumber": 3, "Temperature": 6.8, "IsChillerStock": 1}],
                "row_count": 1,
                "latency_ms": 8.0,
            },
            "Q1.2": {
                "answer": "Warehouse.ColdRoomTemperatures_Archive ValidFrom/ValidTo overlapped chilled delivery windows.",
                "sql": "SELECT ColdRoomSensorNumber, Temperature, ValidFrom, ValidTo FROM warehouse.ColdRoomTemperatures_Archive;",
                "rows": [{"ColdRoomSensorNumber": 2, "Temperature": 6.2, "ValidFrom": "2026-09-10T08:00:00Z", "ValidTo": "2026-09-10T09:00:00Z"}],
                "row_count": 1,
                "latency_ms": 9.0,
            },
            "Q1.3": {
                "answer": "Chilled stock items experienced 6.4C > 5.0C and must be quarantined per cold-chain SOP.",
                "sql": "SELECT ColdRoomSensorNumber, Temperature, IsChillerStock FROM warehouse.ColdRoomTemperatures WHERE Temperature > 5.0;",
                "rows": [{"ColdRoomSensorNumber": 2, "Temperature": 6.4, "IsChillerStock": 1}],
                "row_count": 1,
                "latency_ms": 10.0,
            },
            "Q2.1": {
                "answer": "Customer 101 active CreditLimit at InvoiceDate 2026-09-15 in Sales.Customers_Archive was 5000.00.",
                "sql": "SELECT CustomerID, CreditLimit, ValidFrom, ValidTo FROM sales.Customers_Archive WHERE CustomerID = 101;",
                "rows": [{"CustomerID": 101, "CreditLimit": 5000.0, "ValidFrom": "2026-01-01T00:00:00Z", "ValidTo": "2026-10-01T00:00:00Z"}],
                "row_count": 1,
                "latency_ms": 7.5,
            },
            "Q2.2": {
                "answer": "Invoice 5501 exceeded historical CreditLimit active in Sales.Customers_Archive at InvoiceDate.",
                "sql": "SELECT i.InvoiceID, c.CreditLimit, c.ValidFrom, c.ValidTo FROM sales.Invoices i JOIN sales.Customers_Archive c ON i.CustomerID = c.CustomerID;",
                "rows": [{"InvoiceID": 5501, "CreditLimit": 5000.0, "ValidFrom": "2026-01-01T00:00:00Z", "ValidTo": "2026-10-01T00:00:00Z"}],
                "row_count": 1,
                "latency_ms": 11.0,
            },
            "Q2.3": {
                "answer": "Sales.Customers_Archive CreditLimit changes for Tailspin Toys across ValidFrom and ValidTo windows.",
                "sql": "SELECT CustomerName, CreditLimit, ValidFrom, ValidTo FROM sales.Customers_Archive WHERE CustomerName LIKE '%Tailspin%';",
                "rows": [{"CustomerName": "Tailspin Toys", "CreditLimit": 5000.0, "ValidFrom": "2026-01-01T00:00:00Z", "ValidTo": "2026-12-31T23:59:59Z"}],
                "row_count": 1,
                "latency_ms": 8.2,
            },
            "Q3.1": {
                "answer": "Chiller stock items below ReorderLevel in Warehouse.StockItemHoldings require escalation per SOP.",
                "sql": "SELECT StockItemID, QuantityOnHand, ReorderLevel, IsChillerStock FROM warehouse.StockItemHoldings WHERE QuantityOnHand < ReorderLevel;",
                "rows": [{"StockItemID": 220, "QuantityOnHand": 5, "ReorderLevel": 20, "IsChillerStock": 1}],
                "row_count": 1,
                "latency_ms": 9.1,
            },
            "Q3.2": {
                "answer": "Open purchase orders with high-risk supplier Fabrikam, Inc. flagged per supplier risk SOP.",
                "sql": "SELECT po.PurchaseOrderID, s.SupplierName FROM purchasing.PurchaseOrders po JOIN purchasing.Suppliers s ON po.SupplierID = s.SupplierID;",
                "rows": [{"PurchaseOrderID": 901, "SupplierName": "Fabrikam, Inc."}],
                "row_count": 1,
                "latency_ms": 10.3,
            },
            "Q3.3": {
                "answer": "Gap to TargetStockLevel by Supplier for items where QuantityOnHand < ReorderLevel.",
                "sql": "SELECT s.SupplierID, SUM(h.TargetStockLevel - h.QuantityOnHand) AS gap FROM warehouse.StockItemHoldings h JOIN warehouse.StockItems w ON h.StockItemID = w.StockItemID JOIN website.Suppliers s ON w.SupplierID = s.SupplierID GROUP BY s.SupplierID;",
                "rows": [{"SupplierID": 4, "gap": 17}, {"SupplierID": 7, "gap": 62}],
                "row_count": 2,
                "latency_ms": 12.0,
            },
            "Q4.1": {
                "answer": "W3C PROV-O order-to-cash lineage from Sales.Orders to Sales.Invoices and StockItemTransactions.",
                "sql": "SELECT o.OrderID, i.InvoiceID FROM sales.Orders o JOIN sales.Invoices i ON o.OrderID = i.OrderID;",
                "rows": [{"OrderID": 700, "InvoiceID": 5501}],
                "row_count": 1,
                "latency_ms": 8.5,
            },
            "Q4.2": {
                "answer": "Cryptographic SHA-256 provenance integrity verified for invoice audit report.",
                "sql": "SELECT InvoiceID, CustomerID FROM sales.Invoices WHERE InvoiceID = 5501;",
                "rows": [{"InvoiceID": 5501, "CustomerID": 101}],
                "row_count": 1,
                "latency_ms": 6.4,
            },
            "Q4.3": {
                "answer": "Post-invoice customer edits detected where LastEditedWhen > InvoiceDate with W3C PROV-O invalidation.",
                "sql": "SELECT InvoiceID, CustomerID, InvoiceDate, LastEditedWhen FROM sales.Invoices;",
                "rows": [{"InvoiceID": 5501, "CustomerID": 101, "InvoiceDate": "2026-10-01T10:00:00Z", "LastEditedWhen": "2026-10-05T14:30:00Z"}],
                "row_count": 1,
                "latency_ms": 7.8,
            },
        }

        def _match_qid(query_text: str) -> str:
            for item in semantica_cases:
                if item["query"] == query_text:
                    return str(item["id"])
                if str(item["id"]) in ("Q1.3", "Q3.1", "Q3.2"):
                    dec = decompose_hybrid_query(str(item["query"]))
                    if dec["sql_query"] == query_text:
                        return str(item["id"])
            return "Q1.1"

        class _PerQueryMcp:
            async def check_answerable(self, _q: str) -> bool:
                return True

            async def ask_question(self, q: str) -> dict[str, Any]:
                qid = _match_qid(q)
                return dict(payload_map[qid])

        def _router(state: Any) -> Any:
            q = state.get("original_query", "")
            qid = _match_qid(q)
            intent = "hybrid_query" if qid in sop_map else "structured_data_query"
            return intent_router(state, llm=_mock_router_llm(intent))

        def _retriever(state: Any) -> dict[str, Any]:
            q = state.get("original_query", "")
            qid = _match_qid(q)
            chunk = sop_map.get(qid)
            return {"retrieved_docs": [chunk] if chunk else []}

        mcp = _PerQueryMcp()

        async def _sql_node(state: Any) -> Any:
            return await mcp_sql_node(state, client=mcp)

        async def _hybrid_node(state: Any) -> Any:
            return await hybrid_query_node(state, client=mcp, retriever_fn=_retriever)

        graph = build_graph(
            node_overrides={
                "intent_router": _router,
                "mcp_sql_node": _sql_node,
                "hybrid_query_node": _hybrid_node,
            },
        )

        results = []
        for item in semantica_cases:
            res = await execute_test_case(graph=graph, test_case=item)
            results.append(res)

        scorecard = compute_scorecard(results)
        assert scorecard.mean_context_precision >= 0.85
        assert scorecard.mean_faithfulness >= 0.90
        assert scorecard.mean_temporal_accuracy >= 0.95
        assert scorecard.all_targets_met is True


class TestSem07RoutingAndPrecedence:
    """Integration tests for SEM-07 provenance_audit route, sql_query rewriting, and precedence."""

    @pytest.mark.asyncio
    async def test_provenance_audit_route_bypasses_mcp_sql_node(self) -> None:
        """provenance_audit must route to provenance_audit_node -> memory_manager and never call MCP."""
        from src.graph.nodes import provenance_audit_node

        pm = ProvenanceManager()
        prior_ref = pm.record_execution_provenance(
            query="Count orders",
            response_text="10 orders",
            trace_id="sem07-prior-1",
        )
        prior_verdict = PolicyVerdict(is_compliant=True, shacl_valid=True)

        mcp = _MockMcpClient(
            payload={
                "answer": "Should not be called",
                "sql": "SELECT 1;",
                "rows": [],
                "row_count": 0,
            }
        )

        async def _sql_node(state: Any) -> Any:
            return await mcp_sql_node(state, client=mcp)

        def _audit_node(state: Any) -> Any:
            return provenance_audit_node(state, provenance_manager=pm)

        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_structured.invoke.return_value = IntentClassification(
            intent="provenance_audit",
            provenance_mode="verify_only",
            reasoning="Pure CortexGraph SHA-256 chain verification.",
        )

        graph = build_graph(
            node_overrides={
                "intent_router": lambda s: intent_router(s, llm=mock_llm),
                "mcp_sql_node": _sql_node,
                "provenance_audit_node": _audit_node,
            }
        )

        initial = create_initial_state(
            original_query="Verify cryptographic SHA-256 provenance integrity for the audit ledger.",
            messages=[
                HumanMessage(
                    content="Verify cryptographic SHA-256 provenance integrity for the audit ledger.",
                    id="msg-sem07-audit",
                )
            ],
            provenance_ref=prior_ref,
            policy_verdict=prior_verdict,
        )

        result = await graph.ainvoke(initial)

        assert mcp.recorded_queries == []
        assert result["intent"] == "provenance_audit"
        assert result["provenance_mode"] == "verify_only"
        assert result["is_grounded"] is True
        assert "VERIFIED" in result["messages"][-1].content
        assert prior_ref.provenance_id in result["messages"][-1].content

    @pytest.mark.asyncio
    async def test_structured_data_query_uses_rewritten_sql_query_in_mcp_sql_node(self) -> None:
        """structured_data_query passes rewritten sub_queries['sql_query'] to Auto-Ontology MCP."""
        raw_query = "Trace the W3C PROV-O order-to-cash lineage from Sales.Orders to Sales.Invoices."
        rewritten_sql = "List Sales.Orders joined with Sales.Invoices showing OrderID, InvoiceID, and InvoiceDate."

        mcp = _MockMcpClient(
            payload={
                "answer": "Returned 2 order-to-invoice rows.",
                "sql": "SELECT OrderID, InvoiceID, InvoiceDate FROM sales.Invoices LIMIT 2;",
                "rows": [{"OrderID": 100, "InvoiceID": 200, "InvoiceDate": "2026-10-01"}],
                "row_count": 1,
                "latency_ms": 8.0,
            }
        )

        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_structured.invoke.return_value = IntentClassification(
            intent="structured_data_query",
            provenance_mode="attach_lineage",
            reasoning="Relational order-to-cash query with lineage attachment.",
            sql_query=rewritten_sql,
        )

        async def _sql_node(state: Any) -> Any:
            return await mcp_sql_node(state, client=mcp)

        graph = build_graph(
            node_overrides={
                "intent_router": lambda s: intent_router(s, llm=mock_llm),
                "mcp_sql_node": _sql_node,
            }
        )

        initial = create_initial_state(
            original_query=raw_query,
            messages=[HumanMessage(content=raw_query, id="msg-sem07-sql")],
        )
        result = await graph.ainvoke(initial)

        assert mcp.recorded_queries == [rewritten_sql]
        assert result["intent"] == "structured_data_query"
        assert result["provenance_mode"] == "attach_lineage"
        assert result["sub_queries"] == {"sql_query": rewritten_sql}
        assert result["sql_artifact"] is not None
        assert result["sql_artifact"].query == rewritten_sql
        assert result["provenance_ref"] is not None

    @pytest.mark.parametrize(
        ("query", "expected_intent", "expected_prov_mode", "rag_q", "sql_q", "expected_sub_queries"),
        [
            (
                "Verify the SHA-256 provenance chain and export W3C PROV-O.",
                "provenance_audit",
                "verify_only",
                None,
                None,
                {},
            ),
            (
                "List orders and invoices with W3C PROV-O lineage.",
                "structured_data_query",
                "attach_lineage",
                None,
                "List orders and invoices with OrderID and InvoiceID.",
                {"sql_query": "List orders and invoices with OrderID and InvoiceID."},
            ),
            (
                "Which cold-room sensors exceeded 5.0C per our cold-chain SOP, with PROV-O lineage?",
                "hybrid_query",
                "attach_lineage",
                "What is the cold-chain SOP temperature threshold and escalation procedure?",
                "List cold-room sensors with temperature above 5.0C.",
                {
                    "rag_query": "What is the cold-chain SOP temperature threshold and escalation procedure?",
                    "sql_query": "List cold-room sensors with temperature above 5.0C.",
                },
            ),
            (
                "What does ADR-003 say about ChromaDB chunking?",
                "knowledge_query",
                "none",
                None,
                None,
                {},
            ),
        ],
    )
    def test_precedence_across_provenance_db_sop_and_knowledge(
        self,
        query: str,
        expected_intent: str,
        expected_prov_mode: str,
        rag_q: str | None,
        sql_q: str | None,
        expected_sub_queries: dict[str, str],
    ) -> None:
        """Verify intent_router preserves 5-level precedence, provenance_mode, and sub_queries."""
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_structured.invoke.return_value = IntentClassification(
            intent=expected_intent,  # type: ignore[arg-type]
            provenance_mode=expected_prov_mode,  # type: ignore[arg-type]
            reasoning=f"Precedence test for {expected_intent}.",
            rag_query=rag_q,
            sql_query=sql_q,
        )

        state = create_initial_state(
            original_query=query,
            sub_queries={"stale": "value"},
        )
        result = intent_router(state, llm=mock_llm)

        assert result["intent"] == expected_intent
        assert result["provenance_mode"] == expected_prov_mode
        assert result["sub_queries"] == expected_sub_queries
