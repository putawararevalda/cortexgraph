"""Unit tests for AutoOntologyGraphAdapter, hybrid SOP entity linking, and deterministic coverage."""

from typing import Any

import pytest
import yaml
from fastmcp import FastMCP

from src.graph.state import RetrievedChunk
from src.rag.mcp_client import AutoOntologyMcpClient
from src.semantica_layer import (
    DEFAULT_WWI_CATALOG,
    AutoOntologyGraphAdapter,
    check_entity_coverage,
    hydrate_from_catalog,
    link_retrieved_chunks,
)


class TestCatalogHydration:
    """Tests for hydrating Auto-Ontology semantic models into Semantica ContextGraph."""

    def test_hydrate_default_wwi_catalog_nodes_and_edges(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)

        assert graph.has_node("urn:wwi:entity:Sales.Customers#CustomerID")
        assert graph.has_node("urn:wwi:entity:Sales.Customers_Archive#CustomerID")
        assert graph.has_node("urn:wwi:entity:Sales.Invoices#InvoiceID")
        assert graph.has_node("urn:wwi:entity:Warehouse.StockItems#StockItemID")
        assert graph.has_node(
            "urn:wwi:entity:Warehouse.ColdRoomTemperatures_Archive#ColdRoomTemperatureID"
        )
        assert graph.has_node("urn:wwi:entity:Purchasing.Suppliers#SupplierID")

        invoiced_edges = graph.find_edges(edge_type="INVOICED_TO")
        assert len(invoiced_edges) == 1
        assert invoiced_edges[0]["source"] == "urn:wwi:entity:Sales.Invoices#InvoiceID"
        assert invoiced_edges[0]["target"] == "urn:wwi:entity:Sales.Customers#CustomerID"

        supplied_edges = graph.find_edges(edge_type="SUPPLIED_BY")
        assert len(supplied_edges) == 1
        assert supplied_edges[0]["source"] == "urn:wwi:entity:Warehouse.StockItems#StockItemID"
        assert supplied_edges[0]["target"] == "urn:wwi:entity:Purchasing.Suppliers#SupplierID"

        cold_room_edges = graph.find_edges(edge_type="STORED_IN_COLD_ROOM")
        assert len(cold_room_edges) == 1
        assert cold_room_edges[0]["source"] == "urn:wwi:entity:Warehouse.StockItems#StockItemID"
        assert (
            cold_room_edges[0]["target"]
            == "urn:wwi:entity:Warehouse.ColdRoomTemperatures#ColdRoomTemperatureID"
        )

    def test_hydrate_export_model_yaml_payload(self) -> None:
        yaml_model = """
        database: wideworldimporters
        tables:
          - name: Sales.Invoices
            pk: InvoiceID
            attributes:
              - name: InvoiceID
              - name: CustomerID
          - name: Sales.Customers
            pk: CustomerID
            attributes:
              - name: CustomerID
              - name: CreditLimit
        joins:
          - from_table: Sales.Invoices
            to_table: Sales.Customers
            relationship: INVOICED_TO
            on: CustomerID
        terms:
          - name: credit breach
            entity: Sales.Customers
            aliases:
              - credit hold
        """
        payload = yaml.safe_load(yaml_model)
        adapter = AutoOntologyGraphAdapter()
        graph = adapter.hydrate_from_catalog(payload)

        assert graph.has_node("urn:wwi:entity:Sales.Invoices#InvoiceID")
        assert graph.has_node("urn:wwi:entity:Sales.Customers#CustomerID")
        assert len(graph.find_edges(edge_type="INVOICED_TO")) == 1
        assert adapter.check_entity_coverage(graph, "Which accounts are on credit hold?") is True


class TestHybridEntityLinking:
    """Tests for linking data/wwi_sops/ RetrievedChunks to SQL entities via GOVERNED_BY."""

    def test_link_wwi_sop_chunks_creates_governed_by_edges(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        chunks = [
            RetrievedChunk(
                chunk_id="wwi_cold_chain_sop::chunk_0",
                content=(
                    "All chiller stock items (Warehouse.StockItems.IsChillerStock = 1) must be "
                    "stored at or below 5.0°C. Any reading in Warehouse.ColdRoomTemperatures_Archive "
                    "above 5.0°C is an excursion."
                ),
                source_path="data/wwi_sops/wwi_cold_chain_sop.md",
                heading_path="Policy Threshold: 5.0°C Maximum Limit",
                score=0.92,
                metadata={"tags": ["wwi", "sop", "cold-chain"]},
            ),
            RetrievedChunk(
                chunk_id="wwi_credit_limit_policy::chunk_0",
                content=(
                    "Historical invoices in Sales.Invoices must be evaluated against the "
                    "CreditLimit in Sales.Customers_Archive valid at InvoiceDate."
                ),
                source_path="data/wwi_sops/wwi_credit_limit_policy.md",
                heading_path="Point-in-Time Evaluation Rule",
                score=0.89,
                metadata={"tags": ["wwi", "sop", "credit-limit"]},
            ),
            RetrievedChunk(
                chunk_id="wwi_supplier_risk_reorder_sop::chunk_0",
                content=(
                    "'Fabrikam, Inc.' (Purchasing.Suppliers) is flagged HIGH RISK. Check open "
                    "Purchasing.PurchaseOrders and Warehouse.StockItemHoldings where "
                    "QuantityOnHand < ReorderLevel."
                ),
                source_path="data/wwi_sops/wwi_supplier_risk_reorder_sop.md",
                heading_path="High-Risk Supplier Watchlist",
                score=0.91,
                metadata={"tags": ["wwi", "sop", "supplier-risk"]},
            ),
        ]

        updated = link_retrieved_chunks(graph, chunks)

        assert updated.has_node("urn:wwi:sop:wwi_cold_chain_sop::chunk_0")
        assert updated.has_node("urn:wwi:sop:wwi_credit_limit_policy::chunk_0")
        assert updated.has_node("urn:wwi:sop:wwi_supplier_risk_reorder_sop::chunk_0")

        governed_edges = updated.find_edges(edge_type="GOVERNED_BY")
        edge_pairs = {(e["source"], e["target"]) for e in governed_edges}

        assert (
            "urn:wwi:entity:Warehouse.ColdRoomTemperatures_Archive#ColdRoomTemperatureID",
            "urn:wwi:sop:wwi_cold_chain_sop::chunk_0",
        ) in edge_pairs
        assert (
            "urn:wwi:entity:Warehouse.StockItems#StockItemID",
            "urn:wwi:sop:wwi_cold_chain_sop::chunk_0",
        ) in edge_pairs
        assert (
            "urn:wwi:entity:Sales.Customers_Archive#CustomerID",
            "urn:wwi:sop:wwi_credit_limit_policy::chunk_0",
        ) in edge_pairs
        assert (
            "urn:wwi:entity:Purchasing.Suppliers#SupplierID",
            "urn:wwi:sop:wwi_supplier_risk_reorder_sop::chunk_0",
        ) in edge_pairs
        assert (
            "urn:wwi:entity:Purchasing.PurchaseOrders#PurchaseOrderID",
            "urn:wwi:sop:wwi_supplier_risk_reorder_sop::chunk_0",
        ) in edge_pairs


class TestDeterministicEntityCoverage:
    """Tests for deterministic ContextGraph entity coverage replacing _is_relational_query."""

    @pytest.mark.parametrize(
        "query",
        [
            "Which readings in Warehouse.ColdRoomTemperatures_Archive exceeded 5.0°C?",
            "Show cold-room temperature excursions for sensor 2",
            "Which chiller stock items are below ReorderLevel?",
            "Audit historical CreditLimit breaches in Customers_Archive",
            "List open purchase orders for Fabrikam, Inc.",
        ],
    )
    def test_coverage_positive_for_wwi_entities(self, query: str) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        assert check_entity_coverage(graph, query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "What is the weather in Tokyo?",
            "Any question",
            "Tell me a joke about cats",
            "",
        ],
    )
    def test_coverage_negative_for_non_wwi_queries(self, query: str) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        assert check_entity_coverage(graph, query) is False

    @pytest.mark.asyncio
    async def test_mcp_client_covers_cold_room_archive_when_mcp_returns_zero(self) -> None:
        server = FastMCP(name="zero-coverage-mcp")

        @server.tool(name="check_answerable")
        def zero_check(question: str) -> dict[str, Any]:
            return {"coverage": 0.0, "candidates": [], "question": question}

        client = AutoOntologyMcpClient(transport=server)
        is_covered = await client.check_answerable(
            "Which readings in ColdRoomTemperatures_Archive show cold-room excursions?"
        )
        assert is_covered is True
