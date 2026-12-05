"""Deterministic offline unit tests for Semantica rules, SHACL, Datalog, and temporal engine."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.config import Settings
from src.graph.edges import MAX_RETRIES
from src.graph.state import SqlArtifact
from src.rag.mcp_client import AutoOntologyMcpClient
from src.semantica_layer import (
    DEFAULT_WWI_CATALOG,
    PolicyVerdict,
    SemanticaRuleEvaluator,
    TemporalAuditEvaluator,
    hydrate_from_catalog,
)


def _make_sql_artifact(rows: list[dict[str, object]], sql: str = "SELECT 1;") -> SqlArtifact:
    return SqlArtifact(
        query="test query",
        generated_sql=sql,
        row_count=len(rows),
        data_preview=rows,
        execution_time_ms=1.0,
    )


class TestSemanticaRuleEvaluatorH1ColdChain:
    """H1: Cold-chain 5.0C maximum temperature threshold for IsChillerStock=1."""

    def test_compliant_chiller_temperature(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [{"ColdRoomSensorNumber": 1, "StockItemID": 220, "IsChillerStock": 1, "Temperature": 4.2}]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert isinstance(verdict, PolicyVerdict)
        assert verdict.shacl_valid is True
        assert verdict.is_compliant is True
        assert verdict.violated_rules == []

    def test_excursion_above_5c_violates_h1(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [{"ColdRoomSensorNumber": 2, "StockItemID": 220, "IsChillerStock": 1, "Temperature": 6.4}]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.shacl_valid is True
        assert verdict.is_compliant is False
        assert any("COLD_CHAIN_EXCURSION_H1" in rule for rule in verdict.violated_rules)
        assert any("cold_chain_excursion" in fact for fact in verdict.inferred_facts)

    def test_non_chiller_item_above_5c_is_compliant(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [{"StockItemID": 101, "IsChillerStock": 0, "Temperature": 18.0}]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.is_compliant is True
        assert verdict.violated_rules == []

    def test_shacl_shape_violation_on_non_numeric_temperature(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [{"ColdRoomSensorNumber": 1, "IsChillerStock": 1, "Temperature": "invalid"}]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.shacl_valid is False
        assert verdict.is_compliant is False
        assert any("SHACL_SHAPE_VIOLATION" in rule for rule in verdict.violated_rules)


class TestSemanticaRuleEvaluatorH2CreditLimit:
    """H2: Point-in-time CreditLimit enforcement and post-invoice edit detection."""

    def test_invoice_within_credit_limit(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [
                {
                    "CustomerID": 1,
                    "CreditLimit": 50000.0,
                    "InvoiceAmount": 32000.0,
                    "InvoiceDate": "2016-05-01T10:00:00Z",
                    "LastEditedWhen": "2016-04-15T08:00:00Z",
                }
            ]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.is_compliant is True
        assert verdict.violated_rules == []
        assert verdict.temporal_conflicts == []

    def test_invoice_exceeds_credit_limit_and_post_invoice_edit(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [
                {
                    "CustomerID": 42,
                    "CreditLimit": 10000.0,
                    "InvoiceAmount": 14500.0,
                    "InvoiceDate": "2016-05-01T10:00:00Z",
                    "LastEditedWhen": "2016-05-10T12:00:00Z",
                }
            ]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.is_compliant is False
        assert any("CREDIT_LIMIT_EXCEEDED_H2" in rule for rule in verdict.violated_rules)
        assert len(verdict.temporal_conflicts) == 1
        assert "Post-invoice edit detected" in verdict.temporal_conflicts[0]


class TestSemanticaRuleEvaluatorH3SupplierRisk:
    """H3: Multi-hop Datalog at_risk_order inference and low-stock chiller escalation."""

    def test_fabrikam_low_stock_chiller_infers_at_risk_order(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [
                {
                    "SupplierID": 7,
                    "SupplierName": "Fabrikam, Inc.",
                    "StockItemID": 225,
                    "QuantityOnHand": 12,
                    "ReorderLevel": 50,
                    "IsChillerStock": 1,
                }
            ]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.is_compliant is False
        assert "at_risk_order(225)" in verdict.inferred_facts
        assert "chiller_at_risk(225)" in verdict.inferred_facts
        assert any("AT_RISK_SUPPLIER_ORDER_H3" in rule for rule in verdict.violated_rules)
        assert any("CHILLER_LOW_STOCK_ESCALATION_H3" in rule for rule in verdict.violated_rules)

    def test_fabrikam_open_po_infers_at_risk_order(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [
                {
                    "SupplierID": 7,
                    "SupplierName": "Fabrikam, Inc.",
                    "PurchaseOrderID": 9001,
                    "IsOrderFinalized": 0,
                }
            ]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.is_compliant is False
        assert "at_risk_order(9001)" in verdict.inferred_facts

    def test_healthy_supplier_and_stock_is_compliant(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        artifact = _make_sql_artifact(
            [
                {
                    "SupplierID": 4,
                    "SupplierName": "Contoso, Ltd.",
                    "StockItemID": 100,
                    "QuantityOnHand": 120,
                    "ReorderLevel": 40,
                    "IsChillerStock": 1,
                }
            ]
        )
        verdict = SemanticaRuleEvaluator().evaluate(graph, artifact)

        assert verdict.is_compliant is True
        assert verdict.violated_rules == []


class TestTemporalAuditEvaluator:
    """G2: ValidFrom/ValidTo Archive hydration, half-open state_at, and Allen intervals."""

    def test_archive_hydration_and_half_open_state_at(self) -> None:
        graph = hydrate_from_catalog(DEFAULT_WWI_CATALOG)
        evaluator = TemporalAuditEvaluator()

        archive_rows = [
            {
                "CustomerID": 1,
                "CreditLimit": 50000.0,
                "ValidFrom": "2016-01-01T00:00:00.0000000",
                "ValidTo": "2016-06-01T00:00:00.0000000",
            },
            {
                "CustomerID": 1,
                "CreditLimit": 75000.0,
                "ValidFrom": "2016-06-01T00:00:00.0000000",
                "ValidTo": "9999-12-31T23:59:59.9999999",
            },
        ]
        evaluator.hydrate_archive_rows(graph, "Sales.Customers_Archive", archive_rows)

        # Before ValidFrom: no temporal_record active
        snap_before = evaluator.state_at(graph, datetime(2015, 12, 31, tzinfo=UTC))
        temp_before = [n for n in snap_before["nodes"] if n.get("type") == "temporal_record"]
        assert temp_before == []

        # During v1: CreditLimit == 50000
        snap_v1 = evaluator.state_at(graph, datetime(2016, 3, 15, tzinfo=UTC))
        temp_v1 = [n for n in snap_v1["nodes"] if n.get("type") == "temporal_record"]
        assert len(temp_v1) == 1
        assert temp_v1[0]["properties"]["CreditLimit"] == 50000.0

        # Exact boundary ValidTo == ValidFrom: half-open [start, end) selects ONLY v2
        snap_boundary = evaluator.state_at(graph, datetime(2016, 6, 1, 0, 0, 0, tzinfo=UTC))
        temp_boundary = [n for n in snap_boundary["nodes"] if n.get("type") == "temporal_record"]
        assert len(temp_boundary) == 1
        assert temp_boundary[0]["properties"]["CreditLimit"] == 75000.0
        assert temp_boundary[0]["properties"].get("valid_until") is None

        # Far future with 9999-12-31 sentinel normalized to None: v2 remains active
        snap_future = evaluator.state_at(graph, datetime(2028, 1, 1, tzinfo=UTC))
        temp_future = [n for n in snap_future["nodes"] if n.get("type") == "temporal_record"]
        assert len(temp_future) == 1
        assert temp_future[0]["properties"]["CreditLimit"] == 75000.0

    def test_allen_interval_algebra_overlaps_during_contains(self) -> None:
        evaluator = TemporalAuditEvaluator()

        # Overlaps
        res_overlap = evaluator.check_interval_overlap(
            "2016-05-10T10:00:00Z",
            "2016-05-10T12:00:00Z",
            "2016-05-10T11:00:00Z",
            "2016-05-10T13:00:00Z",
        )
        assert res_overlap.overlaps is True
        assert res_overlap.matches is True

        # During (interval A inside interval B)
        res_during = evaluator.check_interval_overlap(
            "2016-05-10T10:30:00Z",
            "2016-05-10T11:30:00Z",
            "2016-05-10T10:00:00Z",
            "2016-05-10T12:00:00Z",
        )
        assert res_during.during is True
        assert res_during.matches is True

        # Contains (interval A contains interval B)
        res_contains = evaluator.check_interval_overlap(
            "2016-05-10T10:00:00Z",
            "2016-05-10T12:00:00Z",
            "2016-05-10T10:30:00Z",
            "2016-05-10T11:30:00Z",
        )
        assert res_contains.contains is True
        assert res_contains.matches is True

        # Disjoint
        res_disjoint = evaluator.check_interval_overlap(
            "2016-05-10T08:00:00Z",
            "2016-05-10T09:00:00Z",
            "2016-05-10T10:00:00Z",
            "2016-05-10T12:00:00Z",
        )
        assert res_disjoint.overlaps is False
        assert res_disjoint.during is False
        assert res_disjoint.contains is False
        assert res_disjoint.matches is False


class TestMockFallbackGuardAndCircuitBreaker:
    """Ensure allow_mock_fallback defaults to False and MAX_RETRIES=2 is preserved."""

    def test_allow_mock_fallback_default_false(self) -> None:
        settings = Settings()
        assert settings.allow_mock_fallback is False
        assert MAX_RETRIES == 2

    @pytest.mark.asyncio
    async def test_mcp_client_does_not_mask_errors_when_mock_fallback_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "src.rag.mcp_client.get_settings",
            lambda: Settings(ALLOW_MOCK_FALLBACK=False),
        )
        client = AutoOntologyMcpClient(mcp_url="http://127.0.0.1:59999/mcp", timeout=0.5)
        result = await client.ask_question("How many customers do we have?")
        assert result["sql"] == ""
        assert result["row_count"] == 0
        assert "error" in result

    @pytest.mark.asyncio
    async def test_mcp_client_uses_registry_only_when_mock_fallback_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "src.rag.mcp_client.get_settings",
            lambda: Settings(ALLOW_MOCK_FALLBACK=True),
        )
        client = AutoOntologyMcpClient(mcp_url="http://127.0.0.1:59999/mcp", timeout=0.5)
        result = await client.ask_question("How many customers do we have?")
        assert result["row_count"] == 1
        assert "CUSTOMERS" in result["sql"]
