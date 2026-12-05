"""Zero-LLM deterministic rules, SHACL validation, Rete, and Datalog reasoning engine."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, cast

from semantica.context import ContextGraph, Policy, PolicyEngine
from semantica.ontology import OntologyValidator, SHACLGenerator
from semantica.reasoning import DatalogReasoner, Fact, ReteEngine, Rule, RuleType

from src.graph.state import PolicyVerdict, SqlArtifact
from src.semantica_layer.temporal_engine import TemporalAuditEvaluator

__all__ = [
    "COLD_CHAIN_MAX_TEMP_C",
    "HIGH_RISK_SUPPLIERS",
    "PolicyVerdict",
    "SemanticaRuleEvaluator",
]

COLD_CHAIN_MAX_TEMP_C: float = 5.0
HIGH_RISK_SUPPLIERS: frozenset[str] = frozenset({"fabrikam, inc.", "fabrikam inc", "fabrikam"})

_ATOM_RE = re.compile(r"[^a-z0-9_]+")


def _to_atom(value: Any) -> str:
    """Normalize an arbitrary identifier into a safe lowercase Datalog atom."""
    cleaned = _ATOM_RE.sub("_", str(value).strip().lower()).strip("_")
    return cleaned or "unknown"


def _to_float(value: Any) -> float | None:
    """Safely coerce numeric values to float, returning None if not numeric."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _is_truthy_flag(value: Any) -> bool:
    """Return True if a SQL boolean/bit flag (1, True, '1', 'true') is active."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


# PolicyVerdict is defined in src.graph.state and re-exported here.


class SemanticaRuleEvaluator:
    """Zero-LLM deterministic policy evaluator using SHACL, Rete, Datalog, and PolicyEngine."""

    def __init__(self) -> None:
        """Initialize Semantica deterministic validators, policy registry, and temporal helper."""
        self._shacl_generator = SHACLGenerator()
        self._ontology_validator = OntologyValidator()
        self._temporal_evaluator = TemporalAuditEvaluator()
        self._policy_engine = self._build_policy_engine()

    @staticmethod
    def _build_policy_engine() -> PolicyEngine:
        """Register Wide World Importers deterministic compliance policies."""
        engine = PolicyEngine(graph_store=ContextGraph())
        now = datetime.now(UTC).isoformat()
        policies = [
            Policy(
                policy_id="H1_COLD_CHAIN_5C",
                name="WWI Cold-Chain 5.0C Maximum Threshold",
                description="All IsChillerStock=1 items and cold-room sensors must stay <= 5.0C.",
                rules={"max_temperature_c": COLD_CHAIN_MAX_TEMP_C, "chiller_only": True},
                category="cold_chain",
                version="1.0",
                created_at=now,
                updated_at=now,
            ),
            Policy(
                policy_id="H2_POINT_IN_TIME_CREDIT",
                name="WWI Point-in-Time Credit Limit Audit",
                description="Invoices must not exceed active CreditLimit at InvoiceDate.",
                rules={"point_in_time": True, "flag_post_invoice_edits": True},
                category="credit_audit",
                version="1.0",
                created_at=now,
                updated_at=now,
            ),
            Policy(
                policy_id="H3_HIGH_RISK_SUPPLIER_REORDER",
                name="WWI High-Risk Supplier & Low-Stock Chiller Escalation",
                description="Flag at-risk orders from watchlist suppliers and low-stock chillers.",
                rules={"watchlist": sorted(HIGH_RISK_SUPPLIERS), "escalate_chiller": True},
                category="supply_chain",
                version="1.0",
                created_at=now,
                updated_at=now,
            ),
        ]
        for policy in policies:
            engine.add_policy(policy)
        return engine

    @property
    def policy_engine(self) -> PolicyEngine:
        """Return the registered Semantica PolicyEngine."""
        return self._policy_engine

    def _collect_data_rows(
        self, graph: ContextGraph, sql_artifact: SqlArtifact | None
    ) -> list[dict[str, Any]]:
        """Collect structured data rows from SqlArtifact and hydrated ContextGraph records."""
        rows: list[dict[str, Any]] = []
        if sql_artifact is not None and sql_artifact.data_preview:
            rows.extend(dict(r) for r in sql_artifact.data_preview)

        for node in graph.find_nodes(node_type="temporal_record"):
            meta = cast(dict[str, Any], node.get("metadata") or {})
            if meta:
                rows.append(dict(meta))
        return rows

    def _validate_shacl(
        self, graph: ContextGraph, rows: list[dict[str, Any]]
    ) -> tuple[bool, list[str]]:
        """Validate graph ontology structure with SHACLGenerator/OntologyValidator and row shapes."""
        violations: list[str] = []

        sql_nodes = graph.find_nodes(node_type="sql_entity")
        classes = [
            {"name": str((n.get("metadata") or {}).get("table_name") or n.get("id"))}
            for n in sql_nodes
        ]
        if not classes:
            classes = [{"name": "ColdRoomTemperature"}, {"name": "Customer"}, {"name": "StockItem"}]

        ontology_spec: dict[str, Any] = {
            "name": "WideWorldImporters",
            "classes": classes,
            "properties": [
                {"name": "Temperature", "domain": "ColdRoomTemperatures", "range": "xsd:decimal"},
                {"name": "CreditLimit", "domain": "Customers", "range": "xsd:decimal"},
                {"name": "QuantityOnHand", "domain": "StockItemHoldings", "range": "xsd:integer"},
                {"name": "ReorderLevel", "domain": "StockItemHoldings", "range": "xsd:integer"},
            ],
        }

        self._shacl_generator.generate(ontology_spec)
        validation_res = self._ontology_validator.validate(ontology_spec)
        if not validation_res.valid:
            for err in validation_res.errors:
                violations.append(f"SHACL_ONTOLOGY_ERROR: {err}")

        for idx, row in enumerate(rows):
            if "Temperature" in row and _to_float(row.get("Temperature")) is None:
                violations.append(
                    f"SHACL_SHAPE_VIOLATION: row[{idx}].Temperature must be numeric"
                )
            if "CreditLimit" in row:
                credit_val = _to_float(row.get("CreditLimit"))
                if credit_val is None or credit_val < 0:
                    violations.append(
                        f"SHACL_SHAPE_VIOLATION: row[{idx}].CreditLimit must be non-negative"
                    )
            if "QuantityOnHand" in row and _to_float(row.get("QuantityOnHand")) is None:
                violations.append(
                    f"SHACL_SHAPE_VIOLATION: row[{idx}].QuantityOnHand must be numeric"
                )

        return len(violations) == 0, violations

    def _run_rete_rules(
        self, rows: list[dict[str, Any]]
    ) -> tuple[list[str], list[str]]:
        """Evaluate H1, H2, and H3 deterministic constraints using Semantica ReteEngine."""
        rete = ReteEngine()
        rules = [
            Rule(
                rule_id="H1_COLD_CHAIN_EXCURSION",
                name="COLD_CHAIN_EXCURSION_H1",
                conditions=["chiller_excursion(?sensor, ?temp)"],
                conclusion="violate(COLD_CHAIN_EXCURSION_H1)",
                rule_type=RuleType.CONSTRAINT,
            ),
            Rule(
                rule_id="H2_CREDIT_LIMIT_BREACH",
                name="CREDIT_LIMIT_EXCEEDED_H2",
                conditions=["credit_breach(?customer, ?amount, ?limit)"],
                conclusion="violate(CREDIT_LIMIT_EXCEEDED_H2)",
                rule_type=RuleType.CONSTRAINT,
            ),
            Rule(
                rule_id="H3_CHILLER_LOW_STOCK",
                name="CHILLER_LOW_STOCK_ESCALATION_H3",
                conditions=["chiller_low_stock(?item, ?qty, ?reorder)"],
                conclusion="escalate(CHILLER_LOW_STOCK_ESCALATION_H3)",
                rule_type=RuleType.IMPLICATION,
            ),
        ]
        rete.build_network(rules)

        inferred: list[str] = []
        for idx, row in enumerate(rows):
            # H1: Temperature > 5.0C for IsChillerStock=1 or cold-room sensor readings
            temp = _to_float(row.get("Temperature"))
            is_chiller = _is_truthy_flag(row.get("IsChillerStock")) or (
                "ColdRoomSensorNumber" in row
                or str(row.get("table_name", "")).lower().startswith("coldroom")
            )
            if temp is not None and is_chiller and temp > COLD_CHAIN_MAX_TEMP_C:
                sensor = row.get("ColdRoomSensorNumber") or row.get("StockItemID") or f"row_{idx}"
                rete.add_fact(
                    Fact(
                        fact_id=f"h1_{idx}",
                        predicate="chiller_excursion",
                        arguments=[str(sensor), str(temp)],
                    )
                )
                inferred.append(f"cold_chain_excursion({sensor}, {temp}C > {COLD_CHAIN_MAX_TEMP_C}C)")

            # H2: Invoice amount exceeds active CreditLimit
            credit_limit = _to_float(row.get("CreditLimit"))
            invoice_amount = _to_float(
                row.get("InvoiceAmount")
                if "InvoiceAmount" in row
                else row.get("TotalAmount", row.get("ExtendedPrice"))
            )
            if credit_limit is not None and invoice_amount is not None and invoice_amount > credit_limit:
                cust = row.get("CustomerID") or row.get("CustomerName") or f"row_{idx}"
                rete.add_fact(
                    Fact(
                        fact_id=f"h2_{idx}",
                        predicate="credit_breach",
                        arguments=[str(cust), str(invoice_amount), str(credit_limit)],
                    )
                )
                inferred.append(
                    f"credit_limit_breach({cust}, amount={invoice_amount}, limit={credit_limit})"
                )

            # H3: QuantityOnHand < ReorderLevel for chiller stock
            qty = _to_float(row.get("QuantityOnHand"))
            reorder = _to_float(row.get("ReorderLevel"))
            if qty is not None and reorder is not None and qty < reorder and _is_truthy_flag(row.get("IsChillerStock")):
                item = row.get("StockItemID") or row.get("StockItemName") or f"row_{idx}"
                rete.add_fact(
                    Fact(
                        fact_id=f"h3_{idx}",
                        predicate="chiller_low_stock",
                        arguments=[str(item), str(qty), str(reorder)],
                    )
                )
                inferred.append(f"chiller_reorder_escalation({item}, qty={qty}, reorder={reorder})")

        matches = rete.match_patterns()
        violated_rules: list[str] = []
        for match in matches:
            rule_name = match.rule.name
            entry = f"{rule_name}: {match.bindings}"
            if entry not in violated_rules:
                violated_rules.append(entry)

        return violated_rules, inferred

    def _run_datalog_inference(
        self, graph: ContextGraph, rows: list[dict[str, Any]]
    ) -> tuple[list[str], list[str]]:
        """Run multi-hop DatalogReasoner inference for H3 at_risk_order and chiller_at_risk."""
        reasoner = DatalogReasoner()

        # Load structural relationships from ContextGraph if instance edges exist
        for edge in graph.find_edges():
            edge_type = str(edge.get("edge_type", "")).upper()
            src = _to_atom(edge.get("source_id", ""))
            tgt = _to_atom(edge.get("target_id", ""))
            if edge_type == "SUPPLIED_BY":
                reasoner.add_fact(f"supplied_by({src}, {tgt})")
            elif edge_type == "ORDERED_FROM":
                reasoner.add_fact(f"open_po({src}, {tgt})")

        for idx, row in enumerate(rows):
            sup_id = row.get("SupplierID")
            sup_name = row.get("SupplierName")
            sup_atom = _to_atom(sup_id if sup_id is not None else (sup_name or f"sup_{idx}"))

            if sup_name is not None:
                sup_name_str = str(sup_name).strip().lower()
                reasoner.add_fact(f"supplier_name({sup_atom}, {_to_atom(sup_name_str)})")
                if sup_name_str in HIGH_RISK_SUPPLIERS:
                    reasoner.add_fact(f"flagged_supplier({sup_atom})")

            if _is_truthy_flag(row.get("IsHighRiskSupplier")):
                reasoner.add_fact(f"flagged_supplier({sup_atom})")

            item_id = row.get("StockItemID") or row.get("StockItemName")
            if item_id is not None:
                item_atom = _to_atom(item_id)
                if sup_id is not None or sup_name is not None:
                    reasoner.add_fact(f"supplied_by({item_atom}, {sup_atom})")

                qty = _to_float(row.get("QuantityOnHand"))
                reorder = _to_float(row.get("ReorderLevel"))
                if qty is not None and reorder is not None and qty < reorder:
                    reasoner.add_fact(f"low_stock({item_atom})")

                if _is_truthy_flag(row.get("IsChillerStock")):
                    reasoner.add_fact(f"chiller_stock({item_atom})")

            po_id = row.get("PurchaseOrderID")
            if po_id is not None and (sup_id is not None or sup_name is not None):
                is_finalized = row.get("IsOrderFinalized")
                if is_finalized is None or not _is_truthy_flag(is_finalized):
                    reasoner.add_fact(f"open_po({_to_atom(po_id)}, {sup_atom})")

        reasoner.add_rule("high_risk_supplier(Sup) :- supplier_name(Sup, fabrikam_inc)")
        reasoner.add_rule("high_risk_supplier(Sup) :- flagged_supplier(Sup)")
        reasoner.add_rule(
            "at_risk_order(Item) :- low_stock(Item), supplied_by(Item, Sup), high_risk_supplier(Sup)"
        )
        reasoner.add_rule(
            "at_risk_order(PO) :- open_po(PO, Sup), high_risk_supplier(Sup)"
        )
        reasoner.add_rule(
            "chiller_at_risk(Item) :- at_risk_order(Item), chiller_stock(Item)"
        )

        reasoner.derive_all()

        inferred: list[str] = []
        violated: list[str] = []

        for binding in reasoner.query("at_risk_order(X)"):
            target = binding.get("X")
            if target:
                fact_str = f"at_risk_order({target})"
                if fact_str not in inferred:
                    inferred.append(fact_str)
                rule_str = f"AT_RISK_SUPPLIER_ORDER_H3: {fact_str}"
                if rule_str not in violated:
                    violated.append(rule_str)

        for binding in reasoner.query("chiller_at_risk(X)"):
            target = binding.get("X")
            if target:
                fact_str = f"chiller_at_risk({target})"
                if fact_str not in inferred:
                    inferred.append(fact_str)

        return violated, inferred

    def evaluate(
        self,
        graph: ContextGraph,
        sql_artifact: SqlArtifact | None = None,
    ) -> PolicyVerdict:
        """Deterministically evaluate WWI policy rules over ContextGraph and SqlArtifact."""
        rows = self._collect_data_rows(graph, sql_artifact)

        shacl_valid, shacl_violations = self._validate_shacl(graph, rows)
        rete_violations, rete_inferred = self._run_rete_rules(rows)
        datalog_violations, datalog_inferred = self._run_datalog_inference(graph, rows)
        temporal_conflicts = self._temporal_evaluator.detect_post_invoice_edits(rows)

        violated_rules = [*shacl_violations, *rete_violations, *datalog_violations]
        inferred_facts = [*rete_inferred, *datalog_inferred]

        is_compliant = shacl_valid and len(violated_rules) == 0

        return PolicyVerdict(
            is_compliant=is_compliant,
            shacl_valid=shacl_valid,
            violated_rules=violated_rules,
            temporal_conflicts=temporal_conflicts,
            inferred_facts=inferred_facts,
        )
