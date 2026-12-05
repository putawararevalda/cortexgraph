"""Semantica AGI deterministic graph, rules, temporal, and provenance layer."""

from src.semantica_layer.graph_adapter import (
    DEFAULT_WWI_CATALOG,
    AutoOntologyGraphAdapter,
    check_entity_coverage,
    hydrate_from_catalog,
    link_retrieved_chunks,
)
from src.semantica_layer.provenance import ProvenanceManager
from src.semantica_layer.rules_engine import PolicyVerdict, SemanticaRuleEvaluator
from src.semantica_layer.temporal_engine import (
    IntervalCheckResult,
    TemporalAuditEvaluator,
)

__all__ = [
    "AutoOntologyGraphAdapter",
    "DEFAULT_WWI_CATALOG",
    "IntervalCheckResult",
    "PolicyVerdict",
    "ProvenanceManager",
    "SemanticaRuleEvaluator",
    "TemporalAuditEvaluator",
    "check_entity_coverage",
    "hydrate_from_catalog",
    "link_retrieved_chunks",
]
