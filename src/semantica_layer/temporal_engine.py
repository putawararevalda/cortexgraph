"""Deterministic temporal reasoning and archive hydration for Wide World Importers."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import BaseModel, ConfigDict
from semantica.context import ContextGraph
from semantica.reasoning import IntervalRelation, TemporalInterval, TemporalReasoningEngine

_FRACTIONAL_7_RE = re.compile(r"(\.\d{6})\d+")
_OPEN_ENDED_END = datetime(9999, 12, 30, 23, 59, 59, tzinfo=UTC)


def normalize_utc_datetime(value: datetime | str) -> datetime:
    """Parse a datetime or ISO-8601 string (including SQL Server 7-digit fractions) to UTC."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    raw = value.strip()
    if raw.endswith("Z"):
        raw = f"{raw[:-1]}+00:00"
    raw = _FRACTIONAL_7_RE.sub(r"\1", raw)
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def normalize_valid_to(value: datetime | str | None) -> datetime | None:
    """Normalize SQL Server ValidTo, mapping 9999-12-31 open-ended sentinels to None."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    dt = normalize_utc_datetime(value)
    if dt.year >= 9999:
        return None
    return dt


def _is_half_open_active(
    valid_from: datetime | str | None,
    valid_until: datetime | str | None,
    ts_utc: datetime,
) -> bool:
    """Enforce SQL Server FOR SYSTEM_TIME AS OF half-open [valid_from, valid_until) semantics."""
    if valid_from is not None:
        start = normalize_utc_datetime(valid_from)
        if ts_utc < start:
            return False
    if valid_until is not None:
        end = normalize_valid_to(valid_until)
        if end is not None and ts_utc >= end:
            return False
    return True


class IntervalCheckResult(BaseModel):
    """Structured Allen Interval Algebra comparison result."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    overlaps: bool
    during: bool
    contains: bool
    relation: str
    matches: bool


class TemporalAuditEvaluator:
    """Deterministic bi-temporal evaluator using Semantica ContextGraph and TemporalReasoningEngine."""

    def __init__(self) -> None:
        """Initialize the underlying Semantica TemporalReasoningEngine."""
        self._engine = TemporalReasoningEngine()

    def hydrate_archive_rows(
        self,
        graph: ContextGraph,
        table_name: str,
        rows: list[dict[str, Any]],
        *,
        pk_field: str | None = None,
    ) -> ContextGraph:
        """Map WWI ValidFrom/ValidTo _Archive rows into ContextGraph temporal nodes and edges."""
        matching_entities = [
            node
            for node in graph.find_nodes(node_type="sql_entity")
            if str((node.get("metadata") or {}).get("full_name", "")).lower() == table_name.lower()
            or str((node.get("metadata") or {}).get("table_name", "")).lower()
            == table_name.lower()
        ]
        parent_urn = str(matching_entities[0]["id"]) if matching_entities else None

        for idx, row in enumerate(rows):
            raw_from = row.get("ValidFrom") or row.get("valid_from") or row.get("RecordedWhen")
            raw_to = row.get("ValidTo") or row.get("valid_until")

            valid_from_dt = normalize_utc_datetime(raw_from) if raw_from is not None else None
            valid_until_dt = normalize_valid_to(raw_to)

            valid_from_iso = valid_from_dt.isoformat() if valid_from_dt is not None else None
            valid_until_iso = valid_until_dt.isoformat() if valid_until_dt is not None else None

            pk_val: Any = None
            if pk_field and pk_field in row:
                pk_val = row[pk_field]
            else:
                for candidate in (
                    "CustomerID",
                    "ColdRoomTemperatureID",
                    "ColdRoomSensorNumber",
                    "StockItemID",
                    "InvoiceID",
                    "id",
                ):
                    if candidate in row:
                        pk_val = row[candidate]
                        break
            if pk_val is None:
                pk_val = idx

            version_suffix = valid_from_iso or f"row-{idx}"
            node_id = f"urn:wwi:temporal:{table_name}#{pk_val}@{version_suffix}"

            props = {k: v for k, v in row.items() if k not in {"valid_from", "valid_until"}}
            graph.add_node(
                node_id=node_id,
                node_type="temporal_record",
                content=f"{table_name} record {pk_val}",
                table_name=table_name,
                record_pk=pk_val,
                valid_from=valid_from_iso,
                valid_until=valid_until_iso,
                **props,
            )

            if parent_urn is not None:
                graph.add_edge(
                    source_id=parent_urn,
                    target_id=node_id,
                    edge_type="HAS_TEMPORAL_STATE",
                    valid_from=valid_from_iso,
                    valid_until=valid_until_iso,
                )

        return graph

    def state_at(self, graph: ContextGraph, ts: datetime | str) -> dict[str, Any]:
        """Evaluate point-in-time graph state using half-open [valid_from, valid_until) bounds."""
        ts_utc = normalize_utc_datetime(ts)
        snapshot = graph.state_at(ts_utc)

        raw_nodes = cast(list[dict[str, Any]], snapshot.get("nodes", []))
        active_nodes = [
            node
            for node in raw_nodes
            if _is_half_open_active(
                node.get("valid_from") or (node.get("properties") or {}).get("valid_from"),
                node.get("valid_until") or (node.get("properties") or {}).get("valid_until"),
                ts_utc,
            )
        ]
        active_ids = {str(node["id"]) for node in active_nodes if "id" in node}

        raw_edges = cast(list[dict[str, Any]], snapshot.get("edges", []))
        active_edges = [
            edge
            for edge in raw_edges
            if str(edge.get("source_id")) in active_ids
            and str(edge.get("target_id")) in active_ids
            and _is_half_open_active(
                edge.get("valid_from") or (edge.get("properties") or {}).get("valid_from"),
                edge.get("valid_until") or (edge.get("properties") or {}).get("valid_until"),
                ts_utc,
            )
        ]

        raw_decisions = cast(list[dict[str, Any]], snapshot.get("decisions", []))
        active_decisions = [
            dec
            for dec in raw_decisions
            if _is_half_open_active(dec.get("valid_from"), dec.get("valid_until"), ts_utc)
        ]

        return {
            "timestamp": ts_utc.isoformat(),
            "nodes": active_nodes,
            "edges": active_edges,
            "entities": active_nodes,
            "relationships": active_edges,
            "decisions": active_decisions,
        }

    def check_interval_overlap(
        self,
        start_a: datetime | str,
        end_a: datetime | str | None,
        start_b: datetime | str,
        end_b: datetime | str | None,
    ) -> IntervalCheckResult:
        """Evaluate Allen Interval Algebra (overlaps, during, contains) between two intervals."""
        s_a = normalize_utc_datetime(start_a)
        e_a = normalize_valid_to(end_a) or _OPEN_ENDED_END
        s_b = normalize_utc_datetime(start_b)
        e_b = normalize_valid_to(end_b) or _OPEN_ENDED_END

        iv_a: TemporalInterval = self._engine.normalize_interval(s_a, e_a, "second")
        iv_b: TemporalInterval = self._engine.normalize_interval(s_b, e_b, "second")

        rel: IntervalRelation = self._engine.relation(iv_a, iv_b)
        is_overlaps = bool(self._engine.overlaps(iv_a, iv_b))
        is_during = rel == IntervalRelation.DURING or bool(self._engine.contains(iv_b, iv_a))
        is_contains = rel == IntervalRelation.CONTAINS or bool(self._engine.contains(iv_a, iv_b))

        return IntervalCheckResult(
            overlaps=is_overlaps,
            during=is_during,
            contains=is_contains,
            relation=rel.value,
            matches=is_overlaps or is_during or is_contains,
        )

    def detect_post_invoice_edits(self, rows: list[dict[str, Any]]) -> list[str]:
        """Detect post-invoice customer edits (LastEditedWhen > InvoiceDate) for Q4.3/H2."""
        conflicts: list[str] = []
        for row in rows:
            raw_edited = row.get("LastEditedWhen")
            raw_invoiced = row.get("InvoiceDate")
            if raw_edited is None or raw_invoiced is None:
                continue
            edited_dt = normalize_utc_datetime(raw_edited)
            invoiced_dt = normalize_utc_datetime(raw_invoiced)
            if edited_dt > invoiced_dt:
                entity_ref = row.get("CustomerID") or row.get("InvoiceID") or "unknown"
                conflicts.append(
                    f"Post-invoice edit detected for {entity_ref}: "
                    f"LastEditedWhen ({edited_dt.isoformat()}) > InvoiceDate ({invoiced_dt.isoformat()})"
                )
        return conflicts
