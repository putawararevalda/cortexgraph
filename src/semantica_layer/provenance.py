"""W3C PROV-O provenance manager with chained SHA-256 integrity and prov:Invalidation."""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from typing import Any

from semantica.provenance import (
    InMemoryStorage,
    ProvenanceEntry,
    SQLiteStorage,
)
from semantica.provenance import (
    ProvenanceManager as _SemanticaProvenanceManager,
)

from src.graph.state import (
    PolicyVerdict,
    RetrievedChunk,
    SemanticaProvenanceRef,
    SqlArtifact,
)


def _compute_sha256(payload: str) -> str:
    """Compute a deterministic SHA-256 hex digest for provenance payloads."""
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ProvenanceManager:
    """W3C PROV-O provenance manager backed by Semantica's chained SHA-256 ledger."""

    def __init__(self, storage_path: str | None = None) -> None:
        """Initialize the provenance manager with in-memory or SQLite storage."""
        storage = SQLiteStorage(storage_path) if storage_path else InMemoryStorage()
        self._manager = _SemanticaProvenanceManager(storage=storage)
        self._chain_head: str | None = None

    @property
    def semantica_manager(self) -> _SemanticaProvenanceManager:
        """Return the underlying Semantica ProvenanceManager instance."""
        return self._manager

    @property
    def chain_head(self) -> str | None:
        """Return the latest SHA-256 checksum at the head of the provenance chain."""
        return self._chain_head

    def track_entity(
        self,
        entity_id: str,
        source: str,
        *,
        entity_type: str = "knowledge_artifact",
        activity_id: str | None = None,
        agent_id: str = "urn:cortexgraph:agent:langgraph",
        derived_from_id: str | None = None,
        used_entities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProvenanceEntry | None:
        """Track a W3C PROV-O entity in the chained SHA-256 ledger."""
        entry = self._manager.track_entity(
            entity_id=entity_id,
            source=source,
            entity_type=entity_type,
            activity_id=activity_id,
            agent_id=agent_id,
            derived_from_id=derived_from_id,
            used_entities=used_entities or [],
            metadata=metadata or {},
        )
        if entry is not None and getattr(entry, "checksum", None):
            self._chain_head = str(entry.checksum)
        return entry

    def invalidate_entity(
        self,
        entity_id: str,
        *,
        agent_id: str = "urn:cortexgraph:agent:temporal_audit",
        reason: str = "Superseded by post-invoice edit (LastEditedWhen > InvoiceDate)",
        metadata: dict[str, Any] | None = None,
    ) -> ProvenanceEntry:
        """Record a W3C PROV-O prov:Invalidation entry for a superseded entity."""
        entry = self._manager.invalidate(
            entity_id=entity_id,
            agent_id=agent_id,
            reason=reason,
            metadata=metadata or {},
        )
        if getattr(entry, "checksum", None):
            self._chain_head = str(entry.checksum)
        return entry

    def verify_chain(self) -> dict[str, Any]:
        """Verify the cryptographic SHA-256 hash chain across all recorded entries."""
        result = dict(self._manager.verify_chain())
        result["chain_head"] = self._chain_head
        return result

    def export_prov(self, fmt: str = "turtle", base_uri: str | None = None) -> str:
        """Export the recorded W3C PROV-O graph in Turtle or JSON-LD format."""
        return str(self._manager.export_prov(format=fmt, base_uri=base_uri))

    def get_lineage(self, entity_id: str) -> dict[str, Any]:
        """Return upstream/downstream W3C PROV-O lineage for an entity."""
        return dict(self._manager.get_lineage(entity_id))

    def record_execution_provenance(
        self,
        *,
        query: str,
        response_text: str,
        retrieved_docs: list[RetrievedChunk] | None = None,
        sql_artifact: SqlArtifact | None = None,
        policy_verdict: PolicyVerdict | None = None,
        trace_id: str | None = None,
        agent_id: str = "urn:cortexgraph:agent:langgraph",
    ) -> SemanticaProvenanceRef:
        """Record end-to-end W3C PROV-O lineage for a CortexGraph turn.

        Tracks retrieved ChromaDB chunks, SQL execution artifacts, deterministic
        PolicyVerdict outcomes, and any post-invoice edit invalidations (`prov:Invalidation`),
        returning a `SemanticaProvenanceRef` bound to the SHA-256 chain head.
        """
        run_uid = trace_id or uuid.uuid4().hex
        activity_id = f"urn:cortexgraph:activity:{run_uid}"
        now_iso = datetime.now(UTC).isoformat()

        used_entities: list[str] = []
        derived_from: list[str] = []
        invalidation_ids: list[str] = []
        invalidated_entities: list[str] = []

        # 1. Track retrieved RAG chunks
        for idx, chunk in enumerate(retrieved_docs or []):
            chunk_entity_id = f"urn:cortexgraph:chunk:{chunk.chunk_id or idx}:{run_uid}"
            self.track_entity(
                entity_id=chunk_entity_id,
                source=f"vault://{chunk.source_path}",
                entity_type="sop_chunk",
                activity_id=activity_id,
                agent_id=agent_id,
                metadata={
                    "source_path": chunk.source_path,
                    "heading_path": chunk.heading_path,
                    "score": chunk.score,
                },
            )
            used_entities.append(chunk_entity_id)
            derived_from.append(chunk_entity_id)

        # 2. Track SQL artifact & detect post-invoice edits (Q4.3 prov:Invalidation)
        sql_entity_id: str | None = None
        if sql_artifact is not None and sql_artifact.generated_sql:
            sql_hash = _compute_sha256(sql_artifact.generated_sql)[:12]
            sql_entity_id = f"urn:wwi:sql:{sql_hash}:{run_uid}"
            self.track_entity(
                entity_id=sql_entity_id,
                source="db://wideworldimporters",
                entity_type="sql_query_result",
                activity_id=activity_id,
                agent_id="urn:cortexgraph:agent:auto_ontology_mcp",
                metadata={
                    "query": sql_artifact.query,
                    "generated_sql": sql_artifact.generated_sql,
                    "row_count": sql_artifact.row_count,
                    "execution_time_ms": sql_artifact.execution_time_ms,
                },
            )
            used_entities.append(sql_entity_id)
            derived_from.append(sql_entity_id)

            # Detect post-invoice edits on Customer/Invoice rows (LastEditedWhen > InvoiceDate)
            for row_idx, row in enumerate(sql_artifact.data_preview):
                last_edited = row.get("LastEditedWhen") or row.get("last_edited_when")
                invoice_date = row.get("InvoiceDate") or row.get("invoice_date")
                if last_edited and invoice_date and str(last_edited) > str(invoice_date):
                    inv_id = row.get("InvoiceID") or row.get("CustomerID") or row_idx
                    prior_entity_id = f"urn:wwi:entity:prior_state:{inv_id}:{run_uid}"
                    self.track_entity(
                        entity_id=prior_entity_id,
                        source="db://wideworldimporters#Customers_Archive",
                        entity_type="temporal_snapshot",
                        activity_id=activity_id,
                        agent_id="urn:cortexgraph:agent:temporal_audit",
                        metadata={
                            "InvoiceDate": str(invoice_date),
                            "LastEditedWhen": str(last_edited),
                        },
                    )
                    inv_entry = self.invalidate_entity(
                        entity_id=prior_entity_id,
                        agent_id="urn:cortexgraph:agent:temporal_audit",
                        reason=(
                            f"Post-invoice edit detected: LastEditedWhen ({last_edited}) "
                            f"> InvoiceDate ({invoice_date})"
                        ),
                        metadata={"sql_entity_id": sql_entity_id},
                    )
                    invalidated_entities.append(prior_entity_id)
                    invalidation_ids.append(
                        f"urn:cortexgraph:invalidation:{inv_entry.sequence_id}:{prior_entity_id}"
                    )

        # 3. Track deterministic PolicyVerdict
        verdict_entity_id: str | None = None
        if policy_verdict is not None:
            verdict_entity_id = f"urn:cortexgraph:policy_verdict:{run_uid}"
            self.track_entity(
                entity_id=verdict_entity_id,
                source="semantica://policy_engine",
                entity_type="policy_verdict",
                activity_id=activity_id,
                agent_id="urn:cortexgraph:agent:semantica_rules",
                derived_from_id=sql_entity_id or (derived_from[0] if derived_from else None),
                used_entities=list(used_entities),
                metadata=policy_verdict.model_dump(),
            )
            used_entities.append(verdict_entity_id)
            derived_from.append(verdict_entity_id)

            # Record prov:Invalidation if temporal_conflicts flag a post-invoice edit
            for conflict_idx, conflict in enumerate(policy_verdict.temporal_conflicts):
                if "post" in conflict.lower() or "lasteditedwhen" in conflict.lower():
                    conflict_entity_id = f"urn:wwi:entity:temporal_conflict:{conflict_idx}:{run_uid}"
                    if conflict_entity_id not in invalidated_entities:
                        self.track_entity(
                            entity_id=conflict_entity_id,
                            source="semantica://temporal_audit",
                            entity_type="temporal_conflict",
                            activity_id=activity_id,
                            agent_id="urn:cortexgraph:agent:temporal_audit",
                            metadata={"conflict": conflict},
                        )
                        inv_entry = self.invalidate_entity(
                            entity_id=conflict_entity_id,
                            agent_id="urn:cortexgraph:agent:temporal_audit",
                            reason=conflict,
                        )
                        invalidated_entities.append(conflict_entity_id)
                        invalidation_ids.append(
                            f"urn:cortexgraph:invalidation:{inv_entry.sequence_id}:{conflict_entity_id}"
                        )

        # 4. Track final synthesized response entity
        response_entity_id = f"urn:cortexgraph:response:{run_uid}"
        response_entry = self.track_entity(
            entity_id=response_entity_id,
            source="cortexgraph://langgraph",
            entity_type="synthesized_response",
            activity_id=activity_id,
            agent_id=agent_id,
            derived_from_id=derived_from[-1] if derived_from else None,
            used_entities=used_entities,
            metadata={
                "query_sha256": _compute_sha256(query),
                "response_sha256": _compute_sha256(response_text),
            },
        )

        verification = self.verify_chain()
        checksum = (
            str(response_entry.checksum)
            if response_entry is not None and response_entry.checksum
            else _compute_sha256(f"{response_entity_id}:{response_text}")
        )
        prev_checksum = (
            str(response_entry.previous_checksum)
            if response_entry is not None and response_entry.previous_checksum
            else None
        )
        chain_head = self._chain_head or checksum

        return SemanticaProvenanceRef(
            provenance_id=f"prov-{run_uid}",
            prov_entity=response_entity_id,
            prov_activity=activity_id,
            prov_agent=agent_id,
            was_derived_from=derived_from,
            used_entities=used_entities,
            sha256_checksum=checksum,
            sha256_chain_head=chain_head,
            previous_checksum=prev_checksum,
            invalidation_ids=invalidation_ids,
            invalidated_entities=invalidated_entities,
            chain_valid=bool(verification.get("valid", True)),
            prov_format="w3c-prov-o",
            recorded_at=now_iso,
        )
