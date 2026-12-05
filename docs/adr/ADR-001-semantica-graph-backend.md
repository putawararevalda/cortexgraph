# ADR-001: Semantica Graph & Triple Store Backend Selection

- **Status:** Accepted
- **Date:** 2026-12-03
- **Issue:** [KNOW-33](mention://issue/01a23afd-f51d-72a1-a4ca-d064b0e27d5d) (`[Phase 6][SEM-01]`)
- **Parent Epic:** [KNOW-32](mention://issue/01a23afd-64c3-7791-9671-d62c39b58465) (`[Phase 6][SEM-00]`)
- **References:**
  - RFC: [KNOW-23](mention://issue/01a239c2-7d4c-7d76-a0e5-2a1e56f5e607) (Doc `c743cbf2-b75f-4c0b-bbef-441d9baea2e1`)
  - Baseline: [KNOW-31](mention://issue/01a23aae-572c-7ca2-91e2-ed8f879cbc14) (`docs/phase-6/baseline_hypothesis_check.md`)

---

## 1. Context

CortexGraph Phase 6 integrates **Semantica AGI (`semantica-agi/semantica`)** over **NVIDIA Auto-Ontology** (`http://localhost:3003/mcp`) and **ChromaDB** (`cortexgraph_vault`, port `8001`) to deliver four deterministic operational layers:
1. **Graph Layer:** Hybrid entity resolution linking `wideworldimporters` SQL schema entities with `data/wwi_sops/` Markdown SOP chunks.
2. **Rules & Reasoning Layer:** Zero-LLM `SHACL`, `DatalogReasoner`, `ReteEngine`, and `PolicyEngine` evaluation (`G1`).
3. **Temporal Reasoning Layer:** Bi-temporal `state_at` and Allen Interval Algebra (`G2`).
4. **Provenance Layer:** W3C PROV-O lineage with chained SHA-256 digests (`G3`).

### Operational Constraints
- **Offline CI Gate (`G4`):** All unit tests must run deterministically offline in **`<5s`** with zero external database or container dependencies.
- **Local Container Runtime (Windows):** This repository runs on **Podman on Windows** (`podman-machine-default` WSL2 VM), not Docker Desktop. Container inspection confirms `semantica-falkordb-1` (`docker.io/falkordb/falkordb:latest`, port `6379`) is already provisioned in Podman alongside `cortexgraph-chromadb` (`8001`) and `auto-ontology-mcp` (`3003`).
- **Baseline Gap (`KNOW-31`):** Phase 5 `intent_router` achieved `0/12` hybrid vault+SQL retrievals because unstructured SOPs in ChromaDB had no shared graph representation with Auto-Ontology SQL entities.

---

## 2. Options Considered

1. **In-Memory `ContextGraph` + Embedded `Oxigraph` (In-Process RDF/SPARQL/SHACL)**
   - Runs entirely inside the Python process with zero network hops or container orchestration.
   - Native W3C RDF/OWL/SHACL semantics and sub-second startup, ideal for deterministic `<5s` CI unit tests and per-request ephemeral subgraphs.
   - Lacks cross-process persistence across FastAPI restarts unless serialized to disk.

2. **Persistent `FalkorDB` (`semantica-falkordb-1` in Podman)**
   - Redis-protocol property graph (`docker.io/falkordb/falkordb:latest` on port `6379`) already present in the local Podman environment.
   - Low memory footprint on Windows WSL2 (`podman-machine-default`) compared to JVM-based graph databases, with fast Cypher-based multi-hop traversals and persistent storage across FastAPI restarts.
   - Requires a running container (violates `<5s` zero-dependency offline CI if used unconditionally) and requires an in-process layer for W3C SHACL/RDF validation.

3. **Persistent `Neo4j`**
   - Mature Cypher/APOC ecosystem and native graph persistence.
   - Heavy JVM memory footprint inside `podman-machine-default` when co-located with `auto-ontology`, `cortexgraph-chromadb`, and `langfuse`; not currently provisioned in Podman.

---

## 3. Decision Matrix

| Criterion | In-Memory `ContextGraph` / `Oxigraph` | `FalkorDB` (`semantica-falkordb-1`) | `Neo4j` |
| :--- | :--- | :--- | :--- |
| **Offline CI Speed (`<5s`, `G4`)** | **Pass** (in-process, ~ms startup) | **Fail** (requires container) | **Fail** (heavy JVM startup) |
| **W3C RDF / OWL / SHACL (`G1`)** | **Native** | Requires adapter / in-process SHACL | Requires Neosemantics plugin |
| **Cross-Restart Persistence** | Ephemeral (unless file-backed) | **Persistent** (Podman volume) | **Persistent** (Podman volume) |
| **Podman-on-Windows Footprint** | **Zero** | **Low** (already provisioned on `6379`) | **High** (JVM overhead) |
| **Multi-Hop Graph Traversal** | Fast for `<100k` triples | **Fast** (sparse-matrix Cypher) | Fast (index-free adjacency) |

---

## 4. Decision

Adopt a **Dual-Mode Graph Backend Architecture** controlled by `SEMANTICA_GRAPH_BACKEND` in `src/config.py`:

1. **Default / Offline CI & Unit Tests (`SEMANTICA_GRAPH_BACKEND=memory` or `oxigraph`):**
   - Use Semantica's in-memory `ContextGraph` backed by embedded `Oxigraph` for RDF/OWL/SHACL operations.
   - All `pytest` unit tests (`tests/unit/`) and CI pipelines **must** run against this mode by default, guaranteeing `<5s` deterministic offline execution (`G4`) with zero container dependencies.

2. **Persistent Podman / Production Mode (`SEMANTICA_GRAPH_BACKEND=falkordb`):**
   - Use `FalkorDB` (`semantica-falkordb-1` on `localhost:6379` locally, or `falkordb:6379` inside Compose) for persistent property-graph storage across FastAPI restarts.
   - Even when `falkordb` is active as the persistent store, `SHACL` shape validation and `DatalogReasoner` / `PolicyEngine` checks (`G1`) execute deterministically in-process over the hydrated subgraph so rule evaluation remains backend-agnostic.

3. **Explicit Failure & Fallback Policy:**
   - **CI / Unit Tests:** Never attempt to connect to FalkorDB unless explicitly requested by an integration marker; always use `memory` / `oxigraph`.
   - **Runtime:** Do **not** silently fall back from `falkordb` to an empty `memory` graph on connection failure in production—log a structured `structlog` error (`graph_backend_unavailable`) and fail fast or surface a degraded-mode health status.

---

## 5. Consequences & Implementation Guidance

- **`src/config.py`:** Add optional, non-breaking settings (`semantica_graph_backend`, `semantica_falkordb_host`, `semantica_falkordb_port`) defaulting to `"memory"` so existing tests and Phase 5 behavior remain unchanged.
- **`SEM-02` (`src/semantica_layer/graph_adapter.py`):** `AutoOntologyGraphAdapter` must program against the `ContextGraph` abstraction rather than raw Cypher or Oxigraph APIs directly, keeping graph hydration (`hydrate_from_catalog`, `link_retrieved_chunks`) portable across both modes.
- **`SEM-04` (`docker-compose.yml`):** When packaging Phase 6 services, wire `semantica-falkordb-1` (`falkordb/falkordb:latest`) under an optional Compose profile or service dependency compatible with Podman on Windows.
