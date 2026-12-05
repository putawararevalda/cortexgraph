# ADR-002: Wide World Importers Temporal Sync Cadence

- **Status:** Accepted
- **Date:** 2026-12-03
- **Issue:** [KNOW-33](mention://issue/01a23afd-f51d-72a1-a4ca-d064b0e27d5d) (`[Phase 6][SEM-01]`)
- **Parent Epic:** [KNOW-32](mention://issue/01a23afd-64c3-7791-9671-d62c39b58465) (`[Phase 6][SEM-00]`)
- **References:**
  - RFC: [KNOW-23](mention://issue/01a239c2-7d4c-7d76-a0e5-2a1e56f5e607) (Doc `c743cbf2-b75f-4c0b-bbef-441d9baea2e1`)
  - Baseline: [KNOW-31](mention://issue/01a23aae-572c-7ca2-91e2-ed8f879cbc14) (`docs/phase-6/baseline_hypothesis_check.md`)

---

## 1. Context

Wide World Importers (`wideworldimporters`) uses SQL Server **system-versioned temporal tables** (`ValidFrom`, `ValidTo` `datetime2`) paired with `_Archive` history tables:
- **`Warehouse.ColdRoomTemperatures` + `Warehouse.ColdRoomTemperatures_Archive`** (H1: cold-chain excursion intervals where `Temperature > 5.0°C` for `IsChillerStock = 1`).
- **`Sales.Customers` + `Sales.Customers_Archive`** (H2: point-in-time `CreditLimit` and `BuyingGroupID` at `InvoiceDate`; H4: `LastEditedWhen` post-invoice edit audits in `Q4.3`).
- **`Warehouse.StockItems` + `Warehouse.StockItems_Archive`** (H1/H3: historical chiller flag and supplier/item attributes).

### Baseline Findings (`KNOW-31`)
- All 4 temporal baseline queries (`Q2.1`–`Q2.3`, `Q4.3`) and `Q1.2` (`ColdRoomTemperatures_Archive`) failed to generate executable SQL (`0/5`).
- Auto-Ontology's semantic layer does not natively model `ValidFrom <= ts < ValidTo` point-in-time joins or Allen Interval Algebra (`overlaps`, `during`).
- High-frequency sensor tables (`ColdRoomTemperatures_Archive`) make eager full-table replication expensive, while offline CI (`G4`) requires `<5s` deterministic tests without a live SQL Server instance.

---

## 2. Options Considered

1. **Scheduled Full-Table CDC / Snapshot Sync**
   - Periodically extract all rows from `_Archive` tables into `ContextGraph`.
   - **Pros:** Sub-millisecond graph reads at query time.
   - **Cons:** High memory/storage footprint for high-frequency `ColdRoomTemperatures_Archive` telemetry; introduces staleness between sync intervals; requires a background CDC/polling daemon; incompatible with `<5s` zero-DB offline CI.

2. **Pure On-Demand Query Hydration (Stateless Per-Request)**
   - Fetch only the scoped `ValidFrom`/`ValidTo` slice needed for the active query (filtered by `CustomerID`, `ColdRoomSensorNumber`, or `[start_ts, end_ts]` window) from Auto-Ontology MCP / SQL or offline fixtures, hydrate into an ephemeral `ContextGraph`, evaluate `state_at(ts)` / Allen intervals, and discard.
   - **Pros:** Zero staleness, zero background sync daemons, natural `<5s` offline fixture support.
   - **Cons:** Repeated identical historical audits re-fetch the same `_Archive` slice over MCP.

3. **Hybrid On-Demand Hydration + Short-Lived TTL Cache (`hybrid_ttl`)**
   - **Static/Slow-Changing Catalog:** Hydrate Auto-Ontology's exported YAML/JSON schema (`entities`, `joins`, `terms`) once at adapter initialization (or on catalog hash change).
   - **Temporal `_Archive` Slices:** Hydrate **on-demand** per query scope (`entity_id` / time window) into bi-temporal `ContextGraph` edges (`valid_from`, `valid_until`).
   - **Short-Lived TTL Cache:** Cache hydrated temporal subgraphs in-memory (or in `FalkorDB` when enabled per `ADR-001`) keyed by `(table_name, entity_key, window_start, window_end)` with a configurable TTL (`SEMANTICA_TEMPORAL_CACHE_TTL_SECONDS=300`) and explicit invalidation on `prov:Invalidation`.

---

## 3. Decision Matrix

| Criterion | Scheduled Full CDC | Pure On-Demand | Hybrid On-Demand + TTL (`hybrid_ttl`) |
| :--- | :--- | :--- | :--- |
| **Data Freshness** | Stale between syncs | **Always fresh** | **Fresh** (scoped TTL + invalidation) |
| **Sensor Table (`_Archive`) Footprint** | **High** (full history) | **Minimal** (query-scoped) | **Minimal** (query-scoped) |
| **Repeated Audit Latency** | Fast | Slower (re-fetches MCP) | **Fast** (TTL cache hit) |
| **Offline CI Testability (`<5s`, `G4`)** | Poor (needs CDC mock) | **Excellent** (fixture dict) | **Excellent** (`on_demand` / fixture dict) |
| **Operational Complexity (Podman)** | High (extra worker/cron) | Low | **Low** (no extra container) |

---

## 4. Decision

Adopt **Hybrid On-Demand Hydration with Optional TTL Caching (`hybrid_ttl`)** as the default strategy, with **`on_demand`** supported for stateless/test execution (`SEMANTICA_TEMPORAL_SYNC_MODE` in `src/config.py`):

1. **Catalog Hydration (Startup / Hash-Gated):**
   - `AutoOntologyGraphAdapter` (`SEM-02`) loads the Auto-Ontology YAML/JSON semantic model once at initialization and re-hydrates only if the catalog SHA-256 changes.

2. **Scoped `_Archive` Temporal Hydration (On-Demand + TTL):**
   - Temporal rows from `Sales.Customers` + `Sales.Customers_Archive`, `Warehouse.ColdRoomTemperatures` + `Warehouse.ColdRoomTemperatures_Archive`, and `Warehouse.StockItems` + `Warehouse.StockItems_Archive` are hydrated **on-demand** for the entities and time window referenced by the query.
   - Hydrated temporal subgraphs may be cached for `SEMANTICA_TEMPORAL_CACHE_TTL_SECONDS` (default `300s`). Setting `SEMANTICA_TEMPORAL_SYNC_MODE=on_demand` (or `ttl=0`) bypasses caching for strict stateless runs and unit tests.

3. **Temporal Semantics & Normalization Rules (Required for `SEM-03`):**
   - **Open-Ended Sentinel (`ValidTo`):** SQL Server system-versioned current rows use `9999-12-31T23:59:59.9999999` (UTC). Normalize any `ValidTo >= 9999-12-31` to `valid_until=None` (open-ended interval) in `ContextGraph`.
   - **Half-Open Interval Semantics:** Match SQL Server `FOR SYSTEM_TIME AS OF ts` using `[valid_from, valid_until)` (`valid_from <= ts < valid_until`, or `valid_from <= ts` when `valid_until is None`) for `graph.state_at(ts)`.
   - **Allen Interval Algebra (`TemporalReasoningEngine`):** Evaluate `overlaps`, `during`, `contains`, `meets`, `before`, `after` over normalized UTC ISO-8601 intervals (e.g., cold-room excursion intervals `[ValidFrom, ValidTo)` vs. invoice picking/delivery windows).
   - **Post-Invoice Edit Invalidation (`Q4.3`):** When `LastEditedWhen > InvoiceDate` or a newer `_Archive` version supersedes the invoiced snapshot, emit a W3C `prov:Invalidation` record (`SEM-04`) rather than silently overwriting historical state.

4. **Offline CI Fallback Rule (`G4`):**
   - Unit tests in `tests/unit/` must inject deterministic `_Archive` row fixtures (dicts/JSON) directly into the temporal hydrator with `SEMANTICA_TEMPORAL_SYNC_MODE=on_demand`, achieving `<5s` execution with zero SQL Server or Auto-Ontology MCP network calls.

---

## 5. Consequences & Implementation Guidance

- **`src/config.py`:** Add optional `semantica_temporal_sync_mode` (`"hybrid_ttl"` / `"on_demand"`) and `semantica_temporal_cache_ttl_seconds` (`300`).
- **`SEM-03` (`src/semantica_layer/temporal_engine.py`):** Implement `ValidFrom`/`ValidTo` normalization (`9999-12-31` -> `None`), half-open `state_at(ts)` lookup, and Allen interval overlap checks targeting `>= 0.95` accuracy (`G2`).
- **`SEM-04` (`src/semantica_layer/provenance.py`):** Attach source table URI (`db://wideworldimporters#<schema>.<table>_Archive`) and temporal window bounds to `SemanticaProvenanceRef` for end-to-end auditability (`G3`).
