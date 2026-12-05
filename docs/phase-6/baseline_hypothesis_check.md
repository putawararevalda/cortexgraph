# Phase 6 Baseline Hypothesis Check (`Q1.1`–`Q4.3`): CortexGraph Phase 5 + NVIDIA Auto-Ontology MCP

**Issue:** [KNOW-31](mention://issue/01a23aae-572c-7ca2-91e2-ed8f879cbc14) (design from [KNOW-23](mention://issue/01a239c2-7d4c-7d76-a0e5-2a1e56f5e607))  
**Date:** 2026-12-03  
**Environment:** CortexGraph Phase 5 (`build_graph()`) + Live NVIDIA Auto-Ontology MCP (`http://localhost:3003/mcp`, database `wideworldimporters`) + ChromaDB (`cortexgraph_vault`, Podman `cortexgraph-chromadb`)  
**Strict Gate:** Local mock fallback (`LOCAL_SQL_REGISTRY` in `src/rag/mcp_client.py`) was explicitly **disabled** (fail-fast guard) so all results reflect live execution.

---

## 1. Executive Summary

We executed all **12 baseline hypothesis questions (`Q1.1`–`Q4.3`)** covering **H1 (Cold-Chain Compliance)**, **H2 (Point-in-Time Credit Auditing)**, **H3 (Multi-Hop Supply Chain & Reorder Risk)**, and **H4 (Order-to-Cash Auditability / W3C PROV-O)** against CortexGraph Phase 5 and the live Auto-Ontology MCP server.

### Key Quantitative Outcomes
- **Executable SQL Generated:** **1 / 12** (`Q3.3` only; `8.3%`)
- **Hybrid Vault + SQL Retrieval:** **0 / 12** (`retrieved_docs_count = 0` for all 12 queries, including `Q1.3`, `Q3.1`, `Q3.2` which explicitly require internal SOP/policy notes)
- **Schema-Only / Metadata-Limit Failures:** **9 / 12** (`Q1.1`, `Q2.1`, `Q2.2`, `Q2.3`, `Q3.1`, `Q3.2`, `Q4.1`, `Q4.2`, `Q4.3`)
- **Pre-Flight Rejection (`check_answerable`):** **1 / 12** (`Q1.2`)
- **Timeout (>120s) Triggering Fallback Guard:** **1 / 12** (`Q1.3`)
- **Verdict:** **All four hypotheses (H1–H4) are empirically confirmed as baseline gaps.** CortexGraph Phase 5 + Auto-Ontology MCP alone cannot reliably answer cross-source SOP+SQL, temporal point-in-time, multi-hop supply chain, or W3C PROV-O lineage questions, establishing a clear quantitative baseline for Phase 6 Semantica MVP (`G1`–`G4`).

---

## 2. Pre-Flight & Knowledge Base Setup

### 2.1 WWI SOP Notes Ingestion (`data/wwi_sops/`)
Three focused Markdown SOP notes with YAML frontmatter were created and ingested into ChromaDB (`cortexgraph_vault`) without modifying `data/sample_vault/`:
- [`data/wwi_sops/wwi_cold_chain_sop.md`](file:///E:/Portfolios/cortexgraph/data/wwi_sops/wwi_cold_chain_sop.md) — 5.0°C max cold-chain policy, excursion detection, and spoilage escalation.
- [`data/wwi_sops/wwi_credit_limit_policy.md`](file:///E:/Portfolios/cortexgraph/data/wwi_sops/wwi_credit_limit_policy.md) — Point-in-time credit limit evaluation (`Sales.Customers_Archive` `ValidFrom`/`ValidTo`) and post-invoice edit audit rules.
- [`data/wwi_sops/wwi_supplier_risk_reorder_sop.md`](file:///E:/Portfolios/cortexgraph/data/wwi_sops/wwi_supplier_risk_reorder_sop.md) — `'Fabrikam, Inc.'` high-risk watchlist flag, open PO exposure, and low-stock chiller item escalation.

**Ingestion Telemetry (`vs.sync_vault('data/wwi_sops')`):**
- `files_scanned`: `3`, `files_skipped`: `0`, `chunks_upserted`: `10`, `chunks_deleted`: `0`
- Total chunks in `cortexgraph_vault`: `113` (`103` from `data/sample_vault/` + `10` from `data/wwi_sops/`).

### 2.2 Live MCP Pre-Flight (`http://localhost:3003/mcp`)
- **Tools Exposed:** `ask_question`, `check_readiness`, `describe_table`, `check_answerable`, `get_sql_attribute`, `search_terms`, `get_term`, `get_term_columns`, `get_term_sql_attributes`.
- **`check_readiness` Response:**
  - `semantic_layer_built`: `true`
  - `catalog_present`: `true`
  - `databases`: `["wideworldimporters"]`
  - `ready`: `false`, `can_execute_sql`: `false`
  - `blockers`: `["No database connection is configured, so generated SQL cannot execute. Questions will still be accepted and will still cost a full agent run before failing with an empty answer. Add a connection in the Auto Ontology UI."]`
  - *(Note: Despite `can_execute_sql: false`, `Q3.3` still returned `row_count: 2` and `data_preview` rows when Auto-Ontology reached SQL execution.)*

---

## 3. Master Scorecard (`Q1.1`–`Q4.3`)

| ID | Hyp | CortexGraph `intent` | `check_answerable` (Direct / Node) | Auto-Ontology `question_intent` | SQL Generated? | Rows | `exec_ms` / `wall_ms` | Citations | `is_grounded` | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1.1** | H1 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 31,655 / 47,469 | 0 | `True`* | **FAIL** (reasoning limit) |
| **Q1.2** | H1 | `structured_data_query` | `1.0` / `0.0` (rejected) | *(not reached)* | N/A | 0 | — / 10,495 | 0 | `True`* | **FAIL** (`unanswerable`) |
| **Q1.3** | H1 | `structured_data_query` | `1.0` / `1.0` | `type=calculation` (`match_based`) | Timed out | 0 | >120,000 / 129,675 | 0 | `True`* | **FAIL** (120s timeout; SOP dropped) |
| **Q2.1** | H2 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 31,224 / 43,661 | 0 | `True`* | **FAIL** (tool-call limit) |
| **Q2.2** | H2 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 23,850 / 34,128 | 0 | `True`* | **FAIL** (schema-only) |
| **Q2.3** | H2 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 26,107 / 35,358 | 0 | `True`* | **FAIL** (missing rels) |
| **Q3.1** | H3 | `structured_data_query` | `0.8` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 26,123 / 36,569 | 0 | `True`* | **FAIL** (schema-only; SOP dropped) |
| **Q3.2** | H3 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 30,656 / 40,009 | 0 | `True`* | **FAIL** (schema-only; SOP dropped) |
| **Q3.3** | H3 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=calculation` (`numeric_computation`) | **Yes** | **2** | 50,792 / 60,598 | **1** | `True`* | **PARTIAL PASS** (SQL ran; grouped by `supplierid` only) |
| **Q4.1** | H4 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 30,394 / 39,879 | 0 | `True`* | **FAIL** (schema-only) |
| **Q4.2** | H4 | `structured_data_query` | `0.2` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 25,300 / 34,045 | 0 | `True`* | **FAIL** (tool-call limit) |
| **Q4.3** | H4 | `structured_data_query` | `1.0` / `0.0` (rel fallback) | `type=information` | No (`""`) | 0 | 28,450 / 38,294 | 0 | `True`* | **FAIL** (schema-only) |

*\*Note: `mcp_sql_node` bypasses `hallucination_grader`, so `AgentState.is_grounded` remains at its default `True` even when `citations=[]` and `generated_sql=""`.*

---

## 4. Detailed Per-Hypothesis Findings

### H1: Cold-Chain Compliance & Spoilage Attribution (`Q1.1`–`Q1.3`)
- **`Q1.1`:** Direct `check_answerable` returned `coverage=1.0` (6 candidates), but inside `mcp_sql_node` returned `0.0` and passed via `_is_relational_query()`. Auto-Ontology classified it as `type=information` and hit its reasoning limit: *"I couldn't complete the metadata lookup safely. The metadata lookup reached its reasoning limit. No source data was queried."*
- **`Q1.2`:** Inside `mcp_sql_node`, `check_answerable` returned `coverage=0.0`, and because `"ColdRoomTemperatures_Archive"` and `"cold-room"` are absent from `_is_relational_query()`'s keyword list in `src/rag/mcp_client.py`, the node aborted with *"not covered by the current semantic layer"*.
- **`Q1.3`:** Auto-Ontology classified `Q1.3` as `type=calculation (match_based)` and entered SQL construction (`prepare_candidates -> refine_evidence -> construct_sql_from_candidates`), exceeding the 120s FastMCP client timeout. Without our strict no-fallback guard, `mcp_client.py` would have silently invoked `_get_local_sql_fallback()`. Furthermore, `intent_router` routed `Q1.3` exclusively to `mcp_sql_node`, never retrieving the 5.0°C policy from `data/wwi_sops/wwi_cold_chain_sop.md`.

### H2: Point-in-Time Credit Policy Auditing (`Q2.1`–`Q2.3`)
- **`Q2.1`:** Classified by Auto-Ontology as `type=information`, hitting the tool-call limit after 31.2s (`0` SQL, `0` rows).
- **`Q2.2`:** Classified as `type=information`; returned only column descriptions for `customers_archive` (`creditlimit`, `validfrom`, `validto`) and 6 catalog UUIDs—no temporal interval query was executed.
- **`Q2.3`:** Classified as `type=information`; reported *"there is no data available regarding tables or relationships that can provide these details as the sales schema does not contain specific tables."* Temporal point-in-time joins (`ValidFrom <= InvoiceDate < ValidTo`) are not modeled in the Auto-Ontology semantic layer.

### H3: Multi-Hop Supply Chain & Reorder Risk (`Q3.1`–`Q3.3`)
- **`Q3.1`:** `intent_router` sent the entire query to `mcp_sql_node` (`retrieved_docs_count = 0`). Auto-Ontology's `question_intent` rewrote the question to *"Which stock items in Warehouse.StockItemHoldings are currently below their ReorderLevel?"*—**stripping the internal SOP escalation question**—and returned only `Reorder Level` and `Quantity On Hand` column metadata.
- **`Q3.2`:** Same single-branch failure: ChromaDB (`wwi_supplier_risk_reorder_sop.md`, which flags `'Fabrikam, Inc.'`) was never queried. Auto-Ontology stripped `'Fabrikam, Inc.'` from its rewritten question and returned schema descriptions for `purchaseorders` and `purchaseorderlines`.
- **`Q3.3`:** **The sole query to generate and execute SQL:**
  ```sql
  SELECT s.supplierid, SUM(h.targetstocklevel - h.quantityonhand) AS gap_to_target_stock_level
  FROM wideworldimporters.warehouse.stockitemholdings AS h
  INNER JOIN wideworldimporters.warehouse.stockitems AS w ON h.stockitemid = w.stockitemid
  INNER JOIN wideworldimporters.website.suppliers AS s ON w.supplierid = s.supplierid
  WHERE h.quantityonhand < h.reorderlevel
  GROUP BY s.supplierid;
  ```
  Returned `2` rows (`supplierid: 4` -> `17`, `supplierid: 7` -> `62`) with citation `[Source: db://wideworldimporters#stockitemholdings]`, though it omitted `SupplierName` and per-SKU chiller escalation context.

### H4: Order-to-Cash Auditability / W3C PROV-O (`Q4.1`–`Q4.3`)
- **`Q4.1`:** Classified as `type=information`; listed 6 table/column descriptions (`Invoices`, `Invoice Lines`, `Orders`, `Customer Transactions`, `Stock Item Transactions`, `Salespeople`) and 7 catalog UUIDs, but executed no SQL and traced no actual invoice.
- **`Q4.2`:** Low `check_answerable` coverage (`0.2`, 1/5 entities covered); hit `information_agent` tool-call limit (`0` SQL, `0` rows). No cryptographic or PROV-O derivation lineage exists in Phase 5.
- **`Q4.3`:** Classified as `type=information`; listed `Invoice Date`, `Last Edited When`, and `Customer ID` UUIDs without querying `Customers_Archive` or producing any prior-state / invalidation record.

---

## 5. Log & Root-Cause Analysis (`podman logs auto-ontology` + CortexGraph)

1. **Single-Branch `intent_router` (`src/graph/builder.py`, `src/graph/nodes.py`):**
   `route_by_intent` forces an exclusive choice between `chroma_retriever` (`knowledge_query`) and `mcp_sql_node` (`structured_data_query`). Any hybrid query (`Q1.3`, `Q3.1`, `Q3.2`) that mentions relational tables/entities is routed to `mcp_sql_node`, resulting in `retrieved_docs_count = 0` and complete loss of `data/wwi_sops/` policy context.
2. **Auto-Ontology `question_intent` Misclassification (`type=information` vs `type=calculation`):**
   In `podman logs auto-ontology`, 9 of 11 queries that reached `ask_question` were classified as `type=information` (`node_visits: question_intent -> question_extraction -> retrieve_candidates -> information_agent`), which only inspects catalog metadata and never enters `construct_sql_from_candidates`. Only `Q1.3` and `Q3.3` were classified as `type=calculation`.
3. **Non-Deterministic `check_answerable` & Fragile Keyword Fallback (`src/rag/mcp_client.py`):**
   `check_answerable` invokes an LLM entity-extraction step that returned different coverage scores seconds apart (`Q1.2`: `1.0` direct vs `0.0` in-graph). When `coverage=0.0`, `mcp_client.py` relies on `_is_relational_query()` substring matching—passing 10 queries that happened to contain words like `invoice`, `customer`, `stock`, or `sales`, while rejecting `Q1.2` (`ColdRoomTemperatures_Archive`).
4. **Silent Mock Fallback Risk & Unchecked `is_grounded`:**
   On `Q1.3` (>120s timeout), `mcp_client.py` attempted `_get_local_sql_fallback()`. Additionally, `mcp_sql_node` skips `hallucination_grader`, leaving `is_grounded=True` even on failed/empty responses.

---

## 6. Alignment with Phase 6 Goals (`G1`–`G4` in KNOW-23)

| Phase 6 Goal | Baseline Gap Observed in `Q1.1`–`Q4.3` | Required Semantica MVP Capability |
| :--- | :--- | :--- |
| **G1: Graph Layer** (Hybrid KG + Entity Resolution) | `0/12` hybrid vault+SQL retrievals; SOPs (`Fabrikam, Inc.`, `5.0°C`) completely disconnected from SQL entities. | Unified knowledge graph linking `data/wwi_sops/` policy nodes to `wideworldimporters` schema entities and dual-path hybrid retrieval. |
| **G2: Rules & Deterministic Reasoning** | `Q1.1`, `Q1.3`, `Q3.1`, `Q3.2` fail to apply 5.0°C threshold, high-risk supplier flag, or chiller escalation rules deterministically. | Deterministic rule engine (SHACL/Datalog/forward-chaining) evaluating `Temperature > 5.0`, `QuantityOnHand < ReorderLevel`, and `IsChillerStock = 1` over retrieved facts. |
| **G3: Temporal Reasoning Layer** | `Q2.1`–`Q2.3` and `Q4.3` fail on `ValidFrom`/`ValidTo` point-in-time joins and `LastEditedWhen` post-invoice edits. | Interval-aware temporal model (`valid_from` / `valid_until`, Allen interval overlap) supporting point-in-time credit and temperature excursion windows. |
| **G4: W3C PROV-O Provenance Layer** | `Q4.1`–`Q4.3` return no execution lineage; `mcp_sql_node` bypasses `hallucination_grader` (`is_grounded=True` by default). | End-to-end W3C PROV-O trace (`prov:Entity`, `prov:Activity`, `prov:Agent`, `prov:wasDerivedFrom`) capturing SQL, rules, SOP citations, and grounding verification. |
