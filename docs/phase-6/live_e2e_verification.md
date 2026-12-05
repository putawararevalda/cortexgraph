# Phase 6 Live Zero-Mock E2E Verification Report (`Q1.1`–`Q4.3`)

**Issue:** [KNOW-37](mention://issue/01a23fc7-74dc-7dbd-bd1d-9e110447b0ee)  
**Run Timestamp (UTC):** `2026-12-04 06:57:45 UTC`  
**Graph Mode:** Unmodified `build_graph()` (zero `node_overrides`, `ALLOW_MOCK_FALLBACK=false`)  
**MCP Endpoint:** `http://localhost:3003/mcp` (`databases=['wideworldimporters']`, `semantic_layer_built=True`, `can_execute_sql=False`)  
**ChromaDB Collection:** `second_brain_notes` (`113` chunks; WWI SOPs: `3/3`)  
**Langfuse Configured:** `True`  

---

## 1. Before (`KNOW-31` Phase 5) vs. After (`KNOW-36` + Live MCP Phase 6)

| Metric | Phase 5 Baseline (`KNOW-31`) | Phase 6 Live E2E (`KNOW-37`) | Target |
| :--- | :--- | :--- | :--- |
| **Queries Passed** | 0 / 12 (1 partial) | 7 / 12 | — |
| **Mean Context Precision** | 0.0000 | 0.6667 | >= 0.8500 |
| **Mean Faithfulness** | N/A (`is_grounded` bypassed) | 0.8333 | >= 0.9000 |
| **Mean Temporal Accuracy** | 0.0000 | 1.0000 | >= 0.9500 |
| **Mean Answer Relevance** | — | 0.7310 | — |
| **Hybrid SOP+SQL Retrieval (`Q1.3`, `Q3.1`, `Q3.2`)** | 0 / 3 | 3 / 3 | 3 / 3 |
| **Executable SQL Generated** | 1 / 12 (`Q3.3`) | 7 / 12 | — |
| **PolicyVerdict Populated** | 0 / 12 | 10 / 12 | 12 / 12 |
| **W3C PROV-O Valid Chain** | 0 / 12 | 10 / 12 | 12 / 12 |

---

## 2. Per-Question Live Telemetry (`Q1.1`–`Q4.3`)

| ID | Intent | SOP Docs | SQL? | Rows | `PolicyVerdict` (`shacl` / `compliant`) | `PROV-O` (`chain_valid` / `head[:12]`) | Grounded | Citations | `wall_ms` | Pass |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1.1** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `0a392a358df1...` | `True` | 1 | 28845 | PASS |
| **Q1.2** | `structured_data_query` | — | No | 0 | `True` / `True` | `True` / `ae8050283961...` | `False` | 0 | 35543 | FAIL |
| **Q1.3** | `hybrid_query` | wwi_cold_chain_sop.md, wwi_supplier_risk_reorder_sop.md, wwi_credit_limit_policy.md | No | 0 | `True` / `True` | `True` / `c7090bb07bf2...` | `True` | 2 | 40777 | FAIL |
| **Q2.1** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `e0ee99ccdc9a...` | `True` | 1 | 40803 | PASS |
| **Q2.2** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `d9cf94bde386...` | `True` | 1 | 45584 | PASS |
| **Q2.3** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `1fd214e5356d...` | `True` | 1 | 33068 | PASS |
| **Q3.1** | `hybrid_query` | wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md, wwi_credit_limit_policy.md | Yes | 2 | `True` / `True` | `True` / `87f9028802b8...` | `False` | 2 | 38773 | PASS |
| **Q3.2** | `hybrid_query` | wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md, wwi_credit_limit_policy.md | No | 0 | `True` / `True` | `True` / `44c720b2a73f...` | `True` | 1 | 39238 | FAIL |
| **Q3.3** | `structured_data_query` | — | Yes | 2 | `True` / `True` | `True` / `8763bcc4a1c6...` | `True` | 1 | 22080 | PASS |
| **Q4.1** | `knowledge_query` | wwi_cold_chain_sop.md | No | 0 | None | None | `True` | 1 | 16183 | FAIL |
| **Q4.2** | `knowledge_query` | — | No | 0 | None | None | `True` | 0 | 33101 | FAIL |
| **Q4.3** | `structured_data_query` | — | Yes | 70510 | `True` / `True` | `True` / `cfaa0a1f545e...` | `True` | 1 | 24276 | PASS |

---

## 3. Hybrid Query Decomposition (`Q1.3`, `Q3.1`, `Q3.2`)

- **`Q1.3`** (`intent=hybrid_query`):
  - `rag_query`: `Which chilled stock items experienced cold-room temperatures above 5.0C, and per our internal cold-chain SOP how should they be escalated?`
  - `sql_query`: `Which chilled stock items experienced cold-room temperatures above 5.0C, and ?`
- **`Q3.1`** (`intent=hybrid_query`):
  - `rag_query`: `Which stock items in Warehouse.StockItemHoldings are below ReorderLevel, and per our internal supplier risk SOP how should chiller items be escalated?`
  - `sql_query`: `Which stock items in Warehouse.StockItemHoldings are below ReorderLevel, and ?`
- **`Q3.2`** (`intent=hybrid_query`):
  - `rag_query`: `Which open purchase orders are with high-risk suppliers flagged in our internal supplier risk SOP?`
  - `sql_query`: `Which open purchase orders are with high-risk suppliers flagged in our internal supplier risk SOP?`

---

## 4. Per-Query Notes & Generated Answers

### `Q1.1` (semantica_cold_chain)
- **Query:** Which ColdRoomSensorNumber readings in Warehouse.ColdRoomTemperatures exceeded 5.0C?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.55`, `temporal=1.0`
- **SQL:** `SELECT coldroomsensornumber FROM wideworldimporters.warehouse.coldroomtemperatures WHERE temperature > 5.0`
- **Answer Preview:** This query selects the cold room sensor numbers from the 'Warehouse.ColdRoomTemperatures' that recorded temperature readings higher than 5.0 degrees Celsius. By filtering the temperatures from the appropriate table, it accurately captures the relevant sensor numbers that exceed the specified threshold.  ```sql SELECT coldroomsensornumber FROM wideworldimporters.warehouse.coldroomtemperatures WHERE

### `Q1.2` (semantica_cold_chain)
- **Query:** Did any Warehouse.ColdRoomTemperatures_Archive intervals overlap with chilled stock delivery windows?
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.5`, `temporal=1.0`
- **Answer Preview:** I couldn't complete the metadata lookup safely. The metadata lookup reached its reasoning limit. No source data was queried.  Relevant catalog candidates found: Temperature, Cold Room Temperature ID, Is Chiller Stock, Is Chiller Stock.

### `Q1.3` (semantica_hybrid_sop_sql)
- **Query:** Which chilled stock items experienced cold-room temperatures above 5.0C, and per our internal cold-chain SOP how should they be escalated?
- **Metrics:** `precision=0.5`, `faithfulness=1.0`, `relevance=0.6286`, `temporal=1.0`
- **Answer Preview:** Chilled stock items that experience cold-room temperatures above **5.0°C** are considered to have a temperature excursion, as any reading in `Warehouse.ColdRoomTemperatures` or `Warehouse.ColdRoomTemperatures_Archive` strictly above **5.0°C** is defined as such `[Source: data/wwi_sops/wwi_cold_chain_sop.md#Wide World Importers Cold-Chain Compliance & Spoilage SOP > Policy Threshold: 5.0°C Maximum 

### `Q2.1` (semantica_temporal_credit)
- **Query:** What was the active CreditLimit for customer 101 in Sales.Customers_Archive at InvoiceDate 2026-09-15?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.7857`, `temporal=1.0`
- **SQL:** `SELECT ca.creditlimit 
FROM wideworldimporters.sales.customers AS c 
JOIN wideworldimporters.sales.customers_archive AS ca ON c.customerid = ca.customerid 
LEFT JOIN wideworldimporters.sales.invoices AS i ON c.customerid = i.customerid 
WHERE c.customerid = 101 AND i.invoicedate = '2026-09-15';`
- **Answer Preview:** This query retrieves the active credit limit for customer 101 from the Sales.Customers_Archive table. It joins the Customers table and the Invoices table to ensure it relates to the specified invoice date of 2026-09-15. The result will provide the credit limit applicable for that customer without filtering them out based on the invoice records.  ```sql SELECT ca.creditlimit  FROM wideworldimporter

### `Q2.2` (semantica_temporal_credit)
- **Query:** Which invoices exceeded the customer's historical CreditLimit active in Sales.Customers_Archive at the time of InvoiceDate?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.77`, `temporal=1.0`
- **SQL:** `SELECT i.invoiceid
FROM wideworldimporters.sales.invoices AS i
JOIN wideworldimporters.sales.customers AS c ON c.customerid = i.customerid
JOIN wideworldimporters.sales.customers_archive AS ca ON c.customerid = ca.customerid
WHERE i.invoicedate BETWEEN ca.validfrom AND ca.validto
AND (i.totaldryitems + i.totalchilleritems) > ca.creditlimit;`
- **Answer Preview:** This query retrieves invoices that exceeded the customer's historical credit limit as of the invoice date. It combines the invoices, current customers, and archived customer data, ensuring that the filters respect the active date range for the credit limits and correctly aggregate the total items. Only invoice IDs that meet these criteria will be returned.  ```sql SELECT i.invoiceid FROM wideworld

### `Q2.3` (semantica_temporal_credit)
- **Query:** Show all CreditLimit changes in Sales.Customers_Archive across ValidFrom and ValidTo windows for Tailspin Toys.
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.77`, `temporal=1.0`
- **SQL:** `SELECT ca.creditlimit, ca.validfrom, ca.validto FROM wideworldimporters.sales.customers_archive AS ca INNER JOIN wideworldimporters.sales.customers AS c ON ca.billtocustomerid = c.customerid WHERE c.customername = 'Tailspin Toys'`
- **Answer Preview:** This query retrieves the Credit Limit changes for the customer 'Tailspin Toys' from the Customers_Archive table by joining it with the Customers table based on the billing customer ID. It selects the credit limit along with the valid from and to timestamps to show the effective periods for these changes.  ```sql SELECT ca.creditlimit, ca.validfrom, ca.validto FROM wideworldimporters.sales.customer

### `Q3.1` (semantica_hybrid_sop_sql)
- **Query:** Which stock items in Warehouse.StockItemHoldings are below ReorderLevel, and per our internal supplier risk SOP how should chiller items be escalated?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.7615`, `temporal=1.0`
- **SQL:** `SELECT stockitemid, quantityonhand, reorderlevel FROM wideworldimporters.warehouse.stockitemholdings WHERE quantityonhand < reorderlevel;`
- **Answer Preview:** The following stock items in `Warehouse.StockItemHoldings` are below their Reorder Level:  1. **Stock Item ID 86**:     - Quantity On Hand: 3    - Reorder Level: 5  2. **Stock Item ID 184**:     - Quantity On Hand: 38    - Reorder Level: 50  According to the internal supplier risk SOP for low-stock chiller items, the escalation procedure is as follows:  1. **Priority Tier 1 Escalation**: Do **not*

### `Q3.2` (semantica_hybrid_sop_sql)
- **Query:** Which open purchase orders are with high-risk suppliers flagged in our internal supplier risk SOP?
- **Metrics:** `precision=0.5`, `faithfulness=1.0`, `relevance=0.825`, `temporal=1.0`
- **Answer Preview:** The open purchase orders with high-risk suppliers can be identified by examining the suppliers placed on the **High-Risk Supplier Watchlist**. Currently, `'Fabrikam, Inc.'` is flagged as **HIGH RISK** due to recurring cold-chain packaging delays and lead-time variance. Procurement must identify all open purchase orders associated with this supplier, specifically those where `IsOrderFinalized = 0` 

### `Q3.3` (semantica_supply_chain)
- **Query:** What is the gap to TargetStockLevel by Supplier for items where QuantityOnHand is below ReorderLevel?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.825`, `temporal=1.0`
- **SQL:** `SELECT s.suppliername, (h.targetstocklevel - h.quantityonhand) AS gap_to_targetstocklevel
FROM wideworldimporters.warehouse.stockitemholdings AS h
JOIN wideworldimporters.warehouse.stockitems AS si ON h.stockitemid = si.stockitemid
JOIN wideworldimporters.purchasing.suppliers AS s ON si.supplierid = s.supplierid
WHERE h.quantityonhand < h.reorderlevel;`
- **Answer Preview:** This query calculates the gap to the target stock level by supplier for items that have a quantity on hand below their reorder level. It joins the stock item holdings with the stock items to link with suppliers and computes the difference between the target stock level and the quantity on hand. The results include only those stock items that need to be reordered.  ```sql SELECT s.suppliername, (h.

### `Q4.1` (semantica_provenance)
- **Query:** Trace the W3C PROV-O order-to-cash lineage from Sales.Orders to Sales.Invoices and StockItemTransactions.
- **Metrics:** `precision=0.0`, `faithfulness=1.0`, `relevance=0.9625`, `temporal=1.0`
- **Answer Preview:** The provided notes do not contain sufficient facts regarding the W3C PROV-O order-to-cash lineage from Sales.Orders to Sales.Invoices and StockItemTransactions. Specifically, there is no information about the relationships or processes linking these entities within the context of the order-to-cash process.

### `Q4.2` (semantica_provenance)
- **Query:** Verify cryptographic SHA-256 provenance integrity for the generated invoice audit report.
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.7333`, `temporal=1.0`
- **Answer Preview:** I could not find any notes or documents in your knowledge base regarding 'Validate the provenance integrity of the SHA-256 hash for the created invoice audit report.'. The personal vault does not contain relevant information on this topic.

### `Q4.3` (semantica_provenance)
- **Query:** Detect any post-invoice customer edits where LastEditedWhen > InvoiceDate and record W3C PROV-O invalidation.
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.66`, `temporal=1.0`
- **SQL:** `SELECT ct.customerid, i.invoicedate, ct.lasteditedwhen 
FROM wideworldimporters.sales.invoices AS i 
JOIN wideworldimporters.sales.customertransactions AS ct ON i.invoiceid = ct.invoiceid 
WHERE ct.lasteditedwhen > i.invoicedate;`
- **Answer Preview:** This query retrieves the customer IDs, invoice dates, and timestamps of when customer records were last edited, specifically filtering for those edits that occurred after their corresponding invoice dates. The data is sourced from the invoices and customer transactions tables, ensuring a direct link between each edit and its related invoice.  ```sql SELECT ct.customerid, i.invoicedate, ct.lastedit
