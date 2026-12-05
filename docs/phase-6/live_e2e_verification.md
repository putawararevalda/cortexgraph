# Phase 6 Live Zero-Mock E2E Verification Report (`Q1.1`–`Q4.3`)

**Issue:** [KNOW-37](mention://issue/01a23fc7-74dc-7dbd-bd1d-9e110447b0ee)  
**Run Timestamp (UTC):** `2026-12-05 17:14:03 UTC`  
**Graph Mode:** Unmodified `build_graph()` (zero `node_overrides`, `ALLOW_MOCK_FALLBACK=false`)  
**MCP Endpoint:** `http://localhost:3003/mcp` (`databases=['wideworldimporters']`, `semantic_layer_built=True`, `can_execute_sql=False`)  
**ChromaDB Collection:** `second_brain_notes` (`113` chunks; WWI SOPs: `3/3`)  
**Langfuse Configured:** `True`  

---

## 1. Before (`KNOW-31` Phase 5) vs. After (`KNOW-36` + Live MCP Phase 6)

| Metric | Phase 5 Baseline (`KNOW-31`) | Phase 6 Live E2E (`KNOW-37`) | Target |
| :--- | :--- | :--- | :--- |
| **Queries Passed** | 0 / 12 (1 partial) | 8 / 12 | — |
| **Mean Context Precision** | 0.0000 | 0.7083 | >= 0.8500 |
| **Mean Faithfulness** | N/A (`is_grounded` bypassed) | 0.7500 | >= 0.9000 |
| **Mean Temporal Accuracy** | 0.0000 | 1.0000 | >= 0.9500 |
| **Mean Answer Relevance** | — | 0.7295 | — |
| **Hybrid SOP+SQL Retrieval (`Q1.3`, `Q3.1`, `Q3.2`)** | 0 / 3 | 3 / 3 | 3 / 3 |
| **Executable SQL Generated** | 1 / 12 (`Q3.3`) | 8 / 12 | — |
| **PolicyVerdict Populated** | 0 / 12 | 11 / 12 | 12 / 12 |
| **W3C PROV-O Valid Chain** | 0 / 12 | 11 / 12 | 12 / 12 |

---

## 2. Per-Question Live Telemetry (`Q1.1`–`Q4.3`)

| ID | Intent | SOP Docs | SQL? | Rows | `PolicyVerdict` (`shacl` / `compliant`) | `PROV-O` (`chain_valid` / `head[:12]`) | Grounded | Citations | `wall_ms` | Pass |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1.1** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `0d418310bdb4...` | `True` | 1 | 35636 | PASS |
| **Q1.2** | `structured_data_query` | — | No | 0 | `True` / `True` | `True` / `74828f4f1b83...` | `False` | 0 | 47154 | FAIL |
| **Q1.3** | `hybrid_query` | wwi_cold_chain_sop.md, wwi_supplier_risk_reorder_sop.md, wwi_credit_limit_policy.md | Yes | 0 | `True` / `True` | `True` / `68d0faa965cc...` | `True` | 4 | 49084 | PASS |
| **Q2.1** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `70a569b72173...` | `True` | 1 | 40238 | PASS |
| **Q2.2** | `structured_data_query` | — | Yes | 1 | `True` / `True` | `True` / `a1578c218141...` | `True` | 1 | 38586 | PASS |
| **Q2.3** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `7dc259c66194...` | `True` | 1 | 45866 | PASS |
| **Q3.1** | `hybrid_query` | wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md, wwi_credit_limit_policy.md | Yes | 2 | `True` / `True` | `True` / `721ab652958f...` | `False` | 3 | 42892 | PASS |
| **Q3.2** | `hybrid_query` | wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md, wwi_credit_limit_policy.md | No | 0 | `True` / `True` | `True` / `6fe573ff3469...` | `True` | 1 | 133171 | FAIL |
| **Q3.3** | `structured_data_query` | — | Yes | 2 | `True` / `True` | `True` / `d343ceef8b74...` | `True` | 1 | 26912 | PASS |
| **Q4.1** | `structured_data_query` | — | No | 0 | `True` / `True` | `True` / `51cb0cd00a7f...` | `False` | 0 | 40946 | FAIL |
| **Q4.2** | `provenance_audit` | — | No | 0 | None | None | `True` | 0 | 2508 | FAIL |
| **Q4.3** | `structured_data_query` | — | Yes | 66463 | `True` / `True` | `True` / `d9b7b5c122d4...` | `True` | 1 | 25656 | PASS |

---

## 3. Hybrid Query Decomposition (`Q1.3`, `Q3.1`, `Q3.2`)

- **`Q1.3`** (`intent=hybrid_query`):
  - `rag_query`: `What are the internal cold-chain SOP escalation rules for chilled stock items exposed to temperatures above 5.0C?`
  - `sql_query`: `Count and list all chilled stock items that experienced cold-room temperatures above 5.0C.`
- **`Q3.1`** (`intent=hybrid_query`):
  - `rag_query`: `According to our internal supplier risk SOP, how should chiller stock items below ReorderLevel be escalated?`
  - `sql_query`: `Count and list all stock items in Warehouse.StockItemHoldings below ReorderLevel.`
- **`Q3.2`** (`intent=hybrid_query`):
  - `rag_query`: `Which suppliers are flagged as high-risk in our internal supplier risk SOP?`
  - `sql_query`: `Count and list all open purchase orders (IsOrderFinalized = 0) with PurchaseOrderID, OrderDate, ExpectedDeliveryDate, SupplierID, and SupplierName.`

---

## 4. Per-Query Notes & Generated Answers

### `Q1.1` (semantica_cold_chain)
- **Query:** Which ColdRoomSensorNumber readings in Warehouse.ColdRoomTemperatures exceeded 5.0C?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.7333`, `temporal=1.0`
- **SQL:** `SELECT coldroomsensornumber, COUNT(*) AS reading_count
FROM wideworldimporters.warehouse.coldroomtemperatures_archive
WHERE temperature > 5.0
GROUP BY coldroomsensornumber;`
- **Answer Preview:** This query counts and lists the number of readings from cold room sensors in the coldroomtemperatures_archive table where the temperature exceeded 5.0 degrees Celsius. It groups the results by the sensor number and counts the occurrences of each sensor's readings that meet the temperature condition.  **Query Results (0 rows):** No matching records found.  ```sql SELECT coldroomsensornumber, COUNT(

### `Q1.2` (semantica_cold_chain)
- **Query:** Did any Warehouse.ColdRoomTemperatures_Archive intervals overlap with chilled stock delivery windows?
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.825`, `temporal=1.0`
- **Answer Preview:** The `coldroomtemperatures_archive` table in the `warehouse` schema of the `wideworldimporters` dataset has several columns that may be relevant for querying temperature intervals. Here are the key columns:  1. **coldroomtemperatureid** - A unique identifier for each cold room temperature record. 2. **coldroomsensornumber** - The identifying number of the sensor used to record the cold room tempera

### `Q1.3` (semantica_hybrid_sop_sql)
- **Query:** Which chilled stock items experienced cold-room temperatures above 5.0C, and per our internal cold-chain SOP how should they be escalated?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.7071`, `temporal=1.0`
- **SQL:** `SELECT COUNT(si.stockitemid) AS item_count, si.stockitemname 
FROM wideworldimporters.warehouse.stockitems AS si 
JOIN wideworldimporters.warehouse.stockitemstockgroups AS ssg ON si.stockitemid = ssg.stockitemid 
JOIN wideworldimporters.warehouse.coldroomtemperatures AS crt ON ssg.stockitemid = si.stockitemid 
WHERE si.ischillerstock = TRUE AND crt.temperature > 5.0 
GROUP BY si.stockitemname;`
- **Answer Preview:** According to the internal cold-chain SOP, all chiller stock items must be stored at or below **5.0°C** at all times, with a normal operating range of **2.0°C** to **5.0°C**. Any temperature reading above **5.0°C** is considered a temperature excursion and must be monitored continuously by Cold Room Sensors `[Source: data/wwi_sops/wwi_cold_chain_sop.md#Wide World Importers Cold-Chain Compliance & S

### `Q2.1` (semantica_temporal_credit)
- **Query:** What was the active CreditLimit for customer 101 in Sales.Customers_Archive at InvoiceDate 2026-09-15?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.7857`, `temporal=1.0`
- **SQL:** `SELECT ca.creditlimit
FROM wideworldimporters.sales.customers AS c
JOIN wideworldimporters.sales.customers_archive AS ca ON c.customerid = ca.billtocustomerid
JOIN wideworldimporters.sales.invoices AS i ON c.customerid = i.customerid
WHERE c.customerid = 101 AND i.invoicedate = '2026-09-15';`
- **Answer Preview:** This query retrieves the active credit limit for customer 101 from the customers_archive table by joining it with the invoices table to ensure that there is a corresponding invoice dated 2026-09-15. It filters the records based on the customer ID and the invoice date to ascertain the relevant credit limit.  **Query Results (0 rows):** No matching records found.  ```sql SELECT ca.creditlimit FROM w

### `Q2.2` (semantica_temporal_credit)
- **Query:** Which invoices exceeded the customer's historical CreditLimit active in Sales.Customers_Archive at the time of InvoiceDate?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.88`, `temporal=1.0`
- **SQL:** `SELECT COUNT(i.invoiceid) AS invoice_count
FROM wideworldimporters.sales.invoices AS i
JOIN wideworldimporters.sales.customers AS c ON i.customerid = c.customerid
JOIN wideworldimporters.sales.customers_archive AS ca ON c.customerid = ca.customerid
WHERE i.invoicedate BETWEEN ca.validfrom AND ca.validto
AND (SELECT SUM(il.extendedprice)
      FROM wideworldimporters.sales.invoicelines AS il
      WHERE il.invoiceid = i.invoiceid) > ca.creditlimit;`
- **Answer Preview:** This query counts all invoices that exceeded the customer's historical credit limit from the customers archive at the time the invoice was issued. It joins the invoices and customers tables with the customers archive based on the customer's unique identifier, checking against the invoice date. The total extended price of the related invoice lines is compared to the credit limit that was active dur

### `Q2.3` (semantica_temporal_credit)
- **Query:** Show all CreditLimit changes in Sales.Customers_Archive across ValidFrom and ValidTo windows for Tailspin Toys.
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.66`, `temporal=1.0`
- **SQL:** `SELECT ca.customername, ca.creditlimit, ca.validfrom, ca.validto 
FROM wideworldimporters.sales.customers_archive AS ca 
JOIN wideworldimporters.sales.customers AS c ON ca.billtocustomerid = c.customerid 
WHERE c.customername LIKE 'Tailspin Toys%' 
ORDER BY ca.validfrom;`
- **Answer Preview:** This query retrieves and lists all credit limit changes for the customer 'Tailspin Toys' from the Sales.Customers_Archive table. It joins the Customers_Archive and Customers tables to ensure that the filtering is based on the correct customer names. The result will include the name, current credit limit, valid from, and valid to timestamps, sorted by the valid from date.  **Query Results (0 rows):

### `Q3.1` (semantica_hybrid_sop_sql)
- **Query:** Which stock items in Warehouse.StockItemHoldings are below ReorderLevel, and per our internal supplier risk SOP how should chiller items be escalated?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.7615`, `temporal=1.0`
- **SQL:** `SELECT COUNT(*) AS total_items, s.stockitemname
FROM wideworldimporters.warehouse.stockitemholdings AS h
INNER JOIN wideworldimporters.warehouse.stockitems AS s ON h.stockitemid = s.stockitemid
WHERE h.quantityonhand < h.reorderlevel
GROUP BY s.stockitemname;`
- **Answer Preview:** In the Warehouse.StockItemHoldings, the following stock items are below the Reorder Level:  1. "The Gu" red shirt XML tag t-shirt (White) 5XL 2. Shipping carton (Brown) 305x305x305mm [Source: db://wideworldimporters].  For chiller items, the escalation procedure according to the internal supplier risk SOP is as follows:  1. **Priority Tier 1 Escalation:** Do **not** wait for the standard weekly ba

### `Q3.2` (semantica_hybrid_sop_sql)
- **Query:** Which open purchase orders are with high-risk suppliers flagged in our internal supplier risk SOP?
- **Metrics:** `precision=0.5`, `faithfulness=1.0`, `relevance=0.9167`, `temporal=1.0`
- **Answer Preview:** The open purchase orders with high-risk suppliers can be identified by examining the suppliers flagged as high-risk in the internal supplier risk SOP. Currently, `'Fabrikam, Inc.'` is flagged as **HIGH RISK** due to recurring cold-chain packaging delays and lead-time variance. Procurement must identify all open purchase orders associated with this supplier, specifically those where `IsOrderFinaliz

### `Q3.3` (semantica_supply_chain)
- **Query:** What is the gap to TargetStockLevel by Supplier for items where QuantityOnHand is below ReorderLevel?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.825`, `temporal=1.0`
- **SQL:** `SELECT s.suppliername, (h.targetstocklevel - h.quantityonhand) AS gap_to_target
FROM wideworldimporters.warehouse.stockitemholdings AS h
JOIN wideworldimporters.warehouse.stockitems AS si ON h.stockitemid = si.stockitemid
JOIN wideworldimporters.purchasing.suppliers AS s ON si.supplierid = s.supplierid
WHERE h.quantityonhand < h.reorderlevel;`
- **Answer Preview:** This query retrieves the gap to the target stock level for items that currently have a quantity on hand below the reorder level. It joins the stock item holdings with stock items and suppliers, pulling the supplier's name and calculating the gap by subtracting the quantity on hand from the target stock level. Items are filtered where their quantity on hand falls below the designated reorder thresh

### `Q4.1` (semantica_provenance)
- **Query:** Trace the W3C PROV-O order-to-cash lineage from Sales.Orders to Sales.Invoices and StockItemTransactions.
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.5`, `temporal=1.0`
- **Answer Preview:** ### Order-to-Cash Records Overview  The order-to-cash process involves several tables in the *wideworldimporters* dataset. Here are the detailed descriptions of the relevant tables:  1. **Sales.Orders**      - **Description**: A record of a purchase made by a customer including details such as order dates and delivery instructions.     - **Columns**:      - **Order ID**: The unique identifier for 

### `Q4.2` (semantica_provenance)
- **Query:** Verify cryptographic SHA-256 provenance integrity for the generated invoice audit report.
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.5`, `temporal=1.0`
- **Answer Preview:** ### CortexGraph Provenance Audit - **Chain Integrity:** Verified empty ledger (valid=True, total_entries=0, chain_head=None). No prior execution provenance entries are currently recorded in storage or state. - **SemanticaProvenanceRef:** None attached in current conversation state. - **PolicyVerdict:** None attached in current conversation state.

### `Q4.3` (semantica_provenance)
- **Query:** Detect any post-invoice customer edits where LastEditedWhen > InvoiceDate and record W3C PROV-O invalidation.
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.66`, `temporal=1.0`
- **SQL:** `SELECT COUNT(*) AS edit_count, i.customerid, i.invoicedate, il.lasteditedwhen
FROM wideworldimporters.sales.invoices AS i
JOIN wideworldimporters.sales.invoicelines AS il ON i.invoiceid = il.invoiceid
WHERE il.lasteditedwhen > i.invoicedate
GROUP BY i.customerid, i.invoicedate, il.lasteditedwhen;`
- **Answer Preview:** This query counts the number of post-invoice customer edits where the last edited time is greater than the invoice date. It retrieves data from the invoices and invoice lines tables, linking them by the invoice ID and checking the specified timestamp condition. The result includes counts grouped by customer ID, invoice date, and the last edited time.  **Query Results (showing 10 of 66463 rows):** 
