# Phase 6 Live Zero-Mock E2E Verification Report (`Q1.1`–`Q4.3`)

**Issue:** [KNOW-37](mention://issue/01a23fc7-74dc-7dbd-bd1d-9e110447b0ee)  
**Run Timestamp (UTC):** `2026-12-05 16:31:49 UTC`  
**Graph Mode:** Unmodified `build_graph()` (zero `node_overrides`, `ALLOW_MOCK_FALLBACK=false`)  
**MCP Endpoint:** `http://localhost:3003/mcp` (`databases=['wideworldimporters']`, `semantic_layer_built=True`, `can_execute_sql=False`)  
**ChromaDB Collection:** `second_brain_notes` (`113` chunks; WWI SOPs: `3/3`)  
**Langfuse Configured:** `True`  

---

## 1. Before (`KNOW-31` Phase 5) vs. After (`KNOW-36` + Live MCP Phase 6)

| Metric | Phase 5 Baseline (`KNOW-31`) | Phase 6 Live E2E (`KNOW-37`) | Target |
| :--- | :--- | :--- | :--- |
| **Queries Passed** | 0 / 12 (1 partial) | 7 / 12 | — |
| **Mean Context Precision** | 0.0000 | 0.6250 | >= 0.8500 |
| **Mean Faithfulness** | N/A (`is_grounded` bypassed) | 0.6667 | >= 0.9000 |
| **Mean Temporal Accuracy** | 0.0000 | 1.0000 | >= 0.9500 |
| **Mean Answer Relevance** | — | 0.7997 | — |
| **Hybrid SOP+SQL Retrieval (`Q1.3`, `Q3.1`, `Q3.2`)** | 0 / 3 | 3 / 3 | 3 / 3 |
| **Executable SQL Generated** | 1 / 12 (`Q3.3`) | 7 / 12 | — |
| **PolicyVerdict Populated** | 0 / 12 | 12 / 12 | 12 / 12 |
| **W3C PROV-O Valid Chain** | 0 / 12 | 12 / 12 | 12 / 12 |

---

## 2. Per-Question Live Telemetry (`Q1.1`–`Q4.3`)

| ID | Intent | SOP Docs | SQL? | Rows | `PolicyVerdict` (`shacl` / `compliant`) | `PROV-O` (`chain_valid` / `head[:12]`) | Grounded | Citations | `wall_ms` | Pass |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1.1** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `71ea964fb4be...` | `True` | 1 | 31913 | PASS |
| **Q1.2** | `structured_data_query` | — | No | 0 | `True` / `True` | `True` / `6000b4c1109b...` | `False` | 0 | 29893 | FAIL |
| **Q1.3** | `hybrid_query` | wwi_cold_chain_sop.md, wwi_supplier_risk_reorder_sop.md, wwi_credit_limit_policy.md | No | 0 | `True` / `True` | `True` / `c2509b9f590b...` | `True` | 2 | 40582 | FAIL |
| **Q2.1** | `structured_data_query` | — | Yes | 0 | `True` / `True` | `True` / `f6ce5186f748...` | `True` | 1 | 34771 | PASS |
| **Q2.2** | `hybrid_query` | wwi_credit_limit_policy.md, wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md | Yes | 681 | `True` / `True` | `True` / `96b738d4eb26...` | `False` | 2 | 45512 | PASS |
| **Q2.3** | `structured_data_query` | — | No | 0 | `True` / `True` | `True` / `b2bbd6fa60cf...` | `False` | 0 | 29480 | FAIL |
| **Q3.1** | `hybrid_query` | wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md, wwi_credit_limit_policy.md | Yes | 2 | `True` / `True` | `True` / `ae152c4c88e6...` | `False` | 2 | 32609 | PASS |
| **Q3.2** | `hybrid_query` | wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md, wwi_credit_limit_policy.md | Yes | 2 | `True` / `True` | `True` / `4768b07e5485...` | `False` | 3 | 64021 | PASS |
| **Q3.3** | `hybrid_query` | wwi_supplier_risk_reorder_sop.md, wwi_cold_chain_sop.md, wwi_credit_limit_policy.md | Yes | 2 | `True` / `True` | `True` / `cf939f1d5fe4...` | `False` | 2 | 42446 | PASS |
| **Q4.1** | `structured_data_query` | — | No | 0 | `True` / `True` | `True` / `594aa2a4f88c...` | `False` | 0 | 26866 | FAIL |
| **Q4.2** | `structured_data_query` | — | No | 0 | `True` / `True` | `True` / `38e1524a39ae...` | `False` | 0 | 105699 | FAIL |
| **Q4.3** | `structured_data_query` | — | Yes | 228265 | `True` / `True` | `True` / `afce62e1e6ec...` | `True` | 1 | 46726 | PASS |

---

## 3. Hybrid Query Decomposition (`Q1.3`, `Q3.1`, `Q3.2`)

- **`Q1.3`** (`intent=hybrid_query`):
  - `rag_query`: `What are the internal cold-chain SOP escalation rules for chilled stock items exposed to temperatures above 5.0C?`
  - `sql_query`: `Which chilled stock items experienced cold-room temperatures above 5.0C?`
- **`Q3.1`** (`intent=hybrid_query`):
  - `rag_query`: `According to our internal supplier risk SOP, how should chiller stock items below ReorderLevel be escalated?`
  - `sql_query`: `Which stock items in Warehouse.StockItemHoldings are below ReorderLevel?`
- **`Q3.2`** (`intent=hybrid_query`):
  - `rag_query`: `Which suppliers are flagged as high-risk in our internal supplier risk SOP?`
  - `sql_query`: `Count and list all open purchase orders (IsOrderFinalized = 0) with PurchaseOrderID, OrderDate, ExpectedDeliveryDate, SupplierID, and SupplierName.`

---

## 4. Per-Query Notes & Generated Answers

### `Q1.1` (semantica_cold_chain)
- **Query:** Which ColdRoomSensorNumber readings in Warehouse.ColdRoomTemperatures exceeded 5.0C?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.55`, `temporal=1.0`
- **SQL:** `SELECT coldroomsensornumber, temperature FROM wideworldimporters.warehouse.coldroomtemperatures_archive WHERE temperature > 5.0`
- **Answer Preview:** This query retrieves the cold room sensor numbers along with their corresponding temperature readings from the ColdRoomTemperatures archive table, filtering for readings that exceed 5.0 degrees Celsius. It specifically checks the temperature values recorded in the `wideworldimporters.warehouse.coldroomtemperatures_archive` table to fulfill the user's request.  **Query Results (0 rows):** No matchi

### `Q1.2` (semantica_cold_chain)
- **Query:** Did any Warehouse.ColdRoomTemperatures_Archive intervals overlap with chilled stock delivery windows?
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.9625`, `temporal=1.0`
- **Answer Preview:** It is unclear whether the intervals from the **Warehouse.ColdRoomTemperatures_Archive** overlap with **chilled stock delivery windows** as metadata regarding the specific interval data and the delivery windows could not be accessed. Additionally, the **ColdRoomTemperatures_Archive** table contains columns about temperature readings and stock item statuses, but specific interval data was not confir

### `Q1.3` (semantica_hybrid_sop_sql)
- **Query:** Which chilled stock items experienced cold-room temperatures above 5.0C, and per our internal cold-chain SOP how should they be escalated?
- **Metrics:** `precision=0.5`, `faithfulness=1.0`, `relevance=0.8643`, `temporal=1.0`
- **Answer Preview:** The provided notes do not contain specific information regarding which chilled stock items experienced cold-room temperatures above 5.0°C. However, according to the internal cold-chain SOP, any temperature reading strictly above 5.0°C is considered a temperature excursion, and all chiller stock items must be stored at or below this temperature at all times `[Source: data/wwi_sops/wwi_cold_chain_so

### `Q2.1` (semantica_temporal_credit)
- **Query:** What was the active CreditLimit for customer 101 in Sales.Customers_Archive at InvoiceDate 2026-09-15?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.6286`, `temporal=1.0`
- **SQL:** `SELECT creditlimit
FROM wideworldimporters.sales.customers_archive
WHERE customerid = 101 AND validfrom <= '2026-09-15 00:00:00' AND (validto IS NULL OR validto > '2026-09-15 00:00:00')`
- **Answer Preview:** This query retrieves the active credit limit for customer 101 from the Sales.Customers_Archive table as of the invoice date of September 15, 2026. It filters for the customer ID and ensures the credit limit is valid by checking that the timestamp falls within the valid range set by the valid from and valid to columns.  **Query Results (0 rows):** No matching records found.  ```sql SELECT creditlim

### `Q2.2` (semantica_temporal_credit)
- **Query:** Which invoices exceeded the customer's historical CreditLimit active in Sales.Customers_Archive at the time of InvoiceDate?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.99`, `temporal=1.0`
- **SQL:** `SELECT i.invoiceid 
FROM wideworldimporters.sales.invoices AS i 
JOIN wideworldimporters.sales.customers AS c ON i.customerid = c.customerid 
JOIN wideworldimporters.sales.customers_archive AS ca ON c.customerid = ca.customerid 
WHERE i.invoicedate BETWEEN ca.validfrom AND ca.validto 
AND (SELECT SUM(il.extendedprice) 
	FROM wideworldimporters.sales.invoicelines AS il 
	WHERE il.invoiceid = i.invoiceid) > ca.creditlimit;`
- **Answer Preview:** The invoices that exceeded the customer's historical CreditLimit active in `Sales.Customers_Archive` at the time of `InvoiceDate` are as follows:  - Invoice ID: 3142 - Invoice ID: 3277 - Invoice ID: 6397 - Invoice ID: 7939 - Invoice ID: 9913  This information is derived from a SQL query executed on the `wideworldimporters` database, which identified a total of 681 invoices that met the criteria of

### `Q2.3` (semantica_temporal_credit)
- **Query:** Show all CreditLimit changes in Sales.Customers_Archive across ValidFrom and ValidTo windows for Tailspin Toys.
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.55`, `temporal=1.0`
- **Answer Preview:** The `Sales.Customers_Archive` table does not appear to be present in the **wideworldimporters** database, as indicated by the lack of records in the table listing. Therefore, I cannot show the `CreditLimit` changes in the specified timeframe for the `Tailspin Toys`.

### `Q3.1` (semantica_hybrid_sop_sql)
- **Query:** Which stock items in Warehouse.StockItemHoldings are below ReorderLevel, and per our internal supplier risk SOP how should chiller items be escalated?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.7615`, `temporal=1.0`
- **SQL:** `SELECT sh.stockitemid, sh.quantityonhand, sh.reorderlevel
FROM wideworldimporters.warehouse.stockitemholdings AS sh
WHERE sh.quantityonhand < sh.reorderlevel;`
- **Answer Preview:** In the Warehouse.StockItemHoldings, the following stock items are below their ReorderLevel:  1. **Stock Item ID 86**:     - Quantity On Hand: 3    - Reorder Level: 5  2. **Stock Item ID 184**:     - Quantity On Hand: 38    - Reorder Level: 50  According to the internal supplier risk SOP for low-stock chiller items, the escalation procedure is as follows:  1. **Priority Tier 1 Escalation**: Do **no

### `Q3.2` (semantica_hybrid_sop_sql)
- **Query:** Which open purchase orders are with high-risk suppliers flagged in our internal supplier risk SOP?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.9167`, `temporal=1.0`
- **SQL:** `SELECT po.purchaseorderid, po.orderdate, po.expecteddeliverydate, po.supplierid, s.suppliername 
FROM wideworldimporters.purchasing.purchaseorders AS po 
INNER JOIN wideworldimporters.purchasing.suppliers AS s ON po.supplierid = s.supplierid 
WHERE po.isorderfinalized = FALSE;`
- **Answer Preview:** The open purchase orders with high-risk suppliers flagged in the internal supplier risk SOP are as follows:  1. **Purchase Order ID:** 2073    - **Order Date:** May 31, 2016    - **Expected Delivery Date:** June 20, 2016    - **Supplier Name:** Fabrikam, Inc. (currently flagged as **HIGH RISK** due to recurring cold-chain packaging delays and lead-time variance) [Source: data/wwi_sops/wwi_supplier

### `Q3.3` (semantica_supply_chain)
- **Query:** What is the gap to TargetStockLevel by Supplier for items where QuantityOnHand is below ReorderLevel?
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.825`, `temporal=1.0`
- **SQL:** `SELECT sp.suppliername, (h.targetstocklevel - h.quantityonhand) AS gap_to_targetstocklevel
FROM wideworldimporters.warehouse.stockitemholdings AS h
JOIN wideworldimporters.warehouse.stockitems AS si ON h.stockitemid = si.stockitemid
JOIN wideworldimporters.purchasing.suppliers AS sp ON si.supplierid = sp.supplierid
WHERE h.quantityonhand < h.reorderlevel;`
- **Answer Preview:** The gap to TargetStockLevel for items where QuantityOnHand is below ReorderLevel by supplier is as follows:  - **Fabrikam, Inc.**: Gap to TargetStockLevel is **17**. - **Litware, Inc.**: Gap to TargetStockLevel is **62**.  This information is derived from the SQL execution results that queried the stock item holdings and supplier details for items in Reorder Alert status due to low stock levels `[

### `Q4.1` (semantica_provenance)
- **Query:** Trace the W3C PROV-O order-to-cash lineage from Sales.Orders to Sales.Invoices and StockItemTransactions.
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.825`, `temporal=1.0`
- **Answer Preview:** To trace the order-to-cash lineage from **Sales.Orders** to **Sales.Invoices** and **StockItemTransactions**, here is the path:  1. **Sales.Orders**: This table records all customer orders. It includes columns such as **Order ID** and **Order Date**. The **Order ID** is crucial for identifying specific orders. 2. **Sales.Invoices**: Invoices are generated from orders. The **Sales.Invoices** table 

### `Q4.2` (semantica_provenance)
- **Query:** Verify cryptographic SHA-256 provenance integrity for the generated invoice audit report.
- **Metrics:** `precision=0.0`, `faithfulness=0.0`, `relevance=0.7333`, `temporal=1.0`
- **Answer Preview:** The metadata related to the SHA-256 provenance integrity for the generated invoice audit report is not directly available in the current dataset. The existing columns related to invoices in the `wideworldimporters` dataset include:  1. **Invoice Date** (Column Id: f0f2a7f4-0236-46ef-8f12-494d4dbd1792)  - The date when the invoice was issued. 2. **Invoice ID** (Column Id: d8d22331-b2e8-44bf-9a50-b1

### `Q4.3` (semantica_provenance)
- **Query:** Detect any post-invoice customer edits where LastEditedWhen > InvoiceDate and record W3C PROV-O invalidation.
- **Metrics:** `precision=1.0`, `faithfulness=1.0`, `relevance=0.99`, `temporal=1.0`
- **SQL:** `SELECT c.customerid, c.customername, i.invoicedate, il.lasteditedwhen, 'W3C PROV-O invalidation' AS prov_o_record 
FROM wideworldimporters.sales.customers AS c 
JOIN wideworldimporters.sales.invoices AS i ON c.customerid = i.customerid 
JOIN wideworldimporters.sales.invoicelines AS il ON i.invoiceid = il.invoiceid 
WHERE il.lasteditedwhen > i.invoicedate;`
- **Answer Preview:** This query detects customer edits that occurred after the issuance of invoices by joining the customers, invoices, and invoice lines tables. It filters the results to show only those edits where the last edited timestamp of the invoice lines is greater than the invoice date. The result includes the customer ID, customer name, invoice date, last edited date of the invoice lines, and a record indica
