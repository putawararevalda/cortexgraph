---
title: Wide World Importers Supplier Risk & Reorder Escalation SOP
tags: [wwi, sop, supplier-risk, inventory, reorder]
created: 2026-12-01T09:30:00Z
source_type: markdown
---

# Wide World Importers Supplier Risk & Reorder Escalation SOP

## High-Risk Supplier Watchlist
Suppliers experiencing repeated lead-time delays, quality holds, or financial instability are placed on the **High-Risk Supplier Watchlist**.

- **Current High-Risk Flag:** `'Fabrikam, Inc.'` (`Purchasing.Suppliers`) is currently flagged as **HIGH RISK** due to recurring cold-chain packaging delays and lead-time variance.
- **Exposure Assessment:** Whenever a supplier is flagged high-risk, Procurement must immediately identify:
  1. All open purchase orders (`Purchasing.PurchaseOrders` where `IsOrderFinalized = 0` or pending delivery).
  2. All downstream `Warehouse.StockItems` and `Warehouse.StockItemHoldings` supplied by that vendor.

## Low-Stock Reorder Thresholds
A stock item is in **Reorder Alert** status when:
- `Warehouse.StockItemHoldings.QuantityOnHand < Warehouse.StockItemHoldings.ReorderLevel`
- The **Reorder Gap** is calculated as `TargetStockLevel - QuantityOnHand`.

## Escalation Procedure for Low-Stock Chiller Items
When a low-stock item is also a chiller item (`Warehouse.StockItems.IsChillerStock = 1`):
1. **Priority Tier 1 Escalation:** Do **not** wait for the standard weekly batch PO cycle. Trigger an expedited purchase order within 4 hours.
2. **Cold-Chain Carrier Verification:** Confirm refrigerated transport capacity before finalizing the PO if the supplier is on the High-Risk Watchlist.
3. **Dual-Sourcing & Sign-Off:** Obtain Warehouse Manager and Procurement Lead sign-off, and evaluate backup suppliers for any chiller SKU with `QuantityOnHand < ReorderLevel`.
