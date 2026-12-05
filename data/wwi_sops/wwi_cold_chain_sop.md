---
title: Wide World Importers Cold-Chain Compliance & Spoilage SOP
tags: [wwi, sop, cold-chain, compliance, warehouse]
created: 2026-12-01T09:00:00Z
source_type: markdown
---

# Wide World Importers Cold-Chain Compliance & Spoilage SOP

## Policy Threshold: 5.0°C Maximum Limit
All chiller stock items (`Warehouse.StockItems.IsChillerStock = 1`) must be stored, packed, and staged in cold-room environments maintained at or below **5.0°C** at all times.

- **Normal Operating Range:** `2.0°C` to `5.0°C`
- **Temperature Excursion:** Any reading in `Warehouse.ColdRoomTemperatures` or `Warehouse.ColdRoomTemperatures_Archive` strictly above **5.0°C** (`Temperature > 5.0`).
- **Sensor Coverage:** Monitored continuously by Cold Room Sensors (e.g., `ColdRoomSensorNumber = 1`, `2`, `3`, `4`).

## Excursion Detection & Spoilage Attribution
When a cold-room temperature excursion (`Temperature > 5.0°C`) occurs:
1. Identify the triggering `ColdRoomSensorNumber` and exact excursion window (`RecordedWhen` / `ValidFrom` to `ValidTo`).
2. Cross-reference all `Sales.Invoices` and `Sales.InvoiceLines` containing chiller stock items (`IsChillerStock = 1`) whose `ConfirmedDeliveryTime` or `LastEditedWhen` / packing timestamp overlaps the excursion window.
3. Flag affected invoices and stock items for potential cold-chain spoilage review.

## Escalation Procedure for Violations
1. **Immediate Quarantine:** Place affected chiller stock batches on QA hold in `Warehouse.StockItemHoldings`.
2. **Audit Notification:** Notify the Warehouse Operations Manager and Quality Assurance Lead within 2 hours of sensor alert.
3. **Customer Remediation:** If an affected invoice was already dispatched or delivered during the excursion, issue a proactive spoilage inspection notice and credit memo if product integrity is compromised.
4. **Incident Logging:** Record the sensor ID, peak temperature, excursion duration, and affected `StockItemID` / `InvoiceID` list in the compliance register.
