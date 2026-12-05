---
title: Wide World Importers Point-in-Time Credit Limit Audit Policy
tags: [wwi, sop, credit-limit, finance, audit]
created: 2026-12-01T09:15:00Z
source_type: markdown
---

# Wide World Importers Point-in-Time Credit Limit Audit Policy

## Purpose
This policy governs how Finance and Internal Audit evaluate customer credit-limit compliance for historical and current invoices in Wide World Importers (`Sales.Invoices`, `Sales.InvoiceLines`, `Sales.Customers`, and `Sales.Customers_Archive`).

## Point-in-Time Evaluation Rule
Customer credit limits are subject to periodic review and revision. Therefore:
- Compliance for any historical invoice **must** be evaluated against the `CreditLimit` that was in effect on the invoice's `InvoiceDate` (point-in-time validity), **not** the customer's current `CreditLimit` in `Sales.Customers`.
- Auditors must join `Sales.Invoices` to `Sales.Customers_Archive` (or union with `Sales.Customers`) using the temporal validity interval: `ValidFrom <= InvoiceDate < ValidTo` (accounting for date/timestamp alignment).
- An invoice is **non-compliant** if the invoice total (`SUM(ExtendedPrice)` or net/gross invoice amount per contract) exceeds the active `CreditLimit` at the time of issuance.

## Post-Invoice Customer Record Edits
If a customer record in `Sales.Customers` was edited after an invoice's `InvoiceDate` (`LastEditedWhen > InvoiceDate`):
- The audit report must preserve both the **prior state** from `Sales.Customers_Archive` (the state valid at `InvoiceDate`) and the **subsequent/current state** with its `LastEditedWhen` / `LastEditedBy` audit metadata.
- Silent overwrites of historical credit context are prohibited for compliance reporting.

## Escalation for Credit Breaches
1. Flag the `InvoiceID`, `CustomerID`, active `CreditLimit`, and invoice amount.
2. Route to the Credit Control Committee for retroactive exception sign-off or credit hold placement.
