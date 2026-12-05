"""Auto-Ontology to Semantica ContextGraph adapter and hybrid entity linker."""

from __future__ import annotations

import re
from typing import Any, cast

from semantica.context import ContextGraph

from src.graph.state import RetrievedChunk

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")

# Minimum token length for single-word alias matching to avoid noisy stopword hits.
_MIN_SINGLE_TOKEN_LEN = 4

_GENERIC_ENTITY_TOKENS: frozenset[str] = frozenset(
    {
        "archive",
        "code",
        "data",
        "date",
        "description",
        "detail",
        "details",
        "history",
        "info",
        "information",
        "item",
        "items",
        "level",
        "line",
        "lines",
        "list",
        "name",
        "note",
        "notes",
        "number",
        "record",
        "records",
        "report",
        "status",
        "table",
        "tables",
        "time",
        "type",
        "value",
    }
)

DEFAULT_WWI_CATALOG: dict[str, Any] = {
    "database": "wideworldimporters",
    "entities": [
        {
            "schema": "Sales",
            "table": "Customers",
            "primary_key": "CustomerID",
            "columns": [
                "CustomerID",
                "CustomerName",
                "BuyingGroupID",
                "CreditLimit",
                "LastEditedBy",
                "LastEditedWhen",
                "ValidFrom",
                "ValidTo",
            ],
            "aliases": [
                "customer",
                "customers",
                "credit limit",
                "credit-limit",
                "buying group",
                "wide world importers",
            ],
            "description": "Wide World Importers customer master records with credit limits.",
        },
        {
            "schema": "Sales",
            "table": "Customers_Archive",
            "primary_key": "CustomerID",
            "columns": [
                "CustomerID",
                "CustomerName",
                "BuyingGroupID",
                "CreditLimit",
                "LastEditedBy",
                "LastEditedWhen",
                "ValidFrom",
                "ValidTo",
            ],
            "aliases": [
                "customers_archive",
                "customer archive",
                "historical credit limit",
                "point-in-time credit",
            ],
            "description": "System-versioned history of customer credit limits and edits.",
        },
        {
            "schema": "Sales",
            "table": "Invoices",
            "primary_key": "InvoiceID",
            "columns": [
                "InvoiceID",
                "CustomerID",
                "OrderID",
                "SalespersonPersonID",
                "InvoiceDate",
                "ConfirmedDeliveryTime",
                "LastEditedWhen",
            ],
            "aliases": [
                "invoice",
                "invoices",
                "invoiced",
                "order-to-cash",
                "delivery time",
            ],
            "description": "Customer sales invoices and confirmed delivery timestamps.",
        },
        {
            "schema": "Sales",
            "table": "InvoiceLines",
            "primary_key": "InvoiceLineID",
            "columns": [
                "InvoiceLineID",
                "InvoiceID",
                "StockItemID",
                "Quantity",
                "UnitPrice",
                "ExtendedPrice",
                "TaxAmount",
            ],
            "aliases": ["invoice line", "invoice lines", "extended price", "sales volume"],
            "description": "Line-level invoice items linking invoices to stock items.",
        },
        {
            "schema": "Warehouse",
            "table": "StockItems",
            "primary_key": "StockItemID",
            "columns": [
                "StockItemID",
                "StockItemName",
                "SupplierID",
                "IsChillerStock",
                "UnitPrice",
                "ValidFrom",
                "ValidTo",
            ],
            "aliases": [
                "stock item",
                "stock items",
                "chiller",
                "chiller stock",
                "ischillerstock",
                "sku",
            ],
            "description": "Warehouse SKU catalog including chiller stock classification.",
        },
        {
            "schema": "Warehouse",
            "table": "StockItems_Archive",
            "primary_key": "StockItemID",
            "columns": [
                "StockItemID",
                "StockItemName",
                "SupplierID",
                "IsChillerStock",
                "ValidFrom",
                "ValidTo",
            ],
            "aliases": ["stockitems_archive", "stock item archive"],
            "description": "System-versioned history of warehouse stock items.",
        },
        {
            "schema": "Warehouse",
            "table": "StockItemHoldings",
            "primary_key": "StockItemID",
            "columns": [
                "StockItemID",
                "QuantityOnHand",
                "ReorderLevel",
                "TargetStockLevel",
                "LastEditedWhen",
            ],
            "aliases": [
                "stock holding",
                "stockitemholdings",
                "quantity on hand",
                "reorder level",
                "target stock level",
                "low stock",
                "reorder",
            ],
            "description": "Current inventory levels, reorder thresholds, and QA holds.",
        },
        {
            "schema": "Warehouse",
            "table": "ColdRoomTemperatures",
            "primary_key": "ColdRoomTemperatureID",
            "columns": [
                "ColdRoomTemperatureID",
                "ColdRoomSensorNumber",
                "RecordedWhen",
                "Temperature",
                "ValidFrom",
                "ValidTo",
            ],
            "aliases": [
                "cold room",
                "cold-room",
                "coldroom",
                "cold-chain",
                "cold chain",
                "temperature excursion",
                "cold room sensor",
            ],
            "description": "Active cold-room sensor temperature telemetry.",
        },
        {
            "schema": "Warehouse",
            "table": "ColdRoomTemperatures_Archive",
            "primary_key": "ColdRoomTemperatureID",
            "columns": [
                "ColdRoomTemperatureID",
                "ColdRoomSensorNumber",
                "RecordedWhen",
                "Temperature",
                "ValidFrom",
                "ValidTo",
            ],
            "aliases": [
                "coldroomtemperatures_archive",
                "cold room archive",
                "cold-room archive",
                "cold room temperatures archive",
                "temperature excursion",
                "excursion",
            ],
            "description": "Historical system-versioned cold-room sensor readings.",
        },
        {
            "schema": "Purchasing",
            "table": "Suppliers",
            "primary_key": "SupplierID",
            "columns": [
                "SupplierID",
                "SupplierName",
                "SupplierCategoryID",
                "ValidFrom",
                "ValidTo",
            ],
            "aliases": [
                "supplier",
                "suppliers",
                "vendor",
                "fabrikam",
                "high-risk supplier",
                "watchlist",
            ],
            "description": "Purchasing supplier master data.",
        },
        {
            "schema": "Purchasing",
            "table": "PurchaseOrders",
            "primary_key": "PurchaseOrderID",
            "columns": [
                "PurchaseOrderID",
                "SupplierID",
                "OrderDate",
                "ExpectedDeliveryDate",
                "IsOrderFinalized",
            ],
            "aliases": ["purchase order", "purchase orders", "open po", "open purchase order"],
            "description": "Inbound supplier purchase orders and delivery schedules.",
        },
        {
            "schema": "Purchasing",
            "table": "PurchaseOrderLines",
            "primary_key": "PurchaseOrderLineID",
            "columns": [
                "PurchaseOrderLineID",
                "PurchaseOrderID",
                "StockItemID",
                "OrderedOuters",
                "ReceivedOuters",
            ],
            "aliases": ["purchase order line", "purchase order lines"],
            "description": "Line items for inbound supplier purchase orders.",
        },
    ],
    "relationships": [
        {
            "source": "Sales.Invoices",
            "target": "Sales.Customers",
            "type": "INVOICED_TO",
            "join_key": "CustomerID",
        },
        {
            "source": "Sales.InvoiceLines",
            "target": "Sales.Invoices",
            "type": "CONTAINS_LINE",
            "join_key": "InvoiceID",
        },
        {
            "source": "Sales.InvoiceLines",
            "target": "Warehouse.StockItems",
            "type": "REFERENCES_ITEM",
            "join_key": "StockItemID",
        },
        {
            "source": "Warehouse.StockItems",
            "target": "Purchasing.Suppliers",
            "type": "SUPPLIED_BY",
            "join_key": "SupplierID",
        },
        {
            "source": "Warehouse.StockItems",
            "target": "Warehouse.ColdRoomTemperatures",
            "type": "STORED_IN_COLD_ROOM",
            "join_key": "IsChillerStock",
        },
        {
            "source": "Warehouse.StockItemHoldings",
            "target": "Warehouse.StockItems",
            "type": "HELD_IN",
            "join_key": "StockItemID",
        },
        {
            "source": "Purchasing.PurchaseOrders",
            "target": "Purchasing.Suppliers",
            "type": "ORDERED_FROM",
            "join_key": "SupplierID",
        },
        {
            "source": "Purchasing.PurchaseOrderLines",
            "target": "Purchasing.PurchaseOrders",
            "type": "CONTAINS_PO_LINE",
            "join_key": "PurchaseOrderID",
        },
        {
            "source": "Sales.Customers",
            "target": "Sales.Customers_Archive",
            "type": "ARCHIVED_AS",
            "join_key": "CustomerID",
        },
        {
            "source": "Warehouse.ColdRoomTemperatures",
            "target": "Warehouse.ColdRoomTemperatures_Archive",
            "type": "ARCHIVED_AS",
            "join_key": "ColdRoomTemperatureID",
        },
        {
            "source": "Warehouse.StockItems",
            "target": "Warehouse.StockItems_Archive",
            "type": "ARCHIVED_AS",
            "join_key": "StockItemID",
        },
    ],
}


def _normalize_phrase(text: str) -> str:
    """Normalize text for deterministic phrase matching."""
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", text)
    cleaned = re.sub(r"[^a-z0-9._-]+", " ", spaced.lower())
    return " ".join(cleaned.split())


def _split_identifier_variants(identifier: str) -> set[str]:
    """Generate normalized exact and human-readable variants of a SQL identifier."""
    variants: set[str] = set()
    raw_lower = identifier.strip().lower()
    if raw_lower:
        variants.add(raw_lower)
        variants.add(raw_lower.replace("_", " ").replace("-", " "))

    camel_split = _normalize_phrase(identifier.replace("_", " ").replace(".", " "))
    if camel_split:
        variants.add(camel_split)
    return {v for v in variants if v}


def _extract_schema_and_table(entity: dict[str, Any]) -> tuple[str, str]:
    """Resolve schema and table names from an Auto-Ontology catalog entity entry."""
    raw_schema = str(entity.get("schema") or entity.get("schema_name") or "").strip()
    raw_table = str(
        entity.get("table") or entity.get("table_name") or entity.get("name") or ""
    ).strip()

    if "." in raw_table and not raw_schema:
        schema_part, table_part = raw_table.split(".", 1)
        return schema_part.strip(), table_part.strip()
    if "." in raw_table and raw_schema:
        _, table_part = raw_table.split(".", 1)
        return raw_schema, table_part.strip()
    return raw_schema or "dbo", raw_table or "Unknown"


def _extract_column_names(raw_columns: Any) -> list[str]:
    """Normalize column definitions (strings or dicts) into a list of column names."""
    if not isinstance(raw_columns, list):
        return []
    names: list[str] = []
    for col in raw_columns:
        if isinstance(col, str) and col.strip():
            names.append(col.strip())
        elif isinstance(col, dict):
            col_name = col.get("name") or col.get("column") or col.get("id")
            if isinstance(col_name, str) and col_name.strip():
                names.append(col_name.strip())
    return names


def _build_match_terms(node: dict[str, Any]) -> set[str]:
    """Collect normalized lookup terms for a hydrated sql_entity node."""
    meta = cast(dict[str, Any], node.get("metadata") or {})
    terms: set[str] = set()

    for key in ("full_name", "table_name", "primary_key"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            terms.update(_split_identifier_variants(val))

    for list_key in ("columns", "aliases"):
        items = meta.get(list_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str) and item.strip():
                    terms.update(_split_identifier_variants(item))

    # Filter out overly short or generic single-word tokens
    filtered: set[str] = set()
    for term in terms:
        if " " not in term and (
            len(term) < _MIN_SINGLE_TOKEN_LEN or term in _GENERIC_ENTITY_TOKENS
        ):
            continue
        filtered.add(term)
    return filtered


def _term_matches_text(term: str, raw_lower: str, normalized_text: str, tokens: set[str]) -> bool:
    """Return True if a normalized term deterministically matches the target text."""
    if term in tokens:
        return True
    if "." in term or "_" in term or "-" in term:
        return term in raw_lower
    if " " in term:
        pattern = rf"\b{re.escape(term)}\b"
        return bool(re.search(pattern, normalized_text))
    return bool(re.search(rf"\b{re.escape(term)}\b", raw_lower))


class AutoOntologyGraphAdapter:
    """Adapter bridging NVIDIA Auto-Ontology catalogs and SOP chunks into Semantica ContextGraph."""

    def __init__(self, graph: ContextGraph | None = None) -> None:
        """Initialize the adapter with an optional existing ContextGraph."""
        self.graph = graph or ContextGraph()

    def hydrate_from_catalog(self, catalog_payload: dict[str, Any]) -> ContextGraph:
        """Hydrate SQL entities and typed join edges from an Auto-Ontology catalog payload.

        Args:
            catalog_payload: Exported Auto-Ontology semantic model (`exportModel` JSON/YAML dict).

        Returns:
            Populated `ContextGraph` instance.
        """
        graph = self.graph
        database = str(catalog_payload.get("database") or "wideworldimporters")
        raw_entities = (
            catalog_payload.get("entities")
            or catalog_payload.get("tables")
            or catalog_payload.get("models")
            or []
        )

        # Pre-index optional top-level glossary terms by entity/table reference
        terms_by_ref: dict[str, list[str]] = {}
        raw_terms = catalog_payload.get("terms") or []
        if isinstance(raw_terms, list):
            for term_entry in raw_terms:
                if not isinstance(term_entry, dict):
                    continue
                target_ref = str(term_entry.get("entity") or term_entry.get("table") or "").strip()
                if not target_ref:
                    continue
                extra_terms = [
                    str(t).strip()
                    for t in [term_entry.get("name"), *(term_entry.get("aliases") or [])]
                    if t and str(t).strip()
                ]
                terms_by_ref.setdefault(target_ref.lower(), []).extend(extra_terms)

        # Index table names / full names -> URN for relationship resolution
        entity_urn_index: dict[str, str] = {}

        if isinstance(raw_entities, list):
            for entity in raw_entities:
                if not isinstance(entity, dict):
                    continue
                schema, table = _extract_schema_and_table(entity)
                pk = str(
                    entity.get("primary_key")
                    or entity.get("pk")
                    or entity.get("primaryKey")
                    or "id"
                ).strip()
                urn = f"urn:wwi:entity:{schema}.{table}#{pk}"
                full_name = f"{schema}.{table}"
                columns = _extract_column_names(
                    entity.get("columns") or entity.get("attributes") or []
                )
                raw_aliases = (
                    entity.get("aliases") or entity.get("terms") or entity.get("synonyms") or []
                )
                aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
                for ref_key in (urn.lower(), full_name.lower(), table.lower()):
                    for extra in terms_by_ref.get(ref_key, []):
                        if extra not in aliases:
                            aliases.append(extra)
                description = str(entity.get("description") or full_name)

                graph.add_node(
                    node_id=urn,
                    node_type="sql_entity",
                    content=description,
                    schema_name=schema,
                    table_name=table,
                    full_name=full_name,
                    primary_key=pk,
                    columns=columns,
                    aliases=aliases,
                    database=database,
                )

                entity_urn_index[urn] = urn
                entity_urn_index[full_name.lower()] = urn
                entity_urn_index[table.lower()] = urn

        raw_relationships = (
            catalog_payload.get("relationships")
            or catalog_payload.get("joins")
            or catalog_payload.get("edges")
            or []
        )
        if isinstance(raw_relationships, list):
            for rel in raw_relationships:
                if not isinstance(rel, dict):
                    continue
                src_ref = str(
                    rel.get("source")
                    or rel.get("from")
                    or rel.get("source_table")
                    or rel.get("from_table")
                    or ""
                ).strip()
                tgt_ref = str(
                    rel.get("target")
                    or rel.get("to")
                    or rel.get("target_table")
                    or rel.get("to_table")
                    or ""
                ).strip()
                rel_type = str(
                    rel.get("type")
                    or rel.get("edge_type")
                    or rel.get("relationship")
                    or "RELATED_TO"
                ).strip()

                src_urn = entity_urn_index.get(src_ref) or entity_urn_index.get(src_ref.lower())
                tgt_urn = entity_urn_index.get(tgt_ref) or entity_urn_index.get(tgt_ref.lower())
                if src_urn and tgt_urn:
                    edge_props = {
                        ("join_key" if k is True else str(k)): v
                        for k, v in rel.items()
                        if k
                        not in {
                            "source",
                            "from",
                            "source_table",
                            "from_table",
                            "target",
                            "to",
                            "target_table",
                            "to_table",
                            "type",
                            "edge_type",
                            "relationship",
                        }
                    }
                    graph.add_edge(
                        source_id=src_urn,
                        target_id=tgt_urn,
                        edge_type=rel_type,
                        **edge_props,
                    )

        return graph

    def link_retrieved_chunks(
        self,
        graph: ContextGraph,
        chunks: list[RetrievedChunk],
    ) -> ContextGraph:
        """Link retrieved SOP/policy chunks to matching SQL entity nodes via GOVERNED_BY edges.

        Args:
            graph: Hydrated `ContextGraph` containing `sql_entity` nodes.
            chunks: Unstructured `RetrievedChunk` items (e.g., from `data/wwi_sops/`).

        Returns:
            The updated `ContextGraph` with `sop_chunk` nodes and `GOVERNED_BY` edges.
        """
        sql_nodes = graph.find_nodes(node_type="sql_entity")
        entity_terms: list[tuple[str, set[str]]] = [
            (str(node["id"]), _build_match_terms(node)) for node in sql_nodes if node.get("id")
        ]

        for chunk in chunks:
            chunk_urn = (
                chunk.chunk_id
                if chunk.chunk_id.startswith("urn:")
                else f"urn:wwi:sop:{chunk.chunk_id}"
            )
            tags = chunk.metadata.get("tags", [])
            title = str(chunk.metadata.get("title") or "")
            graph.add_node(
                node_id=chunk_urn,
                node_type="sop_chunk",
                content=chunk.content,
                chunk_id=chunk.chunk_id,
                source_path=chunk.source_path,
                heading_path=chunk.heading_path,
                score=chunk.score,
                tags=tags,
                title=title,
            )

            combined_text = " ".join(
                [
                    chunk.content,
                    chunk.heading_path,
                    chunk.source_path,
                    title,
                    " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags),
                ]
            )
            raw_lower = combined_text.lower()
            normalized_text = _normalize_phrase(combined_text)
            tokens = set(_TOKEN_RE.findall(raw_lower)) | set(normalized_text.split())

            for entity_urn, terms in entity_terms:
                if any(
                    _term_matches_text(term, raw_lower, normalized_text, tokens) for term in terms
                ):
                    graph.add_edge(
                        source_id=entity_urn,
                        target_id=chunk_urn,
                        edge_type="GOVERNED_BY",
                        source_path=chunk.source_path,
                        heading_path=chunk.heading_path,
                    )

        return graph

    def check_entity_coverage(self, graph: ContextGraph, query: str) -> bool:
        """Deterministically check whether a query references entities in the ContextGraph.

        Args:
            graph: Hydrated `ContextGraph` containing `sql_entity` nodes.
            query: Natural-language user query.

        Returns:
            True if any entity, column, or catalog alias matches the query; False otherwise.
        """
        if not query or not query.strip():
            return False

        raw_lower = query.lower()
        normalized_query = _normalize_phrase(query)
        tokens = set(_TOKEN_RE.findall(raw_lower)) | set(normalized_query.split())

        sql_nodes = graph.find_nodes(node_type="sql_entity")
        for node in sql_nodes:
            terms = _build_match_terms(node)
            if any(_term_matches_text(term, raw_lower, normalized_query, tokens) for term in terms):
                return True
        return False


def hydrate_from_catalog(catalog_payload: dict[str, Any]) -> ContextGraph:
    """Hydrate a new ContextGraph from an Auto-Ontology catalog payload."""
    return AutoOntologyGraphAdapter().hydrate_from_catalog(catalog_payload)


def link_retrieved_chunks(graph: ContextGraph, chunks: list[RetrievedChunk]) -> ContextGraph:
    """Link RetrievedChunk SOPs to SQL entity nodes in an existing ContextGraph."""
    return AutoOntologyGraphAdapter(graph=graph).link_retrieved_chunks(graph, chunks)


def check_entity_coverage(graph: ContextGraph, query: str) -> bool:
    """Deterministically verify if a query is covered by entities in the ContextGraph."""
    return AutoOntologyGraphAdapter(graph=graph).check_entity_coverage(graph, query)
