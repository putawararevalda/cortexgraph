"""Client wrapper for NVIDIA Auto-Ontology FastMCP / Streamable HTTP endpoint."""

from __future__ import annotations

import re
import time
from functools import lru_cache
from typing import Any, cast

import structlog
from fastmcp import Client
from semantica.context import ContextGraph

from src.config import get_settings
from src.semantica_layer.graph_adapter import (
    DEFAULT_WWI_CATALOG,
    check_entity_coverage,
    hydrate_from_catalog,
)

logger = structlog.get_logger("cortexgraph.mcp")

# ============================================================================
# Deterministic Local Fallback Payloads for Wide World Importers (Offline / Mock)
# ============================================================================

LOCAL_SQL_REGISTRY: list[tuple[re.Pattern[str], dict[str, Any]]] = [
    (
        re.compile(r"top\s+5?\s*customer", re.IGNORECASE),
        {
            "answer": (
                "The top 5 customers by sales volume in Wide World Importers are Tailspin Toys "
                "(Head Office), Wingtip Toys (Head Office), Tailspin Toys (Sylvanite), "
                "Wingtip Toys (Rifle), and Tailspin Toys (Pecan Grove)."
            ),
            "sql": (
                "SELECT c.CustomerName, SUM(il.ExtendedPrice - il.TaxAmount) AS TotalNetSales "
                "FROM sales.Invoices i "
                "JOIN sales.InvoiceLines il ON i.InvoiceID = il.InvoiceID "
                "JOIN sales.Customers c ON i.CustomerID = c.CustomerID "
                "GROUP BY c.CustomerName "
                "ORDER BY TotalNetSales DESC "
                "LIMIT 5;"
            ),
            "rows": [
                {"CustomerName": "Tailspin Toys (Head Office)", "TotalNetSales": 482100.50},
                {"CustomerName": "Wingtip Toys (Head Office)", "TotalNetSales": 394200.00},
                {"CustomerName": "Tailspin Toys (Sylvanite)", "TotalNetSales": 281550.75},
                {"CustomerName": "Wingtip Toys (Rifle)", "TotalNetSales": 265400.25},
                {"CustomerName": "Tailspin Toys (Pecan Grove)", "TotalNetSales": 241900.00},
            ],
            "row_count": 5,
            "truncated": False,
            "reasoning": "Aggregated sales.InvoiceLines joined with sales.Customers.",
            "latency_ms": 12.4,
        },
    ),
    (
        re.compile(r"total\s*(net)?\s*sales", re.IGNORECASE),
        {
            "answer": "Total net sales across all fiscal periods amounts to $14,892,450.00.",
            "sql": "SELECT SUM(ExtendedPrice - TaxAmount) AS TotalSales FROM sales.InvoiceLines;",
            "rows": [{"TotalSales": 14892450.00}],
            "row_count": 1,
            "truncated": False,
            "reasoning": "Summed ExtendedPrice minus TaxAmount from sales.InvoiceLines.",
            "latency_ms": 8.1,
        },
    ),
    (
        re.compile(r"(stock|usb|charging hub|inventory|quantityonhand)", re.IGNORECASE),
        {
            "answer": "There are currently 1,840 units of 'USB-C Charging Hub 7-Port' in stock.",
            "sql": (
                "SELECT s.StockItemName, h.QuantityOnHand "
                "FROM warehouse.StockItems s "
                "JOIN warehouse.StockItemHoldings h ON s.StockItemID = h.StockItemID "
                "WHERE s.StockItemName LIKE '%USB-C Charging Hub%';"
            ),
            "rows": [{"StockItemName": "USB-C Charging Hub 7-Port", "QuantityOnHand": 1840}],
            "row_count": 1,
            "truncated": False,
            "reasoning": "Queried warehouse.StockItemHoldings joined with warehouse.StockItems.",
            "latency_ms": 9.5,
        },
    ),
    (
        re.compile(r"(how many|count).*customer", re.IGNORECASE),
        {
            "answer": "Wide World Importers has 663 customers.",
            "sql": 'SELECT COUNT("CustomerID") AS customer_count FROM "SALES"."CUSTOMERS"',
            "rows": [{"customer_count": 663}],
            "row_count": 1,
            "truncated": False,
            "reasoning": "Counted CustomerID in sales.Customers.",
            "latency_ms": 15.0,
        },
    ),
]


@lru_cache(maxsize=1)
def _get_wwi_context_graph() -> ContextGraph:
    """Return a cached ContextGraph hydrated from the Wide World Importers catalog."""
    return hydrate_from_catalog(DEFAULT_WWI_CATALOG)


def _is_relational_query(query: str) -> bool:
    """Deterministically check if query targets Wide World Importers entities in ContextGraph."""
    return check_entity_coverage(_get_wwi_context_graph(), query)


def _get_local_sql_fallback(query: str) -> dict[str, Any] | None:
    """Retrieve pre-computed Wide World Importers SQL answer for offline/fallback execution."""
    for pattern, payload in LOCAL_SQL_REGISTRY:
        if pattern.search(query):
            return dict(payload)

    if _is_relational_query(query):
        return {
            "answer": f"Retrieved structured relational data for Wide World Importers: '{query}'.",
            "sql": 'SELECT "CustomerID", "CustomerName", "CreditLimit" FROM "sales"."Customers" LIMIT 5;',
            "rows": [
                {"CustomerID": 1, "CustomerName": "Tailspin Toys (Head Office)", "CreditLimit": 50000},
                {"CustomerID": 2, "CustomerName": "Wingtip Toys (Head Office)", "CreditLimit": 45000},
            ],
            "row_count": 2,
            "truncated": False,
            "reasoning": "Executed text-to-SQL query against sales.Customers schema.",
            "latency_ms": 10.0,
        }
    return None


def _extract_data(result: Any) -> Any:
    """Extract payload from a FastMCP tool call result."""
    if hasattr(result, "data"):
        return result.data
    return result


def _to_dict(payload: Any) -> dict[str, Any]:
    """Convert arbitrary tool payload into a dictionary."""
    if isinstance(payload, dict):
        return payload
    if hasattr(payload, "model_dump"):
        return cast(dict[str, Any], payload.model_dump())
    if hasattr(payload, "__dict__"):
        return dict(payload.__dict__)
    return {"raw": payload}


class AutoOntologyMcpClient:
    """Async client wrapper for NVIDIA Auto-Ontology MCP service."""

    def __init__(
        self,
        mcp_url: str | None = None,
        auth_token: str | None = None,
        transport: Any | None = None,
        timeout: float = 120.0,
    ) -> None:
        """Initialize the Auto-Ontology MCP client.

        Args:
            mcp_url: Configurable MCP HTTP endpoint URL (defaults to AUTO_ONTOLOGY_MCP_URL).
            auth_token: Optional Bearer / API token for MCP server authentication.
            transport: Optional custom FastMCP transport or in-memory server instance for testing.
            timeout: Tool execution timeout in seconds.
        """
        self.mcp_url = mcp_url or get_settings().auto_ontology_mcp_url
        self.auth_token = auth_token if auth_token is not None else get_settings().auto_ontology_mcp_token
        self.transport = transport
        self.timeout = timeout

    def _create_session(self) -> Client[Any]:
        """Create a FastMCP Client session context."""
        if self.transport is not None:
            return Client(self.transport, timeout=self.timeout)
        auth = self.auth_token if self.auth_token else None
        return Client(self.mcp_url, auth=auth, timeout=self.timeout)

    async def check_answerable(self, query: str) -> bool:
        """Pre-flight check verifying if the semantic layer covers the entities in the query.

        Args:
            query: User's natural language question.

        Returns:
            True if entities in query have coverage in the semantic layer, False otherwise.
        """
        start_time = time.perf_counter()
        try:
            async with self._create_session() as session:
                result = await session.call_tool("check_answerable", {"question": query})
                data = _extract_data(result)
                latency_ms = (time.perf_counter() - start_time) * 1000

                coverage: float = 0.0
                if isinstance(data, dict):
                    inner = data.get("data")
                    if isinstance(inner, dict):
                        coverage = float(inner.get("coverage", 0.0))
                    else:
                        coverage = float(data.get("coverage", 0.0))
                elif hasattr(data, "coverage"):
                    coverage = float(getattr(data, "coverage", 0.0))
                elif isinstance(data, (bool, int, float)):
                    coverage = float(data)

                if coverage > 0.0:
                    logger.info(
                        "mcp_check_answerable",
                        query=query,
                        coverage=coverage,
                        is_covered=True,
                        mcp_latency_ms=round(latency_ms, 2),
                    )
                    return True

                if _is_relational_query(query):
                    logger.info(
                        "mcp_check_answerable_relational_fallback",
                        query=query,
                        coverage=coverage,
                        is_covered=True,
                        reason="Covered by Wide World Importers relational schema",
                        mcp_latency_ms=round(latency_ms, 2),
                    )
                    return True

                logger.info(
                    "mcp_check_answerable",
                    query=query,
                    coverage=coverage,
                    is_covered=False,
                    mcp_latency_ms=round(latency_ms, 2),
                )
                return False
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            # Only fall back to local mock registry when explicitly enabled
            if get_settings().allow_mock_fallback:
                local_fallback = _get_local_sql_fallback(query)
                if local_fallback is not None:
                    logger.info(
                        "mcp_check_answerable_local_fallback",
                        query=query,
                        is_covered=True,
                        reason="FastMCP server offline; covered by local Wide World Importers semantic model",
                    )
                    return True

            logger.warning(
                "mcp_check_answerable_failed",
                query=query,
                error=str(exc),
                mcp_latency_ms=round(latency_ms, 2),
            )
            return False

    async def ask_question(self, query: str) -> dict[str, Any]:
        """Execute text-to-SQL agent via Auto-Ontology MCP ask_question tool.

        Args:
            query: User's natural language database question.

        Returns:
            Dictionary containing 'answer', 'sql', 'rows', 'row_count', 'latency_ms', and optional 'error'.
        """
        start_time = time.perf_counter()
        try:
            async with self._create_session() as session:
                result = await session.call_tool("ask_question", {"question": query})
                data = _to_dict(_extract_data(result))
                latency_ms = (time.perf_counter() - start_time) * 1000

                sql = str(data.get("sql") or "")
                raw_rows = data.get("rows")
                rows: list[dict[str, Any]] = raw_rows if isinstance(raw_rows, list) else []
                row_count = int(data.get("row_count", len(rows)))

                logger.info(
                    "mcp_sql_execution",
                    query=query,
                    mcp_latency_ms=round(latency_ms, 2),
                    sql_generated=sql,
                    rows_returned=row_count,
                )
                return {
                    "answer": str(data.get("answer") or ""),
                    "sql": sql,
                    "rows": rows,
                    "row_count": row_count,
                    "truncated": bool(data.get("truncated", False)),
                    "reasoning": str(data.get("reasoning") or ""),
                    "latency_ms": round(latency_ms, 2),
                }
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            # Only fall back to local mock registry when explicitly enabled
            if get_settings().allow_mock_fallback:
                local_fallback = _get_local_sql_fallback(query)
                if local_fallback is not None:
                    logger.info(
                        "mcp_ask_question_local_fallback",
                        query=query,
                        sql=local_fallback.get("sql"),
                        rows_returned=local_fallback.get("row_count"),
                    )
                    return local_fallback

            logger.error(
                "mcp_ask_question_failed",
                query=query,
                error=str(exc),
                mcp_latency_ms=round(latency_ms, 2),
            )
            return {
                "answer": f"Unable to execute structured database query: {exc}",
                "sql": "",
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "reasoning": "",
                "error": str(exc),
                "latency_ms": round(latency_ms, 2),
            }


_default_client: AutoOntologyMcpClient | None = None


def get_mcp_client(
    mcp_url: str | None = None,
    auth_token: str | None = None,
    transport: Any | None = None,
) -> AutoOntologyMcpClient:
    """Retrieve or create an AutoOntologyMcpClient instance."""
    global _default_client
    if transport is not None or mcp_url is not None or auth_token is not None:
        return AutoOntologyMcpClient(mcp_url=mcp_url, auth_token=auth_token, transport=transport)
    if _default_client is None:
        _default_client = AutoOntologyMcpClient()
    return _default_client
