"""Zero-mock live end-to-end evaluation test suite for Phase 6 Semantica MVP (Q1.1-Q4.3)."""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from evals.run_evals import (
    EvaluationScorecard,
    compute_scorecard,
    execute_test_case,
)
from evals.run_evals import (
    TestCaseResult as EvalTestCaseResult,
)
from src.config import get_settings
from src.graph.builder import build_graph
from src.observability.langfuse_client import is_langfuse_configured
from src.rag.mcp_client import _extract_data, _to_dict
from src.rag.vectorstore import get_vectorstore

pytestmark = [
    pytest.mark.live_e2e,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_E2E") != "1",
        reason="Live zero-mock E2E tests are gated on RUN_LIVE_E2E=1.",
    ),
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DATASET_PATH = PROJECT_ROOT / "evals" / "golden_dataset.json"
REPORT_OUTPUT_PATH = PROJECT_ROOT / "docs" / "phase-6" / "live_e2e_verification.md"

REQUIRED_SOP_FILES = (
    "data/wwi_sops/wwi_cold_chain_sop.md",
    "data/wwi_sops/wwi_credit_limit_policy.md",
    "data/wwi_sops/wwi_supplier_risk_reorder_sop.md",
)
HYBRID_QIDS = ("Q1.3", "Q3.1", "Q3.2")
PER_QUERY_TIMEOUT_SECONDS = 150.0


def _resolve_host_mcp_url(configured_url: str) -> str:
    """Resolve Docker-internal MCP hostname to localhost when running on the host."""
    if "auto-ontology-mcp" in configured_url:
        try:
            socket.getaddrinfo("auto-ontology-mcp", 3003)
        except socket.gaierror:
            resolved = "http://localhost:3003/mcp"
            os.environ["AUTO_ONTOLOGY_MCP_URL"] = resolved
            get_settings.cache_clear()
            return resolved
    return configured_url


def _load_semantica_cases() -> list[dict[str, Any]]:
    """Load Q1.1-Q4.3 Semantica MVP test cases from evals/golden_dataset.json."""
    raw = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    cases = [item for item in raw if str(item.get("id", "")).startswith("Q")]
    assert len(cases) == 12, f"Expected 12 Semantica queries (Q1.1-Q4.3), found {len(cases)}"
    return cases


async def _run_preflight_gates() -> dict[str, Any]:
    """Verify all live dependencies (no mock fallback, MCP, ChromaDB, OpenAI, Langfuse)."""
    get_settings.cache_clear()
    settings = get_settings()

    assert settings.allow_mock_fallback is False, (
        "ALLOW_MOCK_FALLBACK must be false for zero-mock live E2E execution."
    )
    assert settings.openai_api_key and settings.openai_api_key != "sk-test-key-for-local-dev", (
        "OPENAI_API_KEY must be set to a real key for live E2E execution."
    )

    mcp_url = _resolve_host_mcp_url(settings.auto_ontology_mcp_url)
    settings = get_settings()
    auth = settings.auto_ontology_mcp_token if settings.auto_ontology_mcp_token else None

    async with Client(mcp_url, auth=auth, timeout=30.0) as session:
        readiness_raw = await session.call_tool("check_readiness", {})
        readiness = _to_dict(_extract_data(readiness_raw))

    databases = list(readiness.get("databases", []))
    assert "wideworldimporters" in databases, (
        f"Expected 'wideworldimporters' in MCP check_readiness databases, got {databases}"
    )

    can_execute_sql = bool(readiness.get("can_execute_sql", False))
    blockers = list(readiness.get("blockers", []))
    if not can_execute_sql:
        print(
            "\n[PRE-FLIGHT WARNING] Auto-Ontology MCP reports can_execute_sql=False. "
            f"Blockers: {blockers}"
        )

    store = get_vectorstore(force_new=True)
    collection_count = store.collection.count()
    assert collection_count > 0, "ChromaDB collection is empty; sync data/sample_vault and data/wwi_sops first."

    metas = store.collection.get(include=["metadatas"]).get("metadatas") or []
    indexed_sources = {
        str(m.get("source_path", "")).replace("\\", "/") for m in metas if isinstance(m, dict)
    }
    missing_sops = [sop for sop in REQUIRED_SOP_FILES if sop not in indexed_sources]
    assert not missing_sops, f"Missing required WWI SOP files in ChromaDB: {missing_sops}"

    langfuse_enabled = is_langfuse_configured()
    return {
        "mcp_url": mcp_url,
        "readiness": readiness,
        "can_execute_sql": can_execute_sql,
        "blockers": blockers,
        "chroma_collection": store.collection_name,
        "chroma_count": collection_count,
        "indexed_sops": [s for s in REQUIRED_SOP_FILES if s in indexed_sources],
        "langfuse_enabled": langfuse_enabled,
    }


def _render_verification_report(
    preflight: dict[str, Any],
    results: list[EvalTestCaseResult],
    state_sink: dict[str, dict[str, Any]],
    scorecard: EvaluationScorecard,
    wall_ms_map: dict[str, float],
) -> str:
    """Render the empirical live E2E verification report in Markdown."""
    readiness = preflight["readiness"]
    sql_generated_count = sum(
        1
        for qid in (r.id for r in results)
        if getattr(state_sink.get(qid, {}).get("sql_artifact"), "generated_sql", "")
    )
    hybrid_sop_count = sum(
        1
        for qid in HYBRID_QIDS
        if any(
            "wwi_sops" in str(getattr(d, "source_path", "")).replace("\\", "/")
            for d in state_sink.get(qid, {}).get("retrieved_docs", [])
        )
    )
    verdict_count = sum(
        1 for r in results if state_sink.get(r.id, {}).get("policy_verdict") is not None
    )
    prov_valid_count = sum(
        1
        for r in results
        if getattr(state_sink.get(r.id, {}).get("provenance_ref"), "chain_valid", False) is True
    )

    lines = [
        "# Phase 6 Live Zero-Mock E2E Verification Report (`Q1.1`–`Q4.3`)",
        "",
        "**Issue:** [KNOW-37](mention://issue/01a23fc7-74dc-7dbd-bd1d-9e110447b0ee)  ",
        f"**Run Timestamp (UTC):** `{scorecard.timestamp}`  ",
        "**Graph Mode:** Unmodified `build_graph()` (zero `node_overrides`, `ALLOW_MOCK_FALLBACK=false`)  ",
        f"**MCP Endpoint:** `{preflight['mcp_url']}` (`databases={readiness.get('databases', [])}`, "
        f"`semantic_layer_built={readiness.get('semantic_layer_built')}`, "
        f"`can_execute_sql={preflight['can_execute_sql']}`)  ",
        f"**ChromaDB Collection:** `{preflight['chroma_collection']}` (`{preflight['chroma_count']}` chunks; "
        f"WWI SOPs: `{len(preflight['indexed_sops'])}/3`)  ",
        f"**Langfuse Configured:** `{preflight['langfuse_enabled']}`  ",
        "",
        "---",
        "",
        "## 1. Before (`KNOW-31` Phase 5) vs. After (`KNOW-36` + Live MCP Phase 6)",
        "",
        "| Metric | Phase 5 Baseline (`KNOW-31`) | Phase 6 Live E2E (`KNOW-37`) | Target |",
        "| :--- | :--- | :--- | :--- |",
        f"| **Queries Passed** | 0 / 12 (1 partial) | {scorecard.passed_queries} / {scorecard.total_queries} | — |",
        f"| **Mean Context Precision** | 0.0000 | {scorecard.mean_context_precision:.4f} | >= 0.8500 |",
        f"| **Mean Faithfulness** | N/A (`is_grounded` bypassed) | {scorecard.mean_faithfulness:.4f} | >= 0.9000 |",
        f"| **Mean Temporal Accuracy** | 0.0000 | {scorecard.mean_temporal_accuracy:.4f} | >= 0.9500 |",
        f"| **Mean Answer Relevance** | — | {scorecard.mean_answer_relevance:.4f} | — |",
        f"| **Hybrid SOP+SQL Retrieval (`Q1.3`, `Q3.1`, `Q3.2`)** | 0 / 3 | {hybrid_sop_count} / 3 | 3 / 3 |",
        f"| **Executable SQL Generated** | 1 / 12 (`Q3.3`) | {sql_generated_count} / 12 | — |",
        f"| **PolicyVerdict Populated** | 0 / 12 | {verdict_count} / 12 | 12 / 12 |",
        f"| **W3C PROV-O Valid Chain** | 0 / 12 | {prov_valid_count} / 12 | 12 / 12 |",
        "",
        "---",
        "",
        "## 2. Per-Question Live Telemetry (`Q1.1`–`Q4.3`)",
        "",
        "| ID | Intent | SOP Docs | SQL? | Rows | `PolicyVerdict` (`shacl` / `compliant`) | `PROV-O` (`chain_valid` / `head[:12]`) | Grounded | Citations | `wall_ms` | Pass |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for res in results:
        st = state_sink.get(res.id, {})
        intent = str(st.get("intent", "unknown"))
        docs = list(st.get("retrieved_docs", []))
        sop_docs = [
            Path(str(getattr(d, "source_path", ""))).name
            for d in docs
            if "wwi_sops" in str(getattr(d, "source_path", "")).replace("\\", "/")
        ]
        sql_art = st.get("sql_artifact")
        has_sql = bool(sql_art and getattr(sql_art, "generated_sql", ""))
        row_count = getattr(sql_art, "row_count", 0) if sql_art else 0
        pv = st.get("policy_verdict")
        pv_str = f"`{pv.shacl_valid}` / `{pv.is_compliant}`" if pv else "None"
        pref = st.get("provenance_ref")
        prov_str = (
            f"`{pref.chain_valid}` / `{pref.sha256_chain_head[:12]}...`"
            if pref
            else "None"
        )
        is_grounded = st.get("is_grounded", False)
        wall_ms = wall_ms_map.get(res.id, res.duration_ms)
        lines.append(
            f"| **{res.id}** | `{intent}` | {', '.join(sop_docs) or '—'} | "
            f"{'Yes' if has_sql else 'No'} | {row_count} | {pv_str} | {prov_str} | "
            f"`{is_grounded}` | {res.citation_count} | {wall_ms:.0f} | "
            f"{'PASS' if res.passed else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Hybrid Query Decomposition (`Q1.3`, `Q3.1`, `Q3.2`)",
            "",
        ]
    )
    for qid in HYBRID_QIDS:
        st = state_sink.get(qid, {})
        sub_q = st.get("sub_queries", {})
        lines.append(f"- **`{qid}`** (`intent={st.get('intent')}`):")
        lines.append(f"  - `rag_query`: `{sub_q.get('rag_query', '')}`")
        lines.append(f"  - `sql_query`: `{sub_q.get('sql_query', '')}`")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Per-Query Notes & Generated Answers",
            "",
        ]
    )
    for res in results:
        st = state_sink.get(res.id, {})
        sql_art = st.get("sql_artifact")
        sql_text = getattr(sql_art, "generated_sql", "") if sql_art else ""
        pref = st.get("provenance_ref")
        inv_ids = getattr(pref, "invalidation_ids", []) if pref else []
        lines.append(f"### `{res.id}` ({res.category})")
        lines.append(f"- **Query:** {res.query}")
        lines.append(
            f"- **Metrics:** `precision={res.context_precision}`, `faithfulness={res.faithfulness}`, "
            f"`relevance={res.answer_relevance}`, `temporal={res.temporal_interval_accuracy}`"
        )
        if sql_text:
            lines.append(f"- **SQL:** `{sql_text}`")
        if inv_ids:
            lines.append(f"- **PROV-O Invalidations:** `{inv_ids}`")
        lines.append(f"- **Answer Preview:** {res.generated_answer[:400].replace(chr(10), ' ')}")
        lines.append("")

    return "\n".join(lines)


@pytest.mark.asyncio
async def test_semantica_live_e2e_q11_to_q43() -> None:
    """Execute Q1.1-Q4.3 against unmodified build_graph() with zero mocks."""
    preflight = await _run_preflight_gates()
    cases = _load_semantica_cases()

    # Zero-mock production graph (no node_overrides)
    graph = build_graph()

    results: list[EvalTestCaseResult] = []
    state_sink: dict[str, dict[str, Any]] = {}
    wall_ms_map: dict[str, float] = {}

    for item in cases:
        qid = str(item["id"])
        t0 = time.perf_counter()
        res = await execute_test_case(
            graph=graph,
            test_case=item,
            timeout_seconds=PER_QUERY_TIMEOUT_SECONDS,
            state_sink=state_sink,
        )
        wall_ms_map[qid] = round((time.perf_counter() - t0) * 1000.0, 2)
        results.append(res)
        print(
            f"[{qid}] intent={state_sink.get(qid, {}).get('intent')} "
            f"prec={res.context_precision} faith={res.faithfulness} "
            f"temp={res.temporal_interval_accuracy} wall_ms={wall_ms_map[qid]}"
        )

    scorecard = compute_scorecard(results)

    REPORT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_md = _render_verification_report(
        preflight=preflight,
        results=results,
        state_sink=state_sink,
        scorecard=scorecard,
        wall_ms_map=wall_ms_map,
    )
    REPORT_OUTPUT_PATH.write_text(report_md, encoding="utf-8")

    # G1: Hybrid queries classify as hybrid_query, retrieve WWI SOPs, and strip SOP clauses
    for qid in HYBRID_QIDS:
        st = state_sink.get(qid, {})
        assert st.get("intent") == "hybrid_query", f"{qid} expected hybrid_query, got {st.get('intent')}"
        retrieved_sources = [
            str(getattr(d, "source_path", "")).replace("\\", "/")
            for d in st.get("retrieved_docs", [])
        ]
        assert any("data/wwi_sops/" in s for s in retrieved_sources), (
            f"{qid} did not retrieve any data/wwi_sops/*.md chunk: {retrieved_sources}"
        )
        sub_queries = st.get("sub_queries", {})
        assert sub_queries.get("sql_query"), f"{qid} missing sub_queries['sql_query']"
        orig_query = str(st.get("original_query", ""))
        sql_sub = str(sub_queries["sql_query"])
        assert sql_sub != orig_query, (
            f"{qid} sql_query was not rewritten from original_query: {sub_queries}"
        )
        sop_meta_terms = ("sop", "policy", "watchlist", "escalation")
        assert not any(term in sql_sub.lower() for term in sop_meta_terms), (
            f"{qid} sql_query still contains SOP meta-terms {sop_meta_terms}: {sub_queries}"
        )

    # G2 & G4: PolicyVerdict, W3C PROV-O chain, and hallucination_grader on every query
    for item in cases:
        qid = str(item["id"])
        st = state_sink.get(qid, {})
        if qid == "Q4.2" and st.get("intent") == "provenance_audit":
            assert st.get("provenance_mode") == "verify_only", (
                f"{qid} expected provenance_mode='verify_only', got {st.get('provenance_mode')}"
            )
            assert st.get("is_grounded") is True, f"{qid} provenance_audit_node is_grounded is not True"
            continue

        verdict = st.get("policy_verdict")
        assert verdict is not None, f"{qid} missing PolicyVerdict"
        assert verdict.shacl_valid is True, f"{qid} PolicyVerdict.shacl_valid is False"

        prov = st.get("provenance_ref")
        assert prov is not None, f"{qid} missing SemanticaProvenanceRef"
        assert prov.chain_valid is True, f"{qid} SemanticaProvenanceRef.chain_valid is False"
        assert len(prov.sha256_chain_head) == 64, (
            f"{qid} expected 64-char sha256_chain_head, got {len(prov.sha256_chain_head)}"
        )
        assert "is_grounded" in st, f"{qid} did not pass through hallucination_grader"

    # Q4.3 prov:Invalidation check when post-invoice edit rows are returned
    q43_state = state_sink.get("Q4.3", {})
    q43_verdict = q43_state.get("policy_verdict")
    q43_prov = q43_state.get("provenance_ref")
    if q43_verdict and q43_verdict.temporal_conflicts:
        assert q43_prov is not None and len(q43_prov.invalidation_ids) >= 1, (
            "Q4.3 detected temporal_conflicts but did not record prov:Invalidation"
        )

    # Scorecard thresholds
    assert scorecard.mean_context_precision >= 0.85, (
        f"mean_context_precision={scorecard.mean_context_precision} < 0.85"
    )
    assert scorecard.mean_faithfulness >= 0.90, (
        f"mean_faithfulness={scorecard.mean_faithfulness} < 0.90"
    )
    assert scorecard.mean_temporal_accuracy >= 0.95, (
        f"mean_temporal_accuracy={scorecard.mean_temporal_accuracy} < 0.95"
    )
