import json
import os

import pytest

from evaluation import agent_eval as E
from modules.grounding import check_quote, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_card_label_evidence_is_verbatim_in_the_pdfs():
    import pymupdf
    labels = json.load(open(E.CARD_LABELS))
    for sc in labels["scenarios"]:
        text = norm(" ".join(p.get_text() for p in pymupdf.open(os.path.join(ROOT, sc["file"]))))
        for issue, quote in sc["expected"].items():
            assert check_quote(quote, text)["status"] == "verbatim", (sc["id"], issue)


@pytest.mark.skipif(not E.CUAD_JSON.exists(), reason="CUAD data not downloaded")
def test_scenarios_are_fixed_and_balanced():
    a, b = E.build_scenarios(), E.build_scenarios()
    assert [s["id"] for s in a] == [s["id"] for s in b] and len(a) == 20
    assert sum(s["side"] == "buyer" for s in a) == 9 and sum(s["side"] == "vendor" for s in a) == 8
    assert len({s["title"] for s in a}) == 20 and not any("AgapeAtp" in s["title"] for s in a)
    assert all(len(s["expected"]) >= 2 for s in a)


def _trace(*events):
    return list(events)


SC = {"id": "cuad-buyer-01", "source": "cuad", "expected": {
    "auto_renewal": ["This Agreement shall automatically renew for successive one-year terms"],
    "liability_cap": ["In no event shall liability exceed fees paid"]}}


def _res(findings, trace, approved=None, status="completed"):
    return {"findings": findings, "approved": approved if approved is not None else findings, "trace": trace,
            "status": status, "review_steps": 5, "draft_steps": 3, "tokens": 20000, "seconds": 40.0, "wall_seconds": 60.0}


def test_score_run_counts_hits_misses_extras_and_evidence():
    findings = [
        {"playbook_issue": "auto_renewal", "quote": "This Agreement shall automatically renew for successive one-year terms",
         "grounding": {"status": "verbatim"}},
        {"playbook_issue": "exclusivity", "quote": "Customer shall buy exclusively from Supplier for the term",
         "grounding": {"status": "verbatim"}},
    ]
    trace = _trace(
        {"kind": "plan", "phase": "review", "decision": "search_contract", "salvaged": True},
        {"kind": "tool", "phase": "review", "name": "search_contract", "ok": True, "summary": "3 passages"},
        {"kind": "tool", "phase": "review", "name": "record_finding", "ok": False, "summary": "rejected: not found",
         "grounding": "not_found", "accepted": False},
        {"kind": "tool", "phase": "review", "name": "record_finding", "ok": True, "summary": "accepted F1",
         "grounding": "verbatim", "accepted": True},
        {"kind": "tool", "phase": "review", "name": "record_finding", "ok": True, "summary": "accepted F2",
         "grounding": "verbatim", "accepted": True},
        {"kind": "tool", "phase": "review", "name": "search_contract", "ok": False,
         "summary": "error: Bad arguments for search_contract"},
        {"kind": "limit", "phase": "review", "detail": "step_limit"},
        {"kind": "tool", "phase": "draft", "name": "draft_redline", "ok": True, "args": {"issue": "auto_renewal"}, "summary": ""},
        {"kind": "tool", "phase": "finalize", "name": "draft_redline", "ok": True, "args": {"issue": "exclusivity"}, "summary": ""},
        {"kind": "tool", "phase": "draft", "name": "draft_email", "ok": True, "args": {}, "summary": ""},
    )
    s = E.score_run(SC, _res(findings, trace))
    assert s["tp"] == ["auto_renewal"] and s["fp"] == ["exclusivity"] and s["fn"] == ["liability_cap"]
    assert s["evidence_matched"] == ["auto_renewal"]
    assert (s["record_attempts"], s["quote_checked"], s["quote_ok"]) == (3, 3, 2)
    assert s["tool_calls"] == 7 and s["invalid_calls"] == 1
    assert s["checks"] == {"searched_before_recording": True, "recorded_when_issues_exist": True,
                           "drafter_redlined_every_approved": False, "drafter_wrote_email": True}
    assert s["finalize_fallback"] and s["review_limit"] == "step_limit"
    assert (s["llm_turns"], s["repaired_turns"]) == (1, 1)


def test_quota_errors_are_not_counted_as_agent_failures():
    quota = _res([], [{"kind": "error", "detail": "Error code: 429 - Rate limit reached ... tokens per day (TPD)"}], status="error")
    other = _res([], [{"kind": "error", "detail": "Connection reset"}], status="error")
    assert E._quota_error(quota) and not E._quota_error(other)


def test_report_tables_render_from_cached_runs(tmp_path, monkeypatch):
    findings = [{"playbook_issue": "auto_renewal", "quote": SC["expected"]["auto_renewal"][0], "grounding": {"status": "verbatim"}}]
    trace = [{"kind": "tool", "phase": "review", "name": "record_finding", "ok": True, "summary": "accepted",
              "grounding": "verbatim", "accepted": True}]
    res = _res(findings, trace)
    run = {"scenario": {**SC, "title": "T", "side": "buyer"}, "result": res, "score": E.score_run(SC, res),
           "meta": {"date": "2026-12-08T01:00:00", "model": "openai/gpt-oss-20b"}}
    monkeypatch.setattr(E, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(E, "build_scenarios", lambda: [SC])
    (tmp_path / "cuad-buyer-01.json").write_text(json.dumps(run))
    a = E.aggregate()
    assert a["n_runs"] == 1 and a["issues"]["all"]["recall"] == 0.5 and a["issues"]["all"]["precision"] == 1.0
    md = E.render_tables(a)
    assert "| All | 1 | 2 | 1 | 1 | 1.00 | 0.50 |" in md and "cuad-buyer-01" in md
