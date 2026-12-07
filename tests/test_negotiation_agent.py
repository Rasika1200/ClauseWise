import json

import pytest

pytest.importorskip("langgraph")

from modules import agent_tools as T
from modules import negotiation_agent as NA

CONTRACT = (
    "1. Term. This Agreement shall automatically renew for successive one-year terms unless either party "
    "gives ninety (90) days' written notice of non-renewal. "
    "2. Liability. IN NO EVENT SHALL SUPPLIER'S AGGREGATE LIABILITY EXCEED THE FEES PAID IN THE ONE (1) "
    "MONTH PRECEDING THE CLAIM. "
    "3. Purchases. Customer shall purchase not less than 10,000 units per calendar year."
)
RENEWAL = "shall automatically renew for successive one-year terms unless either party gives ninety (90) days' written notice"
CAP = "IN NO EVENT SHALL SUPPLIER'S AGGREGATE LIABILITY EXCEED THE FEES PAID IN THE ONE (1) MONTH PRECEDING THE CLAIM"


class ScriptedLLM:
    """Stands in for call_llm_tools: returns the next scripted tool call (or a finish call)."""

    def __init__(self, review, draft=(), tokens=100):
        self.review, self.draft, self.tokens = list(review), list(draft), tokens
        self.calls = []

    def __call__(self, messages, tools, tool_choice="auto", max_tokens=None):
        names = {t["function"]["name"] for t in tools}
        phase = "review" if "finish_review" in names else "draft"
        self.calls.append((phase, [m["role"] for m in messages]))
        queue = self.review if phase == "review" else self.draft
        step = queue.pop(0) if queue else ("finish_review" if phase == "review" else "finish", {})
        if isinstance(step, Exception):
            raise step
        name, args = step
        from modules import llm_engine
        llm_engine._record_usage(type("R", (), {"usage": type("U", (), {
            "prompt_tokens": self.tokens - 10, "completion_tokens": 10, "total_tokens": self.tokens})()})())
        cid = f"call_{len(self.calls)}"
        return {"content": "", "tool_calls": [{"id": cid, "name": name, "arguments": args, "raw_arguments": json.dumps(args)}],
                "usage": {"total_tokens": self.tokens},
                "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}


@pytest.fixture
def env(mocker):
    """Mock retrieval, the drafting LLM and the database; return the recorders."""
    mocker.patch("modules.rag_pipeline.rag_retrieve_and_assemble", return_value=("", []))
    mocker.patch("modules.llm_engine.call_llm", side_effect=lambda prompt, json_mode=False: json.dumps(
        {"revised_clause": "Revised clause.", "rationale": "Playbook.", "subject": "Proposed changes", "body": "Hello, ..."}))
    hitl = mocker.patch("modules.db_manager.save_hitl_decision")
    runs = mocker.patch("modules.db_manager.save_agent_run")
    return {"hitl": hitl, "runs": runs}


def make_ctx():
    return T.AgentContext("t.pdf", [CONTRACT[:150], CONTRACT[150:]], CONTRACT, "commercial", "buyer")


def use(mocker, llm):
    mocker.patch("modules.negotiation_agent.call_llm_tools", side_effect=llm)
    return llm


def kinds(result):
    return [e["kind"] for e in result["trace"]]


# ── full runs ────────────────────────────────────────────────────────────────
def test_happy_path_pauses_for_review_then_drafts(env, mocker):
    llm = use(mocker, ScriptedLLM(
        review=[("search_contract", {"query": "renewal"}),
                ("record_finding", {"playbook_issue": "auto_renewal", "quote": RENEWAL, "severity": "medium", "explanation": "90 days"}),
                ("record_finding", {"playbook_issue": "liability_cap", "quote": CAP, "severity": "high", "explanation": "1 month"})],
        draft=[("draft_redline", {"clause": CAP, "issue": "liability_cap", "position": "standard"}),
               ("draft_email", {"tone": "firm"})]))
    run = NA.AgentRun(make_ctx())
    events = list(run.start())
    assert events[-1]["type"] == "interrupt" and run.waiting_for_human
    assert [f["id"] for f in events[-1]["value"]["findings"]] == ["F1", "F2"]
    assert not any(p == "draft" for p, _ in llm.calls)                # nothing drafted before approval

    list(run.resume({"F1": {"decision": "reject"}, "F2": {"decision": "approve"}}))
    r = run.result()
    assert r["status"] == "completed"
    assert [f["id"] for f in r["approved"]] == ["F2"]
    assert [x["playbook_issue"] for x in r["redlines"]] == ["liability_cap"]
    assert r["email"]["finding_ids"] == ["F2"] and r["email"]["tone"] == "firm"
    assert r["review_steps"] == 4 and r["draft_steps"] == 3           # 3 tools + finish_review; 2 tools + finish
    assert env["hitl"].call_count == 2
    assert [c.args[3] for c in env["hitl"].call_args_list] == ["reject", "approve"]
    env["runs"].assert_called_once()
    assert kinds(r)[:2] == ["plan", "tool"] and "ground" in kinds(r) and "review" in kinds(r) and kinds(r)[-1] == "done"


def test_trace_events_stream_live(env, mocker):
    use(mocker, ScriptedLLM(review=[("search_contract", {"query": "renewal"})]))
    events = list(NA.AgentRun(make_ctx()).start())
    traced = [e["event"]["kind"] for e in events if e["type"] == "trace"]
    assert traced[:3] == ["plan", "tool", "plan"]
    tool = next(e["event"] for e in events if e["type"] == "trace" and e["event"]["kind"] == "tool")
    assert tool["name"] == "search_contract" and "passages" in tool["summary"] and "ms" in tool


def test_invented_quote_never_reaches_the_human(env, mocker):
    use(mocker, ScriptedLLM(review=[
        ("record_finding", {"playbook_issue": "liability_cap", "quote": "Supplier's liability is capped at one hundred dollars total",
                            "severity": "high", "explanation": "x"})]))
    r = NA.run_to_completion(make_ctx())
    assert r["status"] == "no_findings" and r["findings"] == []
    assert "review" not in kinds(r) and env["hitl"].call_count == 0
    rejected = next(e for e in r["trace"] if e["kind"] == "tool")
    assert rejected["ok"] is False and "rejected" in rejected["summary"]


def test_step_limit_moves_on_with_partial_findings(env, mocker):
    llm = use(mocker, ScriptedLLM(review=[
        ("record_finding", {"playbook_issue": "auto_renewal", "quote": RENEWAL, "severity": "medium", "explanation": "x"})]
        + [("search_contract", {"query": "anything"})] * 20))
    r = NA.run_to_completion(make_ctx(), limits=NA.Limits(max_review_steps=3))
    assert r["review_steps"] == 3 and sum(p == "review" for p, _ in llm.calls) == 3
    assert r["status"] == "completed (step_limit)" and len(r["redlines"]) == 1 and r["email"]
    assert any(e["kind"] == "limit" and e["detail"] == "step_limit" for e in r["trace"])


def test_token_budget_stops_review(env, mocker):
    use(mocker, ScriptedLLM(review=[("search_contract", {"query": "x"})] * 20, tokens=4000))
    r = NA.run_to_completion(make_ctx(), limits=NA.Limits(review_token_budget=10_000))
    assert r["review_steps"] == 3 and r["tokens"] >= 10_000
    assert any(e.get("detail") == "token_budget" for e in r["trace"])


def test_all_rejected_skips_drafting(env, mocker):
    llm = use(mocker, ScriptedLLM(review=[
        ("record_finding", {"playbook_issue": "auto_renewal", "quote": RENEWAL, "severity": "medium", "explanation": "x"})]))
    r = NA.run_to_completion(make_ctx(), decisions={"F1": {"decision": "reject"}})
    assert r["status"] == "all_rejected" and r["redlines"] == [] and r["email"] is None
    assert not any(p == "draft" for p, _ in llm.calls)


def test_edit_changes_severity_and_is_logged(env, mocker):
    use(mocker, ScriptedLLM(review=[
        ("record_finding", {"playbook_issue": "auto_renewal", "quote": RENEWAL, "severity": "medium", "explanation": "x"})]))
    r = NA.run_to_completion(make_ctx(), decisions={"F1": {"decision": "edit", "severity": "high", "explanation": "Too long"}})
    assert r["approved"][0]["severity"] == "high" and r["approved"][0]["edited"]
    args = env["hitl"].call_args.args
    assert args[2] == "high" and args[3] == "edit" and "Too long" in args[5]


def test_finalize_fills_in_what_the_drafter_skipped(env, mocker):
    use(mocker, ScriptedLLM(
        review=[("record_finding", {"playbook_issue": "liability_cap", "quote": CAP, "severity": "high", "explanation": "x"})],
        draft=[]))                                                    # drafter calls finish straight away
    r = NA.run_to_completion(make_ctx())
    assert r["status"] == "completed" and len(r["redlines"]) == 1 and r["email"]
    assert [e["name"] for e in r["trace"] if e["kind"] == "tool" and e["phase"] == "finalize"] == ["draft_redline", "draft_email"]


def test_wrong_phase_tool_is_refused(env, mocker):
    use(mocker, ScriptedLLM(review=[("draft_email", {"tone": "firm"})]))
    r = NA.run_to_completion(make_ctx())
    tool = next(e for e in r["trace"] if e["kind"] == "tool")
    assert tool["ok"] is False and "not available" in tool["summary"]


def test_llm_failure_ends_the_run_cleanly(env, mocker):
    use(mocker, ScriptedLLM(review=[RuntimeError("Groq rate limit")]))
    r = NA.run_to_completion(make_ctx())
    assert r["status"] == "error" and any(e["kind"] == "error" for e in r["trace"])
    env["runs"].assert_called_once()


def test_context_is_not_stored_in_checkpoints(env, mocker):
    use(mocker, ScriptedLLM(review=[]))
    run = NA.AgentRun(make_ctx())
    list(run.start())
    assert "agent_ctx" not in json.dumps(run.state, default=str)
    assert CONTRACT not in json.dumps(run.state, default=str)


# ── routing functions ────────────────────────────────────────────────────────
@pytest.mark.parametrize("state,expected", [
    ({"pending": {"name": "search_contract"}}, "review_tools"),
    ({"pending": {"name": "finish_review"}}, "ground"),
    ({"pending": None}, "ground"),
    ({"pending": {"name": "search_contract"}, "stop_reason": "llm_error: x"}, "ground"),
])
def test_route_after_planner(state, expected):
    assert NA.route_after_planner(state) == expected


def test_other_routes():
    assert NA.route_after_review_tools({"stop_reason": "step_limit"}) == "ground"
    assert NA.route_after_review_tools({}) == "planner"
    assert NA.route_after_ground({"findings": [{"id": "F1"}]}) == "human_review"
    assert NA.route_after_ground({"findings": []}) == "finalize"
    assert NA.route_after_human({"approved": []}) == "finalize"
    assert NA.route_after_human({"approved": [{"id": "F1"}]}) == "drafter"
    assert NA.route_after_drafter({"pending": {"name": "finish"}}) == "finalize"
    assert NA.route_after_drafter({"pending": {"name": "draft_email"}}) == "draft_tools"
    assert NA.route_after_draft_tools({"stop_reason": "token_budget"}) == "finalize"


def test_compact_shortens_old_tool_results():
    msgs = [{"role": "tool", "content": "x" * 1000, "tool_call_id": str(i)} for i in range(4)]
    out = NA._compact(msgs)
    assert [len(m["content"]) < 300 for m in out] == [True, True, False, False]
    assert msgs[0]["content"] == "x" * 1000                           # input untouched


def test_identical_repeat_calls_are_refused(env, mocker):
    use(mocker, ScriptedLLM(review=[("search_contract", {"query": "renewal"})] * 3))
    r = NA.run_to_completion(make_ctx())
    tools = [e for e in r["trace"] if e["kind"] == "tool"]
    assert tools[0]["ok"] and tools[1]["ok"]                          # one repeat may re-read a shortened result
    assert not tools[2]["ok"] and "already made this exact call twice" in tools[2]["summary"]


def test_review_limit_does_not_cut_drafting_short(env, mocker):
    llm = use(mocker, ScriptedLLM(
        review=[("record_finding", {"playbook_issue": "liability_cap", "quote": CAP, "severity": "high", "explanation": "x"}),
                ("record_finding", {"playbook_issue": "auto_renewal", "quote": RENEWAL, "severity": "medium", "explanation": "x"})],
        draft=[("draft_redline", {"clause": CAP, "issue": "liability_cap", "position": "standard"}),
               ("draft_redline", {"clause": RENEWAL, "issue": "auto_renewal", "position": "acceptable"}),
               ("draft_email", {"tone": "collaborative"})]))
    r = NA.run_to_completion(make_ctx(), limits=NA.Limits(max_review_steps=2))
    assert r["status"] == "completed (step_limit)"
    assert r["draft_steps"] == 4                                      # 3 tools + finish, all by the drafter
    assert not any(e["kind"] == "tool" and e["phase"] == "finalize" for e in r["trace"])


def test_review_step_limit_can_be_lowered_by_env(monkeypatch):
    monkeypatch.setenv("CLAUSEWISE_AGENT_REVIEW_STEPS", "4")
    assert NA.Limits().max_review_steps == 4
    monkeypatch.setenv("CLAUSEWISE_AGENT_REVIEW_STEPS", "x")
    assert NA.Limits().max_review_steps == 12
