"""
Contract Negotiation Agent (LangGraph).

    START → planner ⇄ review_tools → ground → human_review (interrupt) → drafter ⇄ draft_tools → finalize → END

- planner: the LLM picks one tool per turn (search_contract, get_key_terms, compare_to_playbook,
  record_finding) or calls finish_review. record_finding refuses quotes that are not in the contract.
- ground: re-checks every finding's quote against the full contract text (modules/grounding.py);
  findings that fail are dropped and shown as "flagged".
- human_review: pauses the graph (langgraph interrupt). The UI resumes it with approve/edit/reject
  decisions per finding, which are logged to the SQLite audit trail (hitl_feedback).
- drafter: the LLM drafts redlines for the approved findings and a negotiation email.
- finalize: fills in any missing redline or email directly if budget allows, logs the run (agent_runs).

Limits: review steps, drafting steps, a token budget (counted with llm_engine.usage_meter, including
LLM calls made inside tools) and a time budget (time spent in nodes; the human pause doesn't count).
When a limit is hit the agent moves on with the findings it has and the run status says why.

The AgentContext (contract text, playbook, findings) travels in config["configurable"]["agent_ctx"],
so it is never copied into checkpoints; the graph state holds JSON-friendly copies for the UI.
"""

from __future__ import annotations

import json
import operator
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Dict, Iterator, List, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from modules import agent_tools as T
from modules.grounding import ground_findings
from modules.llm_engine import call_llm_tools, usage_meter


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Limits:
    # CLAUSEWISE_AGENT_REVIEW_STEPS lowers the review step limit (e.g. for cheap smoke tests)
    max_review_steps: int = field(default_factory=lambda: _env_int("CLAUSEWISE_AGENT_REVIEW_STEPS", 12))
    max_draft_steps: int = 6
    review_token_budget: int = 22_000
    total_token_budget: int = 32_000
    time_budget_s: float = 240.0


class AgentState(TypedDict, total=False):
    messages: Annotated[List[Dict], operator.add]
    draft_messages: Annotated[List[Dict], operator.add]
    trace: Annotated[List[Dict], operator.add]
    seen_calls: Annotated[List[str], operator.add]
    pending: Optional[Dict]
    review_steps: int
    draft_steps: int
    tokens: int
    seconds: float
    stop_reason: str
    review_stop: str
    status: str
    findings: List[Dict]
    flagged: List[Dict]
    decisions: List[Dict]
    approved: List[Dict]
    redlines: List[Dict]
    email: Optional[Dict]


FINISH_REVIEW = T._fn("finish_review", "Call this when you have checked the playbook issues that matter.",
                      {"summary": {"type": "string", "description": "One sentence on what you found"}}, [])
FINISH_DRAFT = T._fn("finish", "Call this when every approved finding has a redline and the email is written.",
                     {}, [])
KEEP_FULL_TOOL_RESULTS = 2      # older tool results are shortened before each LLM call
SHORT_TOOL_RESULT = 160


# ── helpers ──────────────────────────────────────────────────────────────────
def _ctx(config) -> T.AgentContext:
    return config["configurable"]["agent_ctx"]


def _limits(config) -> Limits:
    return config["configurable"].get("limits") or Limits()


def _emit(event: Dict) -> Dict:
    """Send a trace event to the live UI (stream_mode="custom") and return it for the state."""
    try:
        get_stream_writer()(event)
    except Exception:
        pass
    return event


def _compact(messages: List[Dict]) -> List[Dict]:
    """Shorten all but the last few tool results so the prompt stays small (8K TPM free tier)."""
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    old = set(tool_idx[:-KEEP_FULL_TOOL_RESULTS])
    out = []
    for i, m in enumerate(messages):
        if i in old and len(m.get("content", "")) > SHORT_TOOL_RESULT:
            m = {**m, "content": m["content"][:SHORT_TOOL_RESULT] + " …(shortened)"}
        out.append(m)
    return out


def _summarize(name: str, result: Dict) -> str:
    """One-line description of a tool result for the trace."""
    if "error" in result:
        return f"error: {result['error'][:160]}"
    if name == "search_contract":
        return f"{len(result.get('passages', []))} passages ({result.get('method')})"
    if name == "get_key_terms":
        flagged = [t["term"] for t in result.get("terms", []) if t.get("assessment") == "unfavorable"]
        return f"{len(result.get('terms', []))} terms; unfavourable: {', '.join(flagged) or 'none'}"
    if name == "compare_to_playbook":
        return f"positions: {', '.join(p['playbook_issue'] for p in result.get('positions', [])) or 'none'}; " \
               f"red-flag patterns: {', '.join(result.get('pattern_hits', [])) or 'none'}"
    if name == "record_finding":
        return (f"accepted {result['id']} ({result['grounding']})" if result.get("accepted")
                else f"rejected: {result.get('reason', '')[:140]}")
    if name == "draft_redline":
        return f"redline for {result.get('playbook_issue')}"
    if name == "draft_email":
        return f"email '{result.get('subject', '')[:60]}' ({result.get('words')} words)"
    return json.dumps(result)[:160]


def _limit_hit(state: AgentState, limits: Limits, phase: str) -> str:
    if phase == "review":
        if state.get("review_steps", 0) >= limits.max_review_steps:
            return "step_limit"
        if state.get("tokens", 0) >= limits.review_token_budget:
            return "token_budget"
    else:
        if state.get("draft_steps", 0) >= limits.max_draft_steps:
            return "step_limit"
        if state.get("tokens", 0) >= limits.total_token_budget:
            return "token_budget"
    if state.get("seconds", 0.0) >= limits.time_budget_s:
        return "time_limit"
    return ""


def _issue_lines(ctx: T.AgentContext) -> str:
    return "\n".join(f"- {i['key']}: {i['label']}. Red flag: {i['red_flag']}"
                     for i in T.side_issues(ctx.playbook, ctx.side))


def review_prompt(ctx: T.AgentContext, limits: Limits) -> List[Dict]:
    side = ctx.playbook["sides"][ctx.side]
    ours, theirs = ", ".join(ctx.our_parties), ", ".join(ctx.their_parties)
    system = f"""You review a {ctx.playbook['label']} for the {side}. Find terms that are bad for the {side} according to this playbook, with exact evidence.
You represent the {ctx.party_label(ctx.side)} (named in this contract as: {ours}). The other party is the {ctx.party_label(ctx.other_side)} (named as: {theirs}).
Before recording a finding, check whose rights the clause restricts: only record it if it burdens your side. A clause that limits the other party (e.g. exclusivity or a non-compete binding them) protects you, so skip it.

Playbook issues (key: label. Red flag):
{_issue_lines(ctx)}

How to work (one tool call per turn):
1. search_contract for an issue. Each passage lists "red_flags": playbook issues whose warning words it contains.
2. If a passage shows an issue that hurts the {side}, call record_finding right away. Use compare_to_playbook only when unsure.
3. Move to the next issue. Search each topic once; if nothing relevant comes back, the contract doesn't have it, so move on.
Rules:
- Never assume what the contract says. Quote only text you saw in a search result, copied word for word (one sentence or clause, at least 8 words). If a quote is rejected, copy from the sentences it returns or move on.
- Severity: high = matches the red flag, medium = worse than our standard, low = minor.
- You have at most {limits.max_review_steps} tool calls. Call finish_review when you have covered the main issues."""
    user = f"Review the contract for the {side} ({ctx.party_label(ctx.side)}) and record the findings."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def draft_prompt(ctx: T.AgentContext, approved: List[Dict]) -> List[Dict]:
    side = ctx.playbook["sides"][ctx.side]
    lines = []
    for f in approved:
        issue = ctx.issue(f["playbook_issue"]) or {}
        lines.append(f"{f['id']} [{f['playbook_issue']}] severity {f['severity']}\n"
                     f"  quote: \"{f['quote'][:400]}\"\n  why: {f['explanation'][:200]}\n  our ask: {issue.get('ask', '')}")
    system = f"""You draft negotiation changes for the {side}. A human approved the findings below.
1. Call draft_redline once for each finding (clause = the finding's quote exactly, issue = its key; position "standard" for high severity, "acceptable" otherwise).
2. Then call draft_email once.
3. Then call finish. One tool call per turn."""
    user = "Approved findings:\n" + "\n".join(lines)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _llm_turn(state: AgentState, config, phase: str) -> Dict:
    """One planner/drafter turn: ask the LLM for the next tool call."""
    ctx, limits = _ctx(config), _limits(config)
    key = "messages" if phase == "review" else "draft_messages"
    history = state.get(key) or []
    new = []
    if not history:
        new = review_prompt(ctx, limits) if phase == "review" else draft_prompt(ctx, state.get("approved", []))
    if phase == "review":
        tools = T.review_tool_schemas(ctx) + [FINISH_REVIEW]
        left = limits.max_review_steps - state.get("review_steps", 0)
        note = f"Tool calls left: {left}. Findings recorded: {len(ctx.findings)}."
    else:
        tools = T.draft_tool_schemas(ctx) + [FINISH_DRAFT]
        left = limits.max_draft_steps - state.get("draft_steps", 0)
        note = f"Tool calls left: {left}. Redlines so far: {len(ctx.redlines)}. Email written: {bool(ctx.email)}."
    convo = _compact(history + new) + [{"role": "user", "content": note}]

    t0 = time.time()
    with usage_meter() as used:
        try:
            res = call_llm_tools(convo, tools)
            err = ""
        except Exception as e:
            res, err = None, str(e)
    secs = time.time() - t0
    steps_key = "review_steps" if phase == "review" else "draft_steps"
    update: Dict[str, Any] = {
        steps_key: state.get(steps_key, 0) + 1,
        "tokens": state.get("tokens", 0) + used["total_tokens"],
        "seconds": state.get("seconds", 0.0) + secs,
    }
    if res is None:
        update.update(pending=None, stop_reason=f"llm_error: {err[:200]}",
                      trace=[_emit({"kind": "error", "phase": phase, "detail": err[:200], "ms": int(secs * 1000)})])
        return update
    call = res["tool_calls"][0] if res["tool_calls"] else None
    update[key] = new + [res["message"]]
    update["pending"] = call
    update["trace"] = [_emit({"kind": "plan", "phase": phase,
                              "decision": call["name"] if call else "(no tool call)",
                              "args": call["arguments"] if call else {},
                              "thought": (res.get("content") or "")[:240],
                              "salvaged": bool(res.get("salvaged")),
                              "tokens": used["total_tokens"], "ms": int(secs * 1000)})]
    return update


def _tool_turn(state: AgentState, config, phase: str) -> Dict:
    """Run the pending tool call and append its result to the conversation."""
    ctx, limits = _ctx(config), _limits(config)
    call = state["pending"]
    allowed = T.REVIEW_TOOLS if phase == "review" else T.DRAFT_TOOLS
    t0 = time.time()
    signature = call["name"] + json.dumps(call["arguments"], sort_keys=True)
    with usage_meter() as used:
        if call["name"] not in allowed:
            result = {"error": f"'{call['name']}' is not available now. Use one of: {', '.join(allowed)}."}
        elif state.get("seen_calls", []).count(signature) >= 2:
            result = {"error": "You already made this exact call twice. Try a different issue, record a "
                               "finding, or call finish."}
        else:
            result = T.run_tool(ctx, call["name"], call["arguments"])
            if signature in state.get("seen_calls", []) and isinstance(result, dict) and "error" not in result:
                # Older results are shortened in the prompt, so one repeat is allowed to re-read them
                result["note"] = "Same call as before. Record a finding from this result now, or move on."
    secs = time.time() - t0
    key = "messages" if phase == "review" else "draft_messages"
    update: Dict[str, Any] = {
        key: [{"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, default=str)}],
        "pending": None,
        "seen_calls": [signature],
        "tokens": state.get("tokens", 0) + used["total_tokens"],
        "seconds": state.get("seconds", 0.0) + secs,
        "trace": [_emit({"kind": "tool", "phase": phase, "name": call["name"], "args": call["arguments"],
                         "summary": _summarize(call["name"], result), "ok": "error" not in result
                         and result.get("accepted", True) is not False,
                         "tokens": used["total_tokens"], "ms": int(secs * 1000)})],
    }
    if call["name"] == "record_finding" and isinstance(result, dict):
        g = result.get("grounding")
        update["trace"][0]["grounding"] = g if isinstance(g, str) else (g or {}).get("status", "")
        update["trace"][0]["accepted"] = bool(result.get("accepted"))
    if phase == "review":
        update["findings"] = [dict(f) for f in ctx.findings]
    else:
        update["redlines"] = [dict(r) for r in ctx.redlines]
        update["email"] = dict(ctx.email) if ctx.email else None
    hit = _limit_hit({**state, **update}, limits, phase)
    if hit:
        update["stop_reason"] = hit
        update["trace"].append(_emit({"kind": "limit", "phase": phase, "detail": hit}))
    return update


# ── nodes ────────────────────────────────────────────────────────────────────
def planner(state: AgentState, config) -> Dict:
    return _llm_turn(state, config, "review")


def review_tools(state: AgentState, config) -> Dict:
    return _tool_turn(state, config, "review")


def ground(state: AgentState, config) -> Dict:
    ctx = _ctx(config)
    kept, dropped = ground_findings(ctx.findings, ctx.full_text)
    ctx.findings = kept
    return {"findings": kept, "flagged": dropped,
            "trace": [_emit({"kind": "ground", "kept": len(kept), "dropped": len(dropped),
                             "detail": f"{len(kept)} findings have verified quotes; {len(dropped)} dropped"})]}


def _log_decision(ctx: T.AgentContext, f: Dict, decision: str, edited: str):
    try:
        from modules.db_manager import save_hitl_decision
        save_hitl_decision(ctx.contract_name, f"agent:{f['playbook_issue']}", f["severity"], decision,
                           f["quote"], edited)
    except Exception as e:
        print(f"negotiation_agent: could not log decision ({e})")


def human_review(state: AgentState, config) -> Dict:
    """
    Pause for the human. Resume with {"F1": {"decision": "approve"}, "F2": {"decision": "edit",
    "severity": "high", "explanation": "..."}, "F3": {"decision": "reject"}} or "approve_all".
    Nothing before interrupt() has side effects, because the node re-runs from the top on resume.
    """
    ctx = _ctx(config)
    findings = state.get("findings", [])
    answer = interrupt({"findings": findings, "flagged": state.get("flagged", [])})
    if answer == "approve_all":
        answer = {f["id"]: {"decision": "approve"} for f in findings}
    answer = answer or {}
    approved, decisions = [], []
    for f in findings:
        d = answer.get(f["id"], {"decision": "reject"})
        decision = d.get("decision", "reject")
        if decision not in ("approve", "edit", "reject"):
            decision = "reject"
        edited = ""
        if decision == "edit":
            f = {**f, "severity": d.get("severity") if d.get("severity") in T.SEVERITIES else f["severity"],
                 "explanation": (d.get("explanation") or f["explanation"])[:400], "edited": True}
            edited = json.dumps({"severity": f["severity"], "explanation": f["explanation"]})
        if decision in ("approve", "edit"):
            approved.append(f)
        decisions.append({"id": f["id"], "decision": decision})
        _log_decision(ctx, f, decision, edited)
    ctx.approved = approved
    counts = {k: sum(1 for d in decisions if d["decision"] == k) for k in ("approve", "edit", "reject")}
    return {"approved": approved, "decisions": decisions,
            "review_stop": state.get("stop_reason", ""), "stop_reason": "",
            "trace": [_emit({"kind": "review", "detail": f"human: {counts['approve']} approved, "
                             f"{counts['edit']} edited, {counts['reject']} rejected"})]}


def drafter(state: AgentState, config) -> Dict:
    return _llm_turn(state, config, "draft")


def draft_tools(state: AgentState, config) -> Dict:
    return _tool_turn(state, config, "draft")


def finalize(state: AgentState, config) -> Dict:
    """Fill gaps the drafter left (if budget allows), set the final status and log the run."""
    ctx, limits = _ctx(config), _limits(config)
    trace: List[Dict] = []
    tokens, seconds = state.get("tokens", 0), state.get("seconds", 0.0)
    approved = state.get("approved", [])
    if approved:
        todo = [f for f in approved if f["playbook_issue"] not in {r["playbook_issue"] for r in ctx.redlines}]
        jobs = [("draft_redline", {"clause": f["quote"], "issue": f["playbook_issue"],
                                   "position": "standard" if f["severity"] == "high" else "acceptable"}) for f in todo]
        if not ctx.email:
            jobs.append(("draft_email", {"tone": "collaborative"}))
        for name, args in jobs:
            if tokens >= limits.total_token_budget or seconds >= limits.time_budget_s:
                trace.append(_emit({"kind": "limit", "phase": "finalize", "detail": "budget left no room to finish drafting"}))
                break
            t0 = time.time()
            with usage_meter() as used:
                result = T.run_tool(ctx, name, args)
            secs = time.time() - t0
            tokens += used["total_tokens"]
            seconds += secs
            trace.append(_emit({"kind": "tool", "phase": "finalize", "name": name, "args": args,
                                "summary": _summarize(name, result), "ok": "error" not in result,
                                "tokens": used["total_tokens"], "ms": int(secs * 1000)}))

    stop = state.get("stop_reason", "") or state.get("review_stop", "")
    if stop.startswith("llm_error") and not state.get("findings"):
        status = "error"
    elif not state.get("findings"):
        status = "no_findings"
    elif not approved:
        status = "all_rejected"
    elif stop in ("step_limit", "token_budget", "time_limit"):
        status = f"completed ({stop})"
    else:
        status = "completed"
    steps = state.get("review_steps", 0) + state.get("draft_steps", 0)
    trace.append(_emit({"kind": "done", "status": status, "steps": steps, "tokens": tokens,
                        "seconds": round(seconds, 1)}))
    try:
        from modules.db_manager import save_agent_run
        save_agent_run(config["configurable"].get("thread_id", ""), ctx.contract_name, ctx.doc_type, ctx.side,
                       status, steps, tokens, seconds, len(state.get("findings", [])), len(approved),
                       len(ctx.redlines), state.get("trace", []) + trace)
    except Exception as e:
        print(f"negotiation_agent: could not log run ({e})")
    return {"status": status, "tokens": tokens, "seconds": seconds, "trace": trace,
            "redlines": [dict(r) for r in ctx.redlines], "email": dict(ctx.email) if ctx.email else None}


# ── routing ──────────────────────────────────────────────────────────────────
def route_after_planner(state: AgentState) -> str:
    call = state.get("pending")
    if state.get("stop_reason") or not call or call["name"] == "finish_review":
        return "ground"
    return "review_tools"


def route_after_review_tools(state: AgentState) -> str:
    return "ground" if state.get("stop_reason") else "planner"


def route_after_ground(state: AgentState) -> str:
    return "human_review" if state.get("findings") else "finalize"


def route_after_human(state: AgentState) -> str:
    return "drafter" if state.get("approved") else "finalize"


def route_after_drafter(state: AgentState) -> str:
    call = state.get("pending")
    if state.get("stop_reason", "").startswith("llm_error") or not call or call["name"] == "finish":
        return "finalize"
    return "draft_tools"


def route_after_draft_tools(state: AgentState) -> str:
    return "finalize" if state.get("stop_reason") else "drafter"


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    for name, fn in [("planner", planner), ("review_tools", review_tools), ("ground", ground),
                     ("human_review", human_review), ("drafter", drafter), ("draft_tools", draft_tools),
                     ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_planner, ["review_tools", "ground"])
    g.add_conditional_edges("review_tools", route_after_review_tools, ["planner", "ground"])
    g.add_conditional_edges("ground", route_after_ground, ["human_review", "finalize"])
    g.add_conditional_edges("human_review", route_after_human, ["drafter", "finalize"])
    g.add_conditional_edges("drafter", route_after_drafter, ["draft_tools", "finalize"])
    g.add_conditional_edges("draft_tools", route_after_draft_tools, ["drafter", "finalize"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# ── running ──────────────────────────────────────────────────────────────────
class AgentRun:
    """One agent run: holds the compiled graph, its checkpointer, the context and the thread id."""

    def __init__(self, ctx: T.AgentContext, limits: Optional[Limits] = None):
        self.ctx = ctx
        self.limits = limits or Limits()
        self.thread_id = uuid.uuid4().hex[:12]
        self.graph = build_graph()
        self.config = {"configurable": {"thread_id": self.thread_id, "agent_ctx": ctx, "limits": self.limits},
                       "recursion_limit": 2 * (self.limits.max_review_steps + self.limits.max_draft_steps) + 20}

    def _stream(self, payload) -> Iterator[Dict]:
        for chunk in self.graph.stream(payload, self.config, stream_mode=["updates", "custom"], version="v2"):
            if chunk["type"] == "custom":
                yield {"type": "trace", "event": chunk["data"]}
            elif chunk["type"] == "updates" and "__interrupt__" in chunk["data"]:
                yield {"type": "interrupt", "value": chunk["data"]["__interrupt__"][0].value}

    def start(self) -> Iterator[Dict]:
        """Run until the human-review pause (or the end). Yields trace events as they happen."""
        yield from self._stream({"review_steps": 0, "draft_steps": 0, "tokens": 0, "seconds": 0.0})

    def resume(self, decisions) -> Iterator[Dict]:
        """Continue after human review with per-finding decisions (or "approve_all")."""
        yield from self._stream(Command(resume=decisions))

    @property
    def state(self) -> Dict:
        return self.graph.get_state(self.config).values

    @property
    def waiting_for_human(self) -> bool:
        return bool(self.graph.get_state(self.config).interrupts)

    def result(self) -> Dict:
        s = self.state
        return {"run_id": self.thread_id, "contract": self.ctx.contract_name, "doc_type": self.ctx.doc_type,
                "side": self.ctx.side, "status": s.get("status", "running"),
                "review_steps": s.get("review_steps", 0), "draft_steps": s.get("draft_steps", 0),
                "tokens": s.get("tokens", 0), "seconds": round(s.get("seconds", 0.0), 2),
                "findings": s.get("findings", []), "flagged": s.get("flagged", []),
                "decisions": s.get("decisions", []), "approved": s.get("approved", []),
                "redlines": s.get("redlines", []), "email": s.get("email"), "trace": s.get("trace", []),
                "limits": asdict(self.limits)}


def run_to_completion(ctx: T.AgentContext, decisions="approve_all", limits: Optional[Limits] = None,
                      on_event=None) -> Dict:
    """Run the whole graph without a UI (CLI and evaluation). The human step uses `decisions`."""
    run = AgentRun(ctx, limits)
    for ev in run.start():
        if on_event:
            on_event(ev)
    if run.waiting_for_human:
        for ev in run.resume(decisions):
            if on_event:
                on_event(ev)
    return run.result()
