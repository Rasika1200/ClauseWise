"""
🤝 Negotiation Agent page (rendered from main_app.py).

Rendering this page makes no LLM calls and loads no models. The agent (LangGraph + Groq) runs only
inside the "Run" button handlers, and "Replay a recorded run" plays back a saved run with no calls.
"""

import json
import os
import time

import streamlit as st

DEMO_PDF = "data/demo_contracts/Supply-Agreement-CUAD.pdf"
DEMO_NAME = "Supply-Agreement-CUAD.pdf"
DEMO_REPLAY = "data/demo_contracts/agent_demo_run.json"
DEMO_CREDIT = ("ODM supply agreement between Organic Preparations Inc. (manufacturer) and Agape ATP International "
               "(customer), from the CUAD v1 dataset by The Atticus Project (CC BY 4.0).")

_SEV_COLOR = {"high": "#ef4444", "medium": "#f59e0b", "low": "#94a3b8"}
_STATUS = {
    "completed": ("success", "Run complete: findings reviewed, redlines and email drafted."),
    "no_findings": ("info", "The agent found no playbook issues it could back with an exact quote."),
    "all_rejected": ("info", "You rejected every finding, so nothing was drafted."),
    "error": ("error", "The run stopped because the LLM call failed."),
}


def _init_state():
    for k, v in {"agent_run": None, "agent_events": [], "agent_phase": "idle", "agent_result": None,
                 "agent_pending": None, "agent_is_replay": False, "agent_replay_meta": None}.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset():
    for k in ("agent_run", "agent_result", "agent_pending", "agent_replay_meta"):
        st.session_state[k] = None
    st.session_state.agent_events = []
    st.session_state.agent_phase = "idle"
    st.session_state.agent_is_replay = False


@st.cache_data(show_spinner=False)
def _playbooks():
    from modules.agent_tools import list_playbooks, load_playbook
    return {k: load_playbook(k) for k in list_playbooks()}


# ── trace formatting ─────────────────────────────────────────────────────────
def _short(args: dict, n: int = 90) -> str:
    if not args:
        return ""
    if "query" in args:
        return f"“{args['query'][:n]}”"
    if "playbook_issue" in args:
        return f"{args['playbook_issue']} · “{str(args.get('quote', ''))[:n - 30]}…”"
    if "issue" in args:
        return args["issue"]
    if "tone" in args:
        return f"tone: {args['tone']}"
    return json.dumps(args)[:n]


def _event_line(e: dict) -> str:
    k = e.get("kind")
    if k == "plan":
        return (f"🧠 **{e['phase']}** · decides → `{e['decision']}` {_short(e.get('args'))}"
                f"  <span style='color:#64748b'>({e['ms']:,} ms · {e['tokens']:,} tok)</span>")
    if k == "tool":
        mark = "✅" if e.get("ok") else "⛔"
        extra = f" · {e['tokens']:,} tok" if e.get("tokens") else ""
        return (f"&nbsp;&nbsp;&nbsp;{mark} `{e['name']}` → {e['summary']}"
                f"  <span style='color:#64748b'>({e['ms']:,} ms{extra})</span>")
    if k == "ground":
        return f"🔎 **grounding check** · {e['detail']}"
    if k == "review":
        return f"🧑‍⚖️ **your review** · {e['detail']}"
    if k == "limit":
        return f"⏱️ **limit reached** · {e['detail']}"
    if k == "error":
        return f"⚠️ **error** · {e['detail'][:200]}"
    if k == "done":
        return f"🏁 **done** · {e['status']} · {e['steps']} steps · {e['tokens']:,} tokens · {e['seconds']}s"
    return json.dumps(e)[:200]


def _stream_into(status_box, events_iter, replay_delay: float = 0.0):
    """Write streamed events into a st.status box; return the interrupt payload if the run paused."""
    pending = None
    for ev in events_iter:
        if ev["type"] == "interrupt":
            pending = ev["value"]
            status_box.markdown("⏸️ **Paused for your review**")
            continue
        st.session_state.agent_events.append(ev["event"])
        status_box.markdown(_event_line(ev["event"]), unsafe_allow_html=True)
        if replay_delay:
            time.sleep(replay_delay)
    return pending


# ── building the agent context ───────────────────────────────────────────────
def _demo_context(doc_type: str, side: str):
    from modules.agent_tools import AgentContext
    from modules.doc_processor import extract_text, process_contract
    chunks, _ = process_contract(DEMO_PDF, chunk_size=500, overlap=80, strategy="semantic")
    full_text = "\n".join(p["text"] for p in extract_text(DEMO_PDF))
    # Keyword search only: leaves the Q&A index of any loaded contract untouched and loads no models
    return AgentContext(DEMO_NAME, [c.text for c in chunks], full_text, doc_type, side, search_mode="bm25")


def _loaded_context(doc_type: str, side: str):
    from modules.agent_tools import AgentContext
    texts = [c.text for c in st.session_state.chunks]
    return AgentContext(st.session_state.contract_name, texts, "\n".join(texts), doc_type, side,
                        search_mode="hybrid" if st.session_state.get("indexed") else "bm25")


def _finish_live(run, pending):
    if pending is not None:
        st.session_state.agent_pending = pending
        st.session_state.agent_phase = "review"
    else:
        st.session_state.agent_result = run.result()
        st.session_state.agent_phase = "done"


# ── result rendering ─────────────────────────────────────────────────────────
def _render_finding(f: dict, decision: str = ""):
    sev = f.get("severity", "medium")
    g = (f.get("grounding") or {}).get("status", "")
    badge = (f"<span style='background:{_SEV_COLOR.get(sev, '#94a3b8')}22;color:{_SEV_COLOR.get(sev, '#94a3b8')};"
             f"padding:2px 8px;border-radius:8px;font-size:12px;font-weight:600'>{sev.upper()}</span>")
    dec = f" · <b>{decision}</b>" if decision else ""
    st.markdown(f"**{f['id']} · {f['label']}** {badge} <span style='color:#64748b;font-size:12px'>"
                f"quote {g.replace('_', '-')}{dec}</span>", unsafe_allow_html=True)
    st.markdown(f"> {f['quote']}")
    if f.get("explanation"):
        st.caption(f["explanation"])


def _render_trace(events, expanded=False):
    if not events:
        return
    steps = sum(1 for e in events if e.get("kind") == "plan")
    with st.expander(f"🧭 Agent trace · {steps} LLM decisions · {len(events)} events", expanded=expanded):
        for e in events:
            st.markdown(_event_line(e), unsafe_allow_html=True)


def _render_review_form(pending: dict, playbook: dict):
    from modules.agent_tools import SEVERITIES
    findings = pending.get("findings", [])
    st.markdown("### 🧑‍⚖️ Your review")
    st.caption("Every finding below quotes the contract word for word (checked against the full text). "
               "Approve, edit or reject each one; only approved findings are redlined. "
               "Your decisions are logged to the audit trail.")
    with st.form("agent_review_form"):
        for f in findings:
            with st.container(border=True):
                _render_finding(f)
                ask = next((i.get("ask") for i in playbook["issues"] if i["key"] == f["playbook_issue"]), "")
                if ask:
                    st.markdown(f"<span style='color:#60a5fa;font-size:13px'>Playbook ask: {ask}</span>",
                                unsafe_allow_html=True)
                c1, c2, c3 = st.columns([1.3, 1, 2])
                c1.radio("Decision", ["Approve", "Edit", "Reject"], horizontal=True, key=f"agent_dec_{f['id']}")
                c2.selectbox("Severity (if editing)", list(SEVERITIES),
                             index=list(SEVERITIES).index(f["severity"]), key=f"agent_sev_{f['id']}")
                c3.text_input("Explanation (if editing)", value=f["explanation"], key=f"agent_exp_{f['id']}")
        submitted = st.form_submit_button("✍️ Continue to drafting", type="primary", use_container_width=True)
    if pending.get("flagged"):
        with st.expander(f"⛔ {len(pending['flagged'])} findings dropped by the grounding check"):
            for f in pending["flagged"]:
                st.markdown(f"- **{f['playbook_issue']}** ({f['grounding']['status']}): “{f['quote'][:200]}”")
    if submitted:
        decisions = {}
        for f in findings:
            d = st.session_state[f"agent_dec_{f['id']}"].lower()
            decisions[f["id"]] = {"decision": d, "severity": st.session_state[f"agent_sev_{f['id']}"],
                                  "explanation": st.session_state[f"agent_exp_{f['id']}"]}
        run = st.session_state.agent_run
        if run is None:
            st.error("This run's state was lost (the app restarted). Start a new run.")
            return
        with st.status("Drafting redlines and the negotiation email…", expanded=True) as box:
            try:
                pending2 = _stream_into(box, run.resume(decisions))
                _finish_live(run, pending2)
                box.update(label="Drafting finished", state="complete")
            except Exception as e:
                box.update(label=f"Drafting failed: {e}", state="error")
                return
        st.rerun()


def _render_results(res: dict):
    kind, text = _STATUS.get(res["status"].split(" ")[0], ("info", res["status"]))
    if res["status"].startswith("completed (") and res["status"] != "completed":
        text = (f"Run complete. The review stopped at its {res['status'][11:-1].replace('_', ' ')}, "
                "so it covered fewer issues than it could have.")
    err = next((e["detail"] for e in res.get("trace", []) if e.get("kind") == "error"), "")
    if err and "rate" in err.lower():
        text += " Groq's free-tier rate limit was hit; try again in a minute, or use the recorded replay."
    getattr(st, kind)(text)

    # Two rows of short labels so no label or value is cut off in a narrow main column
    top = st.columns(3)
    top[0].metric("Approved", f"{len(res['approved'])} / {len(res['findings'])}",
                  help="Findings the reviewer approved, out of all grounded findings")
    top[1].metric("Tokens", f"{res['tokens']:,}")
    top[2].metric("Time", f"{res['seconds']:.0f}s", help="Time spent in agent steps (LLM and tool calls)")
    bottom = st.columns(3)
    bottom[0].metric("Review steps", res["review_steps"])
    bottom[1].metric("Draft steps", res["draft_steps"])

    decided = {d["id"]: d["decision"] for d in res.get("decisions", [])}
    if res["findings"]:
        st.markdown("#### Findings")
        approved = {f["id"]: f for f in res["approved"]}
        for f in res["findings"]:
            with st.container(border=True):
                _render_finding(approved.get(f["id"], f), decided.get(f["id"], ""))

    if res["redlines"]:
        st.markdown("#### ✍️ Redlines")
        for r in res["redlines"]:
            with st.container(border=True):
                st.markdown(f"**{r['label']}**")
                a, b = st.columns(2)
                a.markdown("<span style='color:#ef4444;font-size:12px;font-weight:600'>ORIGINAL</span>",
                           unsafe_allow_html=True)
                a.markdown(r["original"])
                b.markdown("<span style='color:#10b981;font-size:12px;font-weight:600'>PROPOSED</span>",
                           unsafe_allow_html=True)
                b.markdown(r["revised"])
                if r.get("rationale"):
                    st.caption(r["rationale"])

    if res.get("email"):
        st.markdown("#### 📧 Negotiation email")
        em = res["email"]
        st.text_input("Subject", value=em["subject"], key="agent_email_subject")
        st.text_area("Body", value=em["body"], height=280, key="agent_email_body")
        st.download_button("📥 Download email (.txt)", f"Subject: {em['subject']}\n\n{em['body']}",
                           file_name="negotiation_email.txt", mime="text/plain")

    _render_trace(res.get("trace", []))
    st.download_button("📥 Download full run (JSON)", json.dumps(res, indent=2, default=str),
                       file_name=f"agent_run_{res.get('run_id', 'replay')}.json", mime="application/json")


# ── page ─────────────────────────────────────────────────────────────────────
def render_negotiation_page(is_cloud_available):
    _init_state()
    st.title("🤝 Contract Negotiation Agent")
    st.caption("Pick a side. A LangGraph agent plans its own steps: it searches the contract, compares clauses "
               "with a negotiation playbook and records findings, each backed by an exact quote. It then pauses "
               "for your review and drafts redlines and a negotiation email for the findings you approve.")
    st.markdown("<div style='font-size:13px;color:#94a3b8'>planner ⇄ tools → grounding check → "
                "<b>your review</b> → drafter ⇄ tools → redlines + email</div>", unsafe_allow_html=True)

    books = _playbooks()
    has_loaded = bool(st.session_state.get("contract_name")) and bool(st.session_state.get("chunks"))
    sources = ["demo"] + (["loaded"] if has_loaded else [])
    c1, c2, c3 = st.columns([2, 1.3, 1.2])
    source = c1.radio("Contract", sources, horizontal=True, key="agent_source",
                      format_func=lambda s: "Demo: supply agreement (CUAD)" if s == "demo"
                      else f"Loaded: {st.session_state.contract_name[:32]}")
    if source == "demo":
        doc_type = "commercial"
        c2.selectbox("Playbook", [doc_type], format_func=lambda k: books[k]["label"], key="agent_dt_demo",
                     disabled=True)
    else:
        detected = st.session_state.get("doc_type") or "commercial"
        keys = list(books)
        doc_type = c2.selectbox("Playbook", keys, index=keys.index(detected) if detected in keys else 0,
                                format_func=lambda k: books[k]["label"], key="agent_dt")
        if detected and detected not in books:
            c2.caption(f"No playbook for this document type ({detected}) yet; pick the closest one.")
    pb = books[doc_type]
    side_keys = list(pb["sides"])
    side = c3.selectbox("Negotiate for", side_keys, format_func=lambda s: pb["sides"][s], key=f"agent_side_{doc_type}")
    if source == "demo":
        st.caption(f"📄 {DEMO_CREDIT}")
    st.caption(f"⚖️ {pb['disclaimer']}")

    live_ok = is_cloud_available()
    b1, b2, b3 = st.columns([2, 2, 1])
    run_label = "▶️ Run agent on demo contract" if source == "demo" else "▶️ Run agent on loaded contract"
    run_clicked = b1.button(run_label, type="primary", use_container_width=True, disabled=not live_ok,
                            help=None if live_ok else "Live runs need a GROQ_API_KEY.")
    replay_clicked = b2.button("⏯️ Replay a recorded run (no LLM calls)", use_container_width=True,
                               disabled=not os.path.exists(DEMO_REPLAY))
    if b3.button("↺ Reset", use_container_width=True):
        _reset()
        st.rerun()
    if not live_ok:
        st.info("Live runs need Groq (GROQ_API_KEY). You can still watch the recorded replay.")
    else:
        st.caption("A live run makes about 20 Groq calls (25–35K tokens, 1–3 minutes on the free tier). "
                   "The replay shows a real earlier run instantly.")

    if run_clicked:
        _reset()
        try:
            from modules.negotiation_agent import AgentRun
            with st.status("Agent reviewing the contract…", expanded=True) as box:
                box.markdown("📄 Reading the contract…")
                ctx = _demo_context(doc_type, side) if source == "demo" else _loaded_context(doc_type, side)
                run = AgentRun(ctx)
                st.session_state.agent_run = run
                pending = _stream_into(box, run.start())
                _finish_live(run, pending)
                box.update(label="Review finished: waiting for you" if pending else "Run finished",
                           state="complete")
            st.rerun()
        except Exception as e:
            st.error(f"Agent run failed: {e}")

    if replay_clicked:
        _reset()
        with open(DEMO_REPLAY) as fh:
            rec = json.load(fh)
        st.session_state.agent_is_replay = True
        st.session_state.agent_replay_meta = rec.get("recorded", {})
        with st.status("Replaying a recorded run…", expanded=True) as box:
            _stream_into(box, ({"type": "trace", "event": e} for e in rec["trace"]), replay_delay=0.12)
            box.update(label="Replay finished", state="complete")
        st.session_state.agent_events = []
        st.session_state.agent_result = rec
        st.session_state.agent_phase = "done"
        st.rerun()

    phase = st.session_state.agent_phase
    if phase == "review" and st.session_state.agent_pending:
        st.divider()
        _render_trace(st.session_state.agent_events, expanded=False)
        _render_review_form(st.session_state.agent_pending, pb if source != "demo" else books["commercial"])
    elif phase == "done" and st.session_state.agent_result:
        st.divider()
        if st.session_state.agent_is_replay:
            meta = st.session_state.agent_replay_meta or {}
            st.warning(f"⏯️ Recorded run from {meta.get('date', 'an earlier session')} "
                       f"(model {meta.get('model', 'openai/gpt-oss-20b')}, side: {meta.get('side_label', '')}). "
                       f"Replayed with no LLM calls. Human review: {meta.get('human_review', 'decisions shown below')}, "
                       "so it may include findings a reviewer would reject.")
        _render_results(st.session_state.agent_result)
