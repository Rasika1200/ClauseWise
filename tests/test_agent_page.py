"""UI tests for the Negotiation Agent page (Streamlit AppTest; no LLM, no LangGraph run)."""
import json
import os

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = f"""
import sys
sys.path.insert(0, {ROOT!r})
sys.path.insert(0, {os.path.join(ROOT, "app")!r})
import streamlit as st
from agent_page import render_negotiation_page

class FakeRun:
    def __init__(self):
        self.decisions = None
    def resume(self, decisions):
        self.decisions = decisions
        yield {{"type": "trace", "event": {{"kind": "done", "status": "completed", "steps": 1, "tokens": 0, "seconds": 0}}}}
    def result(self):
        return {{"status": "completed", "review_steps": 1, "draft_steps": 1, "tokens": 0, "seconds": 0.0,
                 "findings": [], "flagged": [], "decisions": [], "approved": [], "redlines": [], "email": None,
                 "trace": [], "run_id": "x"}}

if "agent_run" not in st.session_state or st.session_state.agent_run is None:
    st.session_state.agent_run = FakeRun()
render_negotiation_page(lambda: True)
"""

FINDING = {"id": "F1", "playbook_issue": "auto_renewal", "label": "Automatic renewal with long notice",
           "clause_type": "termination", "quote": "This agreement will be automatically renewed at the end of every term",
           "severity": "high", "explanation": "Long lock-in", "grounding": {"status": "verbatim", "coverage": 1.0}}


def _app():
    return AppTest.from_string(SCRIPT, default_timeout=30)


def test_page_renders_without_running_anything():
    at = _app().run()
    assert not at.exception
    assert any("Run agent on demo contract" in b.label for b in at.button)
    assert any("Replay a recorded run" in b.label for b in at.button)


def test_review_form_sends_edit_and_reject_decisions():
    at = _app()
    at.session_state["agent_phase"] = "review"
    at.session_state["agent_pending"] = {"findings": [FINDING, {**FINDING, "id": "F2", "playbook_issue": "liability_cap",
                                                                "label": "Cap on liability"}], "flagged": []}
    at.run()
    assert not at.exception
    at.radio(key="agent_dec_F1").set_value("Edit")
    at.selectbox(key="agent_sev_F1").set_value("medium")
    at.text_input(key="agent_exp_F1").set_value("Edited explanation")
    at.radio(key="agent_dec_F2").set_value("Reject")
    next(b for b in at.button if "Continue to drafting" in b.label).click()
    at.run()
    assert not at.exception
    sent = at.session_state["agent_run"].decisions
    assert sent["F1"] == {"decision": "edit", "severity": "medium", "explanation": "Edited explanation"}
    assert sent["F2"]["decision"] == "reject"
    assert at.session_state["agent_phase"] == "done"


def test_replay_renders_the_recorded_run():
    at = _app().run()
    next(b for b in at.button if "Replay a recorded run" in b.label).click()
    at.run(timeout=60)
    assert not at.exception
    rec = json.load(open(os.path.join(ROOT, "data/demo_contracts/agent_demo_run.json")))
    assert at.session_state["agent_is_replay"] is True
    assert any("Recorded run from" in w.value for w in at.warning)
    assert any("Redlines" in m.value for m in at.markdown)
    assert len(rec["redlines"]) >= 1
