import json

import pytest

from modules import agent_tools as T
from modules import llm_engine

CONTRACT = (
    "1. Term. This Agreement shall automatically renew for successive one-year terms unless either party "
    "gives ninety (90) days' written notice of non-renewal. "
    "2. Liability. IN NO EVENT SHALL SUPPLIER'S AGGREGATE LIABILITY EXCEED THE FEES PAID IN THE ONE (1) "
    "MONTH PRECEDING THE CLAIM. "
    "3. Assignment. Customer may not assign this Agreement without the prior written consent of Supplier. "
    "4. Purchases. Customer shall purchase not less than 10,000 units per calendar year."
)
CHUNKS = [s.strip() for s in CONTRACT.split(". 2.")]


@pytest.fixture
def ctx():
    return T.AgentContext(contract_name="test.pdf", chunk_texts=[CONTRACT[:230], CONTRACT[230:]],
                          full_text=CONTRACT, doc_type="commercial", side="buyer")


# ── playbooks & context ──────────────────────────────────────────────────────
def test_playbooks_load_and_sides_are_validated():
    books = T.list_playbooks()
    assert {"commercial", "credit_card", "employment"} <= set(books)
    assert set(books["commercial"]["sides"]) == {"buyer", "vendor"}
    with pytest.raises(ValueError):
        T.AgentContext("x", [], "", "commercial", "tenant")
    with pytest.raises(ValueError):
        T.load_playbook("not_a_type")


def test_issue_keys_are_side_specific(ctx):
    assert "liability_cap" in ctx.issue_keys and "minimum_commitment" in ctx.issue_keys
    assert "uncapped_liability" not in ctx.issue_keys          # vendor-only issue
    vendor = T.AgentContext("x", [], CONTRACT, "commercial", "vendor")
    assert "uncapped_liability" in vendor.issue_keys and "liability_cap" not in vendor.issue_keys


# ── search_contract ──────────────────────────────────────────────────────────
def test_search_contract_uses_hybrid_rag(ctx, mocker):
    rag = mocker.patch("modules.rag_pipeline.rag_retrieve_and_assemble",
                       return_value=("ctx", [{"text": "x" * 2000, "metadata": {"clause_type": "liability"}}]))
    out = T.search_contract(ctx, "liability cap")
    rag.assert_called_once_with(query="liability cap", top_k=3, filter_source_file="test.pdf")
    assert out["method"] == "hybrid"
    assert len(out["passages"][0]["text"]) == T.SEARCH_CHARS
    assert out["passages"][0]["clause_type"] == "liability"


def test_search_contract_falls_back_to_bm25_when_index_is_empty(ctx, mocker):
    mocker.patch("modules.rag_pipeline.rag_retrieve_and_assemble", return_value=("", []))
    out = T.search_contract(ctx, "purchase units per calendar year")
    assert out["method"] == "bm25"
    assert "10,000 units" in out["passages"][0]["text"]


def test_search_contract_rejects_empty_query(ctx):
    assert "error" in T.search_contract(ctx, "  ")


# ── get_key_terms ────────────────────────────────────────────────────────────
def test_get_key_terms_reuses_doc_types(ctx, mocker):
    ekt = mocker.patch("modules.doc_types.extract_key_terms", return_value=[
        {"label": "Liability cap", "value": "one month of fees", "assessment": "unfavorable", "quote": "AGGREGATE LIABILITY"}])
    out = T.get_key_terms(ctx, "bogus_type")
    ekt.assert_called_once_with(ctx.chunk_texts, "commercial")      # unknown type -> the context's type
    assert out["terms"][0] == {"term": "Liability cap", "value": "one month of fees",
                               "assessment": "unfavorable", "quote": "AGGREGATE LIABILITY"}


# ── compare_to_playbook ──────────────────────────────────────────────────────
def test_compare_to_playbook_by_issue_key_and_patterns(ctx):
    text = "IN NO EVENT SHALL SUPPLIER'S AGGREGATE LIABILITY EXCEED THE FEES PAID IN THE ONE (1) MONTH"
    out = T.compare_to_playbook(ctx, "liability_cap", text)
    assert [p["playbook_issue"] for p in out["positions"]] == ["liability_cap"]
    assert "liability_cap" in out["pattern_hits"]
    assert out["positions"][0]["red_flag"]


def test_compare_to_playbook_by_clause_type_and_unknown_type(ctx):
    out = T.compare_to_playbook(ctx, "termination", "shall automatically renew for successive one-year terms")
    keys = [p["playbook_issue"] for p in out["positions"]]
    assert "auto_renewal" in keys and "auto_renewal" in out["pattern_hits"]
    unknown = T.compare_to_playbook(ctx, "force majeure", "acts of God")
    assert unknown["positions"] == [] and "Valid issues" in unknown["note"]


# ── record_finding (grounding guardrail) ─────────────────────────────────────
def test_record_finding_accepts_verbatim_quote(ctx):
    out = T.record_finding(ctx, "auto_renewal", "shall automatically renew for successive one-year terms",
                           "medium", "90-day opt-out window is easy to miss")
    assert out == {"accepted": True, "id": "F1", "grounding": "verbatim", "findings_so_far": 1}
    assert ctx.findings[0]["label"] == "Automatic renewal with long notice"


def test_record_finding_rejects_invented_quote_and_unknown_issue(ctx):
    bad = T.record_finding(ctx, "liability_cap", "Supplier's liability is capped at $100 for all claims",
                           "high", "too low")
    assert bad["accepted"] is False and "not found" in bad["reason"]
    unknown = T.record_finding(ctx, "uncapped_liability", "AGGREGATE LIABILITY EXCEED THE FEES PAID", "high", "x")
    assert unknown["accepted"] is False and "liability_cap" in unknown["reason"]
    assert ctx.findings == []


def test_record_finding_rejects_duplicates_and_fixes_severity(ctx):
    q = "Customer may not assign this Agreement without the prior written consent of Supplier"
    assert T.record_finding(ctx, "anti_assignment", q, "URGENT", "x")["accepted"]
    assert ctx.findings[0]["severity"] == "medium"
    assert T.record_finding(ctx, "anti_assignment", q, "high", "x")["accepted"] is False


# ── drafting tools ───────────────────────────────────────────────────────────
def test_draft_redline_requires_contract_wording(ctx, mocker):
    llm = mocker.patch("modules.llm_engine.call_llm")
    out = T.draft_redline(ctx, "Liability is capped at one dollar", "liability_cap")
    assert "error" in out and not llm.called


def test_draft_redline_uses_playbook_position(ctx, mocker):
    llm = mocker.patch("modules.llm_engine.call_llm", return_value=json.dumps(
        {"revised_clause": "Supplier's aggregate liability shall not exceed the fees paid in the twelve (12) months preceding the claim.",
         "rationale": "Moves to the standard 12-month cap."}))
    clause = "IN NO EVENT SHALL SUPPLIER'S AGGREGATE LIABILITY EXCEED THE FEES PAID IN THE ONE (1) MONTH PRECEDING THE CLAIM"
    out = T.draft_redline(ctx, clause, "liability_cap", "standard")
    assert out["ok"] and "twelve (12) months" in out["revised_clause"]
    prompt = llm.call_args[0][0]
    assert ctx.playbook["issues"][0]["standard"] in prompt          # the playbook position is in the prompt
    # a second redline for the same issue replaces the first
    T.draft_redline(ctx, clause, "liability_cap", "acceptable")
    assert len(ctx.redlines) == 1


def test_draft_email_covers_approved_findings(ctx, mocker):
    T.record_finding(ctx, "auto_renewal", "shall automatically renew for successive one-year terms", "medium", "easy to miss")
    T.record_finding(ctx, "minimum_commitment", "Customer shall purchase not less than 10,000 units per calendar year", "high", "fixed volume")
    ctx.approved = [ctx.findings[1]]                                  # human approved only F2
    llm = mocker.patch("modules.llm_engine.call_llm", return_value='{"subject": "Contract points", "body": "Hi, about the minimum..."}')
    out = T.draft_email(ctx, "firm")
    assert out["ok"] and ctx.email["finding_ids"] == ["F2"] and ctx.email["tone"] == "firm"
    prompt = llm.call_args[0][0]
    assert "Minimum purchase commitment" in prompt and "Automatic renewal" not in prompt
    assert "test.pdf" not in prompt and "the Customer" in prompt and "the Supplier" in prompt


def test_draft_email_without_findings_is_an_error(ctx):
    assert "error" in T.draft_email(ctx)


# ── schemas & dispatch ───────────────────────────────────────────────────────
def test_schemas_constrain_issue_keys_to_our_side(ctx):
    review = {s["function"]["name"]: s for s in T.review_tool_schemas(ctx)}
    assert set(review) == set(T.REVIEW_TOOLS)
    assert review["record_finding"]["function"]["parameters"]["properties"]["playbook_issue"]["enum"] == ctx.issue_keys
    assert {s["function"]["name"] for s in T.draft_tool_schemas(ctx)} == set(T.DRAFT_TOOLS)


def test_run_tool_reports_errors_instead_of_raising(ctx):
    assert "Unknown tool" in T.run_tool(ctx, "delete_everything", {})["error"]
    assert "Its parameters are: query, k" in T.run_tool(ctx, "search_contract", {"q": "x"})["error"]


def test_run_tool_ignores_extra_arguments(ctx, mocker):
    mocker.patch("modules.rag_pipeline.rag_retrieve_and_assemble", return_value=("", []))
    out = T.run_tool(ctx, "search_contract", {"query": "renew", "doc_type": "commercial"})
    assert "error" not in out


# ── token meter ──────────────────────────────────────────────────────────────
def test_usage_meter_counts_calls_made_inside_tools(monkeypatch):
    from types import SimpleNamespace
    import groq

    class Fake:
        def __init__(self, api_key=None):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **k: SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120))))
    monkeypatch.setattr(groq, "Groq", Fake)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm_engine.call_llm("outside")                                   # not counted
    with llm_engine.usage_meter() as m:
        llm_engine.call_llm("a")
        llm_engine.call_llm("b")
    assert m == {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240, "calls": 2}


# ── hints that help the agent recover ────────────────────────────────────────
def test_search_marks_red_flags(ctx, mocker):
    mocker.patch("modules.rag_pipeline.rag_retrieve_and_assemble", return_value=("", []))
    out = T.search_contract(ctx, "automatically renew successive terms")
    assert "auto_renewal" in out["passages"][0]["red_flags"]


def test_rejected_quote_comes_back_with_real_sentences(ctx):
    out = T.record_finding(ctx, "minimum_commitment",
                           "Customer shall purchase a minimum of 50,000 units with a shortfall payment", "high", "x")
    assert out["accepted"] is False
    assert any("not less than 10,000 units" in s for s in out["closest_contract_sentences"])


def test_search_hints_at_unrecorded_red_flags(ctx, mocker):
    mocker.patch("modules.rag_pipeline.rag_retrieve_and_assemble", return_value=("", []))
    assert "auto_renewal" in T.search_contract(ctx, "automatically renew successive terms")["hint"]
    T.record_finding(ctx, "auto_renewal", "shall automatically renew for successive one-year terms", "medium", "x")
    assert "auto_renewal" not in T.search_contract(ctx, "automatically renew successive terms").get("hint", "")


def test_bm25_mode_never_touches_the_vector_index(mocker):
    rag = mocker.patch("modules.rag_pipeline.rag_retrieve_and_assemble")
    c = T.AgentContext("demo.pdf", [CONTRACT[:230], CONTRACT[230:]], CONTRACT, "commercial", "buyer", search_mode="bm25")
    out = T.search_contract(c, "automatically renew")
    assert out["method"] == "bm25" and out["passages"] and not rag.called


# ── party awareness ──────────────────────────────────────────────────────────
def test_party_names_come_from_the_contract(ctx):
    assert ctx.our_parties == ["Customer"] and ctx.their_parties == ["Supplier"]
    assert ctx.party_label("buyer") == "Customer" and ctx.other_side == "vendor"
    vendor = T.AgentContext("x", [], "Licensor grants. Licensee pays. Licensee may audit. Licensor warrants.",
                            "commercial", "vendor")
    assert vendor.our_parties == ["Licensor"] and vendor.their_parties == ["Licensee"]
    sparse = T.AgentContext("x", [], "No party names here.", "commercial", "buyer")
    assert "Customer" in sparse.our_parties and len(sparse.our_parties) > 1     # falls back to every alias


def test_single_side_playbook_still_knows_the_other_party():
    card = T.AgentContext("x", [], "We may change the terms. We will tell you. You must pay us.", "credit_card", "cardholder")
    assert card.other_side == "issuer" and "We" not in card.their_parties and card.party_label("issuer") == "Bank"


def test_record_finding_refuses_clauses_that_only_restrict_the_other_party(ctx):
    q = "IN NO EVENT SHALL SUPPLIER'S AGGREGATE LIABILITY EXCEED THE FEES PAID"
    out = T.record_finding(ctx, "liability_cap", q, "high", "x", who_is_restricted="other side")
    assert out["accepted"] is False and "Supplier" in out["reason"] and not ctx.findings
    ok = T.record_finding(ctx, "liability_cap", q, "high", "x", who_is_restricted="both")
    assert ok["accepted"] and ctx.findings[0]["who_is_restricted"] == "both"
    schema = next(s for s in T.review_tool_schemas(ctx) if s["function"]["name"] == "record_finding")
    assert "who_is_restricted" in schema["function"]["parameters"]["required"]
