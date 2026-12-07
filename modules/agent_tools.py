"""
Tools for the Contract Negotiation Agent.

Each tool reuses existing ClauseWise code (hybrid RAG, key-term extraction, the LLM engine)
and reads its contract, side and playbook from an AgentContext, so the LLM only supplies the
arguments that matter. Results are small JSON-able dicts to keep each agent step cheap on the
Groq free tier (8K tokens/minute).

Review phase:   search_contract, get_key_terms, compare_to_playbook, record_finding
Drafting phase: draft_redline, draft_email
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from modules.grounding import check_quote, norm

PLAYBOOK_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "playbooks")
SEVERITIES = ("high", "medium", "low")
SEARCH_CHARS = 500       # per retrieved passage returned to the LLM
MAX_TEXT_CHARS = 2000    # clause text accepted by compare_to_playbook


# ── Playbooks ────────────────────────────────────────────────────────────────
def list_playbooks() -> Dict[str, Dict]:
    """{doc_type: {"label", "sides"}} for every playbook on disk."""
    out = {}
    for name in sorted(os.listdir(PLAYBOOK_DIR)):
        if name.endswith(".json"):
            pb = load_playbook(name[:-5])
            out[pb["doc_type"]] = {"label": pb["label"], "sides": pb["sides"]}
    return out


def load_playbook(doc_type: str) -> Dict:
    path = os.path.join(PLAYBOOK_DIR, f"{doc_type}.json")
    if not os.path.exists(path):
        raise ValueError(f"No playbook for document type '{doc_type}'.")
    with open(path) as f:
        return json.load(f)


def side_issues(playbook: Dict, side: str) -> List[Dict]:
    return [i for i in playbook["issues"] if side in i["sides"]]


# ── Per-run state the tools share ────────────────────────────────────────────
@dataclass
class AgentContext:
    contract_name: str            # also the source_file the chunks were indexed under
    chunk_texts: List[str]
    full_text: str
    doc_type: str                 # playbook / doc_types key: commercial, credit_card, employment
    side: str
    playbook: Dict = field(default_factory=dict)
    findings: List[Dict] = field(default_factory=list)       # accepted by record_finding
    approved: List[Dict] = field(default_factory=list)       # after human review
    redlines: List[Dict] = field(default_factory=list)
    email: Optional[Dict] = None
    search_mode: str = "hybrid"   # "bm25": keyword search over chunk_texts only (no vector index or models)
    _text_norm: str = ""

    def __post_init__(self):
        if not self.playbook:
            self.playbook = load_playbook(self.doc_type)
        if self.side not in self.playbook["sides"]:
            raise ValueError(f"Side '{self.side}' is not in the {self.doc_type} playbook "
                             f"({', '.join(self.playbook['sides'])}).")
        self._text_norm = norm(self.full_text)

    @property
    def issue_keys(self) -> List[str]:
        return [i["key"] for i in side_issues(self.playbook, self.side)]

    def issue(self, key: str) -> Optional[Dict]:
        return next((i for i in side_issues(self.playbook, self.side) if i["key"] == key), None)

    @property
    def other_side(self) -> str:
        sides = list(self.playbook["sides"]) + list(self.playbook.get("party_names", {}))
        return next((s for s in sides if s != self.side), "")

    def party_names(self, side: str) -> List[str]:
        """Names this contract uses for a side (e.g. "Customer"), from the playbook's alias list.
        Only aliases that occur at least twice are kept; if none do, the whole list is returned."""
        aliases = self.playbook.get("party_names", {}).get(side, [])
        return self._names_in_text(side) or aliases

    def _names_in_text(self, side: str) -> List[str]:
        # Exact case, plus ALL CAPS (disclaimers often shout "SUPPLIER"), so "customer" as a plain word doesn't count
        return [a for a in self.playbook.get("party_names", {}).get(side, [])
                if len(re.findall(rf"\b(?:{re.escape(a)}|{re.escape(a.upper())})\b", self.full_text)) >= 2]

    def party_label(self, side: str) -> str:
        """Short display name for a side: its capitalised names in this contract, e.g. "Customer"."""
        caps = [n for n in self._names_in_text(side) if n[:1].isupper()]
        if not caps:
            caps = [n for n in self.playbook.get("party_names", {}).get(side, []) if n[:1].isupper()][:1]
        return " / ".join(caps[:2]) or self.playbook["sides"].get(side, side or "other party")

    @property
    def our_parties(self) -> List[str]:
        return self.party_names(self.side)

    @property
    def their_parties(self) -> List[str]:
        return self.party_names(self.other_side)


# ── Review tools ─────────────────────────────────────────────────────────────
def _bm25_fallback(ctx: AgentContext, query: str, k: int) -> List[Dict]:
    """Keyword search over the contract's own chunks (used if the vector index is empty)."""
    from rank_bm25 import BM25Okapi
    tok = lambda t: re.findall(r"\w+", t.lower())
    if not ctx.chunk_texts:
        return []
    bm25 = BM25Okapi([tok(c) or ["_"] for c in ctx.chunk_texts])
    q = tok(query)
    scores = bm25.get_scores(q)
    # BM25Okapi's IDF is <= 0 for terms in half or more of a small corpus, so rank by score
    # but keep any chunk that shares a query term.
    overlap = [len(set(q) & set(tok(c))) for c in ctx.chunk_texts]
    order = sorted(range(len(scores)), key=lambda i: (scores[i], overlap[i]), reverse=True)
    return [{"text": ctx.chunk_texts[i], "metadata": {}} for i in order if overlap[i] > 0][:k]


def search_contract(ctx: AgentContext, query: str, k: int = 3) -> Dict:
    """Hybrid RAG (dense + BM25, RRF, re-rank) over this contract, as used by the Q&A page."""
    query = (query or "").strip()
    if not query:
        return {"error": "query is empty"}
    try:
        k = min(max(int(k), 3), 5)        # the model sometimes asks for k=1, which hides relevant passages
    except (TypeError, ValueError):
        k = 3
    passages, method = [], "hybrid"
    if ctx.search_mode != "bm25":
        try:
            from modules.rag_pipeline import rag_retrieve_and_assemble
            _, chunks = rag_retrieve_and_assemble(query=query, top_k=k, filter_source_file=ctx.contract_name)
            passages = chunks[:k]
        except Exception as e:
            print(f"search_contract: hybrid retrieval failed ({e}); using BM25 over chunks.")
    if not passages:
        passages, method = _bm25_fallback(ctx, query, k), "bm25"
    out = {
        "query": query,
        "method": method,
        "passages": [{"n": i + 1,
                      "clause_type": (p.get("metadata") or {}).get("clause_type", ""),
                      "red_flags": _pattern_hits(ctx, p["text"]),
                      "text": p["text"][:SEARCH_CHARS]} for i, p in enumerate(passages)],
    }
    recorded = {f["playbook_issue"] for f in ctx.findings}
    flagged = sorted({k for p in out["passages"] for k in p["red_flags"]} - recorded)
    if flagged:
        out["hint"] = (f"These passages contain wording linked to: {', '.join(flagged)}. If one of them hurts the "
                       f"{ctx.playbook['sides'][ctx.side]}, call record_finding now with an exact sentence from it.")
    return out


def _pattern_hits(ctx: AgentContext, text: str) -> List[str]:
    """Playbook issues (for this side) whose red-flag patterns appear in the text."""
    return [i["key"] for i in side_issues(ctx.playbook, ctx.side)
            if any(re.search(p, text or "", re.I) for p in i["patterns"])]


def closest_sentences(ctx: AgentContext, quote: str, n: int = 2, max_chars: int = 300) -> List[str]:
    """The contract sentences that share the most words with a (rejected) quote, to copy from."""
    tok = lambda t: set(re.findall(r"[a-z0-9]{3,}", t.lower()))
    want = tok(quote)
    if not want:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.;:])\s+", re.sub(r"\s+", " ", ctx.full_text)) if len(s.split()) >= 5]
    ranked = sorted(sentences, key=lambda s: len(want & tok(s)), reverse=True)
    return [s[:max_chars] for s in ranked[:n] if want & tok(s)]


def get_key_terms(ctx: AgentContext, doc_type: Optional[str] = None) -> Dict:
    """The key-terms checklist (modules/doc_types.extract_key_terms) for this contract."""
    from modules.doc_types import DOC_TYPES, extract_key_terms
    dt = doc_type if doc_type in DOC_TYPES else ctx.doc_type
    if dt not in DOC_TYPES:
        dt = "commercial"
    rows = extract_key_terms(ctx.chunk_texts, dt)
    return {"doc_type": dt, "terms": [{"term": r["label"], "value": r["value"][:160],
                                       "assessment": r["assessment"], "quote": r.get("quote", "")[:200]}
                                      for r in rows]}


def _match_issues(ctx: AgentContext, clause_type: str) -> List[Dict]:
    want = norm((clause_type or "").replace("_", " "))
    issues = side_issues(ctx.playbook, ctx.side)
    exact = [i for i in issues if want and want in (norm(i["key"].replace("_", " ")), norm(i["label"]))]
    if exact:
        return exact
    by_type = [i for i in issues if want and (want in norm(i["clause_type"]) or norm(i["clause_type"]) in want)]
    return by_type


def compare_to_playbook(ctx: AgentContext, clause_type: str, text: str) -> Dict:
    """
    Compare clause text with the playbook for this side. Rule-based (no LLM): returns the
    playbook's positions for the matching issues and which red-flag patterns the text triggers.
    """
    text = (text or "")[:MAX_TEXT_CHARS]
    candidates = _match_issues(ctx, clause_type)
    hits = _pattern_hits(ctx, text)
    if not candidates:
        candidates = [i for i in side_issues(ctx.playbook, ctx.side) if i["key"] in hits]
    return {
        "side": ctx.playbook["sides"][ctx.side],
        "clause_type": clause_type,
        "pattern_hits": hits,
        "positions": [{"playbook_issue": i["key"], "label": i["label"], "standard": i["standard"],
                       "acceptable": i["acceptable"], "red_flag": i["red_flag"]} for i in candidates],
        "note": "" if candidates else
                f"No playbook issue for '{clause_type}' on this side. Valid issues: {', '.join(ctx.issue_keys)}",
    }


RESTRICTED = ("our side", "other side", "both")


def record_finding(ctx: AgentContext, playbook_issue: str, quote: str, severity: str, explanation: str,
                   who_is_restricted: str = "our side") -> Dict:
    """
    Record one finding. Guardrails: the clause must burden our side (a clause that only restricts
    the other party helps us), and the quote must appear in the contract (verbatim or
    near-verbatim); otherwise the finding is rejected and the agent is told why.
    """
    issue = ctx.issue(playbook_issue)
    if issue is None:
        return {"accepted": False, "reason": f"Unknown playbook_issue '{playbook_issue}'. "
                                             f"Use one of: {', '.join(ctx.issue_keys)}"}
    who = (who_is_restricted or "our side").strip().lower()
    if who not in RESTRICTED:
        who = "our side"
    if who == "other side":
        return {"accepted": False, "reason": f"This clause restricts the other party ({ctx.party_label(ctx.other_side)}), "
                                             f"which protects us ({ctx.party_label(ctx.side)}). Do not record it; move on."}
    severity = (severity or "").lower()
    if severity not in SEVERITIES:
        severity = "medium"
    grounding = check_quote(quote, ctx._text_norm)
    if grounding["status"] not in ("verbatim", "near_verbatim"):
        if grounding["status"] == "too_short":
            return {"accepted": False, "reason": "Quote is too short; copy at least one full sentence.",
                    "grounding": grounding}
        return {"accepted": False, "grounding": grounding,
                "reason": "Quote was not found in the contract. Do not quote from memory. If the contract has "
                          "this issue, copy exact words from one of these sentences; otherwise move on.",
                "closest_contract_sentences": closest_sentences(ctx, quote)}
    if any(f["playbook_issue"] == playbook_issue and norm(f["quote"]) == norm(quote) for f in ctx.findings):
        return {"accepted": False, "reason": "Duplicate finding (same issue and quote)."}
    finding = {"id": f"F{len(ctx.findings) + 1}", "playbook_issue": playbook_issue, "label": issue["label"],
               "clause_type": issue["clause_type"], "quote": quote.strip(), "severity": severity,
               "explanation": (explanation or "").strip()[:400], "grounding": grounding,
               "who_is_restricted": who}
    ctx.findings.append(finding)
    return {"accepted": True, "id": finding["id"], "grounding": grounding["status"],
            "findings_so_far": len(ctx.findings)}


# ── Drafting tools ───────────────────────────────────────────────────────────
def draft_redline(ctx: AgentContext, clause: str, issue: str, position: str = "standard") -> Dict:
    """Rewrite one contract clause toward the playbook position for this side."""
    from modules.llm_engine import _parse_json, call_llm
    pb_issue = ctx.issue(issue)
    if pb_issue is None:
        return {"error": f"Unknown issue '{issue}'. Use one of: {', '.join(ctx.issue_keys)}"}
    if check_quote(clause, ctx._text_norm)["status"] not in ("verbatim", "near_verbatim"):
        return {"error": "Redlines must start from the contract's own wording; pass the finding's quote as clause."}
    target = pb_issue.get(position) if position in ("standard", "acceptable") else position
    prompt = f"""You are drafting a contract redline for the {ctx.playbook['sides'][ctx.side]} (called
{ctx.party_label(ctx.side)} in this contract; the other party is {ctx.party_label(ctx.other_side)}).
Original clause (verbatim from the contract):
\"\"\"{clause[:1500]}\"\"\"

Issue: {pb_issue['label']}
Position to move toward: {target}
Suggested ask: {pb_issue['ask']}

Rewrite the clause so it reflects that position. Keep the original structure and defined terms;
change only what the position requires. Do not add facts, numbers or parties that are not in the
original or the position.
Respond ONLY with JSON: {{"revised_clause": "...", "rationale": "one sentence"}}"""
    try:
        data = _parse_json(call_llm(prompt, json_mode=True))
        revised = str(data.get("revised_clause", "")).strip()
        if not revised:
            raise ValueError("empty revised_clause")
    except Exception as e:
        return {"error": f"Redline drafting failed: {e}"}
    finding = next((f for f in ctx.approved or ctx.findings if f["playbook_issue"] == issue), None)
    redline = {"finding_id": finding["id"] if finding else None, "playbook_issue": issue,
               "label": pb_issue["label"], "original": clause.strip(), "revised": revised,
               "rationale": str(data.get("rationale", ""))[:300]}
    ctx.redlines = [r for r in ctx.redlines if r["playbook_issue"] != issue] + [redline]
    return {"ok": True, "playbook_issue": issue, "revised_clause": revised[:600],
            "redlines_so_far": len(ctx.redlines)}


def draft_email(ctx: AgentContext, tone: str = "collaborative", findings: Optional[List[str]] = None) -> Dict:
    """Write the negotiation email from the approved findings and drafted redlines."""
    from modules.llm_engine import _parse_json, call_llm
    pool = ctx.approved or ctx.findings
    chosen = [f for f in pool if not findings or f["id"] in findings or f["playbook_issue"] in findings]
    if not chosen:
        return {"error": "No approved findings to write about."}
    tone = tone if tone in ("collaborative", "firm", "formal") else "collaborative"
    redlines = {r["playbook_issue"]: r for r in ctx.redlines}
    points = "\n".join(
        f"- {f['label']} ({f['severity']}): {f['explanation']}\n  Contract text: \"{f['quote'][:300]}\""
        + (f"\n  Proposed wording: \"{redlines[f['playbook_issue']]['revised'][:400]}\"" if f["playbook_issue"] in redlines else "")
        for f in chosen)
    prompt = f"""Write a short negotiation email from the {ctx.party_label(ctx.side)} to the other party,
the {ctx.party_label(ctx.other_side)}, about their {ctx.playbook['label'].lower()}. Tone: {tone}.
Raise each point below, explain briefly why, and propose the change. Quote contract text only
from the points given. Refer to the contract as "the Agreement"; never mention file names.
Do not invent deadlines, amounts or names. Sign off as "[Your name]".

Points:
{points}

Respond ONLY with JSON: {{"subject": "...", "body": "..."}}"""
    try:
        data = _parse_json(call_llm(prompt, json_mode=True))
        body = str(data.get("body", "")).strip()
        if not body:
            raise ValueError("empty body")
    except Exception as e:
        return {"error": f"Email drafting failed: {e}"}
    ctx.email = {"subject": str(data.get("subject", "Contract points to discuss"))[:200], "body": body,
                 "tone": tone, "finding_ids": [f["id"] for f in chosen]}
    return {"ok": True, "subject": ctx.email["subject"], "words": len(body.split())}


# ── Schemas (OpenAI / Groq function-calling format) ──────────────────────────
def _fn(name: str, description: str, properties: Dict, required: List[str]) -> Dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


def review_tool_schemas(ctx: AgentContext) -> List[Dict]:
    return [
        _fn("search_contract", "Search this contract for passages about a topic. Returns up to 3 passages.",
            {"query": {"type": "string", "description": "What to look for, e.g. 'limitation of liability cap'"}},
            ["query"]),
        _fn("get_key_terms", "Get the key-terms checklist for this contract (value, favorable/standard/unfavorable, quote).",
            {"doc_type": {"type": "string", "enum": ["commercial", "credit_card", "employment", "nda", "lease", "loan"]}},
            []),
        _fn("compare_to_playbook", "Compare a clause with the negotiation playbook for our side. Returns the standard, "
            "acceptable and red-flag positions and which red-flag patterns the text triggers.",
            {"clause_type": {"type": "string", "description": "Playbook issue key or clause type, e.g. 'liability_cap' or 'termination'"},
             "text": {"type": "string", "description": "The clause text copied from the contract"}},
            ["clause_type", "text"]),
        _fn("record_finding", "Record one issue our side should push back on. The quote must be copied exactly "
            "from the contract or the finding is rejected.",
            {"playbook_issue": {"type": "string", "enum": ctx.issue_keys},
             "quote": {"type": "string", "description": "Exact contract text (one or two sentences)"},
             "severity": {"type": "string", "enum": list(SEVERITIES)},
             "explanation": {"type": "string", "description": "Why this matters for our side, one or two sentences"},
             "who_is_restricted": {"type": "string", "enum": list(RESTRICTED),
                                   "description": "Whose rights or money the clause limits"}},
            ["playbook_issue", "quote", "severity", "explanation", "who_is_restricted"]),
    ]


def draft_tool_schemas(ctx: AgentContext) -> List[Dict]:
    return [
        _fn("draft_redline", "Rewrite one approved finding's clause toward our playbook position.",
            {"clause": {"type": "string", "description": "The finding's quote (exact contract text)"},
             "issue": {"type": "string", "enum": ctx.issue_keys},
             "position": {"type": "string", "enum": ["standard", "acceptable"]}},
            ["clause", "issue"]),
        _fn("draft_email", "Write the negotiation email covering the approved findings and redlines.",
            {"tone": {"type": "string", "enum": ["collaborative", "firm", "formal"]},
             "findings": {"type": "array", "items": {"type": "string"}, "description": "Finding ids to include (default: all approved)"}},
            ["tone"]),
    ]


TOOLS: Dict[str, Callable] = {
    "search_contract": search_contract,
    "get_key_terms": get_key_terms,
    "compare_to_playbook": compare_to_playbook,
    "record_finding": record_finding,
    "draft_redline": draft_redline,
    "draft_email": draft_email,
}
REVIEW_TOOLS = ("search_contract", "get_key_terms", "compare_to_playbook", "record_finding")
DRAFT_TOOLS = ("draft_redline", "draft_email")


def run_tool(ctx: AgentContext, name: str, arguments: Dict) -> Dict:
    """Dispatch one tool call. Unknown tools and bad arguments come back as errors the agent can read."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool '{name}'."}
    import inspect
    params = [p for p in inspect.signature(fn).parameters if p != "ctx"]
    # Models sometimes add arguments a tool doesn't take (e.g. doc_type on search_contract): ignore them
    arguments = {k: v for k, v in (arguments or {}).items() if k in params}
    try:
        return fn(ctx, **arguments)
    except TypeError as e:
        return {"error": f"Bad arguments for {name}: {e}. Its parameters are: {', '.join(params)}."}
    except Exception as e:
        return {"error": f"{name} failed: {e}"}
