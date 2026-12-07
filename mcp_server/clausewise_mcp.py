"""
ClauseWise MCP server: the Negotiation Agent's contract tools over the Model Context Protocol.

Any MCP client (Claude Desktop, Claude Code, an IDE, another agent) can open a contract and review it
for one side with the same tools and guardrails the LangGraph agent uses:
  - tools:     open_contract, search_contract, get_key_terms, compare_to_playbook, record_finding,
               list_findings, draft_redline, draft_email, list_playbooks
  - resources: clausewise://playbooks/{doc_type}   (the negotiation playbook as JSON)
  - prompts:   review_contract                     (the agent's review instructions for a contract)

The grounding guardrail still applies: record_finding rejects a quote that is not in the contract and
a clause that only restricts the other party. Search is keyword (BM25) over the contract's own chunks,
so no models load. draft_redline, draft_email and get_key_terms call Groq (GROQ_API_KEY in .env).

Run (stdio):  .venv/bin/python mcp_server/clausewise_mcp.py
"""
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Literal, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from modules import agent_tools as T

CONTRACT_SUFFIXES = {".pdf", ".docx", ".txt"}
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

mcp = MCPServer(
    name="clausewise",
    title="ClauseWise contract negotiation tools",
    instructions=(
        "Review a contract for one side of a negotiation. Start with open_contract (it returns the playbook "
        "issues for that side and the party names), search_contract for each issue, and record_finding only "
        "with quotes copied word for word from search results, for clauses that burden your side. Then "
        "draft_redline for each finding and draft_email. Use the review_contract prompt for full instructions."
    ),
    version="1.0.0",
)

# One contract per id for this server process (a stdio server serves one client)
_contracts: Dict[str, T.AgentContext] = {}


def _ctx(contract_id: str) -> T.AgentContext:
    ctx = _contracts.get(contract_id)
    if ctx is None:
        raise ToolError(f"Unknown contract_id '{contract_id}'. Call open_contract first"
                        + (f"; open ids: {', '.join(_contracts)}." if _contracts else "."))
    return ctx


def _check(out: Dict) -> Dict:
    """Agent tools report problems as {"error": ...}; surface those as MCP tool errors."""
    if isinstance(out, dict) and out.get("error"):
        raise ToolError(out["error"])
    return out


@mcp.tool(annotations=READ_ONLY)
def list_playbooks() -> Dict:
    """Contract types with a negotiation playbook, and the sides you can negotiate for."""
    return {dt: {"label": pb["label"], "sides": pb["sides"]} for dt, pb in T.list_playbooks().items()}


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False))
def open_contract(path: str, doc_type: str = "commercial", side: str = "buyer") -> Dict:
    """Load a contract file (PDF, DOCX or TXT) to review for one side. Returns a contract_id for the
    other tools, the party names this contract uses for each side, and the playbook issues to check."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    if p.suffix.lower() not in CONTRACT_SUFFIXES or not p.is_file():
        raise ToolError(f"Not a contract file: {path} (expected an existing .pdf, .docx or .txt).")
    books = T.list_playbooks()
    if doc_type not in books:
        raise ToolError(f"No playbook for '{doc_type}'. Use one of: {', '.join(books)}.")
    if p.suffix.lower() == ".txt":
        text = p.read_text(errors="ignore")
        chunks = [text[i:i + 2000] for i in range(0, len(text), 1800)] or [""]
    else:
        from evaluation.run_agent import load_contract
        _, chunks, text = load_contract(str(p), index=False)
    try:
        ctx = T.AgentContext(contract_name=p.name, chunk_texts=chunks, full_text=text, doc_type=doc_type,
                             side=side, search_mode="bm25")
    except ValueError as e:
        raise ToolError(str(e))
    contract_id = uuid.uuid4().hex[:8]
    _contracts[contract_id] = ctx
    return {
        "contract_id": contract_id, "file": p.name, "chunks": len(chunks), "characters": len(text),
        "playbook": ctx.playbook["label"], "side": ctx.playbook["sides"][side],
        "our_party": ctx.party_label(side), "our_names": ctx.our_parties,
        "other_party": ctx.party_label(ctx.other_side), "other_names": ctx.their_parties,
        "issues": [{"key": i["key"], "label": i["label"], "red_flag": i["red_flag"]}
                   for i in T.side_issues(ctx.playbook, side)],
    }


@mcp.tool(annotations=READ_ONLY)
def search_contract(contract_id: str, query: str, k: int = 3) -> Dict:
    """Keyword search over the contract. Each passage lists the playbook issues whose red-flag
    wording it contains, so you can see which clauses to look at."""
    return _check(T.search_contract(_ctx(contract_id), query, k))


@mcp.tool(annotations=READ_ONLY)
def get_key_terms(contract_id: str) -> Dict:
    """The key-terms checklist for the contract (term, value, assessment, quote). Uses the LLM."""
    return _check(T.get_key_terms(_ctx(contract_id)))


@mcp.tool(annotations=READ_ONLY)
def compare_to_playbook(contract_id: str, clause_type: str, text: str) -> Dict:
    """Compare a clause with the playbook for your side: the standard, acceptable and red-flag
    positions, and which red-flag patterns the text triggers. Rule-based, no LLM."""
    return _check(T.compare_to_playbook(_ctx(contract_id), clause_type, text))


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
def record_finding(contract_id: str, playbook_issue: str, quote: str, severity: Literal["high", "medium", "low"],
                   explanation: str, who_is_restricted: Literal["our side", "other side", "both"]) -> Dict:
    """Record one issue your side should push back on. Guardrails: the quote must be copied word for
    word from the contract, and a clause that only restricts the other party is refused (it protects
    you). A rejection explains why and, for a bad quote, returns the closest real sentences."""
    return T.record_finding(_ctx(contract_id), playbook_issue, quote, severity, explanation, who_is_restricted)


@mcp.tool(annotations=READ_ONLY)
def list_findings(contract_id: str) -> Dict:
    """Findings, redlines and the email recorded so far for this contract."""
    ctx = _ctx(contract_id)
    return {"findings": [{k: f[k] for k in ("id", "playbook_issue", "label", "severity", "quote", "explanation",
                                              "who_is_restricted")} | {"grounding": f["grounding"]["status"]}
                         for f in ctx.findings],
            "redlines": ctx.redlines, "email": ctx.email}


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True))
def draft_redline(contract_id: str, clause: str, issue: str,
                  position: Literal["standard", "acceptable"] = "standard") -> Dict:
    """Rewrite one clause (copied from the contract) toward the playbook position for your side. Uses the LLM."""
    return _check(T.draft_redline(_ctx(contract_id), clause, issue, position))


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True))
def draft_email(contract_id: str, tone: Literal["collaborative", "firm", "formal"] = "collaborative",
                findings: Optional[List[str]] = None) -> Dict:
    """Write the negotiation email to the other party from the recorded findings and redlines
    (all of them, or the finding ids given). Uses the LLM."""
    ctx = _ctx(contract_id)
    out = _check(T.draft_email(ctx, tone, findings))
    return {**out, "body": ctx.email["body"]}


@mcp.resource("clausewise://playbooks/{doc_type}", mime_type="application/json")
def playbook(doc_type: str) -> str:
    """The negotiation playbook for a contract type: issues, positions and red flags for each side."""
    import json
    try:
        return json.dumps(T.load_playbook(doc_type), indent=2)
    except ValueError as e:
        raise ToolError(str(e))


@mcp.prompt()
def review_contract(contract_id: str) -> str:
    """The Negotiation Agent's review instructions for an opened contract."""
    from modules.negotiation_agent import Limits, review_prompt
    system = review_prompt(_ctx(contract_id), Limits())[0]["content"]
    system = system.replace("Call finish_review when you have covered the main issues.",
                            "Stop when you have covered the main issues.")
    return (f"{system}\n\nUse contract_id \"{contract_id}\" in every tool call. After recording findings, "
            "call draft_redline for each one and then draft_email, and show me the results.")


if __name__ == "__main__":
    mcp.run()
