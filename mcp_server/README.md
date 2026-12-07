# ClauseWise MCP server

An [MCP](https://modelcontextprotocol.io) server that exposes the Negotiation Agent's contract tools, so any
MCP client (Claude Desktop, Claude Code, an IDE or another agent) can review a contract for one side of a
negotiation. The client's model does the reasoning; ClauseWise supplies the tools and the guardrails.

Built with the official MCP Python SDK (`mcp==2.3.0`, `MCPServer`), stdio transport.

## What it exposes

| Kind | Name | What it does |
|------|------|--------------|
| Tool | `list_playbooks` | Contract types with a playbook and the sides you can negotiate for |
| Tool | `open_contract` | Load a PDF/DOCX/TXT for one side; returns a `contract_id`, the party names the contract uses for each side, and the playbook issues to check |
| Tool | `search_contract` | Keyword (BM25) search; each passage lists the playbook red flags it contains |
| Tool | `compare_to_playbook` | Rule-based comparison of a clause with the playbook positions (no LLM) |
| Tool | `get_key_terms` | Key-terms checklist (uses Groq) |
| Tool | `record_finding` | Record an issue. **Guardrails:** the quote must be in the contract word for word, and a clause that only restricts the other party is refused |
| Tool | `list_findings` | Findings, redlines and email so far |
| Tool | `draft_redline` | Rewrite a clause toward the playbook position (uses Groq) |
| Tool | `draft_email` | Negotiation email from the findings and redlines (uses Groq) |
| Resource | `clausewise://playbooks/{doc_type}` | The playbook as JSON |
| Prompt | `review_contract` | The agent's review instructions for an opened contract |

Tools carry MCP annotations (read-only, open-world) and typed JSON schemas (enums for severity,
`who_is_restricted`, tone, redline position). Bad input comes back as MCP tool errors the model can read.

## Connect it

Claude Code:

```bash
claude mcp add clausewise -- /path/to/ClauseWise/.venv/bin/python /path/to/ClauseWise/mcp_server/clausewise_mcp.py
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "clausewise": {
      "command": "/path/to/ClauseWise/.venv/bin/python",
      "args": ["/path/to/ClauseWise/mcp_server/clausewise_mcp.py"]
    }
  }
}
```

Then ask, for example: *"Open data/demo_contracts/Supply-Agreement-CUAD.pdf for the buyer, review it with
the clausewise tools, and draft redlines and an email."* The drafting tools need `GROQ_API_KEY` in `.env`.

## Tests

`pytest tests/test_mcp_server.py` drives the server with an in-process MCP client: tool schemas, the
review flow with both guardrails, error handling, the playbook resource and the review prompt. No LLM calls.
