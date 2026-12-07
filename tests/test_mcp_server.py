"""MCP server tests: an in-process MCP client calls the ClauseWise tools (no LLM calls)."""
import asyncio
import json
import os
import sys

import pytest

pytest.importorskip("mcp")
from mcp import Client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mcp_server"))
import clausewise_mcp as S  # noqa: E402

CONTRACT = (
    "1. Term. This Agreement shall automatically renew for successive one-year terms unless either party "
    "gives ninety (90) days' written notice of non-renewal. "
    "2. Liability. IN NO EVENT SHALL SUPPLIER'S AGGREGATE LIABILITY EXCEED THE FEES PAID IN THE ONE (1) "
    "MONTH PRECEDING THE CLAIM. "
    "3. Assignment. Customer may not assign this Agreement without the prior written consent of Supplier. "
    "4. Exclusivity. Supplier shall sell the products exclusively to Customer and to no other buyer."
)


def _run(coro_fn):
    async def go():
        async with Client(S.mcp) as c:
            return await coro_fn(c)
    return asyncio.run(go())


def _data(result):
    assert not result.is_error, result.content[0].text
    return result.structured_content["result"]


@pytest.fixture
def contract(tmp_path):
    p = tmp_path / "supply.txt"
    p.write_text(CONTRACT)
    return str(p)


def test_server_lists_tools_with_typed_schemas():
    async def go(c):
        return (await c.list_tools()).tools
    tools = {t.name: t for t in _run(go)}
    assert {"open_contract", "search_contract", "record_finding", "draft_redline", "draft_email",
            "list_findings", "compare_to_playbook", "get_key_terms", "list_playbooks"} <= set(tools)
    props = tools["record_finding"].input_schema["properties"]
    assert props["who_is_restricted"]["enum"] == ["our side", "other side", "both"]
    assert props["severity"]["enum"] == ["high", "medium", "low"]
    assert tools["search_contract"].annotations.read_only_hint is True


def test_review_flow_with_guardrails(contract):
    async def go(c):
        opened = _data(await c.call_tool("open_contract", {"path": contract, "doc_type": "commercial", "side": "buyer"}))
        cid = opened["contract_id"]
        hits = _data(await c.call_tool("search_contract", {"contract_id": cid, "query": "automatically renew"}))
        args = {"contract_id": cid, "severity": "high", "explanation": "x"}
        made_up = _data(await c.call_tool("record_finding", {**args, "playbook_issue": "auto_renewal",
                        "quote": "This Agreement renews forever with no way to terminate it at all",
                        "who_is_restricted": "our side"}))
        theirs = _data(await c.call_tool("record_finding", {**args, "playbook_issue": "exclusivity",
                       "quote": "Supplier shall sell the products exclusively to Customer and to no other buyer.",
                       "who_is_restricted": "other side"}))
        ok = _data(await c.call_tool("record_finding", {**args, "playbook_issue": "auto_renewal",
                   "quote": "This Agreement shall automatically renew for successive one-year terms",
                   "who_is_restricted": "our side"}))
        listed = _data(await c.call_tool("list_findings", {"contract_id": cid}))
        return opened, hits, made_up, theirs, ok, listed
    opened, hits, made_up, theirs, ok, listed = _run(go)
    assert opened["our_party"] == "Customer" and opened["other_party"] == "Supplier"
    assert any(i["key"] == "auto_renewal" for i in opened["issues"])
    assert "automatically renew" in hits["passages"][0]["text"]
    assert made_up["accepted"] is False and made_up["closest_contract_sentences"]
    assert theirs["accepted"] is False and "protects us" in theirs["reason"]
    assert ok["accepted"] is True
    assert [f["playbook_issue"] for f in listed["findings"]] == ["auto_renewal"]


def test_bad_inputs_come_back_as_tool_errors(contract):
    async def go(c):
        return (await c.call_tool("search_contract", {"contract_id": "nope", "query": "x"}),
                await c.call_tool("open_contract", {"path": "/etc/passwd"}),
                await c.call_tool("open_contract", {"path": contract, "side": "tenant"}))
    unknown, not_contract, bad_side = _run(go)
    assert unknown.is_error and "open_contract first" in unknown.content[0].text
    assert not_contract.is_error and "Not a contract file" in not_contract.content[0].text
    assert bad_side.is_error and "tenant" in bad_side.content[0].text


def test_playbook_resource_and_review_prompt(contract):
    async def go(c):
        cid = _data(await c.call_tool("open_contract", {"path": contract}))["contract_id"]
        res = await c.read_resource("clausewise://playbooks/commercial")
        prompt = await c.get_prompt("review_contract", {"contract_id": cid})
        return res, prompt, cid
    res, prompt, cid = _run(go)
    assert "liability_cap" in {i["key"] for i in json.loads(res.contents[0].text)["issues"]}
    text = prompt.messages[0].content.text
    assert "You represent the Customer" in text and cid in text and "finish_review" not in text
