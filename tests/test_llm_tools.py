from types import SimpleNamespace

import pytest

from modules import llm_engine


def _response(content="", tool_calls=None, usage=(120, 30)):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=sum(usage)),
    )


def _tool_call(name, arguments, id_="call_1"):
    return SimpleNamespace(id=id_, function=SimpleNamespace(name=name, arguments=arguments))


class FakeGroq:
    """Stands in for groq.Groq: replays a scripted list of responses/exceptions."""
    script = []
    calls = []

    def __init__(self, api_key=None):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        FakeGroq.calls.append(kwargs)
        item = FakeGroq.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def fake_groq(monkeypatch):
    import groq
    monkeypatch.setattr(groq, "Groq", FakeGroq)
    monkeypatch.setattr(llm_engine.time, "sleep", lambda s: None)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    FakeGroq.script, FakeGroq.calls = [], []
    return FakeGroq


def test_call_llm_tools_parses_one_tool_call(fake_groq):
    fake_groq.script = [_response(tool_calls=[_tool_call("search_contract", '{"query": "liability cap"}')])]
    out = llm_engine.call_llm_tools([{"role": "user", "content": "go"}], tools=[{"type": "function"}])

    assert out["tool_calls"] == [{"id": "call_1", "name": "search_contract",
                                  "arguments": {"query": "liability cap"},
                                  "raw_arguments": '{"query": "liability cap"}'}]
    assert out["usage"]["total_tokens"] == 150
    assert out["message"]["tool_calls"][0]["function"]["name"] == "search_contract"
    sent = fake_groq.calls[0]
    assert sent["parallel_tool_calls"] is False
    assert sent["reasoning_effort"] == "low"


def test_call_llm_tools_keeps_only_first_call_and_survives_bad_json(fake_groq):
    fake_groq.script = [_response(tool_calls=[_tool_call("a", "{not json", "c1"), _tool_call("b", "{}", "c2")])]
    out = llm_engine.call_llm_tools([], tools=[])
    assert [c["name"] for c in out["tool_calls"]] == ["a"]
    assert out["tool_calls"][0]["arguments"] == {}


def test_rate_limit_is_retried_with_the_shared_policy(fake_groq):
    fake_groq.script = [Exception("Error code: 429 rate limit. Please try again in 1.5s"),
                        _response(content="final answer")]
    out = llm_engine.call_llm_tools([], tools=[])
    assert out["content"] == "final answer"
    assert len(fake_groq.calls) == 2


def test_unsupported_parallel_flag_is_dropped(fake_groq):
    fake_groq.script = [Exception("property 'parallel_tool_calls' is unsupported"), _response(content="ok")]
    assert llm_engine.call_llm_tools([], tools=[])["content"] == "ok"
    assert "parallel_tool_calls" not in fake_groq.calls[1]


def test_call_llm_tools_raises_without_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        llm_engine.call_llm_tools([], tools=[])


def test_call_llm_still_uses_groq_with_retry(fake_groq):
    fake_groq.script = [Exception("429 tokens per minute"), _response(content='{"ok": true}')]
    assert llm_engine.call_llm("hi", json_mode=True) == '{"ok": true}'
    assert fake_groq.calls[1]["response_format"] == {"type": "json_object"}
    assert llm_engine.LAST_LLM_ERROR == ""


def test_malformed_tool_call_from_model_is_resampled(fake_groq):
    fake_groq.script = [Exception("Error code: 400 - {'error': {'message': 'Failed to parse tool call arguments as JSON', "
                                  "'code': 'tool_use_failed'}}"),
                        _response(tool_calls=[_tool_call("search_contract", '{"query": "x"}')])]
    out = llm_engine.call_llm_tools([], tools=[])
    assert out["tool_calls"][0]["name"] == "search_contract" and len(fake_groq.calls) == 2
    assert fake_groq.calls[1]["temperature"] >= 0.7                 # resampled, not a deterministic repeat


SEARCH_TOOL = [{"type": "function", "function": {"name": "search_contract", "parameters": {}}}]


def test_broken_tool_call_is_repaired_from_groq_error(fake_groq):
    # The exact output gpt-oss-20b produced that Groq rejected
    err = Exception("Error code: 400 - {'error': {'message': 'Failed to parse tool call arguments as JSON', "
                    "'type': 'invalid_request_error', 'code': 'tool_use_failed', 'failed_generation': "
                    "'{\"name\": \"search_contract\", \"arguments\": {\"query\":\"liability cap\",\"\"}\"}'}}")
    fake_groq.script = [err]
    with llm_engine.usage_meter() as used:
        out = llm_engine.call_llm_tools([{"role": "user", "content": "go"}], tools=SEARCH_TOOL)
    assert out["tool_calls"][0]["name"] == "search_contract"
    assert out["tool_calls"][0]["arguments"] == {"query": "liability cap"}
    assert len(fake_groq.calls) == 1 and used["calls"] == 1 and used["total_tokens"] > 0   # estimate counted


def test_unrepairable_tool_call_falls_back_to_resampling(fake_groq):
    err = Exception("Error code: 400 - {'error': {'code': 'tool_use_failed', "
                    "'failed_generation': '{\"name\": \"delete_everything\", \"arguments\": {}}'}}")
    fake_groq.script = [err, _response(tool_calls=[_tool_call("search_contract", '{"query": "x"}')])]
    out = llm_engine.call_llm_tools([], tools=SEARCH_TOOL)
    assert out["tool_calls"][0]["arguments"] == {"query": "x"} and len(fake_groq.calls) == 2
