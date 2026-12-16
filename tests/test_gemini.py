"""Offline tests for the Gemini backend. A fake HTTP client stands in for the network."""
import pytest

from app.agent import run_agent
from app.db import connect, get_business
import httpx

from app.llm import GeminiLLM, LLMError, OfflineDemoLLM, make_llm
from app.seed import seed
from app.tools import TOOL_SCHEMAS, ShopTools


class FakeResponse:
    def __init__(self, status=200, data=None, text=""):
        self.status_code = status
        self._data = data or {}
        self.text = text

    def json(self):
        return self._data


class FakeHttp:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def post(self, url, json=None, headers=None):
        self.requests.append({"url": url, "json": json, "headers": headers})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def reply(*parts):
    return FakeResponse(data={"candidates": [{"content": {"role": "model", "parts": list(parts)}}]})


def make(responses, **kw):
    http = FakeHttp(responses)
    return GeminiLLM(model="test-model", api_key="fake-key", http=http, sleep=lambda s: None, **kw), http


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        GeminiLLM()


def test_text_reply_maps_to_end_turn():
    llm, http = make([reply({"text": "Hello"})])
    stop, blocks = llm.complete("sys", [{"role": "user", "content": "hi"}], TOOL_SCHEMAS)
    assert stop == "end_turn"
    assert blocks == [{"type": "text", "text": "Hello"}]
    req = http.requests[0]
    assert req["headers"]["x-goog-api-key"] == "fake-key"
    assert "key=" not in req["url"] and "test-model" in req["url"]  # key goes in a header, never the URL
    assert req["json"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert req["json"]["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]


def test_tool_schemas_converted_and_never_expose_business_id():
    llm, http = make([reply({"text": "ok"})])
    llm.complete("s", [{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    decls = http.requests[0]["json"]["tools"][0]["functionDeclarations"]
    by_name = {d["name"]: d for d in decls}
    assert set(by_name) == {"search_products", "calculate_price", "get_shop_info"}
    assert "parameters" not in by_name["get_shop_info"]  # empty parameter objects are omitted
    assert "business_id" not in str(decls)


def test_function_call_maps_to_tool_use_and_keeps_signature():
    llm, _ = make([reply({"functionCall": {"name": "search_products", "args": {"query": "rice"}},
                          "thoughtSignature": "sig123"})])
    stop, blocks = llm.complete("s", [{"role": "user", "content": "rice?"}], TOOL_SCHEMAS)
    assert stop == "tool_use"
    assert blocks[0]["name"] == "search_products" and blocks[0]["input"] == {"query": "rice"}
    assert blocks[0]["thought_signature"] == "sig123"


def test_thought_parts_are_dropped():
    llm, _ = make([reply({"text": "thinking...", "thought": True}, {"text": "Answer"})])
    _, blocks = llm.complete("s", [{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    assert blocks == [{"type": "text", "text": "Answer"}]


def test_history_is_converted_with_tool_names_and_signature():
    llm, http = make([reply({"text": "done"})])
    messages = [
        {"role": "user", "content": "rice?"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "gemini-1", "name": "search_products",
             "input": {"query": "rice"}, "thought_signature": "sig"}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "gemini-1", "content": '{"results": []}'}]},
    ]
    llm.complete("s", messages, TOOL_SCHEMAS)
    contents = http.requests[0]["json"]["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]
    assert contents[1]["parts"][0] == {
        "functionCall": {"name": "search_products", "args": {"query": "rice"}}, "thoughtSignature": "sig"}
    assert contents[2]["parts"][0]["functionResponse"] == {
        "name": "search_products", "response": {"result": {"results": []}}}


def test_retries_rate_limit_then_succeeds():
    sleeps = []
    http = FakeHttp([FakeResponse(429, text="slow down"), reply({"text": "ok"})])
    llm = GeminiLLM(api_key="k", http=http, sleep=sleeps.append)
    stop, blocks = llm.complete("s", [{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    assert blocks[0]["text"] == "ok" and len(sleeps) == 1 and len(http.requests) == 2


def test_gives_up_after_retries_and_error_hides_key():
    http = FakeHttp([FakeResponse(429, text="quota")] * 3)
    llm = GeminiLLM(api_key="secret-key", http=http, sleep=lambda s: None, retries=2)
    with pytest.raises(LLMError) as e:
        llm.complete("s", [{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    assert "429" in str(e.value) and "secret-key" not in str(e.value)


def test_empty_candidates_gives_fallback_through_agent():
    llm, _ = make([FakeResponse(data={"candidates": []})])
    conn = connect(":memory:")
    seed(conn)
    biz = get_business(conn, "sharma_general")
    result = run_agent(llm, ShopTools(conn, biz["id"]), biz["name"], biz["type"], "hello")
    assert "Sorry" in result.answer


def test_full_agent_loop_with_gemini_format():
    conn = connect(":memory:")
    seed(conn)
    biz = get_business(conn, "sharma_general")
    llm, http = make([
        reply({"functionCall": {"name": "get_shop_info", "args": {}}}),
        reply({"text": "We are open daily."}),
    ])
    result = run_agent(llm, ShopTools(conn, biz["id"]), biz["name"], biz["type"], "When do you open?")
    assert result.answer == "We are open daily."
    assert [t["tool"] for t in result.tool_calls] == ["get_shop_info"]
    assert len(http.requests) == 2


def test_make_llm_selects_backend(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    assert isinstance(make_llm("gemini"), GeminiLLM)
    assert isinstance(make_llm("offline"), OfflineDemoLLM)
    monkeypatch.setenv("SHOP_AGENT_LLM", "gemini")
    assert isinstance(make_llm(), GeminiLLM)
    with pytest.raises(ValueError):
        make_llm("nope")


def test_retries_connection_errors_with_growing_backoff():
    sleeps = []
    http = FakeHttp([httpx.ConnectError("[Errno 11001] getaddrinfo failed"),
                     httpx.ReadTimeout("timed out"), reply({"text": "ok"})])
    llm = GeminiLLM(api_key="k", http=http, sleep=sleeps.append)
    _, blocks = llm.complete("s", [{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    assert blocks[0]["text"] == "ok" and len(http.requests) == 3
    assert sleeps == [5, 10]  # waits grow between attempts


def test_connection_errors_that_never_clear_raise_llm_error():
    http = FakeHttp([httpx.ConnectError("getaddrinfo failed")] * 3)
    llm = GeminiLLM(api_key="secret-key", http=http, sleep=lambda s: None, retries=2)
    with pytest.raises(LLMError) as e:
        llm.complete("s", [{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    assert "network error" in str(e.value) and "3 attempts" in str(e.value) and "secret-key" not in str(e.value)


def test_bad_request_is_not_retried():
    http = FakeHttp([FakeResponse(400, text="bad request")])
    llm = GeminiLLM(api_key="k", http=http, sleep=lambda s: None)
    with pytest.raises(LLMError):
        llm.complete("s", [{"role": "user", "content": "x"}], TOOL_SCHEMAS)
    assert len(http.requests) == 1
