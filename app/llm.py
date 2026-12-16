"""LLM backends.

All backends have the same method:
    complete(system, messages, tools) -> (stop_reason, blocks)
where blocks is a list of {"type": "text", ...} or {"type": "tool_use", ...} dicts
in the same shape the Anthropic Messages API uses.
"""
import json
import os
import re
import time

from .config import GEMINI_MODEL, MODEL


class LLMError(RuntimeError):
    """The model API could not be reached or refused the request (network, timeout, rate limit, HTTP error).

    This is not a wrong answer from the agent. The eval harness counts it separately.
    """


class AnthropicLLM:
    """Real model. Needs ANTHROPIC_API_KEY in the environment (or a .env file)."""

    def __init__(self, model: str = MODEL, max_tokens: int = 700):
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system, messages, tools):
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )
        blocks = []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        return resp.stop_reason, blocks


class GeminiLLM:
    """Google Gemini (free tier available). Needs GEMINI_API_KEY. Model name from GEMINI_MODEL.

    Talks to the REST API with httpx, so no extra package is needed. It converts our
    Anthropic-style messages and tool schemas to Gemini's format and back.
    """

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str = GEMINI_MODEL, max_tokens: int = 2048, api_key: str | None = None,
                 http=None, sleep=time.sleep, retries: int = 6):
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        import httpx

        self.http = http or httpx.Client(timeout=60)
        self.key = key
        self.model = model
        self.max_tokens = max_tokens
        self.sleep = sleep
        self.retries = retries

    @staticmethod
    def _tools(tools):
        decls = []
        for t in tools:
            d = {"name": t["name"], "description": t["description"]}
            if t["input_schema"].get("properties"):  # Gemini rejects an empty parameter object
                d["parameters"] = t["input_schema"]
            decls.append(d)
        return [{"functionDeclarations": decls}]

    @staticmethod
    def _contents(messages):
        names = {}  # tool_use id -> tool name, needed to label results
        out = []
        for m in messages:
            role = "user" if m["role"] == "user" else "model"
            if isinstance(m["content"], str):
                out.append({"role": role, "parts": [{"text": m["content"]}]})
                continue
            parts = []
            for b in m["content"]:
                if b["type"] == "text":
                    parts.append({"text": b["text"]})
                elif b["type"] == "tool_use":
                    names[b["id"]] = b["name"]
                    part = {"functionCall": {"name": b["name"], "args": b["input"]}}
                    if b.get("thought_signature"):
                        part["thoughtSignature"] = b["thought_signature"]
                    parts.append(part)
                elif b["type"] == "tool_result":
                    parts.append({"functionResponse": {
                        "name": names.get(b["tool_use_id"], "unknown"),
                        "response": {"result": json.loads(b["content"])},
                    }})
            out.append({"role": role, "parts": parts})
        return out

    def _post(self, body):
        import httpx

        last = "no attempt made"
        for attempt in range(self.retries + 1):
            try:
                resp = self.http.post(self.URL.format(model=self.model), json=body,
                                      headers={"x-goog-api-key": self.key})
            except httpx.TransportError as exc:  # DNS failure, refused connection, timeout, dropped link
                last = f"network error: {type(exc).__name__}: {str(exc)[:150]}"
            else:
                if resp.status_code == 200:
                    return resp.json()
                last = f"Gemini API error {resp.status_code}: {resp.text[:300]}"
                if resp.status_code not in (429, 500, 503):
                    raise LLMError(last)  # a bad request will not get better by retrying
            if attempt < self.retries:
                self.sleep(min(2 ** attempt * 5, 60))  # backoff: 5, 10, 20, 40, 60, 60 seconds
        raise LLMError(f"{last} (gave up after {self.retries + 1} attempts)")

    def complete(self, system, messages, tools):
        data = self._post({
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": self._contents(messages),
            "tools": self._tools(tools),
            "generationConfig": {"maxOutputTokens": self.max_tokens},
        })
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        blocks, n = [], 0
        for p in parts:
            if p.get("thought"):
                continue
            if "functionCall" in p:
                n += 1
                fc = p["functionCall"]
                block = {"type": "tool_use", "id": f"gemini-{n}", "name": fc["name"],
                         "input": dict(fc.get("args") or {})}
                if p.get("thoughtSignature"):
                    block["thought_signature"] = p["thoughtSignature"]
                blocks.append(block)
            elif p.get("text"):
                blocks.append({"type": "text", "text": p["text"]})
        has_tool = any(b["type"] == "tool_use" for b in blocks)
        return ("tool_use" if has_tool else "end_turn"), blocks


def make_llm(name: str | None = None):
    """Pick a backend by name (default: SHOP_AGENT_LLM, then anthropic)."""
    name = (name or os.getenv("SHOP_AGENT_LLM", "anthropic")).lower()
    if name == "offline":
        return OfflineDemoLLM()
    if name == "gemini":
        return GeminiLLM()
    if name == "anthropic":
        return AnthropicLLM()
    raise ValueError(f"Unknown SHOP_AGENT_LLM '{name}' (use anthropic, gemini or offline)")


class ScriptedLLM:
    """For unit tests: returns pre-written replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, messages, tools):
        self.calls.append({"system": system, "messages": json.loads(json.dumps(messages))})
        if not self.replies:
            raise AssertionError("ScriptedLLM ran out of replies")
        return self.replies.pop(0)


_STOPWORDS = {
    "do", "you", "have", "is", "the", "a", "an", "available", "in", "stock", "price", "of", "what",
    "how", "much", "does", "cost", "for", "please", "show", "me", "i", "want", "need", "any",
    "there", "your", "are", "can", "get", "to", "and", "or", "my",
}
_INFO_WORDS = ("open", "close", "hours", "timing", "deliver", "payment", "contact", "when")
_AVAIL_TEXT = {"in_stock": "in stock", "low_stock": "low stock", "out_of_stock": "out of stock"}


class OfflineDemoLLM:
    """A keyword-based stand-in so the API and eval plumbing run without an API key.

    It is NOT a language model. Eval pass rates measured with it say nothing about quality.
    """

    def complete(self, system, messages, tools):
        last = messages[-1]
        if last["role"] == "user" and isinstance(last["content"], str):
            text = last["content"].lower()
            if any(w in text for w in _INFO_WORDS):
                return "tool_use", [{"type": "tool_use", "id": "offline-1", "name": "get_shop_info", "input": {}}]
            words = [w for w in re.findall(r"[a-z0-9]+", text) if w not in _STOPWORDS]
            query = " ".join(words)[:80] or "x"
            return "tool_use", [
                {"type": "tool_use", "id": "offline-1", "name": "search_products", "input": {"query": query}}
            ]
        payload = json.loads(last["content"][0]["content"])
        return "end_turn", [{"type": "text", "text": self._format(payload)}]

    @staticmethod
    def _format(payload: dict) -> str:
        if "error" in payload:
            return "Sorry, I couldn't look that up."
        if "results" in payload:
            if not payload["results"]:
                return "Sorry, I couldn't find that in our catalog."
            lines = []
            for r in payload["results"]:
                line = f"{r['name']} {r['unit']}: Rs {r['price_inr']} ({_AVAIL_TEXT[r['availability']]})"
                if r.get("bulk"):
                    line += f"; bulk Rs {r['bulk']['price_inr']} from {r['bulk']['min_qty']} units"
                lines.append(line)
            return "\n".join(lines)
        if "hours" in payload:
            return f"{payload['shop_name']}: open {payload['hours']}. Delivery: {payload['delivery']}"
        return "Sorry, I couldn't help with that."
