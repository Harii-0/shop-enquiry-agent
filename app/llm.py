"""LLM backends.

All backends have the same method:
    complete(system, messages, tools) -> (stop_reason, blocks)
where blocks is a list of {"type": "text", ...} or {"type": "tool_use", ...} dicts
in the same shape the Anthropic Messages API uses.
"""
import json
import re

from .config import MODEL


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
