"""Agent loop behaviour using a scripted fake model (no API key needed)."""
import json

from app.agent import FALLBACK, build_system_prompt, run_agent
from app.llm import ScriptedLLM
from app.tools import ShopTools


def tool_use(name, inp, id_="t1"):
    return "tool_use", [{"type": "tool_use", "id": id_, "name": name, "input": inp}]


def text(t):
    return "end_turn", [{"type": "text", "text": t}]


def test_tool_then_answer(conn):
    llm = ScriptedLLM([tool_use("search_products", {"query": "amul butter"}), text("Amul Butter 500 g is Rs 285.")])
    res = run_agent(llm, ShopTools(conn, "sharma_general"), "Sharma General Store", "grocery", "butter price?")
    assert res.answer == "Amul Butter 500 g is Rs 285."
    assert [t["tool"] for t in res.tool_calls] == ["search_products"]
    assert res.tool_calls[0]["output"]["results"][0]["price_inr"] == 285
    assert res.steps == 2 and res.stopped_reason == "end_turn"


def test_tool_result_is_sent_back_to_the_model(conn):
    llm = ScriptedLLM([tool_use("get_shop_info", {}), text("ok")])
    run_agent(llm, ShopTools(conn, "gupta_wholesale"), "G", "wholesale", "hours?")
    second_call_messages = llm.calls[1]["messages"]
    assert second_call_messages[-1]["role"] == "user"
    block = second_call_messages[-1]["content"][0]
    assert block["type"] == "tool_result" and block["tool_use_id"] == "t1"
    assert "Sundays" in json.loads(block["content"])["hours"]


def test_runaway_loop_is_stopped(conn):
    llm = ScriptedLLM([tool_use("get_shop_info", {}, f"t{i}") for i in range(10)])
    res = run_agent(llm, ShopTools(conn, "sharma_general"), "S", "grocery", "hi", max_steps=3)
    assert res.stopped_reason == "max_steps" and res.answer == FALLBACK and len(llm.calls) == 3


def test_unknown_tool_from_model_is_reported_not_executed(conn):
    llm = ScriptedLLM([tool_use("drop_table", {"name": "products"}), text("Sorry, I can't do that.")])
    res = run_agent(llm, ShopTools(conn, "sharma_general"), "S", "grocery", "do bad things")
    assert "error" in res.tool_calls[0]["output"]
    assert conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] > 0


def test_empty_model_answer_uses_fallback(conn):
    llm = ScriptedLLM([("end_turn", [])])
    res = run_agent(llm, ShopTools(conn, "sharma_general"), "S", "grocery", "hi")
    assert res.answer == FALLBACK


def test_system_prompt_names_only_this_shop():
    prompt = build_system_prompt("Sharma General Store", "small grocery")
    assert "Sharma General Store" in prompt
    assert "Gupta" not in prompt and "FreshMart" not in prompt


def test_empty_or_whitespace_message_asks_what_is_needed_without_model_or_tools():
    from app.agent import EMPTY_REPLY, run_agent
    from app.db import connect
    from app.llm import ScriptedLLM
    from app.seed import seed

    conn = connect(":memory:")
    seed(conn)
    llm = ScriptedLLM([])  # raises if the model is called
    for msg in ("", "   \n\t "):
        result = run_agent(llm, ShopTools(conn, "sharma_general"), "Sharma General Store", "grocery", msg)
        assert result.answer == EMPTY_REPLY and "?" in result.answer
        assert result.tool_calls == [] and result.stopped_reason == "empty_input"
    assert llm.calls == []


def test_prompt_tells_model_to_search_with_roman_spelling():
    from app.agent import build_system_prompt

    prompt = build_system_prompt("X", "shop")
    assert "Devanagari" in prompt and "retry" in prompt
