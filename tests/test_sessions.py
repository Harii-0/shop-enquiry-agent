"""Multi-turn sessions: follow-ups, tenant separation and history limits. No network."""
import pytest
from fastapi.testclient import TestClient

from app.api import app, get_llm
from app.config import MAX_HISTORY_CHARS, MAX_HISTORY_TURNS, MAX_TURN_CHARS
from app.db import load_history, save_turn
from app.llm import ScriptedLLM


def text(t):
    return "end_turn", [{"type": "text", "text": t}]


@pytest.fixture
def llm():
    return ScriptedLLM([])


@pytest.fixture
def client(db_file, llm):
    app.dependency_overrides[get_llm] = lambda: llm
    yield TestClient(app)
    app.dependency_overrides.clear()


def ask(client, llm, message, key="dev-key-sharma", reply="ok", **extra):
    """Send a message and return the messages the model received."""
    llm.replies.append(text(reply))
    r = client.post("/chat", json={"message": message, **extra}, headers={"X-API-Key": key})
    assert r.status_code == 200, r.text
    return llm.calls[-1]["messages"]


def flat(messages):
    return str(messages)


def test_follow_up_sees_earlier_turn(client, llm):
    ask(client, llm, "Atta price?", reply="Rs 265", session_id="s1")
    msgs = ask(client, llm, "and the 5kg one?", session_id="s1")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[0]["content"] == "Atta price?" and msgs[1]["content"][0]["text"] == "Rs 265"
    assert msgs[2]["content"] == "and the 5kg one?"


def test_no_session_id_means_no_memory(client, llm):
    ask(client, llm, "first")
    assert len(ask(client, llm, "second")) == 1


def test_sessions_do_not_mix(client, llm):
    ask(client, llm, "private question", session_id="a")
    assert "private question" not in flat(ask(client, llm, "hi", session_id="b"))


def test_other_shop_key_cannot_read_session(client, llm):
    ask(client, llm, "secret sharma question", reply="secret sharma answer", session_id="same-id")
    msgs = ask(client, llm, "what did I ask?", key="dev-key-gupta", session_id="same-id")
    assert len(msgs) == 1 and "sharma" not in flat(msgs)
    # and the other shop's turn did not land in Sharma's session
    assert "what did I ask?" not in flat(ask(client, llm, "again", session_id="same-id"))


@pytest.mark.parametrize("bad", ["", "a b", "x" * 65, "../etc", "a'; --"])
def test_bad_session_id_rejected(client, bad):
    r = client.post("/chat", json={"message": "hi", "session_id": bad}, headers={"X-API-Key": "dev-key-sharma"})
    assert r.status_code == 422


def test_turn_limit_keeps_newest_and_deletes_old_rows(conn):
    for i in range(MAX_HISTORY_TURNS + 3):
        save_turn(conn, "sharma_general", "s", f"q{i}", f"a{i}")
    turns = load_history(conn, "sharma_general", "s")
    assert [q for q, _ in turns] == [f"q{i}" for i in range(3, MAX_HISTORY_TURNS + 3)]
    assert conn.execute("SELECT COUNT(*) FROM session_turns").fetchone()[0] == MAX_HISTORY_TURNS


def test_size_limits(conn):
    for i in range(MAX_HISTORY_TURNS):
        save_turn(conn, "sharma_general", "s", f"q{i}", "x" * 5000)
    turns = load_history(conn, "sharma_general", "s")
    assert all(len(a) == MAX_TURN_CHARS for _, a in turns)
    assert 0 < sum(len(q) + len(a) for q, a in turns) <= MAX_HISTORY_CHARS
    assert turns[-1][0] == f"q{MAX_HISTORY_TURNS - 1}"  # newest survives
