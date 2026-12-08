"""HTTP-level tests, run with the offline demo model."""
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.db import connect


@pytest.fixture
def client(db_file, monkeypatch):
    monkeypatch.setenv("SHOP_AGENT_LLM", "offline")
    return TestClient(app)


def ask(client, key, message, **extra):
    headers = {"X-API-Key": key} if key else {}
    return client.post("/chat", json={"message": message, **extra}, headers=headers)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_missing_or_wrong_key_is_rejected(client):
    assert ask(client, None, "hi").status_code == 401
    assert ask(client, "nope", "hi").status_code == 401


def test_message_validation(client):
    assert ask(client, "dev-key-sharma", "").status_code == 422
    assert ask(client, "dev-key-sharma", "   ").status_code == 422
    assert ask(client, "dev-key-sharma", "x" * 501).status_code == 422


def test_price_question(client):
    r = ask(client, "dev-key-sharma", "Amul butter price?")
    assert r.status_code == 200
    assert "285" in r.json()["answer"] and r.json()["tools_used"] == ["search_products"]


def test_key_decides_the_shop_not_the_body(client):
    # Asking Sharma's endpoint for wholesale rice, while claiming to be the wholesaler in the body.
    r = ask(client, "dev-key-sharma", "basmati rice", business_id="gupta_wholesale")
    assert r.status_code == 200 and "2300" not in r.json()["answer"] and "couldn't find" in r.json()["answer"]
    r2 = ask(client, "dev-key-gupta", "basmati rice")
    assert "2300" in r2.json()["answer"]


def test_chats_are_logged_per_business(client, db_file):
    ask(client, "dev-key-freshmart", "quinoa price")
    conn = connect(db_file)
    rows = conn.execute("SELECT business_id, question FROM chat_logs").fetchall()
    assert [(r["business_id"], r["question"]) for r in rows] == [("freshmart_big", "quinoa price")]
