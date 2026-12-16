"""SQLite storage. Every business-owned table carries a business_id column."""
import hashlib
import json
import os
import sqlite3
from pathlib import Path

from .config import DEFAULT_DB_PATH, MAX_HISTORY_CHARS, MAX_HISTORY_TURNS, MAX_TURN_CHARS

SCHEMA = """
CREATE TABLE IF NOT EXISTS businesses (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  type TEXT NOT NULL,
  api_key_hash TEXT NOT NULL UNIQUE,
  info_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  business_id TEXT NOT NULL REFERENCES businesses(id),
  name TEXT NOT NULL,
  brand TEXT,
  category TEXT,
  unit TEXT,
  price REAL NOT NULL,
  stock_qty INTEGER NOT NULL DEFAULT 0,
  bulk_min_qty INTEGER,
  bulk_price REAL
);
CREATE INDEX IF NOT EXISTS idx_products_business ON products(business_id);

CREATE TABLE IF NOT EXISTS chat_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  business_id TEXT NOT NULL,
  ts TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  tools_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_logs_business ON chat_logs(business_id);

CREATE TABLE IF NOT EXISTS session_turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  business_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  question TEXT NOT NULL,
  answer TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON session_turns(business_id, session_id);
"""


def db_path() -> str:
    return os.getenv("SHOP_AGENT_DB") or str(DEFAULT_DB_PATH)


def connect(path=None) -> sqlite3.Connection:
    p = str(path) if path is not None else db_path()
    if p != ":memory:":
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: FastAPI may use the connection from a worker thread.
    conn = sqlite3.connect(p, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def business_for_api_key(conn: sqlite3.Connection, api_key: str):
    """The ONLY way the API decides which business a request belongs to."""
    if not api_key:
        return None
    return conn.execute(
        "SELECT * FROM businesses WHERE api_key_hash = ?", (hash_key(api_key),)
    ).fetchone()


def get_business(conn: sqlite3.Connection, business_id: str):
    return conn.execute("SELECT * FROM businesses WHERE id = ?", (business_id,)).fetchone()


def log_chat(conn: sqlite3.Connection, business_id: str, question: str, answer: str, tools: list) -> None:
    conn.execute(
        "INSERT INTO chat_logs (business_id, question, answer, tools_json) VALUES (?, ?, ?, ?)",
        (business_id, question, answer, json.dumps(tools, ensure_ascii=False)),
    )
    conn.commit()


def load_history(conn: sqlite3.Connection, business_id: str, session_id: str) -> list:
    """Recent (question, answer) pairs, oldest first. Always filtered by business AND session."""
    rows = conn.execute(
        "SELECT question, answer FROM session_turns WHERE business_id = ? AND session_id = ?"
        " ORDER BY id DESC LIMIT ?",
        (business_id, session_id, MAX_HISTORY_TURNS),
    ).fetchall()
    turns, size = [], 0
    for r in rows:  # newest first, so the oldest turns are the ones dropped
        size += len(r["question"]) + len(r["answer"])
        if size > MAX_HISTORY_CHARS:
            break
        turns.append((r["question"], r["answer"]))
    return turns[::-1]


def save_turn(conn: sqlite3.Connection, business_id: str, session_id: str, question: str, answer: str) -> None:
    """Store one turn and delete turns of this session that are too old to be used again."""
    conn.execute(
        "INSERT INTO session_turns (business_id, session_id, question, answer) VALUES (?, ?, ?, ?)",
        (business_id, session_id, question[:MAX_TURN_CHARS], answer[:MAX_TURN_CHARS]),
    )
    conn.execute(
        "DELETE FROM session_turns WHERE business_id = ? AND session_id = ? AND id NOT IN"
        " (SELECT id FROM session_turns WHERE business_id = ? AND session_id = ? ORDER BY id DESC LIMIT ?)",
        (business_id, session_id, business_id, session_id, MAX_HISTORY_TURNS),
    )
    conn.commit()
