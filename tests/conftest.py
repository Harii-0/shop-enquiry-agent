import pytest

from app.db import connect
from app.seed import seed


@pytest.fixture
def db_file(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setenv("SHOP_AGENT_DB", str(path))
    conn = connect(path)
    seed(conn)
    conn.close()
    return path


@pytest.fixture
def conn(db_file):
    c = connect(db_file)
    yield c
    c.close()


def product_id(conn, business_id, name):
    row = conn.execute(
        "SELECT id FROM products WHERE business_id = ? AND name = ?", (business_id, name)
    ).fetchone()
    return row["id"]
