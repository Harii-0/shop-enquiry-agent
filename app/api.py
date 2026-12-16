"""HTTP API.

The business is identified ONLY by the X-API-Key header. The request body has no
business_id field, so a caller cannot pick another tenant.
"""
import logging
import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, StringConstraints

from .agent import run_agent
from .config import MAX_MESSAGE_CHARS, MAX_SESSION_ID_CHARS
from .db import business_for_api_key, connect, init_db, load_history, log_chat, save_turn
from .llm import make_llm
from .tools import ShopTools

logger = logging.getLogger("shop_agent")
app = FastAPI(title="Shop Enquiry Agent", version="0.1.0")


class ChatIn(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)]
    # Optional. Send the same value again to continue a conversation. Use a random value per customer.
    session_id: Annotated[str, StringConstraints(max_length=MAX_SESSION_ID_CHARS, pattern=r"^[A-Za-z0-9_-]+$")] | None = None


class ChatOut(BaseModel):
    answer: str
    tools_used: list[str]


def get_conn():
    conn = connect()
    try:
        init_db(conn)  # creates tables added since the database was seeded
        yield conn
    finally:
        conn.close()


def get_llm():
    try:
        return make_llm()
    except Exception:
        logger.exception("Could not create the LLM client")
        raise HTTPException(503, "The assistant is not configured. Set SHOP_AGENT_LLM and its API key (ANTHROPIC_API_KEY or GEMINI_API_KEY), or SHOP_AGENT_LLM=offline.")


def authenticated_business(x_api_key: str | None = Header(default=None), conn=Depends(get_conn)):
    business = business_for_api_key(conn, x_api_key or "")
    if business is None:
        raise HTTPException(401, "Invalid or missing API key.")
    return business


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, business=Depends(authenticated_business), conn=Depends(get_conn), llm=Depends(get_llm)):
    tools = ShopTools(conn, business["id"])
    history = load_history(conn, business["id"], body.session_id) if body.session_id else []
    try:
        result = run_agent(llm, tools, business["name"], business["type"], body.message, history=history)
    except Exception:
        logger.exception("Agent failed for business %s", business["id"])
        raise HTTPException(502, "The assistant is temporarily unavailable.")
    if body.session_id:
        save_turn(conn, business["id"], body.session_id, body.message, result.answer)
    log_chat(conn, business["id"], body.message, result.answer,
             [{"tool": t["tool"], "input": t["input"]} for t in result.tool_calls])
    return ChatOut(answer=result.answer, tools_used=[t["tool"] for t in result.tool_calls])
