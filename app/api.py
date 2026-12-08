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
from .config import MAX_MESSAGE_CHARS
from .db import business_for_api_key, connect, log_chat
from .llm import AnthropicLLM, OfflineDemoLLM
from .tools import ShopTools

logger = logging.getLogger("shop_agent")
app = FastAPI(title="Shop Enquiry Agent", version="0.1.0")


class ChatIn(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)]


class ChatOut(BaseModel):
    answer: str
    tools_used: list[str]


def get_conn():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def get_llm():
    if os.getenv("SHOP_AGENT_LLM", "anthropic") == "offline":
        return OfflineDemoLLM()
    try:
        return AnthropicLLM()
    except Exception:
        logger.exception("Could not create the Anthropic client")
        raise HTTPException(503, "The assistant is not configured. Set ANTHROPIC_API_KEY, or SHOP_AGENT_LLM=offline.")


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
    try:
        result = run_agent(llm, tools, business["name"], business["type"], body.message)
    except Exception:
        logger.exception("Agent failed for business %s", business["id"])
        raise HTTPException(502, "The assistant is temporarily unavailable.")
    log_chat(conn, business["id"], body.message, result.answer,
             [{"tool": t["tool"], "input": t["input"]} for t in result.tool_calls])
    return ChatOut(answer=result.answer, tools_used=[t["tool"] for t in result.tool_calls])
