"""FastAPI entry point: GET /health and POST /chat (see CONTRACT.md)."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .agent import Agent, fallback_response
from .catalog import Catalog

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

CHAT_HARD_TIMEOUT_S = 27.0  # contract: 30 s per call

# Built at import time: pure local work (JSON + BM25), no network, < 1 s.
catalog = Catalog()
agent = Agent(catalog)
log.info("catalog loaded: %d items", len(catalog.items))

app = FastAPI(title="SHL Assessment Recommender")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


INDEX_HTML = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    """Minimal self-contained chat UI (no external assets). It keeps the history in
    the browser and calls POST /chat with all of it, so the server stays stateless."""
    return INDEX_HTML


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> dict:
    # Request-shape errors are rejected by FastAPI with 422 before reaching here.
    # From here on, every path returns the contract schema.
    messages = [m.model_dump() for m in req.messages]
    try:
        return await asyncio.wait_for(run_in_threadpool(agent.respond, messages), CHAT_HARD_TIMEOUT_S)
    except Exception as e:  # includes asyncio.TimeoutError
        log.exception("chat failed, returning fallback: %s", e)
        try:
            return fallback_response()
        except Exception:
            return {"reply": "Sorry, something went wrong. Could you rephrase your request?",
                    "recommendations": [], "end_of_conversation": False}
