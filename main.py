"""
FastAPI backend — conversational agent with real-time streaming.

Supports several simultaneous conversations, each with its own history
(identified by conversation_id). History is persisted in a SQLite database, so
it survives server restarts.

The agent logic lives in the `agent/` package. The provider (OpenRouter by
default), the API key and the model are configured in the .env file.

Start with:
    uv run uvicorn main:app --reload

Interactive docs at: http://127.0.0.1:8000/docs
"""

import json

import gradio as gr
import markdown as md
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from agent import (
    PROVIDER_API_KEY,
    conversation_exists,
    create_conversation,
    get_history,
    list_conversations,
    send_message,
)
from rag.chunking import KNOWLEDGE_DIR
from webui import demo as chat_ui

app = FastAPI(title="Stonecutter Backend", version="0.1.0")


class ChatRequest(BaseModel):
    conversation_id: str
    message: str


@app.get("/")
def root():
    """Redirect to the web chat interface."""
    return RedirectResponse(url="/ui")


@app.get("/ping")
def ping():
    return {"ping": "pong"}


@app.get("/docs/{source}", response_class=HTMLResponse)
def view_doc(source: str):
    """Serve a knowledge-base document as HTML, with ids on the headings (the
    `toc` extension) so it can be linked to a section with an #anchor.

    The UI citations point here so the source can be opened and verified.
    """
    # Path-traversal guard: only real files from the folder are allowed.
    if source not in {p.name for p in KNOWLEDGE_DIR.glob("*.md")}:
        raise HTTPException(status_code=404, detail="Document not found")

    text = (KNOWLEDGE_DIR / source).read_text(encoding="utf-8")
    body = md.markdown(text, extensions=["toc", "tables", "fenced_code"])
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{source}</title>"
        "<style>body{max-width:820px;margin:2rem auto;padding:0 1rem;"
        "font-family:system-ui,sans-serif;line-height:1.6}"
        "code,pre{background:#f4f4f4;border-radius:4px;padding:.1rem .3rem}"
        "pre{padding:1rem;overflow:auto}table{border-collapse:collapse}"
        "th,td{border:1px solid #ccc;padding:.4rem .6rem}"
        ":target{background:#fff6cc}</style></head>"
        f"<body>{body}</body></html>"
    )
    return HTMLResponse(html)


@app.post("/conversations")
def new_conversation():
    """Create a new conversation and return its conversation_id."""
    return {"conversation_id": create_conversation()}


@app.get("/conversations")
def all_conversations():
    """List the ids of all active conversations."""
    return {"conversation_ids": list_conversations()}


@app.get("/conversations/{conversation_id}/history")
def history(conversation_id: str):
    """History of a specific conversation (without the system prompt)."""
    if not conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return get_history(conversation_id)


def _guard(req: ChatRequest) -> None:
    """Validations common to the chat endpoints."""
    if not PROVIDER_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="PROVIDER_API_KEY is missing in the .env file",
        )
    if not conversation_exists(req.conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")


@app.post("/chat")
async def chat(req: ChatRequest):
    """Send a message and stream back ONLY the answer text (text/plain).
    Simple client: ignores the tool rounds."""
    _guard(req)
    stream = await send_message(
        conversation_id=req.conversation_id, message=req.message
    )

    async def text_only():
        async for event in stream:
            if event["type"] == "token":
                yield event["content"]

    return StreamingResponse(text_only(), media_type="text/plain")


@app.post("/chat/events")
async def chat_events(req: ChatRequest):
    """Same as /chat but emits ALL the agent's events (token, tool_call,
    tool_result) as NDJSON: one JSON object per line. The UI uses this to show
    the tool calls while the agent thinks."""
    _guard(req)
    stream = await send_message(
        conversation_id=req.conversation_id, message=req.message
    )

    async def ndjson():
        async for event in stream:
            yield json.dumps(event) + "\n"

    return StreamingResponse(ndjson(), media_type="application/x-ndjson")


# Mount the web chat interface (Gradio) inside this same app, at /ui.
app = gr.mount_gradio_app(app, chat_ui, path="/ui")
