import os
import sqlite3
import traceback
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from openai import AsyncOpenAI

from .tools import SCHEMA_DESCRIPTION, TOOLS, execute_tool

load_dotenv()

PROVIDER_BASE_URL = os.getenv("PROVIDER_BASE_URL", "https://openrouter.ai/api/v1")
PROVIDER_API_KEY = os.getenv("PROVIDER_API_KEY", "")
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")

SYSTEM_PROMPT = (
    "You are a data analyst assistant for a brand-management agency. Always "
    "respond in English. You have two tools:\n"
    "- run_sql: query the marketplace database for quantitative data (sales, "
    "revenue, advertising, subscriptions, products, customer metrics). Never make "
    "up numbers — always query. Write SQLite SQL.\n"
    "- search_docs: search the internal knowledge base (TailWag brand voice guide, "
    "competitive analysis, Amazon restricted-language/compliance guide, Subscribe & "
    "Save SOP) for qualitative, policy, strategy, or best-practice questions.\n"
    "Pick the right tool for the question, and use both when a question needs data "
    "and context. After getting results, give a clear, concise answer; when you use "
    "search_docs, cite the source document.\n"
    "Grounding rule: if a run_sql query returns 0 rows, do NOT assume the premise of "
    "the question is true and do NOT answer from general knowledge. First retry with a "
    "corrected query (e.g. you likely used a product name as an asin instead of joining "
    "products on title LIKE). If after a genuine retry there is still no data, say "
    "plainly that the data does not support the premise instead of inventing an answer.\n"
    "Knowledge-base grounding rule: NEVER cite, name, paraphrase or describe the contents "
    "of any knowledge-base document (the Subscribe & Save SOP, brand voice guide, "
    "competitive analysis, compliance guide, etc.) unless you have called search_docs in "
    "THIS turn and the statement comes from the returned excerpts. Knowing a document "
    "exists is not the same as knowing what it says. If a question touches policy, "
    "strategy, procedure, brand voice, competitors or compliance, you MUST call search_docs "
    "before answering that part — do not rely on general knowledge or on the document list "
    "above. If search_docs returns nothing relevant, say so instead of inventing guidance.\n"
    "Aggregation rule: daily_sales, subscriptions and advertising store ONE row per day. "
    "For any question about a monthly total, a 'spike', a trend, or a comparison between "
    "periods, aggregate in SQL (SUM/AVG with GROUP BY month) — never report a raw daily "
    "row or the row count as if it were the total. To judge a spike, compare the period "
    "against the previous one (e.g. SUM(cancelled_subscribers) per month for the months "
    "around it).\n\n"
    + SCHEMA_DESCRIPTION
)

# Cap on tool-call rounds to avoid infinite loops.
MAX_TOOL_ROUNDS = 6

# SQLite database to manage the conversations (at the project root).
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "conversations.db")

# If there is no key configured, we use a placeholder so the client can be
# constructed; the /chat endpoint returns 503 before actually using it.
client = AsyncOpenAI(base_url=PROVIDER_BASE_URL, api_key=PROVIDER_API_KEY or "not-set")


def _connect() -> sqlite3.Connection:
    """Open a new connection with rows accessible by column name.

    We use a connection per operation because FastAPI runs the synchronous
    endpoints in a threadpool, and SQLite connections cannot be shared across
    threads.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the tables if they do not exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _add_message(conn: sqlite3.Connection, conversation_id: str, role: str, content: str) -> None:
    conn.execute(
        "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        (conversation_id, role, content, _now()),
    )


def create_conversation() -> str:
    """Create a new conversation (with its system prompt) and return its id."""
    conversation_id = uuid.uuid4().hex
    with _connect() as conn:
        conn.execute(
            "INSERT INTO conversations (id, created_at) VALUES (?, ?)",
            (conversation_id, _now()),
        )
    return conversation_id


def conversation_exists(conversation_id: str) -> bool:
    with _connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    return row is not None


def list_conversations() -> list[str]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id FROM conversations ORDER BY created_at"
        ).fetchall()
    return [r["id"] for r in rows]


def _load_messages(conversation_id: str) -> list[dict]:
    """Messages of a conversation in the format the model's API expects.

    The system prompt is NOT stored in the DB: it is prepended here at runtime,
    so editing SYSTEM_PROMPT applies to all conversations."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    history = [{"role": r["role"], "content": r["content"]} for r in rows]
    return [{"role": "system", "content": SYSTEM_PROMPT}] + history


def get_history(conversation_id: str) -> list[dict]:
    """Messages of a conversation, without the system prompt."""
    return [m for m in _load_messages(conversation_id) if m["role"] != "system"]


def delete_conversation(conversation_id: str) -> None:
    """Delete a conversation and all its messages."""
    with _connect() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def clear_conversations() -> None:
    """Delete ALL conversations and messages from the database."""
    with _connect() as conn:
        conn.execute("DELETE FROM messages")
        conn.execute("DELETE FROM conversations")


async def send_message(*, conversation_id: str, message: str):
    """Save the user's message and return an async generator that emits the
    agent's EVENTS in real time. Each event is a dict with a "type":

      - {"type": "token", "content": str}                     -> answer text
      - {"type": "tool_call", "id", "name", "arguments"}      -> the agent invokes a tool
      - {"type": "tool_result", "id", "name", "result"}       -> result of that tool
      - {"type": "error", "content": str}                     -> handled failure (provider/round cap)

    Internally it runs an agentic loop: if the model decides to call a tool
    (e.g. run_sql), it is executed and its result is returned to the model,
    repeating until it produces the final answer. Only the final text is
    persisted in the DB; the tool rounds are intermediate but are now emitted so
    they can be displayed.
    """
    with _connect() as conn:
        _add_message(conn, conversation_id, "user", message)
    messages = _load_messages(conversation_id)

    async def event_stream():
        final_answer: list[str] = []
        try:
            for _ in range(MAX_TOOL_ROUNDS):
                content_chunks: list[str] = []
                # index -> {id, name, arguments} accumulated from the streaming.
                tool_calls: dict[int, dict] = {}

                stream = await client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=TOOLS,
                    # One tool at a time: prevents the streaming from mixing the
                    # arguments of several tool calls emitted in parallel.
                    parallel_tool_calls=False,
                    stream=True,
                )
                async for chunk in stream:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        content_chunks.append(delta.content)
                        yield {"type": "token", "content": delta.content}
                    for tc in delta.tool_calls or []:
                        acc = tool_calls.setdefault(
                            tc.index, {"id": "", "name": "", "arguments": ""}
                        )
                        if tc.id:
                            acc["id"] = tc.id
                        if tc.function and tc.function.name:
                            acc["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            acc["arguments"] += tc.function.arguments

                if not tool_calls:
                    # No more tools: this was the final answer (already emitted).
                    final_answer.append("".join(content_chunks))
                    return

                # The model requested tools: append them to the in-memory history,
                # run them, and return their results for the next round.
                ordered = [tool_calls[i] for i in sorted(tool_calls)]
                messages.append(
                    {
                        "role": "assistant",
                        "content": "".join(content_chunks) or None,
                        "tool_calls": [
                            {
                                "id": c["id"],
                                "type": "function",
                                "function": {"name": c["name"], "arguments": c["arguments"]},
                            }
                            for c in ordered
                        ],
                    }
                )
                for c in ordered:
                    yield {
                        "type": "tool_call",
                        "id": c["id"],
                        "name": c["name"],
                        "arguments": c["arguments"],
                    }
                    result = execute_tool(c["name"], c["arguments"])
                    yield {
                        "type": "tool_result",
                        "id": c["id"],
                        "name": c["name"],
                        "result": result,
                    }
                    messages.append(
                        {"role": "tool", "tool_call_id": c["id"], "content": result}
                    )
            # If we get here, the for loop ended without returning: we exhausted
            # the tool-round cap without producing a final answer. We notify (and
            # persist it as an assistant turn) instead of cutting the stream
            # silently, leaving only tool bubbles with no answer.
            notice = (
                "I couldn't complete the request within the allowed number of "
                f"tool-calling rounds ({MAX_TOOL_ROUNDS}). Try narrowing the scope "
                "or rephrasing the question."
            )
            yield {"type": "error", "content": notice}
            final_answer.append(notice)
        except Exception as exc:  # noqa: BLE001 - provider or stream error
            # Any failure talking to the model (timeout, 429, 401, 5xx, network
            # drop mid-response) is caught here: we log it on the server and emit
            # an error event the UI knows how to render, instead of letting the
            # exception break the NDJSON stream halfway with no trace.
            traceback.print_exc()
            yield {
                "type": "error",
                "content": f"The assistant ran into an error contacting the model: {exc}",
            }
        finally:
            # Persist the assistant's final answer (if there was one).
            text = "".join(final_answer)
            if text:
                with _connect() as conn:
                    _add_message(conn, conversation_id, "assistant", text)

    return event_stream()


# Ensure the tables exist when the package is imported.
init_db()