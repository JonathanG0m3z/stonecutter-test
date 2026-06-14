"""Tools the agent can invoke. For now: a read-only query against the Amazon
marketplace database (skills-test/data/sample.db)."""

import json
import os
import sqlite3

SAMPLE_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "skills-test", "data", "sample.db"
)


def _latest_data_date() -> str:
    """Most recent date with data in daily_sales (YYYY-MM-DD)."""
    try:
        conn = sqlite3.connect(f"file:{SAMPLE_DB_PATH}?mode=ro", uri=True)
        row = conn.execute("SELECT MAX(date) FROM daily_sales").fetchone()
        conn.close()
        if row and row[0]:
            return row[0]
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


# Up to when we have data (computed from the DB itself at load time).
LATEST_DATA_DATE = _latest_data_date()
LATEST_DATA_MONTH = LATEST_DATA_DATE[:7] if LATEST_DATA_DATE != "unknown" else "unknown"

# Schema description so the model knows which tables and columns exist.
SCHEMA_DESCRIPTION = f"""\
The database is a brand-management agency's data warehouse for Amazon marketplace data (SQLite).

Tables and columns:
- products(asin PK, title, brand, category, price, rating, review_count, is_subscribe_save_eligible, launch_date)
- daily_sales(date, asin, units_ordered, revenue, sessions, page_views, buy_box_percentage, unit_session_percentage)  -- PK (date, asin)
- advertising(date, asin, campaign_type, impressions, clicks, spend, ad_sales, ad_units)  -- PK (date, asin, campaign_type)
- subscriptions(date, asin, active_subscribers, new_subscribers, cancelled_subscribers, subscription_revenue, subscription_units)  -- PK (date, asin)
- customer_metrics(date, brand, new_customers, returning_customers, new_to_brand_orders, repeat_orders)  -- PK (date, brand)

Notes:
- `date` columns are TEXT in 'YYYY-MM-DD' format.
- Brands are: 'PureVita Supplements', 'GlowHaven Skincare', 'TailWag Pet Wellness'. Match brands with LIKE (e.g. brand LIKE 'TailWag%').
- Sales revenue lives in daily_sales; to filter by brand, join daily_sales to products on asin.
- `asin` is an opaque product id (e.g. 'B0A3TAILWAG02'), NOT the product name. To filter by a product mentioned by name, join to products and match on `products.title` with LIKE (e.g. ... JOIN products p ON s.asin = p.asin WHERE p.title LIKE '%Calming Treats%'). NEVER put a product name in the `asin` column — it returns 0 rows.
- IMPORTANT — data availability: the database has data up to {LATEST_DATA_DATE} (the most recent date in daily_sales). Treat the month {LATEST_DATA_MONTH} as the latest/most recent month in the data. Ignore the real-world current date.
- When the user says "last month" or "the most recent month" without giving a specific date, use the latest available month ({LATEST_DATA_MONTH}); "the prior month" / "the previous month" is the month immediately before it.
"""

# Tool definitions in the OpenAI API format (OpenRouter-compatible).
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "Run a single read-only SQL SELECT query against the Amazon "
                "marketplace SQLite database and return the resulting rows as JSON. "
                "Use this for any question about sales, revenue, advertising, "
                "subscriptions, products, or customer metrics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A single read-only SQLite SELECT statement (no semicolons, no writes).",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Search the internal knowledge base for qualitative, policy, "
                "strategy, or best-practice information. The knowledge base covers: "
                "the TailWag brand voice guide, the competitive analysis of the pet "
                "supplement category, the Amazon restricted/compliant language guide, "
                "and the Subscribe & Save management SOP. Use this for questions about "
                "brand positioning, competitors, compliance and allowed/prohibited "
                "wording, and standard operating procedures — anything NOT answerable "
                "from the numeric database. Returns the most relevant document excerpts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A natural-language search query describing what to look up.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

_FORBIDDEN = ("insert", "update", "delete", "drop", "alter", "create", "replace", "attach", "pragma")


def run_sql(query: str) -> str:
    """Run a read-only SELECT and return the rows as JSON.
    Rejects anything that is not a single read statement."""
    q = query.strip().rstrip(";").strip()
    lowered = q.lower()

    if not (lowered.startswith("select") or lowered.startswith("with")):
        return json.dumps({"error": "Only read-only SELECT queries are allowed."})
    if ";" in q:
        return json.dumps({"error": "Only a single statement is allowed (no semicolons)."})
    if any(f" {kw} " in f" {lowered} " for kw in _FORBIDDEN):
        return json.dumps({"error": "Write/DDL statements are not allowed."})

    try:
        # Open the DB in read-only mode (mode=ro) as an extra safeguard.
        conn = sqlite3.connect(f"file:{SAMPLE_DB_PATH}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(q).fetchall()
        conn.close()
    except Exception as exc:  # noqa: BLE001 - return the error to the model
        return json.dumps({"error": str(exc)})

    result = [dict(r) for r in rows]
    # Cap the size so we don't flood the model's context.
    return json.dumps({"row_count": len(result), "rows": result[:200]}, default=str)


def search_docs(query: str, top_k: int = 4) -> str:
    """Search the knowledge base (RAG) and return the most relevant fragments as
    JSON. Embeds the query with OpenRouter and searches by cosine similarity in
    ChromaDB."""
    # Lazy import: only load the RAG/Chroma stack when the tool is used.
    from rag.embeddings import embed_text
    from rag.vector_store import get_collection

    try:
        vector = embed_text(query)
        collection = get_collection()
        results = collection.query(query_embeddings=[vector], n_results=top_k)
    except Exception as exc:  # noqa: BLE001 - return the error to the model
        return json.dumps({"error": str(exc)})

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    out = [
        {
            "source": meta.get("source"),
            "title": meta.get("document_title") or None,
            "section": meta.get("section") or None,
            "subsection": meta.get("subsection") or None,
            "similarity": round(1 - dist, 3),
            "content": doc,
        }
        for doc, meta, dist in zip(docs, metas, dists)
    ]
    return json.dumps({"results": out}, default=str)


_TOOL_FUNCTIONS = {"run_sql": run_sql, "search_docs": search_docs}


def execute_tool(name: str, arguments_json: str) -> str:
    """Dispatch a tool call by name with JSON arguments."""
    fn = _TOOL_FUNCTIONS.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        args = json.loads(arguments_json or "{}")
    except json.JSONDecodeError:
        return json.dumps({"error": "Invalid JSON in tool arguments."})
    return fn(**args)
