"""Retrieval methods to compare: dense vs dense + reranking.

  - dense_search:  reproduces what agent.tools.search_docs does — embeds the
    query with OpenRouter and queries ChromaDB by cosine similarity.
  - rerank_search: retrieves a candidate pool with the dense method and reorders
    them with a cross-encoder via OpenRouter's /rerank endpoint (Cohere Rerank).
    The cross-encoder looks at the (query, document) pair together, so it is more
    precise than the bi-encoder cosine, but it only applies to the pool (not the
    whole corpus).

Both methods reuse PROVIDER_API_KEY from .env.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import httpx
from dotenv import load_dotenv

from rag.embeddings import embed_text
from rag.vector_store import get_collection

load_dotenv()

# The rerank endpoint lives under the same OpenRouter base as the embeddings.
RERANK_BASE_URL = os.getenv("RERANK_BASE_URL", "https://openrouter.ai/api/v1")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cohere/rerank-v3.5")
PROVIDER_API_KEY = os.getenv("PROVIDER_API_KEY", "")

# How many candidates the dense method retrieves before the cross-encoder.
DEFAULT_POOL = 20


@dataclass
class Hit:
    """A retrieved result. `score` is the raw metric of the method:
    cosine similarity (dense) or the cross-encoder's relevance_score (rerank)."""

    chunk_id: str
    score: float
    source: str
    section: str | None
    subsection: str | None
    text: str


def dense_search(query: str, top_k: int) -> list[Hit]:
    """Dense semantic search (identical to agent.tools.search_docs)."""
    vector = embed_text(query)
    collection = get_collection()
    results = collection.query(query_embeddings=[vector], n_results=top_k)
    return [
        Hit(
            chunk_id=cid,
            score=round(1 - dist, 4),  # cosine: similarity = 1 - distance
            source=meta.get("source"),
            section=meta.get("section") or None,
            subsection=meta.get("subsection") or None,
            text=doc,
        )
        for cid, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def _rerank(query: str, documents: list[str], top_n: int) -> list[dict]:
    """Call OpenRouter's /rerank endpoint. Returns the `results` list (each item:
    {"index": int, "relevance_score": float, ...}), already sorted by descending
    relevance and trimmed to top_n."""
    if not PROVIDER_API_KEY:
        raise RuntimeError("PROVIDER_API_KEY is missing in the .env file")
    resp = httpx.post(
        f"{RERANK_BASE_URL}/rerank",
        headers={
            "Authorization": f"Bearer {PROVIDER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": top_n,
        },
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["results"]


def rerank_search(query: str, top_k: int, pool: int = DEFAULT_POOL) -> list[Hit]:
    """Dense + cross-encoder reranking: retrieve `pool` candidates by cosine and
    reorder them with the cross-encoder, returning the reordered top_k."""
    candidates = dense_search(query, pool)
    if not candidates:
        return []
    results = _rerank(query, [h.text for h in candidates], top_k)
    return [
        replace(candidates[r["index"]], score=round(r["relevance_score"], 4))
        for r in results
    ]


def collection_chunks() -> list[tuple[str, dict]]:
    """List of (chunk_id, metadata) for the whole collection. Useful to resolve
    the ground truth in the tests."""
    data = get_collection().get()
    return list(zip(data["ids"], data["metadatas"]))


# Name -> function map, to iterate in the tests.
METHODS = {
    "dense": dense_search,
    "rerank": rerank_search,
}
