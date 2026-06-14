#!/usr/bin/env python3
"""RAG verification test: runs a semantic search in the vector DB and shows the
most similar chunks.

The query is embedded with OpenRouter (same model as the ingestion) and searched
by cosine similarity. Chroma's local embedding function is NOT used.

Run from the project root (the query is optional):
    uv run python tests/rag_search.py
    uv run python tests/rag_search.py "what is the recommended S&S discount over $35?"
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.embeddings import embed_text
from rag.vector_store import get_collection

DEFAULT_QUERY = "What should I do if a product's Subscribe & Save cancellation rate spikes above 3%?"
TOP_K = 3


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or DEFAULT_QUERY
    collection = get_collection()
    print(f"Documents in the collection: {collection.count()}")
    print(f"Query: {query}\n")

    query_vector = embed_text(query)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=TOP_K,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    print(f"=== TOP {TOP_K} RESULTS ===")
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
        loc = meta.get("section") or "(preamble)"
        if meta.get("subsection"):
            loc += f" > {meta['subsection']}"
        print("\n" + "-" * 60)
        print(f"#{i}  similarity: {1 - dist:.3f}")
        print(f"    source: {meta.get('source')}  ::  {loc}")
        snippet = doc if len(doc) <= 500 else doc[:500] + " …"
        print(f"    {snippet}")
    print("-" * 60)


if __name__ == "__main__":
    main()
