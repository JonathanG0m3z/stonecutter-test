"""Ingestion: chunk the documents, embed them with OpenRouter, and store them in
the vector DB (ChromaDB).

It is idempotent: it recreates the collection from scratch, so re-running it does
not duplicate.

Run from the project root:
    uv run python rag/ingest.py
"""

import os
import sys

# Allows running as a script (python rag/ingest.py) and as a package module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.chunking import chunk_knowledge_base
from rag.embeddings import EMBEDDING_MODEL, embed_texts
from rag.vector_store import COLLECTION_NAME, reset_collection


def _chunk_id(index: int, source: str) -> str:
    """Stable, unique id per chunk (chunking is deterministic)."""
    return f"{source}#{index:03d}"


def ingest() -> int:
    """Build the vector DB from the documents. Returns the number of chunks."""
    chunks = chunk_knowledge_base()
    texts = [c.text for c in chunks]

    # A single batched call to embed all the chunks.
    embeddings = embed_texts(texts)

    collection = reset_collection()
    collection.add(
        ids=[_chunk_id(i, c.source) for i, c in enumerate(chunks)],
        documents=texts,  # text with breadcrumb, so it is returned readable
        embeddings=embeddings,  # OpenRouter vectors (not Chroma's local EF)
        metadatas=[
            {
                "source": c.source,
                "document_title": c.document_title,
                "section": c.section or "",
                "subsection": c.subsection or "",
            }
            for c in chunks
        ],
    )
    return collection.count()


if __name__ == "__main__":
    print(f"Chunking and embedding with {EMBEDDING_MODEL}...")
    n = ingest()
    print(f"✓ Ingestion complete: {n} documents in collection '{COLLECTION_NAME}'.")
