"""Local vector database (ChromaDB) for the RAG.

Persists in rag/chroma_db/. This module only handles creating/opening the
collection; ingesting the chunks is a separate step.
"""

from pathlib import Path

import chromadb

# Folder where ChromaDB persists the DB (inside rag/).
CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "knowledge"


def get_client() -> chromadb.ClientAPI:
    """Persistent ChromaDB client."""
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def get_collection():
    """Return (creating it if missing) the RAG collection.

    Uses cosine distance, which is the right choice for text embeddings.
    """
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection():
    """Delete and recreate the empty collection. Used to re-ingest from scratch
    (idempotency: re-running the ingest does not duplicate documents)."""
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:  # noqa: BLE001 - does not exist yet, nothing to do
        pass
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def init_db():
    """Create the vector DB and the empty collection if they did not exist."""
    return get_collection()


if __name__ == "__main__":
    collection = init_db()
    print(f"Vector DB created at: {CHROMA_PATH}")
    print(f"Collection: '{collection.name}' (documents: {collection.count()})")
