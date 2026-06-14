#!/usr/bin/env bash
set -e

# 1. Regenera la base de datos de muestra (sample.db no se versiona).
uv run python skills-test/setup-test-database.py

# 2. Construye el índice vectorial del RAG (usa PROVIDER_API_KEY para embeddings).
uv run python rag/ingest.py

# 3. Arranca la app en el host y puerto que espera Hugging Face Spaces.
uv run uvicorn main:app --host 0.0.0.0 --port 7860
