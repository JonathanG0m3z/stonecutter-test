#!/usr/bin/env python3
"""Compares the RAG retrieval methods over a query set labeled with its relevant
chunk (ground truth):

  - dense  : dense search (cosine), the one the agent uses right now.
  - rerank : same dense search, but reordering the pool with a cross-encoder
             (OpenRouter's /rerank endpoint, Cohere Rerank).

Metrics (averaged over all queries):
  - Recall@k : fraction of relevant chunks retrieved in the top-k.
  - Hit@k    : fraction of queries with at least one relevant chunk in the top-k.
  - MRR      : Mean Reciprocal Rank (1 / rank of the first hit).

Needs PROVIDER_API_KEY in .env (embeddings + rerank go through OpenRouter). The
ground truth is specified as (file substring, section substring) and resolved
against the real chunks in the collection at startup.

Run from the project root:
    uv run python tests/compare_search.py            # full evaluation
    uv run python tests/compare_search.py "your query" # side-by-side of one query
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.rerank_search import METHODS, collection_chunks

# Positions (k) at which metrics are reported.
K_VALUES = (1, 3, 5)
MAX_K = max(K_VALUES)

# Evaluation set: each query with its relevant chunk(s), identified by
# (file name substring, section/subsection substring). A deliberate mix of
# lexical and paraphrased queries so the comparison is informative.
EVAL_SET: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "What's the recommended Subscribe & Save discount for a product priced over $35?",
        [("sop-subscribe", "discount strategy")],
    ),
    (
        "What do I do when the weekly cancellation rate climbs above 3%?",
        [("sop-subscribe", "hits red")],
    ),
    (
        "Which words are off-limits in TailWag copy?",
        [("brand-voice", "words we avoid")],
    ),
    (
        "Is it okay to say our chews treat arthritis?",
        [
            ("compliance", "prohibited action verbs"),
            ("compliance", "approved alternative"),
            ("compliance", "human health"),
        ],
    ),
    (
        "How much revenue does Zesty Paws make on Amazon and where are they weak?",
        [("competitive", "zesty paws")],
    ),
    (
        "Why is subscription retention such a strong competitive advantage?",
        [("competitive", "save is the moat")],
    ),
    (
        "What legal disclaimer needs to appear on every supplement listing?",
        [("compliance", "required disclaimers")],
    ),
    (
        "How quickly and in what tone should we reply to buyer questions?",
        [("brand-voice", "q&a responses")],
    ),
    (
        "What's the checklist for launching a new ASIN on Subscribe & Save?",
        [("sop-subscribe", "new asin")],
    ),
    (
        "How does TailWag position itself against Nutramax Cosequin?",
        [
            ("competitive", "nutramax"),
            ("competitive", "strategic implications"),
            ("brand-voice", "competitor positioning"),
        ],
    ),
]


def _resolve(specs: list[tuple[str, str]], chunks) -> set[str]:
    """Convert specs (file, section) into the set of relevant chunk_ids."""
    relevant: set[str] = set()
    for src_sub, loc_sub in specs:
        matched = False
        for chunk_id, meta in chunks:
            loc = f"{meta.get('section') or ''} {meta.get('subsection') or ''}".lower()
            if src_sub.lower() in meta.get("source", "").lower() and loc_sub.lower() in loc:
                relevant.add(chunk_id)
                matched = True
        if not matched:
            raise SystemExit(
                f"Unresolved ground truth: ({src_sub!r}, {loc_sub!r}) matches "
                f"no chunk. Did the corpus change or is a re-ingest missing?"
            )
    return relevant


def _first_hit_rank(hit_ids: list[str], relevant: set[str]) -> int | None:
    """Rank (1-based) of the first relevant chunk, or None if there is none."""
    for rank, cid in enumerate(hit_ids, start=1):
        if cid in relevant:
            return rank
    return None


def run_eval() -> None:
    chunks = collection_chunks()
    cases = [(q, _resolve(specs, chunks)) for q, specs in EVAL_SET]
    print(f"Corpus: {len(chunks)} chunks | Queries: {len(cases)}\n")

    # Accumulators per method.
    recall = {m: {k: 0.0 for k in K_VALUES} for m in METHODS}
    hit = {m: {k: 0 for k in K_VALUES} for m in METHODS}
    rr = {m: 0.0 for m in METHODS}
    # Rank of the first hit per (query, method) for the per-query table.
    per_query: list[tuple[str, dict[str, int | None]]] = []

    for query, relevant in cases:
        ranks: dict[str, int | None] = {}
        for name, fn in METHODS.items():
            hits = fn(query, MAX_K)
            hit_ids = [h.chunk_id for h in hits]
            for k in K_VALUES:
                found = sum(1 for cid in hit_ids[:k] if cid in relevant)
                recall[name][k] += found / len(relevant)
                if found:
                    hit[name][k] += 1
            first = _first_hit_rank(hit_ids, relevant)
            ranks[name] = first
            rr[name] += (1 / first) if first else 0.0
        per_query.append((query, ranks))

    n = len(cases)

    # --- Per-query table: rank of the first hit (· = no hit in top-K) ---
    print(f"Rank of the first relevant chunk (top-{MAX_K}; · = not found):\n")
    header = f"{'#':>2}  " + "  ".join(f"{m:>6}" for m in METHODS) + "   query"
    print(header)
    print("-" * len(header))
    for i, (query, ranks) in enumerate(per_query, start=1):
        cells = "  ".join(
            f"{(str(ranks[m]) if ranks[m] else '·'):>6}" for m in METHODS
        )
        q = query if len(query) <= 60 else query[:57] + "..."
        print(f"{i:>2}  {cells}   {q}")

    # --- Aggregated metrics table ---
    print("\nAggregated metrics (average over the queries):\n")
    mhead = f"{'metric':<10}" + "".join(f"{m:>9}" for m in METHODS)
    print(mhead)
    print("-" * len(mhead))
    for k in K_VALUES:
        row = "".join(f"{recall[m][k] / n:>9.3f}" for m in METHODS)
        print(f"{'Recall@' + str(k):<10}{row}")
    for k in K_VALUES:
        row = "".join(f"{hit[m][k] / n:>9.3f}" for m in METHODS)
        print(f"{'Hit@' + str(k):<10}{row}")
    mrr_row = "".join(f"{rr[m] / n:>9.3f}" for m in METHODS)
    print(f"{'MRR':<10}{mrr_row}")


def show_one(query: str) -> None:
    """Print the top-K of each method for an ad-hoc query (no metrics)."""
    print(f"Query: {query}\n")
    for name, fn in METHODS.items():
        print(f"=== {name.upper()} (top {MAX_K}) ===")
        for i, h in enumerate(fn(query, MAX_K), start=1):
            loc = h.section or "(preamble)"
            if h.subsection:
                loc += f" > {h.subsection}"
            print(f"  #{i}  score={h.score:<8}  {h.source}  ::  {loc}")
        print()


def main() -> None:
    query = " ".join(sys.argv[1:]).strip()
    if query:
        show_one(query)
    else:
        run_eval()


if __name__ == "__main__":
    main()
