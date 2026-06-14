"""Structural chunking of the knowledge documents (Markdown).

Strategy (see design discussion): the documents are well structured in Markdown,
so fixed-size chunks with overlap are NOT used. Instead:

  - Split by headers. The main cut is at the section level (##).
  - Descend to subsection (###) only when the ## section is a container of
    independent subsections (e.g. one ### per competitor), so each chunk maps 1:1
    with the kind of question it would answer.
  - Never split inside tables, DO/DON'T pairs or lists: since we only cut on
    header lines, those blocks always stay intact.
  - Tiny sections are merged with the previous one of the same document.
  - No overlap: each chunk is already a complete idea.
"""

import re
from dataclasses import dataclass
from pathlib import Path

# Folder with the RAG source documents.
KNOWLEDGE_DIR = (
    Path(__file__).resolve().parent.parent / "skills-test" / "data" / "knowledge"
)

# Below this size (characters), a chunk is merged with the previous one IF both
# belong to the same section (##). With this corpus it never triggers (the
# smallest real section is around ~106 chars and is already a complete idea); it
# stays as a safety net for future documents with stub sections.
MIN_CHUNK_CHARS = 100

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    """A fragment ready to embed, with its breadcrumb and metadata."""

    text: str  # breadcrumb + body, ready for the embedding
    source: str  # source file name
    document_title: str
    section: str | None  # ## header
    subsection: str | None  # ### header


def _extract_title(lines: list[str], fallback: str) -> tuple[str, list[str]]:
    """Return (document title, lines after the H1). If there is no H1, use the
    file name as the title and keep all lines."""
    for i, line in enumerate(lines):
        m = _HEADER_RE.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip(), lines[i + 1:]
    return fallback, lines


def _split_by_level(lines: list[str], level: int) -> list[tuple[str | None, list[str]]]:
    """Split the lines into segments delimited by headers of THAT level.

    The first segment (title None) holds whatever comes before the first header
    of that level (preamble)."""
    segments: list[tuple[str | None, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []
    for line in lines:
        m = _HEADER_RE.match(line)
        if m and len(m.group(1)) == level:
            segments.append((current_title, current_lines))
            current_title = m.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)
    segments.append((current_title, current_lines))
    return segments


def _clean_body(lines: list[str]) -> str:
    """Join the lines stripping leading and trailing whitespace."""
    return "\n".join(lines).strip()


def _record(path: Path, doc_title: str, section: str | None, subsection: str | None, body: str) -> dict:
    return {
        "source": path.name,
        "document_title": doc_title,
        "section": section,
        "subsection": subsection,
        "body": body,
    }


def _merge_small(records: list[dict], min_chars: int = MIN_CHUNK_CHARS) -> list[dict]:
    """Merge a tiny chunk backwards into the previous one ONLY if they share the
    same document and section (##), so ideas from different sections don't mix."""
    out: list[dict] = []
    for r in records:
        if (
            out
            and len(r["body"]) < min_chars
            and out[-1]["source"] == r["source"]
            and out[-1]["section"] == r["section"]
        ):
            label = r["subsection"] or r["section"] or ""
            addition = f"{label}\n{r['body']}" if label else r["body"]
            out[-1]["body"] = out[-1]["body"] + "\n\n" + addition
        else:
            out.append(r)
    return out


def _to_chunk(r: dict) -> Chunk:
    crumb = f"Document: {r['document_title']}"
    if r["section"] and r["subsection"]:
        crumb += f"\nSection: {r['section']} > {r['subsection']}"
    elif r["section"]:
        crumb += f"\nSection: {r['section']}"
    return Chunk(
        text=f"{crumb}\n\n{r['body']}",
        source=r["source"],
        document_title=r["document_title"],
        section=r["section"],
        subsection=r["subsection"],
    )


def chunk_markdown_file(path: str | Path) -> list[Chunk]:
    """Chunk a single Markdown file using the structural strategy."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    doc_title, body_lines = _extract_title(lines, fallback=path.stem)

    records: list[dict] = []
    for h2_title, h2_lines in _split_by_level(body_lines, 2):
        if h2_title is None:
            # Document preamble (before the first ##).
            body = _clean_body(h2_lines)
            if body:
                records.append(_record(path, doc_title, None, None, body))
            continue

        h3_segments = _split_by_level(h2_lines, 3)
        has_h3 = any(title is not None for title, _ in h3_segments)

        if not has_h3:
            # Flat section: one chunk with the whole section (tables/lists intact).
            body = _clean_body(h2_lines)
            if body:
                records.append(_record(path, doc_title, h2_title, None, body))
        else:
            # Container section: one chunk per subsection (independent ###).
            for h3_title, h3_lines in h3_segments:
                body = _clean_body(h3_lines)
                if not body:
                    continue
                records.append(_record(path, doc_title, h2_title, h3_title, body))

    records = _merge_small(records)
    return [_to_chunk(r) for r in records]


def chunk_knowledge_base(directory: str | Path = KNOWLEDGE_DIR) -> list[Chunk]:
    """Chunk every .md in the knowledge folder."""
    directory = Path(directory)
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_markdown_file(path))
    return chunks


if __name__ == "__main__":
    chunks = chunk_knowledge_base()
    print(f"{len(chunks)} chunks generated from {KNOWLEDGE_DIR}\n")
    for i, c in enumerate(chunks, 1):
        loc = c.section or "(preamble)"
        if c.subsection:
            loc += f" > {c.subsection}"
        print(f"[{i:02d}] {c.source}  ::  {loc}  ({len(c.text)} chars)")
    print("\n--- Full chunk example ---\n")
    print(chunks[5].text if len(chunks) > 5 else chunks[0].text)
