"""Heading-aware Markdown chunker with deterministic SHA-256 chunk IDs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class TextChunk:
    """Single searchable Markdown chunk."""

    chunk_index: int
    heading_path: str
    content: str
    chunk_sha256: str


def _hash_chunk(heading_path: str, content: str) -> str:
    payload = f"{heading_path}\n{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_long_section(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split an oversized section along paragraph boundaries with overlap."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    segments: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                segments.append(current)
                current = ""
            # Hard-wrap very long single paragraph/transcript block with overlap.
            step = max(1, max_chars - max(0, overlap_chars))
            pos = 0
            while pos < len(para):
                piece = para[pos : pos + max_chars].strip()
                if piece:
                    segments.append(piece)
                if pos + max_chars >= len(para):
                    break
                pos += step
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                segments.append(current)
                tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
                if tail and len(tail) + len(para) + 2 <= max_chars:
                    current = f"{tail}\n\n{para}"
                else:
                    current = para
            else:
                current = para

    if current:
        segments.append(current)
    return segments


def chunk_markdown(
    body: str,
    max_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[TextChunk]:
    """Split Markdown body by H1/H2/H3 headings and paragraph budgets."""
    normalized = body.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    sections: list[tuple[str, str]] = []
    stack: dict[int, str] = {}
    buffer: list[str] = []
    current_heading = ""

    for line in normalized.split("\n"):
        match = HEADING_RE.match(line)
        if match:
            section_text = "\n".join(buffer).strip()
            if section_text:
                sections.append((current_heading, section_text))
                buffer = []

            level = len(match.group(1))
            title = match.group(2).strip()
            stack[level] = f"{'#' * level} {title}"
            for deeper in [lvl for lvl in stack if lvl > level]:
                del stack[deeper]
            current_heading = " > ".join(stack[lvl] for lvl in sorted(stack))
            buffer.append(line)
        else:
            buffer.append(line)

    tail_text = "\n".join(buffer).strip()
    if tail_text:
        sections.append((current_heading, tail_text))

    chunks: list[TextChunk] = []
    idx = 0
    for heading_path, section_text in sections:
        for piece in _split_long_section(section_text, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    heading_path=heading_path,
                    content=piece,
                    chunk_sha256=_hash_chunk(heading_path, piece),
                )
            )
            idx += 1

    return chunks
