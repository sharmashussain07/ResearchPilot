"""Section-aware manuscript chunking for RAG, citation grounding, and vector indexing.

Produces chunks of roughly 500-800 tokens with 80-120 token overlap while
preserving section boundaries, page numbers, character offsets, and ownership.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable

from .parsing import find_page_for_quote


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count without requiring an external tokenizer."""
    words = len(re.findall(r"\S+", text or ""))
    if words == 0:
        return 0
    return max(1, int(round(words * 1.3)))


def _split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split text into sentence-like spans with character offsets relative to `text`."""
    spans: list[tuple[str, int, int]] = []
    # Split on sentence-ending punctuation followed by whitespace, or blank lines
    pos = 0
    for match in re.finditer(r"(?<=[.!?])\s+|\n\s*\n+", text):
        end = match.start()
        segment = text[pos:end].strip()
        if segment:
            seg_start = text.find(segment, pos, end)
            spans.append((segment, seg_start, seg_start + len(segment)))
        pos = match.end()
    tail = text[pos:].strip()
    if tail:
        seg_start = text.find(tail, pos)
        spans.append((tail, seg_start, seg_start + len(tail)))
    return spans


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    user_id: int
    paper_id: int
    version_id: int
    chunk_index: int
    section_name: str
    page_number: int | None
    start_offset: int
    end_offset: int
    token_count: int
    content_hash: str
    text: str

    def to_metadata(self, embedding_model: str = "") -> dict:
        return {
            "user_id": int(self.user_id),
            "paper_id": int(self.paper_id),
            "version_id": int(self.version_id),
            "chunk_id": self.chunk_id,
            "chunk_index": int(self.chunk_index),
            "section_name": self.section_name,
            "page_number": self.page_number,
            "start_offset": int(self.start_offset),
            "end_offset": int(self.end_offset),
            "token_count": int(self.token_count),
            "content_hash": self.content_hash,
            "embedding_model": embedding_model,
        }


def _make_chunk_id(
    user_id: int,
    paper_id: int,
    version_id: int,
    section_name: str,
    chunk_index: int,
    content_hash: str,
) -> str:
    safe_sec = re.sub(r"[^a-z0-9_]+", "_", (section_name or "body").lower()).strip("_") or "body"
    return f"u{user_id}_p{paper_id}_v{version_id}_{safe_sec}_{chunk_index}_{content_hash[:10]}"


def chunk_manuscript(
    *,
    user_id: int,
    paper_id: int,
    version_id: int,
    text: str,
    sections: dict[str, str] | None = None,
    pages: list[dict] | None = None,
    section_pages: dict[str, int] | None = None,
    section_offsets: dict[str, dict[str, int]] | None = None,
    target_tokens: int = 650,
    max_tokens: int = 800,
    overlap_tokens: int = 100,
) -> list[TextChunk]:
    """Split a manuscript into section-aware overlapping chunks."""
    if not (text or "").strip() and not sections:
        return []

    target_tokens = max(500, min(800, int(target_tokens)))
    max_tokens = max(target_tokens, min(850, int(max_tokens)))
    overlap_tokens = max(80, min(120, int(overlap_tokens)))

    ordered_sections: list[tuple[str, str, int]] = []
    if sections:
        for sec_name, sec_body in sections.items():
            body = (sec_body or "").strip()
            if not body:
                continue
            base_off = 0
            if section_offsets and isinstance(section_offsets.get(sec_name), dict):
                base_off = int(section_offsets[sec_name].get("start", 0) or 0)
            elif text:
                found = text.find(body[:120])
                base_off = found if found >= 0 else 0
            ordered_sections.append((sec_name, body, base_off))
    if not ordered_sections and (text or "").strip():
        ordered_sections.append(("full_text", text.strip(), 0))

    chunks: list[TextChunk] = []
    seen_hashes: set[str] = set()
    global_idx = 0

    for sec_name, sec_body, base_off in ordered_sections:
        spans = _split_sentences_with_offsets(sec_body)
        if not spans:
            continue

        # If a single sentence exceeds max_tokens, split it by words
        normalized_spans: list[tuple[str, int, int]] = []
        for seg_text, seg_s, seg_e in spans:
            if estimate_tokens(seg_text) <= max_tokens:
                normalized_spans.append((seg_text, seg_s, seg_e))
            else:
                words = list(re.finditer(r"\S+", seg_text))
                step_words = max(80, int(target_tokens / 1.3))
                ov_words = max(20, int(overlap_tokens / 1.3))
                i = 0
                while i < len(words):
                    j = min(len(words), i + step_words)
                    w_start = words[i].start()
                    w_end = words[j - 1].end()
                    normalized_spans.append((seg_text[w_start:w_end], seg_s + w_start, seg_s + w_end))
                    if j >= len(words):
                        break
                    i = max(i + 1, j - ov_words)

        idx = 0
        while idx < len(normalized_spans):
            cur_segs: list[tuple[str, int, int]] = []
            cur_toks = 0
            j = idx
            while j < len(normalized_spans):
                seg_text, seg_s, seg_e = normalized_spans[j]
                seg_toks = estimate_tokens(seg_text)
                if cur_segs and cur_toks + seg_toks > max_tokens:
                    break
                cur_segs.append((seg_text, seg_s, seg_e))
                cur_toks += seg_toks
                j += 1
                if cur_toks >= target_tokens:
                    break

            chunk_text = " ".join(s[0] for s in cur_segs).strip()
            if not chunk_text:
                idx = max(idx + 1, j)
                continue

            c_hash = hashlib.sha256(f"{sec_name}::{chunk_text}".encode("utf-8")).hexdigest()
            if c_hash not in seen_hashes:
                seen_hashes.add(c_hash)
                start_off = base_off + cur_segs[0][1]
                end_off = base_off + cur_segs[-1][2]
                page_no = find_page_for_quote(chunk_text[:120], pages or [])
                if page_no is None and section_pages:
                    page_no = section_pages.get(sec_name)
                tok_count = estimate_tokens(chunk_text)
                chunk_id = _make_chunk_id(user_id, paper_id, version_id, sec_name, global_idx, c_hash)
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        user_id=int(user_id),
                        paper_id=int(paper_id),
                        version_id=int(version_id),
                        chunk_index=global_idx,
                        section_name=sec_name,
                        page_number=page_no,
                        start_offset=start_off,
                        end_offset=end_off,
                        token_count=tok_count,
                        content_hash=c_hash,
                        text=chunk_text,
                    )
                )
                global_idx += 1

            if j >= len(normalized_spans):
                break

            # Step back to achieve ~overlap_tokens overlap while always advancing at least 1 span
            ov_acc = 0
            next_idx = j
            while next_idx > idx + 1 and ov_acc < overlap_tokens:
                next_idx -= 1
                ov_acc += estimate_tokens(normalized_spans[next_idx][0])
            idx = max(idx + 1, next_idx)

    return chunks
