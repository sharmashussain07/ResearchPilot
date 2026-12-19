"""Manuscript parsing: PDF/DOCX -> text, per-page map, sections, metadata, structured elements, references.

Preserves page numbers wherever possible (exact for PDF, None for DOCX) and
handles scanned PDFs, encrypted files, missing sections, and large documents safely.
"""
import re
from pathlib import Path

CANON = [
    ("abstract", r"abstract"),
    ("introduction", r"introduction|background and motivation|motivation"),
    ("related", r"related work|literature review|review of literature|prior work|background|state of the art"),
    ("problem", r"problem statement|problem formulation|problem definition|research problem"),
    ("objectives", r"objectives?|research objectives?|aims and objectives"),
    ("research_questions", r"research questions?|hypotheses?"),
    ("method", r"method(?:s|ology)?|materials and methods|research methodology|proposed (?:method|approach|framework|system|model)|approach|model description|system design"),
    ("dataset", r"data ?set(?:s)?|data collection|corpus|participants|materials|data description"),
    ("experimental_setup", r"experimental setup|experiment(?:al)? design|implementation details|evaluation protocol|setup"),
    ("results", r"results?(?: and discussion)?|experiments?|experimental results|experimental evaluation|evaluation|findings"),
    ("discussion", r"discussion|analysis|implications"),
    ("limitations", r"limitations?|threats to validity|constraints"),
    ("conclusion", r"conclusions?(?: and future work)?|concluding remarks|summary(?: and future work)?"),
    ("references", r"references|bibliography|works cited"),
]

HEAD_RE = re.compile(
    r"^\s*(?:(?:\d+|[IVX]+)(?:\.\d+)*[.)]?\s+)?(?P<h>[A-Za-z][A-Za-z &/-]{2,60}?)\s*:?\s*$"
)


def canon_name(h: str) -> str | None:
    h = h.strip().lower()
    for key, pat in CANON:
        if re.fullmatch(pat, h):
            return key
    return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def find_page_for_quote(quote: str, pages: list[dict]) -> int | None:
    """Return 1-based page number where quote best appears, or None."""
    if not quote or not pages:
        return None
    needle = _norm(quote)
    if len(needle) < 12:
        return None
    # First try exact normalized substring match
    probe = needle[: min(len(needle), 90)]
    for pg in pages:
        if probe in _norm(pg.get("text", "")):
            return int(pg["page_no"])
    # Fallback: try shorter 45-char window from start or middle
    if len(needle) > 45:
        for start in (0, len(needle) // 3):
            sub = needle[start : start + 45]
            for pg in pages:
                if sub in _norm(pg.get("text", "")):
                    return int(pg["page_no"])
    return None


def verify_quote_in_text(quote: str, full_text: str, pages: list[dict] | None = None) -> tuple[bool, int | None]:
    """Verify that a quote genuinely appears in the manuscript text (whitespace-insensitive)."""
    needle = _norm(quote)
    if len(needle) < 10:
        return False, None
    # Strip trailing ellipsis added by truncation
    needle = needle.rstrip(".… ")
    hay = _norm(full_text)
    if needle in hay:
        return True, find_page_for_quote(quote, pages or [])
    # Check 80% token match on sliding window? Keep strict: require a 40-char exact normalized span
    if len(needle) >= 50:
        span = needle[:40]
        if span in hay:
            return True, find_page_for_quote(span, pages or [])
    return False, None


def extract_text(path: Path) -> tuple[str, dict, list[dict]]:
    ext = path.suffix.lower()
    meta: dict = {}
    pages: list[dict] = []

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError("The PDF is password-protected. Please upload an unlocked copy.")
        raw_pages = [(p.extract_text() or "").replace("\x00", "") for p in reader.pages]
        meta["pages"] = len(raw_pages)
        for idx, pt in enumerate(raw_pages, start=1):
            pages.append({"page_no": idx, "text": pt})
        text = "\n".join(raw_pages)
        info = reader.metadata
        if info and info.title:
            meta["doc_title"] = str(info.title).strip()
        words_total = len(text.split())
        if words_total < 150:
            if len(raw_pages) > 0:
                meta["is_scanned"] = True
                raise ValueError(
                    f"This PDF appears to be scanned or image-based ({words_total} words across {len(raw_pages)} pages). "
                    "Please run OCR before uploading."
                )
            raise ValueError("Very little readable text was found in the PDF.")
        if words_total < 40 * max(1, len(raw_pages)) and len(raw_pages) >= 3:
            meta["low_text_density"] = True
    elif ext == ".docx":
        from docx import Document

        doc = Document(str(path))
        lines = []
        for p in doc.paragraphs:
            t = p.text.strip()
            if t:
                lines.append(t)
        text = "\n".join(lines).replace("\x00", "")
        meta["tables"] = len(doc.tables)
        if doc.core_properties.title:
            meta["doc_title"] = doc.core_properties.title.strip()
        if len(text.split()) < 150:
            raise ValueError("Very little readable text was found in the DOCX file.")
    else:
        raise ValueError("Unsupported file type. Only PDF and DOCX are supported.")

    return text, meta, pages


def split_sections_with_pages(text: str, pages: list[dict]) -> tuple[dict, dict[str, int]]:
    lines = text.splitlines()
    marks = []  # (line_idx, key, heading_text)
    for i, ln in enumerate(lines):
        if len(ln) > 70:
            continue
        m = HEAD_RE.match(ln)
        if m:
            key = canon_name(m.group("h"))
            if key:
                marks.append((i, key, ln.strip()))

    sections: dict[str, str] = {}
    section_pages: dict[str, int] = {}
    for n, (i, key, heading) in enumerate(marks):
        end = marks[n + 1][0] if n + 1 < len(marks) else len(lines)
        body = "\n".join(lines[i + 1 : end]).strip()
        if key not in sections or len(body) > len(sections[key]):
            sections[key] = body
            pg = find_page_for_quote(heading + " " + body[:80], pages) or find_page_for_quote(body[:90], pages)
            if pg:
                section_pages[key] = pg
    return sections, section_pages


def split_sections(text: str) -> dict:
    """Backward-compatible helper."""
    secs, _ = split_sections_with_pages(text, [])
    return secs


def find_abstract(text: str, sections: dict) -> str:
    if sections.get("abstract"):
        return re.sub(r"\s+", " ", sections["abstract"])[:3500]
    m = re.search(
        r"abstract[\s:.\u2014\u2013-]+(.{120,3500}?)(?=\n\s*(?:index terms|keywords?|key words|(?:1|I)[.)]?\s+introduction)|\Z)",
        text,
        re.I | re.S,
    )
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def find_keywords(text: str) -> list[str]:
    m = re.search(r"(?:keywords?|key words|index terms)\s*[:\u2014\u2013-]\s*(.+)", text, re.I)
    if not m:
        return []
    parts = re.split(r"[;,\u00b7\u2022]", m.group(1).split("\n")[0])
    return [p.strip(" .") for p in parts if 2 < len(p.strip()) < 60][:12]


def find_title(text: str, meta: dict) -> str:
    dt = meta.get("doc_title", "")
    if dt and 10 <= len(dt) <= 250 and not re.search(r"\.(docx?|pdf|tex)$|^untitled|microsoft word", dt, re.I):
        return dt
    for ln in text.splitlines()[:14]:
        ln = ln.strip()
        if 12 <= len(ln) <= 220 and not re.match(r"(abstract|keywords|\d)", ln, re.I):
            return ln
    return ""


def _first_matching_sentence(text: str, pattern: str, limit: int = 1) -> list[str]:
    clean = re.sub(r"\s+", " ", text or "")
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", clean) if 20 < len(s) < 550]
    out = []
    for s in sents:
        if re.search(pattern, s, re.I):
            out.append(s[:320] + ("…" if len(s) > 320 else ""))
            if len(out) >= limit:
                break
    return out


def extract_structured_elements(text: str, sections: dict, abstract: str) -> dict:
    """Identify research problem, objectives, questions, dataset info, experimental setup, and limitations."""
    intro = sections.get("introduction", "") or text[:5000]
    method = sections.get("method", "")
    results = sections.get("results", "")

    problem_txt = sections.get("problem", "") or " ".join(
        _first_matching_sentence(abstract + " " + intro, r"\b(problem|challenge|gap|limitation|lack|remains|open question)\b", 2)
    )
    obj_txt = sections.get("objectives", "") or " ".join(
        _first_matching_sentence(
            abstract + " " + intro,
            r"\b(we (propose|present|introduce|develop|investigate|aim|examine)|this (paper|study|work) (proposes|presents|aims|investigates)|objective|aim of)\b",
            2,
        )
    )
    rq_list = (
        [s.strip() for s in sections.get("research_questions", "").splitlines() if len(s.strip()) > 15][:5]
        or _first_matching_sentence(text, r"research question|hypothes[ie]s|\bRQ\s?\d", 4)
    )
    dataset_txt = sections.get("dataset", "")[:600] or " ".join(
        _first_matching_sentence(method + " " + results, r"\b(data ?set|corpus|participants|respondents|samples? collected|benchmark data)\b", 2)
    )
    setup_txt = sections.get("experimental_setup", "")[:600] or " ".join(
        _first_matching_sentence(method + " " + results, r"\b(hyper-?parameter|learning rate|batch size|train[/ -]test|split|cross-validation|baseline|hardware|GPU|implementation details)\b", 2)
    )
    limits_txt = sections.get("limitations", "")[:600] or " ".join(
        _first_matching_sentence(text, r"\b(limitations?|threats to validity|shortcoming|future work)\b", 2)
    )

    return {
        "research_problem": problem_txt.strip()[:600],
        "research_objectives": obj_txt.strip()[:600],
        "research_questions": rq_list,
        "dataset_info": dataset_txt.strip()[:600],
        "experimental_setup": setup_txt.strip()[:600],
        "limitations_summary": limits_txt.strip()[:600],
    }


def parse_references(sections: dict) -> list[dict]:
    body = sections.get("references", "")
    if not body:
        return []
    if re.search(r"^\s*\[\d+\]", body, re.M):
        chunks = re.split(r"\n\s*(?=\[\d+\])", body)
    elif re.search(r"^\s*\d+\.\s", body, re.M):
        chunks = re.split(r"\n\s*(?=\d+\.\s)", body)
    else:
        chunks, cur = [], ""
        for ln in body.splitlines():
            if cur and re.search(r"(19|20)\d{2}", cur) and re.match(r"\s*[A-Z]", ln):
                chunks.append(cur)
                cur = ln
            else:
                cur = (cur + " " + ln).strip()
        if cur:
            chunks.append(cur)
    refs = []
    for c in chunks:
        c = re.sub(r"\s+", " ", c).strip()
        if len(c) < 20:
            continue
        years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-4]\d)\b", c)]
        doi_m = re.search(r"10\.\d{4,9}/\S+", c)
        refs.append({"text": c[:400], "year": max(years) if years else None, "doi": doi_m.group(0) if doi_m else None})
    return refs


def parse_manuscript(path: Path) -> dict:
    text, meta, pages = extract_text(path)
    sections, section_pages = split_sections_with_pages(text, pages)
    abstract = find_abstract(text, sections)
    keywords = find_keywords(text)
    title = find_title(text, meta)
    refs = parse_references(sections)
    structured = extract_structured_elements(text, sections, abstract)

    warnings = []
    if meta.get("low_text_density"):
        warnings.append("Low text density detected; some pages may be scanned images")
    for key in ("abstract", "introduction", "method", "results", "conclusion", "references"):
        if key == "abstract":
            if not abstract:
                warnings.append("No abstract found")
        elif key not in sections:
            warnings.append(f"No '{key}' heading detected")

    # Store compact page snippets/lengths in meta (full page text truncated safely for large PDFs)
    page_store = [{"page_no": pg["page_no"], "text": pg["text"][:25000]} for pg in pages[:120]]

    return {
        "text": text,
        "meta": {
            **meta,
            "words": len(text.split()),
            "warnings": warnings,
            "section_pages": section_pages,
            "structured": structured,
            "pages_data": page_store,
        },
        "sections": sections,
        "abstract": abstract,
        "keywords": keywords,
        "title": title,
        "references": refs,
    }
