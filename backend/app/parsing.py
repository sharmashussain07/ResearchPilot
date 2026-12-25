"""Manuscript parsing: PDF/DOCX -> text, per-page map, sections, metadata, structured elements, references.

Preserves page numbers wherever possible (exact for PDF, None for DOCX) and
handles scanned PDFs, encrypted files, missing sections, and large documents safely.
"""
import re
from pathlib import Path

CANON = [
    ("abstract", r"abstract"),
    ("introduction", r"introduction|background and motivation|motivation"),
    ("related", r"related work|literature review|literature survey|review of literature|prior work|background|state of the art"),
    ("problem", r"problem statement|problem formulation|problem definition|research problem"),
    ("objectives", r"objectives?|research objectives?|aims and objectives"),
    ("research_questions", r"research questions?|hypotheses?"),
    ("method", r"method(?:s|ology)?|materials and methods|research methodology|theoretical framework|proposed (?:method|approach|framework|system|model)|approach|model description|system design"),
    ("dataset", r"data ?set(?:s)?|data collection|corpus|participants|materials|data description"),
    ("experimental_setup", r"experimental setup|experiment(?:al)? design|implementation details|evaluation protocol|setup"),
    ("results", r"results?(?: and discussion)?|experiments?|experimental results|experimental evaluation|empirical results|evaluation|findings"),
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


def _clean_pdf_text(raw: str) -> str:
    """Fix line-break and PDF-split hyphenation while preserving legitimate scientific hyphens."""
    txt = (raw or "").replace("\x00", "")
    # Join line-break hyphenation: "adenocarci-\nnoma" -> "adenocarcinoma"
    txt = re.sub(r"([a-z]{2,})-\s*\n\s*([a-z]{2,})", r"\1\2", txt)
    # Join mid-line broken-word hyphenation: "adenocarci- noma" or "im- ages" -> "adenocarcinoma", "images"
    # Preserves legitimate hyphens like "two-dimensional", "COVID-19", "state-of-the-art" (no space after hyphen)
    txt = re.sub(r"([a-z]{2,})-\s+([a-z]{2,})", r"\1\2", txt)
    return txt


def _strip_repeated_headers_footers(raw_pages: list[str]) -> list[str]:
    """Remove repeated running headers/footers and standalone page numbers across >=3 pages."""
    if len(raw_pages) < 3:
        return raw_pages
    from collections import Counter

    top_counts: Counter[str] = Counter()
    bot_counts: Counter[str] = Counter()
    page_lines = [p.splitlines() for p in raw_pages]
    for lines in page_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        for ln in non_empty[:2]:
            norm = re.sub(r"\d+", "#", ln)
            if 4 <= len(norm) <= 120:
                top_counts[norm] += 1
        for ln in non_empty[-2:]:
            norm = re.sub(r"\d+", "#", ln)
            if 4 <= len(norm) <= 120:
                bot_counts[norm] += 1

    thresh = max(3, int(len(raw_pages) * 0.4))
    bad_top = {k for k, v in top_counts.items() if v >= thresh}
    bad_bot = {k for k, v in bot_counts.items() if v >= thresh}

    cleaned: list[str] = []
    for lines in page_lines:
        out_lines: list[str] = []
        non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
        top_idx = set(non_empty_indices[:2])
        bot_idx = set(non_empty_indices[-2:])
        for i, ln in enumerate(lines):
            s = ln.strip()
            norm = re.sub(r"\d+", "#", s)
            if i in top_idx and norm in bad_top:
                continue
            if i in bot_idx and (norm in bad_bot or re.fullmatch(r"(?:page\s*)?\d+(?:\s*of\s*\d+)?", s, re.I)):
                continue
            out_lines.append(ln)
        cleaned.append("\n".join(out_lines))
    return cleaned


def _extract_fitz_page_reading_order(page) -> str:
    """Extract PyMuPDF page text respecting single- vs double-column reading order."""
    blocks = page.get_text("blocks") or []
    text_blocks = [b for b in blocks if len(b) >= 7 and b[6] == 0 and (b[4] or "").strip()]
    if not text_blocks:
        return page.get_text("text") or ""

    pw = float(page.rect.width or 600.0)
    mid = pw * 0.5
    left_blocks = [b for b in text_blocks if b[2] <= pw * 0.54]
    right_blocks = [b for b in text_blocks if b[0] >= pw * 0.46]
    # Detect genuine two-column layout on this page
    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        full_top = [b for b in text_blocks if b[0] < pw * 0.40 and b[2] > pw * 0.60 and b[1] < page.rect.height * 0.35]
        full_bot = [b for b in text_blocks if b[0] < pw * 0.40 and b[2] > pw * 0.60 and b[1] >= page.rect.height * 0.35]
        full_set = {id(b) for b in full_top + full_bot}
        col_left = sorted([b for b in left_blocks if id(b) not in full_set], key=lambda b: (b[1], b[0]))
        col_right = sorted([b for b in right_blocks if id(b) not in full_set], key=lambda b: (b[1], b[0]))
        ordered = (
            sorted(full_top, key=lambda b: b[1])
            + col_left
            + col_right
            + sorted(full_bot, key=lambda b: b[1])
        )
        return "\n".join(b[4].strip() for b in ordered)
    return page.get_text("text") or ""


def extract_text(path: Path) -> tuple[str, dict, list[dict]]:
    ext = path.suffix.lower()
    meta: dict = {}
    pages: list[dict] = []

    if ext == ".pdf":
        raw_pages: list[str] = []
        pdf_title = ""
        pdf_author = ""
        used_fitz = False
        try:
            import fitz  # PyMuPDF

            with fitz.open(str(path)) as doc:
                if doc.needs_pass or doc.is_encrypted:
                    raise ValueError("The PDF is password-protected. Please upload an unlocked copy.")
                raw_pages = [_clean_pdf_text(_extract_fitz_page_reading_order(page)) for page in doc]
                raw_pages = _strip_repeated_headers_footers(raw_pages)
                doc_meta = doc.metadata or {}
                pdf_title = str(doc_meta.get("title") or "").strip()
                pdf_author = str(doc_meta.get("author") or "").strip()
                used_fitz = True
                meta["pdf_extractor"] = "pymupdf"
        except ValueError:
            raise
        except Exception:
            used_fitz = False

        if not used_fitz:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            if reader.is_encrypted:
                raise ValueError("The PDF is password-protected. Please upload an unlocked copy.")
            raw_pages = [_clean_pdf_text(p.extract_text() or "") for p in reader.pages]
            raw_pages = _strip_repeated_headers_footers(raw_pages)
            info = reader.metadata
            if info and info.title:
                pdf_title = str(info.title).strip()
            if info and getattr(info, "author", None):
                pdf_author = str(info.author).strip()
            meta["pdf_extractor"] = "pypdf"

        # Multi-column heuristic check: if many lines are very short or have wide column gaps, try layout mode if cleaner
        if raw_pages and any("   " in ln for ln in raw_pages[0].splitlines()[:20]):
            meta["multi_column_hint"] = True
        meta["pages"] = len(raw_pages)
        for idx, pt in enumerate(raw_pages, start=1):
            pages.append({"page_no": idx, "text": pt})
        text = "\n".join(raw_pages)
        if pdf_title:
            meta["doc_title"] = pdf_title
        if pdf_author:
            meta["doc_author"] = pdf_author
        words_total = len(text.split())
        if words_total < 150 and len(raw_pages) > 0:
            # Optional OCR fallback when pytesseract + pdf2image are installed
            ocr_text_pages: list[str] = []
            try:
                from pdf2image import convert_from_path  # type: ignore
                import pytesseract  # type: ignore

                imgs = convert_from_path(str(path), first_page=1, last_page=min(15, len(raw_pages)))
                for img in imgs:
                    ocr_text_pages.append(pytesseract.image_to_string(img) or "")
            except Exception:
                ocr_text_pages = []
            if sum(len(p.split()) for p in ocr_text_pages) >= 150:
                pages = [{"page_no": idx, "text": pt} for idx, pt in enumerate(ocr_text_pages, start=1)]
                text = "\n".join(ocr_text_pages)
                meta["ocr_used"] = True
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
        if doc.core_properties.author:
            meta["doc_author"] = doc.core_properties.author.strip()
        if len(text.split()) < 150:
            raise ValueError("Very little readable text was found in the DOCX file.")
    else:
        raise ValueError("Unsupported file type. Only PDF and DOCX are supported.")

    return text, meta, pages


def split_sections_detailed(text: str, pages: list[dict]) -> tuple[dict, dict[str, int], dict[str, dict[str, int]]]:
    lines = text.splitlines(keepends=True)
    # Compute cumulative character start offset of each line in `text`
    line_starts: list[int] = []
    pos = 0
    for raw_ln in lines:
        line_starts.append(pos)
        pos += len(raw_ln)

    marks = []  # (line_idx, key, heading_text)
    for i, raw_ln in enumerate(lines):
        ln = raw_ln.rstrip("\r\n")
        if len(ln) > 70:
            continue
        m = HEAD_RE.match(ln)
        if m:
            key = canon_name(m.group("h"))
            if key:
                marks.append((i, key, ln.strip()))

    sections: dict[str, str] = {}
    section_pages: dict[str, int] = {}
    section_offsets: dict[str, dict[str, int]] = {}
    for n, (i, key, heading) in enumerate(marks):
        end = marks[n + 1][0] if n + 1 < len(marks) else len(lines)
        body_raw = "".join(lines[i + 1 : end])
        body = body_raw.strip()
        if key not in sections or len(body) > len(sections[key]):
            sections[key] = body
            start_char = line_starts[i + 1] if i + 1 < len(line_starts) else len(text)
            end_char = line_starts[end] if end < len(line_starts) else len(text)
            section_offsets[key] = {"start": start_char, "end": max(start_char, end_char)}
            pg = find_page_for_quote(heading + " " + body[:80], pages) or find_page_for_quote(body[:90], pages)
            if pg:
                section_pages[key] = pg
    return sections, section_pages, section_offsets


def split_sections_with_pages(text: str, pages: list[dict]) -> tuple[dict, dict[str, int]]:
    sections, section_pages, _ = split_sections_detailed(text, pages)
    return sections, section_pages


def find_authors(text: str, meta: dict | None = None, pages: list[dict] | None = None) -> list[str]:
    """Extract plausible author names from document metadata or page-1 header block (never fabricates)."""
    authors: list[str] = []
    doc_author = ((meta or {}).get("doc_author") or "").strip()
    if doc_author and not _INVALID_TITLE_PAT.search(doc_author) and "@" not in doc_author:
        for part in re.split(r"[;,|]|\band\b", doc_author):
            cleaned = re.sub(r"\s+", " ", part).strip(" .*†‡0123456789")
            if 3 <= len(cleaned) <= 60 and len(cleaned.split()) >= 2:
                authors.append(cleaned)
    if authors:
        return authors[:12]

    first_page = (pages[0].get("text", "") if pages else "") or (text or "")[:3000]
    for raw_ln in first_page.splitlines()[:25]:
        ln = re.sub(r"\s+", " ", raw_ln).strip()
        if not ln:
            continue
        if re.match(r"^(?:abstract|keywords?|key\s*words|index\s*terms|(?:1|I)[.)]?\s+introduction)\b", ln, re.I):
            break
        if _BOILERPLATE_LINE_PAT.search(ln) or _AFFILIATION_LINE_PAT.search(ln):
            continue
        # Look for comma/semicolon-separated short name-like spans
        if "," in ln or " and " in ln.lower():
            parts = [re.sub(r"[\d*†‡]+$", "", p).strip(" .") for p in re.split(r"[,;]|\band\b", ln)]
            name_like = [
                p for p in parts
                if 4 <= len(p) <= 45 and 2 <= len(p.split()) <= 4 and all(w[0].isupper() for w in p.split() if w and w[0].isalpha())
            ]
            if len(name_like) >= 2:
                return name_like[:12]
    return []


def split_sections(text: str) -> dict:
    """Backward-compatible helper."""
    secs, _ = split_sections_with_pages(text, [])
    return secs


def find_abstract(text: str, sections: dict) -> str:
    if sections.get("abstract"):
        return re.sub(r"\s+", " ", sections["abstract"])[:3500]
    m = re.search(
        r"(?:abstract|a\s+b\s+s\s+t\s+r\s+a\s+c\s+t)[\s:.\u2014\u2013-]+(.{120,3500}?)(?=\n\s*(?:index terms|keywords?|key words|(?:1|I)[.)]?\s+introduction)|\Z)",
        text,
        re.I | re.S,
    )
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def find_keywords(text: str) -> list[str]:
    m = re.search(r"(?:keywords?|key\s*words|index\s*terms)\s*[:\u2014\u2013-]\s*(.+?)(?=\n\s*\n|\n\s*(?:1|I)[.)]?\s+introduction|\Z)", text, re.I | re.S)
    if not m:
        return []
    block = re.sub(r"\s*\n\s*", " ", m.group(1).strip())[:320]
    parts = re.split(r"[;,\u00b7\u2022]", block)
    return [p.strip(" .") for p in parts if 2 < len(p.strip()) < 60][:12]


_INVALID_TITLE_PAT = re.compile(
    r"^(?:\(?\s*anonymous(?:\s+authors?)?\s*\)?|blind\s*review|double[- ]blind|"
    r"untitled(?:\s+document)?|no\s+title|microsoft\s+word.*|latex.*|"
    r"manuscript|research\s+paper|draft|paper|document|insert\s+title(?:\s+here)?|"
    r"title|author[s]?|none|n/?a)$|\.(docx?|pdf|tex|rtf|txt)$",
    re.I,
)

_BOILERPLATE_LINE_PAT = re.compile(
    r"^(?:abstract|keywords?|key\s*words|index\s*terms|introduction|\d+(?:\.\d+)*\s*$|"
    r"page\s+\d+|arxiv:|preprint|submitted\s+to|under\s+review|confidential|"
    r"©|copyright)|\b(?:corresponding\s+author|author\s+name)\b|https?://|^doi:",
    re.I,
)

_AFFILIATION_LINE_PAT = re.compile(
    r"\b(?:university|department(?:\s+of)?|institute(?:\s+of)?|institution|school\s+of|faculty\s+of|"
    r"hospital|laboratory|college(?:\s+of)?|orcid|gmail\.com|edu\.|ac\.|e-?mail)\b|@|\x7f|"
    r"\[(?:author|department|institution|affiliation|corresponding)",
    re.I,
)

_ALGO_MODEL_PAT = re.compile(
    r"\b(?:QCNN|Quantum[- ]Classical\s+Neural\s+Network|Quantum\s+(?:Convolutional\s+)?Neural\s+Network|"
    r"Convolutional\s+Neural\s+Network|CNN|Vision\s+Transformer|ViT|Swin\s+Transformer|"
    r"ResNet(?:-?\d+)?|DenseNet(?:-?\d+)?|EfficientNet(?:-?B\d)?|VGG(?:-?\d+)?|Inception(?:-?v\d)?|"
    r"U-?Net|MobileNet|YOLO|Transformer|BERT|RoBERTa|GPT|LSTM|GRU|GNN|GCN|GraphSAGE|GAT|"
    r"Diffusion\s+Model|GAN|VAE|Random\s+Forest|XGBoost|LightGBM|SVM|Support\s+Vector\s+Machine|"
    r"Grad-?CAM|SHAP|LIME|Reinforcement\s+Learning|Transfer\s+Learning|Contrastive\s+Learning|"
    r"Federated\s+Learning|Meta-?Learning|Self-Supervised\s+Learning|Attention\s+Mechanism)\b",
    re.I,
)


def is_valid_title(title: str | None) -> bool:
    """Return True if title looks like a real manuscript title rather than a placeholder/boilerplate."""
    if not title:
        return False
    t = re.sub(r"\s+", " ", title).strip(" .:-–—")
    if not (10 <= len(t) <= 260):
        return False
    if _INVALID_TITLE_PAT.search(t):
        return False
    # Reject bare filenames or paths
    if "/" in t or "\\" in t:
        return False
    # Reject emails / URLs / DOIs
    if "@" in t or re.search(r"https?://|^10\.\d{4,9}/", t, re.I):
        return False
    # Reject section headers like "ABSTRACT" or "1. INTRODUCTION"
    if canon_name(re.sub(r"^\d+(?:\.\d+)*[.)]?\s*", "", t)):
        return False
    alpha_words = re.findall(r"[A-Za-z]{2,}", t)
    if len(alpha_words) < 3:
        return False
    return True


def _clean_filename_title(filename: str) -> str:
    if not filename:
        return ""
    stem = Path(filename).stem
    # Strip trailing draft/version markers when turning a descriptive filename into a fallback title
    cleaned = re.sub(r"[_\-]+", " ", stem)
    cleaned = re.sub(r"\b(?:draft|final|v\d+|rev\d+|copy)\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if is_valid_title(cleaned) else ""


def _extract_first_page_title(text: str, pages: list[dict] | None = None) -> str:
    """Extract likely paper title from the top of page 1 before Abstract/Introduction."""
    first_page = (pages[0].get("text", "") if pages else "") or text[:4500]
    raw_lines = [re.sub(r"\s+", " ", ln).strip() for ln in first_page.splitlines()]

    # Collect pre-abstract lines
    pre_lines: list[str] = []
    for ln in raw_lines[:30]:
        if not ln:
            if pre_lines:
                pre_lines.append("")
            continue
        if re.match(r"^(?:abstract|keywords?|key\s*words|index\s*terms|(?:1|I)[.)]?\s+introduction)\b", ln, re.I):
            break
        if _BOILERPLATE_LINE_PAT.search(ln) or _AFFILIATION_LINE_PAT.search(ln):
            if pre_lines:
                pre_lines.append("")
            continue
        # Skip pure author-marker / superscript lines like "1, 2*" or "John Doe1, Jane Smith2"
        if re.fullmatch(r"[\d,\s*†‡]+", ln) or ("," in ln and len(ln.split(",")) >= 3 and len(ln) < 90 and not re.search(r"\b(?:for|using|with|via|based|analysis|detection|classification|learning)\b", ln, re.I)):
            if pre_lines:
                pre_lines.append("")
            continue
        pre_lines.append(ln)

    # Group contiguous non-empty lines and evaluate all 1..3 line spans
    groups: list[list[str]] = []
    cur: list[str] = []
    for ln in pre_lines:
        if not ln:
            if cur:
                groups.append(cur)
                cur = []
        else:
            cur.append(ln)
    if cur:
        groups.append(cur)

    blocks: list[tuple[int, str]] = []
    for g_idx, grp in enumerate(groups[:4]):
        for start in range(min(3, len(grp))):
            for span in (1, 2, 3):
                if start + span <= len(grp):
                    blocks.append((g_idx * 3 + start, " ".join(grp[start : start + span])))

    best = ""
    best_score = -1.0
    for pos_idx, blk in blocks:
        if not is_valid_title(blk):
            continue
        if "[" in blk and "]" in blk and re.search(r"\[(?:author|name|department|institution|email)", blk, re.I):
            continue
        words_cnt = len(blk.split())
        if words_cnt > 28:
            continue
        score = 10.0 - pos_idx * 1.2
        if 5 <= words_cnt <= 22:
            score += 3.0
        # Prefer complete multi-line title blocks over truncated single-line prefixes
        n_lines = blk.count("\n") + 1
        score += 0.4 * len(blk.split())
        if words_cnt >= 8:
            score += 1.5
        # Penalize titles ending on dangling prepositions/articles/conjunctions
        if re.search(r"\b(?:for|of|in|on|with|and|or|to|via|using|from|a|an|the|binary)\s*$", blk, re.I):
            score -= 4.0
        if not blk.endswith("."):
            score += 1.5
        if ":" in blk or "-" in blk:
            score += 0.5
        if score > best_score:
            best_score = score
            best = blk
    return best


def find_title_with_source(text: str, meta: dict, pages: list[dict] | None = None, filename: str = "") -> tuple[str, str]:
    """Extract paper title reliably without trusting '(ANONYMOUS)' or placeholder PDF metadata."""
    # 1. Prefer first-page structural title
    fp_title = _extract_first_page_title(text, pages)
    if fp_title:
        return fp_title, "first_page"

    # 2. Fall back to embedded PDF/DOCX metadata only if valid (rejects '(ANONYMOUS)', 'Untitled', etc.)
    dt = re.sub(r"\s+", " ", meta.get("doc_title", "") or "").strip()
    if is_valid_title(dt):
        return dt, "pdf_metadata"

    # 3. Fall back to descriptive filename if available
    fn_title = _clean_filename_title(filename)
    if fn_title:
        return fn_title, "filename_fallback"

    return "", "missing"


def find_title(text: str, meta: dict, pages: list[dict] | None = None, filename: str = "") -> str:
    title, _ = find_title_with_source(text, meta, pages=pages, filename=filename)
    return title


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


_DYNAMIC_TOOL_PAT = re.compile(
    r"\b(?:using|via|applying|with|employing|implemented\s+(?:in|with)|simulated\s+(?:in|with|using))\s+"
    r"(?:a|an|the)?\s*([A-Z][A-Za-z0-9\-]{1,24}(?:\s+[A-Z0-9][A-Za-z0-9\-]{1,20}){0,2})",
)

_DYNAMIC_DATASET_PAT = re.compile(
    r"\b(?:on|from|using|across)\s+(?:the\s+)?([A-Z][A-Za-z0-9\-]{2,24}(?:\s+[A-Z0-9][A-Za-z0-9\-]{1,20})?)\s+"
    r"(?:dataset|data\s*set|corpus|database|benchmark|survey|cohort|panel|archive|repository|index)\b",
)

_DOMAIN_STOP = {
    "this", "that", "with", "from", "into", "their", "there", "these", "those", "which", "where",
    "when", "while", "using", "used", "based", "paper", "study", "work", "research", "approach",
    "method", "methods", "methodology", "proposed", "propose", "present", "presents", "novel",
    "results", "result", "analysis", "evaluation", "performance", "data", "dataset", "experiments",
    "experimental", "problem", "challenge", "solution", "different", "various", "several",
    "abstract", "introduction", "conclusion", "future", "further", "across", "between", "within",
    "through", "over", "under", "however", "moreover", "therefore", "although", "show", "shows",
    "demonstrate", "achieve", "effective", "efficient", "significant", "model", "models", "system",
}


def infer_domain_profile(title: str, abstract: str, keywords: list[str], text: str) -> dict:
    """Dynamically infer the manuscript's research domain & subdomain keyphrases without a fixed domain whitelist."""
    from collections import Counter

    focus_text = " ".join([title or "", title or "", " ".join(keywords or []), abstract or "", text[:2500]])
    tokens = [
        t for t in re.findall(r"[a-z][a-z0-9\-]{2,}", focus_text.lower())
        if t not in _DOMAIN_STOP and not t.isdigit()
    ]
    # Build meaningful bigrams from title + abstract + keywords
    bi_source = " ".join([title or "", " ".join(keywords or []), abstract or ""])
    bi_tokens = re.findall(r"[a-z][a-z0-9\-]{2,}", bi_source.lower())
    bigrams = [
        f"{bi_tokens[i]} {bi_tokens[i + 1]}"
        for i in range(len(bi_tokens) - 1)
        if bi_tokens[i] not in _DOMAIN_STOP and bi_tokens[i + 1] not in _DOMAIN_STOP
    ]
    top_bigrams = [bg for bg, cnt in Counter(bigrams).most_common(6) if cnt >= 1]
    top_unigrams = [ug for ug, _ in Counter(tokens).most_common(10)]

    # Prefer explicit keywords + top bigrams for a concise, human-readable domain profile
    domain_phrases = list(dict.fromkeys([*(k.strip() for k in (keywords or [])[:4] if k.strip()), *top_bigrams[:4]]))[:6]
    primary_focus = domain_phrases[0] if domain_phrases else (" ".join(top_unigrams[:3]) if top_unigrams else "")
    return {
        "primary_focus": primary_focus,
        "domain_keyphrases": domain_phrases or top_unigrams[:5],
        "top_terms": top_unigrams[:10],
    }


def extract_structured_elements(text: str, sections: dict, abstract: str, title: str = "", keywords: list[str] | None = None) -> dict:
    """Identify research problem, objectives, questions, dataset info, experimental setup, and limitations."""
    intro = sections.get("introduction", "") or text[:5000]
    method = sections.get("method", "")
    results = sections.get("results", "")

    problem_txt = sections.get("problem", "") or " ".join(
        _first_matching_sentence(abstract + " " + intro, r"\b(problem|challenge|gap|limitation|lack|remains|open question)\b", 2)
    )
    explicit_obj_pat = r"\b(?:our\s+(?:main\s+|primary\s+|specific\s+)?objectives?|the\s+(?:main\s+|primary\s+)?aim\s+of\s+this|this\s+(?:paper|study|work)\s+aims\s+to|we\s+aim\s+to|research\s+objectives?|specific\s+objectives?|goal\s+of\s+this\s+(?:paper|study|work)|objectives?\s+of\s+this\s+(?:paper|study|work))\b"
    inferred_obj_pat = r"\b(?:we\s+(?:propose|present|introduce|develop|investigate|examine|evaluate)|this\s+(?:paper|study|work)\s+(?:proposes|presents|investigates|examines))\b"
    prior_obj_re = re.compile(r"\b(?:previous\s+(?:studies|work|authors)|prior\s+(?:work|studies)|et\s+al\.)\b", re.I)
    obj_source_text = " ".join([abstract, intro, method[:2500]]).strip()

    if sections.get("objectives"):
        obj_txt = sections.get("objectives", "")
        objectives_origin = "extracted"
    else:
        explicit_sents = [
            s for s in _first_matching_sentence(obj_source_text, explicit_obj_pat, 3)
            if not prior_obj_re.search(s) or re.search(r"\b(?:our|this\s+(?:paper|study|work)|we)\b", s, re.I)
        ][:2]
        if explicit_sents:
            obj_txt = " ".join(explicit_sents)
            objectives_origin = "extracted"
        else:
            inferred_sents = [
                s for s in _first_matching_sentence(obj_source_text, inferred_obj_pat, 3)
                if not prior_obj_re.search(s) or re.search(r"\b(?:our|this\s+(?:paper|study|work)|we)\b", s, re.I)
            ][:2]
            if inferred_sents:
                obj_txt = " ".join(inferred_sents)
                objectives_origin = "inferred"
            else:
                obj_txt = ""
                objectives_origin = "missing"
    rq_list = (
        [s.strip() for s in sections.get("research_questions", "").splitlines() if len(s.strip()) > 15][:5]
        or _first_matching_sentence(text, r"research question|hypothes[ie]s|\bRQ\s?\d", 4)
    )
    dyn_datasets = [m.strip() for m in _DYNAMIC_DATASET_PAT.findall(abstract + " " + method[:4000] + " " + results[:3000])]
    dataset_txt = sections.get("dataset", "")[:600] or " ".join(
        _first_matching_sentence(method + " " + results, r"\b(data ?set|corpus|participants|respondents|samples? collected|benchmark data|survey|panel|cohort)\b", 2)
    ) or (", ".join(dict.fromkeys(dyn_datasets[:4])) if dyn_datasets else "")
    setup_txt = sections.get("experimental_setup", "")[:600] or " ".join(
        _first_matching_sentence(method + " " + results, r"\b(hyper-?parameter|learning rate|batch size|train[/ -]test|split|cross-validation|baseline|hardware|GPU|implementation details|simulation|regression|specimen|protocol)\b", 2)
    )
    limits_txt = sections.get("limitations", "")[:600] or " ".join(
        _first_matching_sentence(text, r"\b(limitations?|threats to validity|shortcoming|constraints?)\b", 2)
    )
    future_txt = " ".join(
        _first_matching_sentence(
            (sections.get("conclusion", "") + " " + sections.get("limitations", "") + " " + text[-4000:]),
            r"\b(future work|future direction|in future|extend this|further (?:study|investigation|research)|promising direction)\b",
            2,
        )
    )
    algos_seen: list[str] = []
    for m in _ALGO_MODEL_PAT.findall(abstract + " " + method[:4000]):
        norm = m.upper() if len(m) <= 4 else m.strip()
        if norm.lower() not in {a.lower() for a in algos_seen}:
            algos_seen.append(norm)
    for m in _DYNAMIC_TOOL_PAT.findall(abstract + " " + method[:4000]):
        cand = m.strip(" .,:;")
        if 2 <= len(cand) <= 35 and cand.lower() not in _DOMAIN_STOP and cand.lower() not in {a.lower() for a in algos_seen}:
            algos_seen.append(cand)

    domain_profile = infer_domain_profile(title, abstract, keywords or [], text)

    metric_hits = re.findall(
        r"\b(accuracy|F1(?:-?score)?|precision|recall|ROC-?AUC|AUC|RMSE|MAE|MSE|R2|BLEU|ROUGE|"
        r"IoU|Dice|p-?value|confidence interval|standard deviation|effect size|elasticity|throughput|latency)\b",
        results + " " + abstract,
        re.I,
    )
    eval_metrics = list(dict.fromkeys(m.strip() for m in metric_hits))[:10]
    results_sum = " ".join(_first_matching_sentence(results or abstract, r"\b(achiev|improv|outperform|result|show|indicat|significant|accuracy|error|effect)\b", 2))

    return {
        "research_problem": problem_txt.strip()[:600],
        "research_objectives": obj_txt.strip()[:600],
        "objectives_origin": objectives_origin,
        "research_questions": rq_list,
        "methodology_summary": method.strip()[:600],
        "algorithms_models": algos_seen[:12],
        "dataset_info": dataset_txt.strip()[:600],
        "experimental_setup": setup_txt.strip()[:600],
        "evaluation_metrics": eval_metrics,
        "results_summary": results_sum.strip()[:600],
        "limitations_summary": limits_txt.strip()[:600],
        "future_work": future_txt.strip()[:600],
        "domain_profile": domain_profile,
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


def parse_manuscript(path: Path, filename: str = "") -> dict:
    text, meta, pages = extract_text(path)
    sections, section_pages, section_offsets = split_sections_detailed(text, pages)
    abstract = find_abstract(text, sections)
    keywords = find_keywords(text)
    title, title_source = find_title_with_source(text, meta, pages=pages, filename=filename or path.name)
    authors = find_authors(text, meta=meta, pages=pages)
    refs = parse_references(sections)
    structured = extract_structured_elements(text, sections, abstract, title=title, keywords=keywords)

    warnings = []
    if meta.get("low_text_density"):
        warnings.append("Low text density detected; some pages may be scanned images")
    if title_source == "missing":
        warnings.append("Could not reliably extract manuscript title; please enter or confirm the title.")
    elif title_source == "filename_fallback":
        warnings.append("PDF metadata and first page lacked a clear title; derived title from filename — please confirm.")
    for key in ("abstract", "introduction", "method", "results", "conclusion", "references"):
        if key == "abstract":
            if not abstract:
                warnings.append("No abstract found")
        elif key not in sections:
            warnings.append(f"No '{key}' heading detected")

    n_words = len(text.split())
    extraction_status = "ok"
    extraction_diagnostic = "Ready"
    if title_source == "missing" and not abstract:
        extraction_status = "failed"
        extraction_diagnostic = "Extraction failed"
    elif title_source in ("missing", "filename_fallback") or not abstract or meta.get("low_text_density") or n_words < 250:
        extraction_status = "partial"
        extraction_diagnostic = "Partial extraction"
    elif warnings:
        extraction_status = "ok"
        extraction_diagnostic = "Ready with warnings"

    field_status = {
        "title": "extracted" if title_source in ("first_page", "pdf_metadata") else ("inferred" if title_source == "filename_fallback" else "missing"),
        "abstract": "extracted" if abstract else "missing",
        "keywords": "extracted" if keywords else "missing",
        "methodology": "extracted" if sections.get("method") else ("inferred" if (structured.get("methodology_summary") or structured.get("algorithms_models")) else "missing"),
        "objectives": structured.get("objectives_origin") or ("extracted" if sections.get("objectives") else ("inferred" if structured.get("research_objectives") else "missing")),
    }

    # Store compact page snippets/lengths in meta (full page text truncated safely for large PDFs)
    page_store = [{"page_no": pg["page_no"], "text": pg["text"][:25000]} for pg in pages[:120]]

    return {
        "text": text,
        "meta": {
            **meta,
            "words": n_words,
            "warnings": warnings,
            "title_source": title_source,
            "extraction_status": extraction_status,
            "extraction_diagnostic": extraction_diagnostic,
            "field_status": field_status,
            "section_pages": section_pages,
            "section_offsets": section_offsets,
            "authors": authors,
            "structured": structured,
            "pages_data": page_store,
        },
        "sections": sections,
        "abstract": abstract,
        "keywords": keywords,
        "title": title,
        "authors": authors,
        "references": refs,
    }
