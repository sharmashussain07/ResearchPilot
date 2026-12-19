"""Evidence-based scope alignment between a manuscript and venue metadata."""
import re
from datetime import datetime, timezone
from .analysis import words


SECTIONS = ("title", "abstract", "keywords", "introduction", "method", "results", "conclusion")


def _quotes(text: str, terms: set[str], limit: int = 2) -> list[str]:
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text or "")):
        lower = sentence.lower()
        if any(term in lower for term in terms):
            out.append(sentence[:260])
            if len(out) >= limit:
                break
    return out


def evaluate(paper_ctx: dict, venue: dict) -> dict:
    text = paper_ctx.get("text", "") or ""
    sections = paper_ctx.get("sections", {}) or {}
    title = paper_ctx.get("title", "") or ""
    abstract = paper_ctx.get("abstract", "") or ""
    keywords = paper_ctx.get("keywords", []) or []
    venue_terms = words(" ".join([venue.get("name", "") or "", " ".join(venue.get("topics", []) or [])]))
    paper_terms = words(" ".join([title, abstract, " ".join(keywords), text[:12000]]))
    overlap = sorted(paper_terms & venue_terms)
    missing = sorted(venue_terms - paper_terms)
    scope = round(100 * len(overlap) / max(1, min(len(venue_terms), 12))) if venue_terms else None

    evidence = []
    for term in overlap[:8]:
        quotes = _quotes(" ".join([title, abstract, text[:18000]]), {term}, 1)
        evidence.extend({"term": term, "quote": q, "source": "manuscript"} for q in quotes)

    official_url = venue.get("homepage") or ""
    official_verified = bool(official_url)
    recommendations = []
    for section in SECTIONS:
        section_text = title if section == "title" else abstract if section == "abstract" else \
            " ".join(keywords) if section == "keywords" else sections.get(
                {"introduction": "introduction", "method": "method", "results": "results",
                 "conclusion": "conclusion"}.get(section, section), "")
        if not section_text:
            issue = "This section or its content could not be verified."
            quote = ""
        elif missing and scope is not None and scope < 70:
            issue = "The section does not clearly demonstrate enough of the venue's identified research areas."
            quote = _quotes(section_text, set(overlap), 1)[0] if overlap and _quotes(section_text, set(overlap), 1) else ""
        else:
            continue
        recommendations.append({
            "section": section,
            "issue": issue,
            "why": "It affects whether reviewers can identify the manuscript's fit with the venue's stated topic metadata.",
            "manuscript_evidence": quote,
            "venue_evidence": ", ".join(missing[:8]) if missing else "No additional venue topic terms available.",
            "suggested_correction": (
                f"State the relevant domain or contribution explicitly in the {section} using accurate terms "
                "only when supported by the manuscript; do not add unsupported claims."
            ),
            "priority": "High" if section in ("title", "abstract", "introduction") else "Medium",
            "confidence": "medium" if section_text else "low",
            "human_verification_required": True,
        })

    return {
        "venue": {"id": venue.get("id"), "name": venue.get("name"), "homepage": official_url,
                  "topics": venue.get("topics", []) or []},
        "official_source": {
            "url": official_url,
            "information": "Venue name and research topics from OpenAlex source metadata.",
            "verification_status": "partially_verified" if official_verified else "unverified",
            "last_verification_date": datetime.now(timezone.utc).isoformat() if official_verified else None,
            "limitations": "Official aims-and-scope text was not retrieved. Topic alignment is provisional.",
        },
        "scope_score": scope,
        "coverage": 100 if overlap or venue_terms else 0,
        "matching_research_areas": overlap,
        "mismatched_or_missing_areas": missing[:20],
        "manuscript_evidence": evidence,
        "recommendations": recommendations,
        "confidence": "medium" if overlap and official_verified else "low",
        "assessment_limitations": [
            "This is transparent metadata-level alignment, not acceptance prediction.",
            "The venue's official aims-and-scope page was not guaranteed to provide a complete or current record.",
            "Human verification is required for every recommendation.",
        ],
    }
