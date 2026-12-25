"""Venue suitability: a match score, never an acceptance probability."""
from collections import Counter
from datetime import datetime, timezone, timedelta
from .config import SUITABILITY_WEIGHTS, AVAILABILITY_FRESHNESS_HOURS
from .analysis import words

AVAIL_SCORE = {"Open": 100, "Continuous submission": 100, "Upcoming": 80, "Closed": 20}


def venue_hits(related_works):
    c, titles = Counter(), {}
    for w in related_works or []:
        if w.get("venue_id"):
            c[w["venue_id"]] += 1
            titles.setdefault(w["venue_id"], []).append(w["title"])
    return c, titles


def credibility(v):
    def item(label, ok, detail):
        return {"label": label, "status": "ok" if ok else ("unknown" if ok is None else "warn"), "detail": detail}
    return [
        item("Has an ISSN", bool(v["issn_l"] or v["issn"]) or (None if v["type"] == "conference" else False),
             ", ".join(v["issn"][:2]) if v["issn"] else "No ISSN in OpenAlex"),
        item("Indexed in OpenAlex with output", v["works_count"] > 0, f"{v['works_count']:,} works recorded"),
        item("Listed in DOAJ (open-access index)", True if v["in_doaj"] else (None if not v["is_oa"] else False),
             "Listed" if v["in_doaj"] else ("Not an OA venue" if not v["is_oa"] else "Open access but not in DOAJ")),
        item("Publisher or host named", bool(v["publisher"]), v["publisher"] or "Unavailable"),
        item("Official website listed", bool(v["homepage"]), v["homepage"] or "Unavailable"),
        item("Fees", None, f"APC about ${v['apc_usd']:,} (OpenAlex)" if v["apc_usd"] else "Unavailable: check the publisher page"),
    ]


def score_venue(v, paper_terms, hits, titles, readiness, avail):
    reasons, gaps, unchecked = [], [], []
    n = hits.get(v["id"], 0)
    vterms = words(" ".join([v["name"] or "", " ".join(v["topics"])]))
    overlap = min(1.0, len(paper_terms & vterms) / max(1, min(len(paper_terms), 8)))
    scope = round(100 * (0.65 * min(1.0, n / 3) + 0.35 * overlap))
    if n:
        reasons.append(f"{n} of your retrieved related papers were published here.")
    if overlap:
        reasons.append("Venue name/topics share terms: " + ", ".join(sorted(paper_terms & vterms)[:5]) + ".")
    if not n and not overlap:
        gaps.append("No retrieved related paper appeared in this venue; scope fit is weak or unknown.")
    comps = {"scope": scope, "readiness": readiness, "contribution_fit": None, "formatting": None, "availability": None}
    if avail and avail["status"] in AVAIL_SCORE:
        comps["availability"] = AVAIL_SCORE[avail["status"]]
        if avail["status"] == "Closed":
            gaps.append("Official page indicates submissions are closed.")
    unchecked += ["Contribution/venue expectation fit (needs the venue's aims and a human read)",
                  "Formatting compatibility (needs the venue's template and author guidelines)"]
    if comps["availability"] is None:
        unchecked.append("Current submission availability (run a status check)")
    if readiness is None:
        unchecked.append("Research readiness (run the paper analysis)")
    assessed = {k: x for k, x in comps.items() if x is not None}
    wsum = sum(SUITABILITY_WEIGHTS[k] for k in assessed)
    total = round(sum(SUITABILITY_WEIGHTS[k] * x for k, x in assessed.items()) / wsum) if wsum else None
    return {"score": total, "coverage": wsum, "components": comps, "reasons": reasons,
            "mismatches": gaps, "unchecked": unchecked, "related_titles": titles.get(v["id"], [])[:3]}


def semantic_venue_alignment(
    paper_title: str,
    paper_abstract: str,
    venue_works: list[dict],
    *,
    db=None,
) -> dict:
    """Compute SPECTER2 semantic topic alignment between a manuscript and venue papers.

    Note: Topic similarity is NOT a journal acceptance probability.
    """
    if not venue_works or not (paper_title or paper_abstract):
        return {"used": False, "mean_similarity": None, "compared_works": 0}
    try:
        from . import scientific_embeddings

        docs = [{"title": paper_title or "", "abstract": paper_abstract or ""}] + [
            {"title": w.get("title") or "", "abstract": w.get("abstract") or "", "doi": w.get("doi")}
            for w in venue_works[:10]
        ]
        res = scientific_embeddings.embed_documents(docs, db=db)
        if not res or res[0].vector is None:
            return {"used": False, "mean_similarity": None, "compared_works": 0}
        sims = [
            max(0.0, scientific_embeddings.cosine_similarity(res[0].vector, r.vector))
            for r in res[1:]
            if r.vector is not None
        ]
        return {
            "used": True,
            "mean_similarity": round(sum(sims) / len(sims), 4) if sims else None,
            "compared_works": len(sims),
            "model": f"{res[0].model_name}+{res[0].adapter_name}",
        }
    except Exception:
        return {"used": False, "mean_similarity": None, "compared_works": 0}


def fresh(check):
    if not check:
        return None
    c = check.checked_at if check.checked_at.tzinfo else check.checked_at.replace(tzinfo=timezone.utc)
    return {"status": check.status, "source_url": check.source_url, "observed_deadline": check.observed_deadline,
            "evidence": check.evidence, "note": check.note, "checked_at": c.isoformat(),
            "stale": datetime.now(timezone.utc) - c > timedelta(hours=AVAILABILITY_FRESHNESS_HOURS)}
