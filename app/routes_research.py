from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session
from . import scholarly, availability, matching, embeddings, gaps as gap_engine
from .analysis import words
from .db import get_db
from .models import User, AvailabilityCheck
from .routes_core import get_paper
from .security import current_user

router = APIRouter(prefix="/api")


def _wrap(fn, *a, **k):
    try:
        return fn(*a, **k)
    except scholarly.ScholarlyError as e:
        raise HTTPException(502, str(e))


def load_related(db, p, refresh=False):
    v = p.versions[-1]
    cached = v.related
    if cached and not refresh:
        # Auto-invalidate legacy unfiltered caches or caches missing per-paper decisions
        diag = cached.get("retrieval_diagnostics") or {}
        if "decisions" in diag and cached.get("queries") != ["ANONYMOUS"]:
            return cached
    if v.status == "Failed":
        raise HTTPException(422, f"Manuscript text extraction failed: {v.error or 'Please upload a readable PDF or DOCX.'}")
    secs = v.sections or {}
    struct = (v.meta or {}).get("structured") or {}
    v.related = _wrap(
        scholarly.related_for,
        p.title,
        p.keywords,
        p.abstract,
        methodology=secs.get("method", "")[:1500] or struct.get("methodology_summary", ""),
        problem=struct.get("research_problem", ""),
        algorithms=struct.get("algorithms_models") or [],
    )
    db.commit()
    return v.related


@router.get("/discovery/status")
def discovery_status(u: User = Depends(current_user)):
    return {
        **embeddings.engine_status(),
        **scholarly.source_capabilities(),
        "sources": ["OpenAlex", "Crossref", "Semantic Scholar"],
    }


@router.get("/discovery/verify-doi")
def verify_doi_route(doi: str, u: User = Depends(current_user)):
    return _wrap(scholarly.verify_doi, doi)


@router.get("/papers/{pid}/related")
def related(pid: int, refresh: bool = False, u: User = Depends(current_user), db: Session = Depends(get_db)):
    return load_related(db, get_paper(db, u, pid), refresh)


@router.get("/papers/{pid}/similarity")
def similarity(pid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    rel = load_related(db, p)
    return embeddings.compute_multiaspect_similarity(p, rel.get("works") or [], db=db)


def candidate_gaps(p, rel, db: Session | None = None):
    works = rel.get("works") or []
    sim = embeddings.compute_multiaspect_similarity(p, works, db=db)
    data = gap_engine.detect_gaps(p, works, similarity=sim)
    v = p.versions[-1]
    meta = v.meta or {}
    data["queries"] = rel.get("queries") or []
    data["source_status"] = rel.get("source_status") or {}
    data["retrieval_diagnostics"] = rel.get("retrieval_diagnostics") or data.get("filter_diagnostics") or {}
    data["title_source"] = meta.get("title_source", "unknown")
    data["field_status"] = meta.get("field_status") or {}
    data["extraction_warnings"] = meta.get("warnings") or []
    return data


@router.get("/papers/{pid}/gaps")
def gaps(pid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    return candidate_gaps(p, load_related(db, p), db=db)


@router.get("/papers/{pid}/graph")
def graph(pid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    rel = load_related(db, p)
    gdata = gap_engine.detect_gaps(p, rel.get("works") or [])
    return gap_engine.build_relationship_graph(p, rel.get("works") or [], gdata)


def latest_check(db, venue_id):
    return db.scalar(
        select(AvailabilityCheck)
        .where(AvailabilityCheck.venue_key == venue_id)
        .order_by(AvailabilityCheck.checked_at.desc())
    )


def decorate(db, v):
    return {**v, "credibility": matching.credibility(v), "availability": matching.fresh(latest_check(db, v["id"]))}


@router.get("/venues/search")
def venue_search(q: str, type: str = "any", u: User = Depends(current_user), db: Session = Depends(get_db)):
    if len(q.strip()) < 2:
        raise HTTPException(400, "Enter at least two characters.")
    vt = None if type == "any" else type
    return {"query": q, "source": "OpenAlex", "venues": [decorate(db, v) for v in _wrap(scholarly.search_sources, q, vt)]}


@router.get("/papers/{pid}/venues")
def recommend(pid: int, type: str = "any", u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    rel = load_related(db, p)
    hits, titles = matching.venue_hits(rel["works"])
    ids = [i for i, _ in hits.most_common(12)]
    cands = {v["id"]: v for v in _wrap(scholarly.get_sources, ids)}
    if p.keywords:
        for v in _wrap(scholarly.search_sources, " ".join(p.keywords[:4]), None if type == "any" else type, 8):
            cands.setdefault(v["id"], v)
    cands = {k: v for k, v in cands.items() if v["type"] in ("journal", "conference") and (type == "any" or v["type"] == type)}
    terms = words(" ".join([p.title or "", " ".join(p.keywords), p.abstract or ""]))
    rep = p.versions[-1].report
    readiness = rep["overall"] if rep else None
    out = []
    for v in cands.values():
        v = decorate(db, v)
        a = v["availability"] if v["availability"] and not v["availability"]["stale"] else None
        v["suitability"] = matching.score_venue(v, terms, hits, titles, readiness, a)
        out.append(v)
    out.sort(key=lambda v: -(v["suitability"]["score"] or 0))
    return {
        "venues": out[:15],
        "readiness_used": readiness,
        "queries": rel["queries"],
        "note": "Suitability is a match score, not an acceptance probability.",
    }


class CheckIn(BaseModel):
    venue_id: str
    url: str


@router.post("/venues/check")
def check(body: CheckIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    res = availability.check_url(body.url.strip())
    row = AvailabilityCheck(
        venue_key=body.venue_id,
        status=res["status"],
        source_url=res["source_url"],
        observed_deadline=res["observed_deadline"],
        evidence=res["evidence"],
        note=res["note"],
    )
    db.add(row)
    db.commit()
    return matching.fresh(row)
