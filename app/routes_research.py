from fastapi import APIRouter, Depends, HTTPException
from datetime import datetime, timezone, timedelta
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session
from . import scholarly, availability, matching, embeddings, gaps as gap_engine, novelty as novelty_engine
from .analysis import words
from .db import get_db
from .models import User, AvailabilityCheck, ScopeEvaluation, NoveltyRun
from .routes_core import get_paper
from .schemas import NoveltyAnalyzeRequest
from .security import current_user
from .scope import evaluate as evaluate_scope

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
        # Auto-invalidate legacy unfiltered caches or caches missing reconciled diagnostics
        diag = cached.get("retrieval_diagnostics") or {}
        if (
            "decisions" in diag
            and "duplicates_removed" in diag
            and "accepted_count" in diag
            and cached.get("queries") != ["ANONYMOUS"]
        ):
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


@router.get("/papers/{pid}/scope-guidance")
def scope_guidance(
    pid: int,
    venue_id: str,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    v = p.versions[-1]
    if v.status not in ("Ready", "Needs attention"):
        raise HTTPException(409, "The manuscript has not been extracted successfully.")
    venues = _wrap(scholarly.get_sources, [venue_id])
    if not venues:
        raise HTTPException(404, "Venue metadata was not found.")
    venue = venues[0]
    cached = db.scalar(
        select(ScopeEvaluation)
        .where(ScopeEvaluation.paper_id == p.id, ScopeEvaluation.version_id == v.id,
               ScopeEvaluation.venue_id == venue_id)
        .order_by(ScopeEvaluation.created_at.desc())
    )
    if cached:
        checked = cached.created_at
        if checked.tzinfo is None:
            checked = checked.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - checked < timedelta(hours=24):
            return cached.report

    ctx = {
        "text": v.text,
        "sections": v.sections,
        "title": p.title,
        "abstract": p.abstract,
        "keywords": p.keywords,
    }
    report = evaluate_scope(ctx, venue)
    row = ScopeEvaluation(
        paper_id=p.id,
        version_id=v.id,
        venue_id=venue_id,
        venue_name=venue.get("name", ""),
        official_url=venue.get("homepage", "") or "",
        verification_status=report["official_source"]["verification_status"],
        verified_at=datetime.now(timezone.utc) if venue.get("homepage") else None,
        score=report["scope_score"],
        coverage=report["coverage"],
        report=report,
    )
    db.add(row)
    db.commit()
    return report


@router.get("/papers/{pid}/scope-guidance/compare")
def compare_scope_guidance(
    pid: int,
    venue_id: str,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    rows = db.scalars(
        select(ScopeEvaluation)
        .where(ScopeEvaluation.paper_id == p.id, ScopeEvaluation.venue_id == venue_id)
        .order_by(ScopeEvaluation.created_at)
    ).all()
    if len(rows) < 2:
        raise HTTPException(409, "At least two manuscript versions must have scope assessments.")
    previous, latest = rows[-2], rows[-1]
    ps, ls = previous.report or {}, latest.report or {}
    pm, lm = set(ps.get("matching_research_areas", []) or []), set(ls.get("matching_research_areas", []) or [])
    return {
        "previous_score": previous.score,
        "latest_score": latest.score,
        "score_change": None if previous.score is None or latest.score is None else latest.score - previous.score,
        "corrected_alignment_areas": sorted(lm - pm),
        "remaining_mismatched_areas": sorted(set(ls.get("mismatched_or_missing_areas", []) or [])),
        "previous_report": ps,
        "latest_report": ls,
        "evidence_note": "Score changes are reported only from current manuscript and venue evidence.",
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


def _resolve_version(p, version_no: int | None):
    if version_no is not None:
        v = next((x for x in p.versions if x.version_no == version_no), None)
        if not v:
            raise HTTPException(404, f"Manuscript version v{version_no} not found.")
        return v
    return p.versions[-1]


@router.post("/papers/{pid}/novelty/analyze")
def analyze_novelty(
    pid: int,
    version: int | None = None,
    refresh: bool = False,
    body: NoveltyAnalyzeRequest | None = None,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    target_vno = body.version if (body and body.version is not None) else version
    do_refresh = bool((body.refresh if body else False) or refresh)
    v = _resolve_version(p, target_vno)
    if v.status not in ("Ready", "Needs attention"):
        raise HTTPException(409, "The manuscript has not been extracted successfully.")
    return novelty_engine.analyze_paper_novelty(db, paper=p, version=v, use_llm=True, refresh=do_refresh)


@router.post("/papers/{pid}/novelty/refresh")
def refresh_novelty(
    pid: int,
    version: int | None = None,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    v = _resolve_version(p, version)
    if v.status not in ("Ready", "Needs attention"):
        raise HTTPException(409, "The manuscript has not been extracted successfully.")
    return novelty_engine.analyze_paper_novelty(db, paper=p, version=v, use_llm=True, refresh=True)


@router.get("/papers/{pid}/novelty")
def get_novelty(
    pid: int,
    version: int | None = None,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    v = _resolve_version(p, version)
    latest = novelty_engine.get_latest_novelty(db, user_id=u.id, paper_id=p.id, version_id=v.id)
    history = db.scalars(
        select(NoveltyRun)
        .where(NoveltyRun.user_id == u.id, NoveltyRun.paper_id == p.id, NoveltyRun.version_id == v.id)
        .order_by(NoveltyRun.created_at.desc())
    ).all()
    if not latest:
        return {
            "status": "not_analyzed",
            "paper_id": p.id,
            "version_id": v.id,
            "version_no": v.version_no,
            "history": [],
        }
    return {
        **latest,
        "status": "ready",
        "history": [
            {
                "id": h.id,
                "version_no": h.version_no,
                "engine": h.engine,
                "overall_assessment": h.overall_assessment,
                "overall_score": h.overall_score,
                "confidence": h.confidence,
                "created_at": h.created_at.isoformat(),
            }
            for h in history[:10]
        ],
    }


@router.get("/papers/{pid}/novelty/comparisons")
def get_novelty_comparisons(
    pid: int,
    version: int | None = None,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    v = _resolve_version(p, version)
    latest = novelty_engine.get_latest_novelty(db, user_id=u.id, paper_id=p.id, version_id=v.id)
    if not latest:
        return {
            "status": "not_analyzed",
            "paper_id": p.id,
            "version_id": v.id,
            "closest_prior_work": [],
            "coverage": {},
        }
    return {
        "status": "ready",
        "paper_id": p.id,
        "version_id": v.id,
        "closest_prior_work": latest.get("closest_prior_work") or [],
        "coverage": latest.get("coverage") or {},
    }
