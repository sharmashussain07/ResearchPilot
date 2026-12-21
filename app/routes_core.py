import hashlib
import uuid
import zipfile
import jwt
from io import BytesIO
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request
from pydantic import BaseModel
from sqlalchemy import select, delete
from sqlalchemy.orm import Session
from . import analysis, llm, embeddings, vector_store, novelty as novelty_engine
from .config import UPLOAD_DIR, MAX_UPLOAD_MB, ALLOWED_EXT
from .db import get_db
from .models import (User, Paper, PaperVersion, AnalysisRun, Submission, SubmissionHistory,
                     RefreshToken, PasswordResetToken, RevokedAccessToken, PaperChunk)
from .parsing import parse_manuscript
from .schemas import AnalyzeRequest
from .security import (hash_password, verify_password, make_token, current_user,
                       increment_limited, clear_limit, make_refresh_token, refresh_expiry)
from .proxy import client_ip
from .emailer import deliver_password_reset
from .config import (AUTH_IP_LIMIT, AUTH_ACCOUNT_LIMIT, PASSWORD_RESET_LIMIT,
                     PASSWORD_RESET_MINUTES, SECRET_KEY, JWT_ISSUER, JWT_AUDIENCE)

router = APIRouter(prefix="/api")
STATUSES = ["Planned", "Preparing", "Submitted", "Under review", "Revision requested", "Accepted", "Rejected", "Published"]


# ---------- auth / profile
class RegisterIn(BaseModel):
    email: str
    password: str
    name: str = ""
    interests: list[str] = []


class LoginIn(BaseModel):
    email: str
    password: str


class RefreshIn(BaseModel):
    refresh_token: str


class PasswordResetRequestIn(BaseModel):
    email: str


class PasswordResetIn(BaseModel):
    token: str
    password: str


class ProfileIn(BaseModel):
    name: str | None = None
    affiliation: str | None = None
    interests: list[str] | None = None
    venue_type: str | None = None
    region: str | None = None


def user_out(u):
    return {"id": u.id, "email": u.email, "name": u.name, "affiliation": u.affiliation,
            "interests": u.interests, "venue_type": u.venue_type, "region": u.region}


@router.post("/auth/register")
def register(body: RegisterIn, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    if "@" not in email or len(body.password) < 8:
        raise HTTPException(400, "Use a valid email and a password of at least 8 characters.")
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists.")
    u = User(email=email, password_hash=hash_password(body.password), name=body.name.strip(), interests=body.interests)
    db.add(u); db.commit()
    raw, digest = make_refresh_token()
    db.add(RefreshToken(user_id=u.id, token_hash=digest, expires_at=refresh_expiry()))
    db.commit()
    return {"token": make_token(u.id), "refresh_token": raw, "user": user_out(u)}


@router.post("/auth/login")
def login(request: Request, body: LoginIn, db: Session = Depends(get_db)):
    ip = client_ip(request)
    email = body.email.strip().lower()
    ip_allowed, _ = increment_limited(db, "login-ip", ip, AUTH_IP_LIMIT)
    account_allowed, _ = increment_limited(db, "login-account", email, AUTH_ACCOUNT_LIMIT)
    if not ip_allowed or not account_allowed:
        raise HTTPException(429, "Too many login attempts. Please try again later.")
    u = db.scalar(select(User).where(User.email == body.email.strip().lower()))
    if not u or not verify_password(body.password, u.password_hash):
        raise HTTPException(401, "Email or password is incorrect.")
    clear_limit(db, "login-ip", ip)
    clear_limit(db, "login-account", email)
    raw, digest = make_refresh_token()
    db.add(RefreshToken(user_id=u.id, token_hash=digest, expires_at=refresh_expiry()))
    db.commit()
    return {"token": make_token(u.id), "refresh_token": raw, "user": user_out(u)}


@router.post("/auth/refresh")
def refresh(body: RefreshIn, db: Session = Depends(get_db)):
    digest = hashlib.sha256(body.refresh_token.encode()).hexdigest()
    row = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == digest))
    now = datetime.now(timezone.utc)
    expires = row.expires_at if row and row.expires_at.tzinfo else (row.expires_at.replace(tzinfo=timezone.utc) if row else now)
    if not row or row.revoked_at or expires <= now:
        raise HTTPException(401, "Session expired. Sign in again.")
    row.revoked_at = now
    raw, new_digest = make_refresh_token()
    row.replaced_by_hash = new_digest
    db.add(RefreshToken(user_id=row.user_id, token_hash=new_digest, expires_at=refresh_expiry()))
    db.commit()
    return {"token": make_token(row.user_id), "refresh_token": raw}


@router.post("/auth/logout")
def logout(request: Request, body: RefreshIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    digest = hashlib.sha256(body.refresh_token.encode()).hexdigest()
    row = db.scalar(select(RefreshToken).where(RefreshToken.token_hash == digest, RefreshToken.user_id == u.id))
    if row:
        row.revoked_at = datetime.now(timezone.utc)
        db.commit()
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        data = jwt.decode(
            authorization[7:], SECRET_KEY, algorithms=["HS256"],
            issuer=JWT_ISSUER, audience=JWT_AUDIENCE,
            options={"require": ["sub", "exp", "jti"]},
        )
        db.add(RevokedAccessToken(
            jti=data["jti"],
            user_id=u.id,
            expires_at=datetime.fromtimestamp(data["exp"], tz=timezone.utc),
        ))
        db.commit()
    return {"logged_out": True}


@router.post("/auth/password-reset/request")
def password_reset_request(request: Request, body: PasswordResetRequestIn, db: Session = Depends(get_db)):
    ip = client_ip(request)
    ip_allowed, _ = increment_limited(db, "password-reset-ip", ip, PASSWORD_RESET_LIMIT)
    if not ip_allowed:
        raise HTTPException(429, "Too many password reset requests. Please try again later.")
    email = body.email.strip().lower()
    u = db.scalar(select(User).where(User.email == email))
    if u:
        raw, digest = make_refresh_token()
        for old in db.scalars(select(PasswordResetToken).where(
            PasswordResetToken.user_id == u.id,
            PasswordResetToken.used_at.is_(None),
        )):
            old.used_at = datetime.now(timezone.utc)
        db.add(PasswordResetToken(
            user_id=u.id,
            token_hash=digest,
            expires_at=datetime.now(timezone.utc).replace(microsecond=0)
            + timedelta(minutes=PASSWORD_RESET_MINUTES),
        ))
        db.commit()
        try:
            deliver_password_reset(email, raw)
        except Exception:
            # The generic API response is intentional. Delivery errors are logged by
            # infrastructure/monitoring without exposing reset tokens.
            import logging
            logging.getLogger("researchpilot.password_reset").exception(
                "Password reset delivery failed for a registered account"
            )
    return {"message": "If the account exists, password reset instructions have been sent."}


@router.post("/auth/password-reset/confirm")
def password_reset_confirm(body: PasswordResetIn, db: Session = Depends(get_db)):
    if len(body.password) < 8:
        raise HTTPException(400, "Use a password of at least 8 characters.")
    digest = hashlib.sha256(body.token.encode()).hexdigest()
    row = db.scalar(select(PasswordResetToken).where(PasswordResetToken.token_hash == digest))
    now = datetime.now(timezone.utc)
    expires = row.expires_at if row and row.expires_at.tzinfo else (row.expires_at.replace(tzinfo=timezone.utc) if row else now)
    if not row or row.used_at or expires <= now:
        raise HTTPException(400, "The password reset link is invalid or expired.")
    u = db.get(User, row.user_id)
    if not u:
        raise HTTPException(400, "The password reset link is invalid.")
    u.password_hash = hash_password(body.password)
    row.used_at = now
    for reset in db.scalars(select(PasswordResetToken).where(
        PasswordResetToken.user_id == u.id,
        PasswordResetToken.used_at.is_(None),
    )):
        reset.used_at = now
    for token in db.scalars(select(RefreshToken).where(RefreshToken.user_id == u.id)):
        token.revoked_at = now
    db.commit()
    return {"reset": True}


@router.get("/me")
def me(u: User = Depends(current_user)):
    return user_out(u)


@router.patch("/me")
def update_me(body: ProfileIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(u, k, v)
    db.commit()
    return user_out(u)


@router.delete("/me")
def delete_me(u: User = Depends(current_user), db: Session = Depends(get_db)):
    for p in db.scalars(select(Paper).where(Paper.user_id == u.id)):
        for v in p.versions:
            Path(v.path).unlink(missing_ok=True)
        db.delete(p)
    for s in db.scalars(select(Submission).where(Submission.user_id == u.id)):
        db.delete(s)
    db.execute(delete(PaperChunk).where(PaperChunk.user_id == u.id))
    db.delete(u); db.commit()
    vector_store.delete_user_vectors(user_id=u.id)
    return {"deleted": True}


# ---------- papers
def get_paper(db, user, pid) -> Paper:
    p = db.get(Paper, pid)
    if not p or p.user_id != user.id:
        raise HTTPException(404, "Paper not found.")
    return p


def version_out(v, full=False):
    d = {"id": v.id, "version_no": v.version_no, "filename": v.filename, "status": v.status, "error": v.error,
         "warnings": v.meta.get("warnings", []), "words": v.meta.get("words"), "n_references": len(v.references),
         "section_keys": list(v.sections.keys()), "created_at": v.created_at.isoformat(),
         "overall": v.report["overall"] if v.report else None,
         "analyzed": bool(v.report)}
    if full:
        d["report"] = v.report
    return d


def paper_out(p, full=False):
    latest = p.versions[-1] if p.versions else None
    d = {"id": p.id, "title": p.title, "abstract": p.abstract, "keywords": p.keywords,
         "created_at": p.created_at.isoformat(), "latest": version_out(latest, full) if latest else None}
    if full:
        d["versions"] = [version_out(v) for v in p.versions]
    return d


async def ingest(file: UploadFile) -> tuple[Path, str]:
    safe_name = Path(file.filename or "upload").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, "Only PDF and DOCX files are supported.")
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    total = 0
    try:
        with path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
                out.write(chunk)
        with path.open("rb") as probe:
            magic = probe.read(4)
    except HTTPException:
        path.unlink(missing_ok=True)
        raise
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "The upload could not be read.")
    if (ext == ".pdf" and magic != b"%PDF") or (ext == ".docx" and magic != b"PK\x03\x04"):
        path.unlink(missing_ok=True)
        raise HTTPException(400, "The file content does not match its extension.")
    if ext == ".docx":
        try:
            with zipfile.ZipFile(str(path), "r") as zf:
                infos = zf.infolist()
                if len(infos) > 1000:
                    raise ValueError("Too many archive entries.")
                unpacked = 0
                for info in infos:
                    name = info.filename.replace("\\", "/")
                    if name.startswith("/") or ".." in Path(name).parts:
                        raise ValueError("Unsafe archive path.")
                    if info.file_size > 20 * 1024 * 1024:
                        raise ValueError("Archive entry is too large.")
                    if info.compress_size and info.file_size / info.compress_size > 100:
                        raise ValueError("Suspicious compression ratio.")
                    unpacked += info.file_size
                    if unpacked > 50 * 1024 * 1024:
                        raise ValueError("Archive expands beyond the size limit.")
                    if info.filename == "[Content_Types].xml":
                        continue
                required = {"[Content_Types].xml", "word/document.xml"}
                if not required.issubset({i.filename for i in infos}):
                    raise ValueError("DOCX document structure is missing.")
        except (zipfile.BadZipFile, ValueError) as e:
            path.unlink(missing_ok=True)
            raise HTTPException(400, f"Invalid or unsafe DOCX archive: {str(e)}")
    return path, safe_name


def fill_version(v: PaperVersion):
    v.status = "Extracting"
    try:
        parsed = parse_manuscript(Path(v.path), filename=v.filename or "")
    except Exception as e:
        v.status, v.error = "Failed", str(e)[:300]
        return None
    v.text, v.sections, v.references, v.meta = parsed["text"], parsed["sections"], parsed["references"], parsed["meta"]
    v.status = "Needs attention" if parsed["meta"]["warnings"] else "Ready"
    return parsed


@router.post("/papers")
async def upload(file: UploadFile = File(...), u: User = Depends(current_user), db: Session = Depends(get_db)):
    path, name = await ingest(file)
    p = Paper(user_id=u.id)
    v = PaperVersion(version_no=1, filename=name, path=str(path))
    p.versions.append(v)
    parsed = fill_version(v)
    if parsed:
        p.title, p.abstract, p.keywords = parsed["title"], parsed["abstract"], parsed["keywords"]
    db.add(p); db.commit()
    if v.status in ("Ready", "Needs attention") and (v.text or "").strip():
        try:
            embeddings.index_manuscript_version(db, user_id=u.id, paper_id=p.id, version=v)
        except Exception:
            pass
    return paper_out(p, full=True)


@router.post("/papers/{pid}/versions")
async def new_version(pid: int, file: UploadFile = File(...), u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    path, name = await ingest(file)
    v = PaperVersion(version_no=p.versions[-1].version_no + 1, filename=name, path=str(path))
    p.versions.append(v)
    parsed = fill_version(v)
    if parsed:
        p.title = p.title or parsed["title"]
        p.abstract = parsed["abstract"] or p.abstract
        p.keywords = p.keywords or parsed["keywords"]
    db.commit()
    if v.status in ("Ready", "Needs attention") and (v.text or "").strip():
        try:
            embeddings.index_manuscript_version(db, user_id=u.id, paper_id=p.id, version=v)
        except Exception:
            pass
    return paper_out(p, full=True)


@router.get("/papers")
def list_papers(q: str = "", u: User = Depends(current_user), db: Session = Depends(get_db)):
    ps = db.scalars(select(Paper).where(Paper.user_id == u.id).order_by(Paper.created_at.desc())).all()
    ql = q.lower().strip()
    return [paper_out(p) for p in ps if not ql or ql in (p.title or "").lower() or ql in " ".join(p.keywords).lower()
            or any(ql in v.filename.lower() for v in p.versions)]


@router.get("/papers/{pid}")
def paper(pid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    return paper_out(get_paper(db, u, pid), full=True)


class MetaIn(BaseModel):
    title: str | None = None
    abstract: str | None = None
    keywords: list[str] | None = None


@router.patch("/papers/{pid}")
def edit_meta(pid: int, body: MetaIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    updates = body.model_dump(exclude_none=True)
    for k, v in updates.items():
        setattr(p, k, v)
    # Invalidate cached literature when paper metadata changes so searches stay accurate
    if updates and p.versions:
        p.versions[-1].related = None
    db.commit()
    return paper_out(p, full=True)


@router.delete("/papers/{pid}")
def delete_paper(pid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    for v in p.versions:
        Path(v.path).unlink(missing_ok=True)
    db.execute(delete(PaperChunk).where(PaperChunk.paper_id == p.id))
    db.delete(p); db.commit()
    vector_store.delete_paper_vectors(user_id=u.id, paper_id=p.id)
    return {"deleted": True}


def analysis_ctx(p: Paper, v: PaperVersion):
    return {"text": v.text, "sections": v.sections, "references": v.references,
            "abstract": p.abstract, "keywords": p.keywords, "title": p.title, "meta": v.meta or {}}


def run_out(r: AnalysisRun, full: bool = False):
    d = {
        "id": r.id, "paper_id": r.paper_id, "version_id": r.version_id, "version_no": r.version_no,
        "engine": r.engine, "analysis_version": r.analysis_version,
        "overall": r.overall, "coverage": r.coverage, "band": r.band,
        "weights": r.weights, "created_at": r.created_at.isoformat(),
    }
    if full:
        d["report"] = r.report
    return d


@router.get("/analysis/status")
def analysis_status(u: User = Depends(current_user)):
    return llm.status_info()


@router.post("/papers/{pid}/analyze")
def analyze(
    pid: int,
    version: int | None = None,
    mode: str = "auto",
    body: AnalyzeRequest | None = None,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    target_version = (body.version if body and body.version is not None else version)
    target_mode = (body.mode if body else mode) or "auto"
    weights_override = body.weights if body else None
    v = next((x for x in p.versions if x.version_no == target_version), None) if target_version else p.versions[-1]
    if not v or v.status not in ("Ready", "Needs attention"):
        raise HTTPException(409, "The manuscript has not been extracted successfully.")
    related = (v.related or {}).get("works")
    rep = analysis.run(analysis_ctx(p, v), related, mode=target_mode, weights_override=weights_override)
    try:
        nov_data = novelty_engine.analyze_paper_novelty(
            db,
            paper=p,
            version=v,
            use_llm=(target_mode != "rules"),
            refresh=False,
        )
    except Exception:
        nov_data = novelty_engine.get_latest_novelty(db, user_id=u.id, paper_id=p.id, version_id=v.id)

    if nov_data:
        cov = nov_data.get("coverage") or {}
        rep["novelty_assessment"] = {
            "classification": nov_data.get("overall_assessment", "insufficient_evidence"),
            "overall_label": nov_data.get("overall_label", "Insufficient Literature Evidence"),
            "overall_score": nov_data.get("overall_score"),
            "confidence": nov_data.get("confidence", "low"),
            "literature_count": cov.get("relevant_papers_selected", 0),
            "summary": nov_data.get("summary", ""),
            "contributions": (nov_data.get("contributions") or [])[:5],
            "closest_prior_work": (nov_data.get("closest_prior_work") or [])[:5],
            "recommendations": (nov_data.get("recommendations") or [])[:5],
            "suggested_contribution_paragraph": nov_data.get("suggested_contribution_paragraph", ""),
            "coverage": cov,
        }
        # Keep single source of truth on the Novelty & Contribution dimension
        for cat in rep.get("categories") or []:
            if cat.get("key") == "novelty":
                cat["confidence"] = nov_data.get("confidence", cat.get("confidence", "low"))
                if nov_data.get("summary"):
                    cat["rationale"] = nov_data["summary"]
                    cat["explanation"] = nov_data["summary"]
                if nov_data.get("overall_score") is not None and cat.get("score") is not None:
                    # Anchor category score to unified novelty assessment when supported
                    cat["score"] = round((cat["score"] + nov_data["overall_score"]) / 2)
    v.report = rep
    run_row = AnalysisRun(
        paper_id=p.id,
        version_id=v.id,
        version_no=v.version_no,
        engine=rep.get("engine", "rules-2.0"),
        analysis_version=rep.get("analysis_version", "ai-2.0"),
        overall=rep.get("overall"),
        coverage=rep.get("coverage", 0),
        band=rep.get("band"),
        weights=rep.get("weights", {}),
        report=rep,
    )
    db.add(run_row)
    db.commit()
    out = paper_out(p, full=True)
    out["analysis_run_id"] = run_row.id
    return out


@router.get("/papers/{pid}/reports")
def list_reports(pid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    rows = db.scalars(
        select(AnalysisRun).where(AnalysisRun.paper_id == p.id).order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
    ).all()
    return [run_out(r) for r in rows]


@router.get("/papers/{pid}/reports/{rid}")
def get_report(pid: int, rid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    r = db.get(AnalysisRun, rid)
    if not r or r.paper_id != p.id:
        raise HTTPException(404, "Analysis report not found.")
    return run_out(r, full=True)


@router.get("/papers/{pid}/compare")
def compare_paper_reports(
    pid: int,
    from_report: int | None = None,
    to_report: int | None = None,
    from_version: int | None = None,
    to_version: int | None = None,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    if from_report and to_report:
        r1 = db.get(AnalysisRun, from_report)
        r2 = db.get(AnalysisRun, to_report)
        if not r1 or not r2 or r1.paper_id != p.id or r2.paper_id != p.id:
            raise HTTPException(404, "One or both reports were not found.")
        return analysis.compare_reports(r1.report, r2.report, r1.version_no, r2.version_no, r1.id, r2.id)
    if from_version and to_version:
        v1 = next((x for x in p.versions if x.version_no == from_version), None)
        v2 = next((x for x in p.versions if x.version_no == to_version), None)
        if not v1 or not v2 or not v1.report or not v2.report:
            raise HTTPException(404, "Both versions must exist and have completed analyses.")
        return analysis.compare_reports(v1.report, v2.report, v1.version_no, v2.version_no)
    # Default: compare the two most recent saved analysis runs
    rows = db.scalars(
        select(AnalysisRun).where(AnalysisRun.paper_id == p.id).order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
    ).all()
    if len(rows) < 2:
        raise HTTPException(409, "At least two analysis runs are required to compare improvements.")
    latest, prev = rows[0], rows[1]
    return analysis.compare_reports(prev.report, latest.report, prev.version_no, latest.version_no, prev.id, latest.id)


@router.get("/papers/{pid}/reviewer")
def reviewer(pid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    p = get_paper(db, u, pid)
    if not p.versions[-1].report:
        raise HTTPException(409, "Run the analysis first.")
    return analysis.reviewer_questions(p.versions[-1].report)


# ---------- submissions
class SubIn(BaseModel):
    paper_id: int | None = None
    version_no: int | None = None
    venue_name: str
    venue_key: str = ""
    portal_url: str = ""
    status: str = "Planned"
    submitted_on: str = ""
    deadline: str = ""
    reminder_on: str = ""
    notes: str = ""


class SubPatch(BaseModel):
    status: str | None = None
    submitted_on: str | None = None
    deadline: str | None = None
    reminder_on: str | None = None
    notes: str | None = None
    portal_url: str | None = None
    note: str = ""


def sub_out(s, db=None):
    return {"id": s.id, "paper_id": s.paper_id, "version_no": s.version_no, "venue_name": s.venue_name,
            "venue_key": s.venue_key, "portal_url": s.portal_url, "status": s.status, "submitted_on": s.submitted_on,
            "deadline": s.deadline, "reminder_on": s.reminder_on, "notes": s.notes,
            "history": [{"status": h.status, "note": h.note, "at": h.at.isoformat()} for h in s.history]}


def check_status(x):
    if x not in STATUSES:
        raise HTTPException(400, "Unknown status.")


def check_date(x):
    if x:
        try:
            date.fromisoformat(x)
        except ValueError:
            raise HTTPException(400, "Dates must be YYYY-MM-DD.")


@router.get("/submissions")
def subs(u: User = Depends(current_user), db: Session = Depends(get_db)):
    return [sub_out(s) for s in db.scalars(select(Submission).where(Submission.user_id == u.id).order_by(Submission.created_at.desc()))]


@router.post("/submissions")
def add_sub(body: SubIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    check_status(body.status)
    for d in (body.submitted_on, body.deadline, body.reminder_on):
        check_date(d)
    if body.paper_id:
        get_paper(db, u, body.paper_id)
    s = Submission(user_id=u.id, **body.model_dump())
    s.history.append(SubmissionHistory(status=s.status, note="Created"))
    db.add(s); db.commit()
    return sub_out(s)


@router.patch("/submissions/{sid}")
def patch_sub(sid: int, body: SubPatch, u: User = Depends(current_user), db: Session = Depends(get_db)):
    s = db.get(Submission, sid)
    if not s or s.user_id != u.id:
        raise HTTPException(404, "Submission not found.")
    data = body.model_dump(exclude_none=True)
    note = data.pop("note", "")
    for d in ("submitted_on", "deadline", "reminder_on"):
        check_date(data.get(d, ""))
    if "status" in data:
        check_status(data["status"])
        if data["status"] != s.status:
            s.history.append(SubmissionHistory(status=data["status"], note=note))
    for k, v in data.items():
        setattr(s, k, v)
    db.commit()
    return sub_out(s)


@router.delete("/submissions/{sid}")
def del_sub(sid: int, u: User = Depends(current_user), db: Session = Depends(get_db)):
    s = db.get(Submission, sid)
    if not s or s.user_id != u.id:
        raise HTTPException(404, "Submission not found.")
    db.delete(s); db.commit()
    return {"deleted": True}


@router.get("/dashboard")
def dashboard(u: User = Depends(current_user), db: Session = Depends(get_db)):
    papers = [paper_out(p) for p in db.scalars(select(Paper).where(Paper.user_id == u.id).order_by(Paper.created_at.desc()))]
    subs_ = db.scalars(select(Submission).where(Submission.user_id == u.id)).all()
    today = date.today().isoformat()
    upcoming = sorted([{"venue_name": s.venue_name, "deadline": s.deadline, "reminder_on": s.reminder_on, "id": s.id, "status": s.status}
                       for s in subs_ if (s.deadline and s.deadline >= today) or (s.reminder_on and s.reminder_on >= today)],
                      key=lambda x: x["deadline"] or x["reminder_on"])
    due = [x for x in upcoming if x["reminder_on"] and x["reminder_on"] <= today]
    return {"papers": papers[:5], "n_papers": len(papers), "n_submissions": len(subs_), "upcoming": upcoming[:6],
            "reminders_due": due, "by_status": {st: sum(1 for s in subs_ if s.status == st) for st in STATUSES if any(s.status == st for s in subs_)}}
