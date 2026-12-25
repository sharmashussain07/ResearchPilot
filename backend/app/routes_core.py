import hashlib
import re
import threading
import uuid
import zipfile
import jwt
from io import BytesIO
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select, delete
from sqlalchemy.orm import Session
from . import analysis, llm, embeddings, vector_store, novelty as novelty_engine, scoring_engine, scientific_embeddings, scholarly
from .config import UPLOAD_DIR, MAX_UPLOAD_MB, ALLOWED_EXT
from .db import get_db, SessionLocal
from .models import (User, Paper, PaperVersion, AnalysisRun, Submission, SubmissionHistory,
                     RefreshToken, PasswordResetToken, RevokedAccessToken, PaperChunk, NoveltyRun)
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

_LOCKS_GUARD = threading.Lock()
_USER_UPLOAD_LOCKS: dict[int, threading.Lock] = {}
_VERSION_ANALYZE_LOCKS: dict[int, threading.Lock] = {}


def _user_upload_lock(user_id: int) -> threading.Lock:
    with _LOCKS_GUARD:
        return _USER_UPLOAD_LOCKS.setdefault(int(user_id), threading.Lock())


def _version_analyze_lock(version_id: int) -> threading.Lock:
    with _LOCKS_GUARD:
        return _VERSION_ANALYZE_LOCKS.setdefault(int(version_id), threading.Lock())


def _norm_title_cmp(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _compute_file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
    meta = v.meta or {}
    d = {
        "id": v.id,
        "version_no": v.version_no,
        "filename": v.filename,
        "file_hash": v.file_hash,
        "status": v.status,
        "extraction_status": meta.get("extraction_status", "ok" if v.status == "Ready" else "partial"),
        "extraction_diagnostic": meta.get("extraction_diagnostic", v.status),
        "analysis_status": v.analysis_status or ("completed" if v.report else "idle"),
        "analysis_error": v.analysis_error or "",
        "error": v.error,
        "warnings": meta.get("warnings", []),
        "words": meta.get("words"),
        "n_references": len(v.references),
        "section_keys": list(v.sections.keys()),
        "created_at": v.created_at.isoformat(),
        "overall": v.report["overall"] if v.report else None,
        "analyzed": bool(v.report),
    }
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


async def ingest(file: UploadFile) -> tuple[Path, str, str]:
    safe_name = Path(file.filename or "upload").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, "Only PDF and DOCX files are supported.")
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    total = 0
    sha256 = hashlib.sha256()
    try:
        with path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
                sha256.update(chunk)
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
    return path, safe_name, sha256.hexdigest()


def fill_version(v: PaperVersion):
    v.status = "Extracting"
    try:
        parsed = parse_manuscript(Path(v.path), filename=v.filename or "")
    except Exception as e:
        v.status, v.error = "Failed", str(e)[:300]
        return None
    v.text, v.sections, v.references, v.meta = parsed["text"], parsed["sections"], parsed["references"], parsed["meta"]
    ext_status = parsed["meta"].get("extraction_status", "ok")
    v.status = "Needs attention" if ext_status in ("partial", "failed") else "Ready"
    return parsed


_ANALYSIS_STAGES = [
    "Extracting manuscript",
    "Identifying research domain",
    "Retrieving related literature",
    "Verifying evidence",
    "Evaluating novelty",
    "Calculating readiness score",
    "Generating report",
]
_JOB_LEASE_SECONDS = 300


def _update_job_state(
    db: Session,
    v: PaperVersion,
    *,
    status: str,
    stage: str,
    stage_index: int,
    job_id: str | None = None,
    analysis_run_id: int | None = None,
    error: str = "",
) -> dict:
    meta = dict(v.meta or {})
    prev = dict(meta.get("analysis_job") or {})
    now_iso = datetime.now(timezone.utc).isoformat()
    job = {
        "job_id": job_id or prev.get("job_id") or uuid.uuid4().hex[:12],
        "paper_id": v.paper_id,
        "version_id": v.id,
        "version_no": v.version_no,
        "status": status,
        "stage": stage,
        "stage_index": stage_index,
        "total_stages": len(_ANALYSIS_STAGES),
        "stages": _ANALYSIS_STAGES,
        "started_at": prev.get("started_at") or now_iso,
        "heartbeat_at": now_iso,
        "lease_seconds": _JOB_LEASE_SECONDS,
        "analysis_run_id": analysis_run_id if analysis_run_id is not None else prev.get("analysis_run_id"),
        "error": error,
    }
    meta["analysis_job"] = job
    v.meta = meta
    v.analysis_status = status
    v.analysis_error = error
    db.commit()
    return job


def _recover_abandoned_job(db: Session, v: PaperVersion) -> bool:
    """Recover jobs left queued/running after a server restart or expired lease."""
    if v.analysis_status not in ("queued", "running"):
        return False
    lock = _version_analyze_lock(v.id)
    if lock.acquire(blocking=False):
        # No in-process worker holds this lock -> process restarted/crashed
        lock.release()
        _update_job_state(
            db, v,
            status="timed_out",
            stage="Interrupted",
            stage_index=0,
            error="Previous analysis job was interrupted by a server restart or timeout. Click Retry Analysis to run again.",
        )
        return True
    # Lock IS held, check heartbeat lease expiry
    job = (v.meta or {}).get("analysis_job") or {}
    hb = job.get("heartbeat_at")
    if hb:
        try:
            hb_dt = datetime.fromisoformat(hb)
            if (datetime.now(timezone.utc) - hb_dt).total_seconds() > int(job.get("lease_seconds", _JOB_LEASE_SECONDS)):
                _update_job_state(
                    db, v,
                    status="timed_out",
                    stage="Timed out",
                    stage_index=0,
                    error="Analysis exceeded the processing time limit. Click Retry Analysis to run again.",
                )
                return True
        except Exception:
            pass
    return False


def _run_full_analysis(
    db: Session,
    p: Paper,
    v: PaperVersion,
    u: User,
    *,
    mode: str = "auto",
    weights_override: dict | None = None,
    preacquired_lock=None,
) -> AnalysisRun:
    """Execute complete analysis pipeline (embeddings -> readiness -> related -> novelty -> save)."""
    lock = preacquired_lock or _version_analyze_lock(v.id)
    if preacquired_lock is None:
        if not lock.acquire(blocking=False):
            job = (v.meta or {}).get("analysis_job") or {}
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "ANALYSIS_IN_PROGRESS",
                    "message": "Analysis is already in progress. Your manuscript has been saved. Please wait while we prepare your report.",
                    "job": job,
                },
            )
    job_id = uuid.uuid4().hex[:12]
    try:
        _update_job_state(db, v, status="running", stage=_ANALYSIS_STAGES[1], stage_index=2, job_id=job_id)

        if (v.text or "").strip():
            try:
                embeddings.index_manuscript_version(db, user_id=u.id, paper_id=p.id, version=v)
            except Exception:
                pass

        # Retrieve related literature if not cached yet (best-effort; never blocks local evaluation)
        _update_job_state(db, v, status="running", stage=_ANALYSIS_STAGES[2], stage_index=3, job_id=job_id)
        if not v.related:
            try:
                works, queries_used, _, _ = scholarly.related_for(
                    p.title or "",
                    p.keywords or [],
                    p.abstract or "",
                    methodology=(v.meta or {}).get("structured", {}).get("methodology_summary", ""),
                    problem=(v.meta or {}).get("structured", {}).get("research_problem", ""),
                )
                if works:
                    v.related = {"works": works, "queries": queries_used}
            except Exception:
                pass

        related = (v.related or {}).get("works")
        _update_job_state(db, v, status="running", stage=_ANALYSIS_STAGES[3], stage_index=4, job_id=job_id)
        rep = analysis.run(analysis_ctx(p, v), related, mode=mode, weights_override=weights_override)

        _update_job_state(db, v, status="running", stage=_ANALYSIS_STAGES[4], stage_index=5, job_id=job_id)
        try:
            nov_data = novelty_engine.analyze_paper_novelty(
                db,
                paper=p,
                version=v,
                use_llm=(mode != "rules"),
                refresh=False,
            )
        except Exception:
            nov_data = novelty_engine.get_latest_novelty(db, user_id=u.id, paper_id=p.id, version_id=v.id)

        _update_job_state(db, v, status="running", stage=_ANALYSIS_STAGES[5], stage_index=6, job_id=job_id)
        rep = scoring_engine.reconcile_report_with_novelty(rep, nov_data)
        sci_st = scientific_embeddings.scientific_status()
        diag = rep.setdefault("quality_profile", {}).setdefault("ml_diagnostics", {})
        if sci_st.get("active_model"):
            diag["active_scientific_model"] = f"{sci_st['active_model']}+{sci_st['active_adapter']}"
        diag["scientific_runtime"] = sci_st.get("inference_runtime")
        cov_data = (nov_data or {}).get("coverage") or {}
        diag["document_embedding_count"] = int(cov_data.get("relevant_papers_selected") or len(related or []))
        diag["embedding_cache_hits"] = int(sci_st.get("memory_cache_size") or 0)

        _update_job_state(db, v, status="running", stage=_ANALYSIS_STAGES[6], stage_index=7, job_id=job_id)
        v.report = rep
        run_row = AnalysisRun(
            paper_id=p.id,
            version_id=v.id,
            version_no=v.version_no,
            engine=rep.get("engine", "rules-2.0"),
            analysis_version=rep.get("analysis_version", "ai-2.1"),
            overall=rep.get("overall"),
            coverage=rep.get("coverage", 0),
            band=rep.get("band"),
            weights=rep.get("weights", {}),
            report=rep,
        )
        db.add(run_row)
        db.flush()
        _update_job_state(
            db, v,
            status="completed",
            stage="Completed",
            stage_index=len(_ANALYSIS_STAGES),
            job_id=job_id,
            analysis_run_id=run_row.id,
            error="",
        )
        return run_row
    except HTTPException:
        raise
    except Exception as exc:
        _update_job_state(
            db, v,
            status="failed",
            stage="Failed",
            stage_index=0,
            job_id=job_id,
            error=str(exc)[:300],
        )
        raise
    finally:
        lock.release()


def _find_duplicate_version(db: Session, user_id: int, file_hash: str) -> PaperVersion | None:
    if not file_hash:
        return None
    return db.scalar(
        select(PaperVersion)
        .join(Paper, Paper.id == PaperVersion.paper_id)
        .where(Paper.user_id == user_id, PaperVersion.file_hash == file_hash)
        .order_by(PaperVersion.created_at.asc(), PaperVersion.id.asc())
    )


@router.post("/papers")
async def upload(
    file: UploadFile = File(...),
    auto_analyze: bool = False,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    path, name, file_hash = await ingest(file)
    ulock = _user_upload_lock(u.id)
    with ulock:
        dup_v = _find_duplicate_version(db, u.id, file_hash)
        if dup_v is not None:
            path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "DUPLICATE_MANUSCRIPT",
                    "message": "This manuscript has already been uploaded.",
                    "existing_paper": paper_out(dup_v.paper, full=True),
                    "existing_version": version_out(dup_v),
                },
            )

        p = Paper(user_id=u.id)
        v = PaperVersion(version_no=1, filename=name, path=str(path), user_id=u.id, file_hash=file_hash)
        p.versions.append(v)
        parsed = fill_version(v)
        similar_match = None
        if parsed:
            p.title, p.abstract, p.keywords = parsed["title"], parsed["abstract"], parsed["keywords"]
            nt = _norm_title_cmp(p.title)
            if len(nt) >= 12:
                other_papers = db.scalars(select(Paper).where(Paper.user_id == u.id)).all()
                for op in other_papers:
                    if _norm_title_cmp(op.title) == nt:
                        similar_match = {"paper_id": op.id, "title": op.title}
                        break
        db.add(p)
        db.commit()

    if v.status in ("Ready", "Needs attention") and (v.text or "").strip():
        try:
            embeddings.index_manuscript_version(db, user_id=u.id, paper_id=p.id, version=v)
        except Exception:
            pass
        if auto_analyze:
            try:
                _run_full_analysis(db, p, v, u, mode="auto")
            except Exception:
                pass
    out = paper_out(p, full=True)
    if similar_match:
        out["similar_title_match"] = similar_match
    return out


@router.post("/papers/{pid}/versions")
async def new_version(
    pid: int,
    file: UploadFile = File(...),
    auto_analyze: bool = False,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    path, name, file_hash = await ingest(file)
    ulock = _user_upload_lock(u.id)
    with ulock:
        dup_v = _find_duplicate_version(db, u.id, file_hash)
        if dup_v is not None:
            path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "DUPLICATE_MANUSCRIPT",
                    "message": "This manuscript has already been uploaded.",
                    "existing_paper": paper_out(dup_v.paper, full=True),
                    "existing_version": version_out(dup_v),
                },
            )
        v = PaperVersion(
            version_no=p.versions[-1].version_no + 1,
            filename=name,
            path=str(path),
            user_id=u.id,
            file_hash=file_hash,
        )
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
        if auto_analyze:
            try:
                _run_full_analysis(db, p, v, u, mode="auto")
            except Exception:
                pass
    return paper_out(p, full=True)


@router.get("/papers/duplicates")
def list_duplicate_papers(u: User = Depends(current_user), db: Session = Depends(get_db)):
    """Identify exact duplicate manuscripts belonging to the authenticated user."""
    ps = db.scalars(select(Paper).where(Paper.user_id == u.id).order_by(Paper.created_at.asc())).all()
    changed = False
    by_hash: dict[str, list[dict]] = {}
    for p in ps:
        for v in p.versions:
            if not v.file_hash and v.path:
                fh = _compute_file_sha256(Path(v.path))
                if fh:
                    v.file_hash = fh
                    v.user_id = v.user_id or u.id
                    changed = True
            if v.file_hash:
                by_hash.setdefault(v.file_hash, []).append({
                    "paper_id": p.id,
                    "version_id": v.id,
                    "version_no": v.version_no,
                    "title": p.title,
                    "filename": v.filename,
                    "words": (v.meta or {}).get("words"),
                    "analyzed": bool(v.report),
                    "overall": v.report.get("overall") if isinstance(v.report, dict) else None,
                    "created_at": v.created_at.isoformat(),
                })
    if changed:
        db.commit()
    groups = [
        {"file_hash": fh, "count": len(items), "items": items}
        for fh, items in by_hash.items()
        if len(items) > 1
    ]
    return {"duplicate_groups": groups, "total_duplicate_groups": len(groups)}


class DuplicateCleanupIn(BaseModel):
    confirm: bool = False
    keep_paper_id: int
    delete_paper_ids: list[int]


@router.post("/papers/duplicates/cleanup")
def cleanup_duplicate_papers(body: DuplicateCleanupIn, u: User = Depends(current_user), db: Session = Depends(get_db)):
    """Delete explicitly confirmed exact duplicate manuscripts while preserving the kept paper."""
    if not body.confirm:
        raise HTTPException(400, "Explicit user confirmation (confirm=true) is required.")
    keep_p = get_paper(db, u, body.keep_paper_id)
    keep_hashes = {v.file_hash for v in keep_p.versions if v.file_hash}
    if not keep_hashes:
        raise HTTPException(400, "Kept manuscript does not have a valid content fingerprint.")

    deleted: list[int] = []
    for pid in body.delete_paper_ids:
        if pid == keep_p.id:
            continue
        dp = get_paper(db, u, pid)
        dp_hashes = {v.file_hash for v in dp.versions if v.file_hash}
        if not (dp_hashes & keep_hashes):
            raise HTTPException(409, f"Paper {pid} does not share an identical content fingerprint with paper {keep_p.id}.")
        for v in dp.versions:
            Path(v.path).unlink(missing_ok=True)
        db.execute(delete(PaperChunk).where(PaperChunk.paper_id == dp.id))
        db.delete(dp)
        vector_store.delete_paper_vectors(user_id=u.id, paper_id=dp.id)
        deleted.append(pid)
    db.commit()
    return {"kept_paper_id": keep_p.id, "deleted_paper_ids": deleted}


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
    # Invalidate cached literature & novelty runs when paper metadata changes so searches stay accurate
    if updates and p.versions:
        latest_v = p.versions[-1]
        latest_v.related = None
        db.execute(delete(NoveltyRun).where(NoveltyRun.version_id == latest_v.id))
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


@router.get("/papers/{pid}/analysis-status")
def paper_analysis_status(
    pid: int,
    version: int | None = None,
    u: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    p = get_paper(db, u, pid)
    v = next((x for x in p.versions if x.version_no == version), None) if version else p.versions[-1]
    if not v:
        raise HTTPException(404, "Manuscript version not found.")
    _recover_abandoned_job(db, v)
    job = dict((v.meta or {}).get("analysis_job") or {})
    status = v.analysis_status or ("completed" if v.report else "idle")
    return {
        "paper_id": p.id,
        "version_id": v.id,
        "version_no": v.version_no,
        "status": status,
        "stage": job.get("stage") or ("Completed" if v.report else "Ready"),
        "stage_index": job.get("stage_index", len(_ANALYSIS_STAGES) if v.report else 0),
        "total_stages": len(_ANALYSIS_STAGES),
        "stages": _ANALYSIS_STAGES,
        "analysis_run_id": job.get("analysis_run_id"),
        "error": v.analysis_error or "",
        "analyzed": bool(v.report),
        "overall": v.report.get("overall") if isinstance(v.report, dict) else None,
    }


@router.post("/papers/{pid}/analyze")
def analyze(
    pid: int,
    version: int | None = None,
    mode: str = "auto",
    async_job: bool = False,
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
    _recover_abandoned_job(db, v)

    if async_job:
        lock = _version_analyze_lock(v.id)
        if not lock.acquire(blocking=False):
            job = (v.meta or {}).get("analysis_job") or {}
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "ANALYSIS_IN_PROGRESS",
                    "message": "Analysis is already in progress. Your manuscript has been saved. Please wait while we prepare your report.",
                    "job": job,
                },
            )
        job = _update_job_state(db, v, status="queued", stage=_ANALYSIS_STAGES[0], stage_index=1)
        paper_id_val, version_id_val, user_id_val = int(p.id), int(v.id), int(u.id)

        def _bg_worker():
            bg_db = SessionLocal()
            try:
                bg_p = bg_db.get(Paper, paper_id_val)
                bg_v = bg_db.get(PaperVersion, version_id_val)
                bg_u = bg_db.get(User, user_id_val)
                if bg_p and bg_v and bg_u:
                    _run_full_analysis(
                        bg_db, bg_p, bg_v, bg_u,
                        mode=target_mode,
                        weights_override=weights_override,
                        preacquired_lock=lock,
                    )
                else:
                    lock.release()
            except Exception:
                # _run_full_analysis records failed status and releases lock
                pass
            finally:
                bg_db.close()

        t = threading.Thread(target=_bg_worker, daemon=True, name=f"analyze-v{version_id_val}")
        t.start()
        return JSONResponse(
            status_code=202,
            content={
                "status": "queued",
                "paper_id": p.id,
                "version_id": v.id,
                "version_no": v.version_no,
                "job": job,
            },
        )

    try:
        run_row = _run_full_analysis(db, p, v, u, mode=target_mode, weights_override=weights_override)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Analysis failed: {str(exc)[:200]}")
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
