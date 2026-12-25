"""Regression tests for duplicate upload detection, PDF extraction, auto-analysis, and retry."""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/dedup_test.db"
subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=Path(__file__).resolve().parents[1], check=True)

from app import config, parsing, routes_core
from app.main import app

config.UPLOAD_DIR = Path(_tmp) / "uploads"
config.UPLOAD_DIR.mkdir(exist_ok=True)
routes_core.UPLOAD_DIR = config.UPLOAD_DIR

client = TestClient(app)


def _auth_headers(email: str) -> dict[str, str]:
    r = client.post("/api/auth/register", json={"email": email, "password": "longenough1", "name": "Tester"})
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": email, "password": "longenough1"})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def _make_pdf(title: str, body_lines: list[str], two_col: bool = False) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(60, 780, title)
    c.setFont("Helvetica", 10)
    if not two_col:
        y = 745
        for ln in body_lines:
            c.drawString(60, y, ln)
            y -= 15
            if y < 60:
                c.showPage()
                y = 770
    else:
        mid = len(body_lines) // 2
        y = 735
        for ln in body_lines[:mid]:
            c.drawString(45, y, ln)
            y -= 15
        y = 735
        for ln in body_lines[mid:]:
            c.drawString(320, y, ln)
            y -= 15
    c.save()
    return buf.getvalue()


def _sample_body(tag: str = "alpha") -> list[str]:
    return [
        f"Abstract",
        f"This study ({tag}) investigates automated histopathology classification using lightweight neural models.",
        f"We evaluate our method on 1,200 annotated slides and report 91.4% accuracy with 5-fold cross-validation",
        f"and paired statistical significance testing against established convolutional neural network baselines.",
        f"1. Introduction",
        f"Early detection of {tag} pathology remains challenging due to high-resolution whole-slide variability",
        f"and limited annotated clinical cohorts across hospitals. Our main contribution is a compact spectral",
        f"attention module that reduces parameter count by 40% while preserving diagnostic sensitivity.",
        f"2. Methodology",
        f"We use a two-dimensional convolutional architecture trained on 1,200 slides with AdamW, cosine",
        f"learning rate scheduling, and five independent random seeds. All images are normalized at 20x",
        f"magnification and split by patient identifier to prevent data leakage across folds.",
        f"3. Results",
        f"Compared against ResNet-50 and DenseNet-121 baselines, accuracy improves by 3.2% (p < 0.01,",
        f"SD = 0.02, 95% CI [0.89, 0.94], Table 1, Fig. 1). Ablation experiments confirm the spectral block.",
        f"4. Limitations",
        f"Limitations include single-center data collection and lack of prospective clinical deployment.",
        f"5. Conclusion",
        f"Lightweight spectral attention improves {tag} histopathology screening efficiency and accuracy.",
        f"References",
        f"[1] Smith J. Histopathology baselines for whole-slide classification. Medical Imaging. 2023.",
    ]


def test_duplicate_upload_same_and_renamed_and_user_isolation():
    h1 = _auth_headers("dup1@test.edu")
    h2 = _auth_headers("dup2@test.edu")
    pdf_bytes = _make_pdf("Duplicate Detection Study Alpha", _sample_body("alpha"))

    r1 = client.post("/api/papers", headers=h1, files={"file": ("paper_a.pdf", pdf_bytes, "application/pdf")})
    assert r1.status_code == 200, r1.text
    p1_id = r1.json()["id"]
    assert r1.json()["latest"]["file_hash"]

    # Identical PDF uploaded twice
    r2 = client.post("/api/papers", headers=h1, files={"file": ("paper_a.pdf", pdf_bytes, "application/pdf")})
    assert r2.status_code == 409
    assert r2.json()["detail"]["code"] == "DUPLICATE_MANUSCRIPT"
    assert r2.json()["detail"]["message"] == "This manuscript has already been uploaded."
    assert r2.json()["detail"]["existing_paper"]["id"] == p1_id

    # Identical PDF with different filename
    r3 = client.post("/api/papers", headers=h1, files={"file": ("renamed_copy.pdf", pdf_bytes, "application/pdf")})
    assert r3.status_code == 409
    assert r3.json()["detail"]["code"] == "DUPLICATE_MANUSCRIPT"

    # Same file uploaded by different user must succeed (strict user isolation)
    r_other = client.post("/api/papers", headers=h2, files={"file": ("paper_a.pdf", pdf_bytes, "application/pdf")})
    assert r_other.status_code == 200
    assert r_other.json()["id"] != p1_id


def test_concurrent_duplicate_upload_prevented():
    h = _auth_headers("conc_dup@test.edu")
    pdf_bytes = _make_pdf("Concurrent Upload Test Paper", _sample_body("concurrent"))

    def _post():
        return client.post("/api/papers", headers=h, files={"file": ("conc.pdf", pdf_bytes, "application/pdf")})

    with ThreadPoolExecutor(max_workers=2) as ex:
        res_list = list(ex.map(lambda _: _post(), range(2)))
    codes = sorted(r.status_code for r in res_list)
    assert codes == [200, 409], codes


def test_same_title_different_content_and_revision_upload():
    h = _auth_headers("rev_user@test.edu")
    pdf1 = _make_pdf("Shared Title Manuscript Study", _sample_body("variant1"))
    pdf2 = _make_pdf("Shared Title Manuscript Study", _sample_body("variant2"))

    r1 = client.post("/api/papers", headers=h, files={"file": ("v1.pdf", pdf1, "application/pdf")})
    assert r1.status_code == 200
    pid = r1.json()["id"]

    # Different content with identical title -> saved separately with similar_title_match hint
    r2 = client.post("/api/papers", headers=h, files={"file": ("v2_sep.pdf", pdf2, "application/pdf")})
    assert r2.status_code == 200
    assert r2.json()["id"] != pid
    assert r2.json()["similar_title_match"]["paper_id"] == pid

    # Upload revised version onto pid
    pdf3 = _make_pdf("Shared Title Manuscript Study", _sample_body("variant3_revised"))
    rv = client.post(f"/api/papers/{pid}/versions", headers=h, files={"file": ("v3.pdf", pdf3, "application/pdf")})
    assert rv.status_code == 200
    assert rv.json()["latest"]["version_no"] == 2

    # Re-uploading identical revision fails with 409
    rv_dup = client.post(f"/api/papers/{pid}/versions", headers=h, files={"file": ("v3_copy.pdf", pdf3, "application/pdf")})
    assert rv_dup.status_code == 409


def test_broken_word_correction_and_double_column_extraction():
    raw = "The adenocarci- noma im- ages show two-dimensional COVID-19 features across multi-\nscale patches."
    cleaned = parsing._clean_pdf_text(raw)
    assert "adenocarcinoma" in cleaned
    assert "images" in cleaned
    assert "multiscale" in cleaned
    assert "two-dimensional" in cleaned
    assert "COVID-19" in cleaned

    two_col_pdf = _make_pdf("Two Column IEEE Paper", _sample_body("twocol"), two_col=True)
    tmp_pdf = Path(_tmp) / "twocol.pdf"
    tmp_pdf.write_bytes(two_col_pdf)
    parsed = parsing.parse_manuscript(tmp_pdf, "twocol.pdf")
    assert parsed["meta"]["words"] >= 80
    assert parsed["meta"]["extraction_diagnostic"] in ("Ready", "Ready with warnings", "Partial extraction")


def test_missing_metadata_allows_analysis_and_auto_analyze_with_gemini_fallback(monkeypatch):
    h = _auth_headers("auto_gem@test.edu")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "AIzaFakeKey12345")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    # Body with no keywords line
    pdf_bytes = _make_pdf("Auto Analyze Fallback Study", _sample_body("autofallback"))
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent")
    err_503 = httpx.HTTPStatusError("503 Unavailable", request=req, response=httpx.Response(503, request=req))

    with patch("app.llm._call_gemini", side_effect=err_503), patch("time.sleep"):
        r = client.post("/api/papers?auto_analyze=true", headers=h, files={"file": ("auto.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["latest"]["analyzed"] is True
    assert data["latest"]["analysis_status"] == "completed"
    assert data["latest"]["overall"] is not None


def test_failed_analysis_retry_and_concurrent_analysis_guard():
    h = _auth_headers("retry@test.edu")
    pdf_bytes = _make_pdf("Retry Analysis Study", _sample_body("retry"))
    r = client.post("/api/papers", headers=h, files={"file": ("retry.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 200
    pid = r.json()["id"]

    # Simulate unexpected failure during analysis -> manuscript preserved, status=failed
    with patch("app.analysis.run", side_effect=RuntimeError("Simulated transient failure")):
        r_fail = client.post(f"/api/papers/{pid}/analyze", headers=h)
    assert r_fail.status_code == 500
    p_after_fail = client.get(f"/api/papers/{pid}", headers=h).json()
    assert p_after_fail["latest"]["analysis_status"] == "failed"
    assert "Simulated transient failure" in p_after_fail["latest"]["analysis_error"]

    # Retry against existing manuscript succeeds without re-uploading
    r_ok = client.post(f"/api/papers/{pid}/analyze", headers=h)
    assert r_ok.status_code == 200
    assert r_ok.json()["latest"]["analyzed"] is True
    assert r_ok.json()["latest"]["analysis_status"] == "completed"

    # Concurrent analysis prevention (409 with ANALYSIS_IN_PROGRESS)
    vid = r_ok.json()["latest"]["id"]
    lock = routes_core._version_analyze_lock(vid)
    assert lock.acquire(blocking=False)
    try:
        r_busy = client.post(f"/api/papers/{pid}/analyze", headers=h)
        assert r_busy.status_code == 409
        assert r_busy.json()["detail"]["code"] == "ANALYSIS_IN_PROGRESS"
        assert "Analysis is already in progress" in r_busy.json()["detail"]["message"]
    finally:
        lock.release()


def test_async_analysis_status_polling_and_crash_recovery():
    h = _auth_headers("async_poll@test.edu")
    pdf_bytes = _make_pdf("Async Polling & Recovery Study", _sample_body("asyncpoll"))
    r = client.post("/api/papers", headers=h, files={"file": ("async.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 200
    pid = r.json()["id"]
    vid = r.json()["latest"]["id"]

    # Simulate abandoned job after server crash (status=running in DB, no lock held)
    from app.db import SessionLocal
    from app.models import PaperVersion
    with SessionLocal() as s:
        pv = s.get(PaperVersion, vid)
        pv.analysis_status = "running"
        s.commit()

    st_rec = client.get(f"/api/papers/{pid}/analysis-status", headers=h)
    assert st_rec.status_code == 200
    assert st_rec.json()["status"] == "timed_out"

    # Launch async analysis job (202) and poll until completed
    r_async = client.post(f"/api/papers/{pid}/analyze?async_job=true", headers=h)
    assert r_async.status_code == 202
    assert r_async.json()["status"] == "queued"

    final_st = None
    for _ in range(60):
        st = client.get(f"/api/papers/{pid}/analysis-status", headers=h).json()
        if st["status"] in ("completed", "failed", "timed_out"):
            final_st = st
            break
        time.sleep(0.25)
    assert final_st is not None and final_st["status"] == "completed", final_st
    assert final_st["analyzed"] is True
    assert final_st["overall"] is not None
