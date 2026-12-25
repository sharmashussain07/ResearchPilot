import io
import os
import tempfile
import time
import subprocess
import sys
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/audit.db"
subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=Path(__file__).resolve().parents[1], check=True)

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas
from app import config, routes_core, analysis, scholarly
config.UPLOAD_DIR = Path(_tmp) / "uploads"
config.UPLOAD_DIR.mkdir(exist_ok=True)
routes_core.UPLOAD_DIR = config.UPLOAD_DIR
from app.main import app

client = TestClient(app)


def _pdf(lines: list[str], pdf_title: str = "") -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    if pdf_title:
        c.setTitle(pdf_title)
    y = 780
    for ln in lines:
        if y < 60:
            c.showPage()
            y = 780
        c.drawString(50, y, ln[:95])
        y -= 16
    c.save()
    return buf.getvalue()


def _auth(email: str):
    r = client.post("/api/auth/register", json={"email": email, "password": "longenough1", "name": email.split("@")[0]})
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": email, "password": "longenough1"})
    return {"Authorization": "Bearer " + r.json()["token"]}


TEN_DOMAINS = [
    ("Healthcare", "Hybrid CNN-QCNN for Lung Histopathology Classification", "lung histopathology, CNN, QCNN, LC25000", "We classify lung adenocarcinoma and squamous cell carcinoma on the LC25000 dataset using CNN and QCNN."),
    ("Cybersecurity", "Post-Quantum Lattice Cryptography for Zero-Trust Networks", "post-quantum, lattice cryptography, zero-trust", "We evaluate Kyber lattice key encapsulation for zero-trust enterprise routers."),
    ("Agriculture", "Sentinel-2 Remote Sensing for Wheat Soil Nitrogen", "precision agriculture, Sentinel-2, soil nitrogen", "Multispectral Sentinel-2 imagery estimates wheat canopy nitrogen using Random Forest."),
    ("Economics", "Carbon Tax Policy and Manufacturing Employment Panels", "carbon tax, employment, difference-in-differences", "We apply difference-in-differences on Eurostat panel data to measure carbon pricing labor effects."),
    ("Civil Engineering", "Finite Element Modeling of Reinforced Concrete Beams", "finite element, reinforced concrete, seismic", "Seismic shear behavior of concrete beams is simulated using ABAQUS nonlinear finite elements."),
    ("Physics", "Topological Insulator Edge States in Quantum Hall Systems", "topological insulator, quantum hall, band gap", "We measure quantized conductance along bismuth selenide topological edge channels."),
    ("Chemistry", "Metal-Organic Frameworks for Direct Air Carbon Capture", "MOF, carbon capture, adsorption", "Amine-functionalized MOF-74 sorbents are tested for CO2 adsorption isotherms."),
    ("Environmental Science", "Microplastic Transport in Estuarine River Systems", "microplastics, estuary, hydrodynamic", "Lagrangian particle tracking models microplastic deposition across tidal river plumes."),
    ("Social Sciences", "Remote Work Autonomy and Employee Burnout Survey", "remote work, burnout, structural equation", "Structural equation modeling on 1,200 survey respondents links schedule autonomy to lower burnout."),
    ("Data Science", "Graph-Based Urban Mobility Forecasting with Transit Feeds", "urban mobility, transit, graph forecasting", "Spatio-temporal graph networks forecast metro ridership from GTFS transit feeds."),
]


def test_ten_domains_end_to_end_pipeline():
    h = _auth("audit10@test.edu")
    for idx, (domain, title, kw, abs_line) in enumerate(TEN_DOMAINS):
        lines = [
            title,
            "Abstract",
            abs_line,
            f"Keywords: {kw}",
            "1. Introduction",
            f"This {domain} study addresses an open practical challenge in {title.lower()}.",
            "2. Methodology",
            f"Our {domain} methodology evaluates empirical performance with standard baselines and ablations.",
            "3. Results",
            "We report accuracy, precision, recall, F1-score, and RMSE across held-out validation splits.",
            "4. Limitations",
            "Limitations include single-region sampling and computational cost.",
            "5. Conclusion",
            "Future work will test cross-domain generalization and external cohorts.",
            "References",
            f"[1] Author A. Prior {domain} study. Journal of {domain}, 2024. 10.1000/ref{idx}",
        ] + [f"{abs_line} Experimental detail {idx}." for _ in range(24)]

        up = client.post(
            "/api/papers",
            headers=h,
            files={"file": (f"paper_{idx}.pdf", _pdf(lines, pdf_title="(ANONYMOUS)"), "application/pdf")},
        )
        assert up.status_code == 200
        p = up.json()
        assert p["title"] == title
        assert p["abstract"]

        an = client.post(f"/api/papers/{p['id']}/analyze", headers=h)
        assert an.status_code == 200
        rep = an.json()["latest"]["report"]
        assert rep["overall"] is not None
        assert rep["structured_understanding"]["domain_profile"]["domain_keyphrases"]

        rq = client.get(f"/api/papers/{p['id']}/reviewer", headers=h)
        assert rq.status_code == 200
        assert len(rq.json()) >= 1


def test_scanned_invalid_pdf_and_metadata_cache_invalidation(monkeypatch):
    h = _auth("audit_neg@test.edu")

    # Spoofed extension rejected
    r_bad = client.post("/api/papers", headers=h, files={"file": ("fake.pdf", b"NOT_A_PDF", "application/pdf")})
    assert r_bad.status_code == 400

    # Scanned/empty PDF marked Failed with OCR guidance
    r_scan = client.post("/api/papers", headers=h, files={"file": ("scan.pdf", _pdf(["Short scanned page."]), "application/pdf")})
    assert r_scan.status_code == 200
    assert r_scan.json()["latest"]["status"] == "Failed"
    assert "OCR" in r_scan.json()["latest"]["error"] or "little readable text" in r_scan.json()["latest"]["error"]

    # Metadata edit invalidates cached related papers
    p = client.post(
        "/api/papers",
        headers=h,
        files={"file": ("valid.pdf", _pdf(["Adaptive Traffic Signal Control", "Abstract", "We optimize urban traffic signals with reinforcement learning."] + ["Urban traffic signal optimization detail for intersections."] * 30), "application/pdf")},
    ).json()
    calls = {"n": 0}
    def fake_rel(*a, **k):
        calls["n"] += 1
        return {
            "queries": ["Adaptive Traffic Signal Control"],
            "works": [],
            "source": "OpenAlex",
            "source_status": {"OpenAlex": "ok (0)"},
            "retrieval_diagnostics": {"decisions": [], "relevant_count": 0, "rejected_count": 0},
            "fetched_at": "2026-12-19T00:00:00Z",
        }
    monkeypatch.setattr(scholarly, "related_for", fake_rel)
    client.get(f"/api/papers/{p['id']}/related", headers=h)
    assert calls["n"] == 1
    client.patch(f"/api/papers/{p['id']}", headers=h, json={"title": "Updated Traffic Control Title"})
    client.get(f"/api/papers/{p['id']}/related", headers=h)
    assert calls["n"] == 2


def test_llm_doi_hallucination_guard():
    ctx = {
        "title": "Test Paper",
        "abstract": "Test abstract on solar forecasting.",
        "text": "Solar irradiance forecasting using LSTM networks on NREL data.",
        "references": [{"doi": "10.1000/realref", "text": "Real ref", "year": 2024}],
        "sections": {},
        "keywords": ["solar"],
        "meta": {},
    }
    base = analysis._run_rules(ctx)
    fake_llm_json = {
        "dimensions": [
            {
                "key": "literature_review",
                "score": 80,
                "explanation": "Builds on 10.9999/fabricated-doi-123 which was not in the paper.",
                "strengths": [],
                "weaknesses": [],
                "missing_information": [],
                "recommendations": [],
                "evidence": [],
            }
        ]
    }
    overlay = analysis._apply_llm_overlay(base, fake_llm_json, ctx, "mock", "mock-1", related=[])
    assert "unverified DOI" in overlay.llm_note
    assert "10.9999/fabricated-doi-123" in overlay.llm_note
