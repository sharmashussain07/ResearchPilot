import io
import os
import tempfile
import subprocess
import sys
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/gaps_fix.db"
subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=Path(__file__).resolve().parents[1], check=True)

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas
from app import config, routes_core, parsing, scholarly, gaps
config.UPLOAD_DIR = Path(_tmp) / "uploads"
config.UPLOAD_DIR.mkdir(exist_ok=True)
routes_core.UPLOAD_DIR = config.UPLOAD_DIR
from app.main import app

client = TestClient(app)


def _make_pdf_bytes(lines: list[str], pdf_title: str = "") -> bytes:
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


def _auth_headers():
    r = client.post("/api/auth/register", json={"email": "gapfix@test.edu", "password": "longenough1", "name": "Tester"})
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": "gapfix@test.edu", "password": "longenough1"})
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_pdf_anonymous_metadata_and_title_extraction(tmp_path):
    pdf_path = tmp_path / "Hybrid_CNN_QCNN_Lung_Histopathology_Research_Paper_Draft.pdf"
    lines = [
        "Hybrid CNN-QCNN Architecture for Automated Lung Histopathology",
        "Image Classification",
        "Anonymous Authors",
        "Abstract",
        "Lung cancer histopathology diagnosis requires accurate tissue classification.",
        "We propose a hybrid Convolutional Neural Network (CNN) and Quantum-Classical",
        "Neural Network (QCNN) evaluated on the LC25000 lung histopathology dataset.",
        "Keywords: lung histopathology, CNN, QCNN, medical image classification",
        "1. Introduction",
        "Automated histopathological analysis remains challenging due to staining variability.",
        "2. Methodology",
        "Our hybrid CNN-QCNN extracts spatial features using ResNet and variational quantum circuits.",
        "3. Results",
        "We achieve 97.4% accuracy on LC25000 lung tissue slides.",
        "4. Conclusion",
        "Future work will validate cross-cohort generalization on TCGA.",
    ] + ["Supporting experimental detail for lung histopathology classification."] * 25
    pdf_path.write_bytes(_make_pdf_bytes(lines, pdf_title="(ANONYMOUS)"))

    parsed = parsing.parse_manuscript(pdf_path, filename=pdf_path.name)
    assert "(ANONYMOUS)" not in parsed["title"].upper()
    assert "Hybrid CNN-QCNN" in parsed["title"]
    assert parsed["meta"]["title_source"] == "first_page"
    assert "LC25000" in parsed["abstract"]
    assert "QCNN" in parsed["meta"]["structured"]["algorithms_models"] or "CNN" in parsed["meta"]["structured"]["algorithms_models"]
    fs = parsed["meta"]["field_status"]
    assert fs["title"] == "extracted"
    assert fs["abstract"] == "extracted"
    assert fs["keywords"] == "extracted"
    assert fs["methodology"] == "extracted"
    assert fs["objectives"] in ("extracted", "inferred")


def test_missing_title_and_filename_fallback(tmp_path):
    # No title on page 1 and anonymous PDF metadata -> safe filename fallback
    p1 = tmp_path / "Quantum_Lung_Histopathology_Draft.pdf"
    lines = [
        "Abstract",
        "This study investigates lung histopathology classification with deep neural networks.",
        "1. Introduction",
        "Histopathological slides require careful diagnostic evaluation.",
    ] + ["Lung histopathology tissue image analysis detail."] * 25
    p1.write_bytes(_make_pdf_bytes(lines, pdf_title="Anonymous"))
    parsed = parsing.parse_manuscript(p1, filename=p1.name)
    assert parsed["title"] != "Anonymous"
    assert "Quantum Lung Histopathology" in parsed["title"]
    assert parsed["meta"]["title_source"] == "filename_fallback"

    # Generic filename + anonymous metadata + no page-1 title -> missing
    p2 = tmp_path / "paper.pdf"
    p2.write_bytes(_make_pdf_bytes(lines, pdf_title="(ANONYMOUS)"))
    parsed2 = parsing.parse_manuscript(p2, filename=p2.name)
    assert parsed2["title"] == ""
    assert parsed2["meta"]["title_source"] == "missing"
    assert parsed2["meta"]["extraction_status"] == "partial"


def test_query_generation_never_uses_anonymous():
    qs = scholarly.build_queries(
        title="(ANONYMOUS)",
        keywords=["lung histopathology", "QCNN", "medical imaging"],
        abstract="We classify lung histopathology images using a hybrid CNN and QCNN model.",
        methodology="Convolutional Neural Network and Variational Quantum Circuit",
        algorithms=["CNN", "QCNN"],
    )
    assert qs
    assert all("anonymous" not in q.lower() for q in qs)
    assert any("lung" in q.lower() or "histopathology" in q.lower() for q in qs)


def test_relevance_filtering_rejects_evoting_for_lung_histopathology():
    lung_title = "Hybrid CNN-QCNN Architecture for Lung Histopathology Classification"
    lung_kw = ["lung histopathology", "CNN", "QCNN", "medical image classification"]
    lung_abs = (
        "We propose a hybrid convolutional neural network and quantum-classical neural network "
        "for automated lung histopathology tissue classification on LC25000."
    )
    candidates = [
        {
            "id": "W_REL_1",
            "title": "Deep CNN Classification of Lung Histopathology Images",
            "year": 2024,
            "doi": "https://doi.org/10.1000/lung1",
            "url": "https://doi.org/10.1000/lung1",
            "topics": ["Lung Histopathology", "Medical Image Classification"],
            "abstract": "Convolutional neural networks classify lung histopathology slides on LC25000, though external validation across hospitals remains limited.",
            "source": "OpenAlex",
            "cited_by": 25,
        },
        {
            "id": "W_REL_2",
            "title": "Quantum-Classical Neural Networks for Medical Image Analysis",
            "year": 2025,
            "doi": "https://doi.org/10.1000/qcnn1",
            "url": "https://doi.org/10.1000/qcnn1",
            "topics": ["Quantum Neural Networks", "Histopathology"],
            "abstract": "Hybrid QCNN models improve medical image classification, yet scalability and interpretability via Grad-CAM require further investigation.",
            "source": "OpenAlex",
            "cited_by": 14,
        },
        {
            "id": "W_IRREL_EVOTING",
            "title": "Internet Traffic Analysis and Secure E-voting Protocols",
            "year": 2023,
            "doi": "https://doi.org/10.1000/evote",
            "url": "https://doi.org/10.1000/evote",
            "topics": ["Secure E-voting", "Advanced Authentication Protocols Security"],
            "abstract": "Cryptographic e-voting systems protect anonymous ballots against network traffic analysis attacks.",
            "source": "OpenAlex",
            "cited_by": 50,
        },
        {
            "id": "W_IRREL_EMOTION",
            "title": "Evaluation of Emotion Detection Using CNN VGG16 and Hybrid QCNN",
            "year": 2024,
            "doi": "https://doi.org/10.1000/emotion",
            "url": "https://doi.org/10.1000/emotion",
            "topics": ["Facial Emotion Recognition", "Affective Computing"],
            "abstract": "We evaluate facial emotion detection from speech and video using VGG16 and hybrid QCNN.",
            "source": "OpenAlex",
            "cited_by": 10,
        },
    ]

    kept, diag = scholarly.score_and_filter_works(
        candidates,
        title=lung_title,
        keywords=lung_kw,
        abstract=lung_abs,
        methodology="Hybrid CNN and QCNN on LC25000",
        algorithms=["CNN", "QCNN"],
    )
    kept_ids = {w["id"] for w in kept}
    assert "W_REL_1" in kept_ids
    assert "W_REL_2" in kept_ids
    assert "W_IRREL_EVOTING" not in kept_ids
    assert "W_IRREL_EMOTION" not in kept_ids
    assert diag["rejected_count"] >= 2
    assert any(d["id"] == "W_IRREL_EMOTION" and d["decision"] == "rejected" for d in diag["decisions"])


def test_cross_domain_and_empty_or_insufficient_gaps(monkeypatch):
    h = _auth_headers()
    # Upload a smart-grid forecasting PDF
    pdf_bytes = _make_pdf_bytes(
        [
            "Transformer Models for Short-Term Smart Grid Load Forecasting",
            "Abstract",
            "Accurate electricity load forecasting stabilizes renewable smart grid operations.",
            "Keywords: smart grid, load forecasting, transformer, time series",
            "1. Introduction",
            "Renewable integration increases demand volatility in power grids.",
            "2. Methodology",
            "We evaluate a Transformer architecture on hourly regional smart meter load data.",
        ] + ["Smart grid electricity load forecasting experimental evaluation."] * 25,
        pdf_title="(ANONYMOUS)",
    )
    p = client.post(
        "/api/papers",
        headers=h,
        files={"file": ("smart_grid.pdf", pdf_bytes, "application/pdf")},
    ).json()
    pid = p["id"]
    assert "Transformer Models" in p["title"]

    # Case A: Empty retrieval -> no_relevant_papers, zero invented gaps
    monkeypatch.setattr(
        scholarly,
        "related_for",
        lambda *a, **k: {
            "queries": ["Transformer Models for Short-Term Smart Grid Load Forecasting"],
            "works": [],
            "source": "OpenAlex",
            "source_status": {"OpenAlex": "ok (0)"},
            "retrieval_diagnostics": {"relevant_count": 0, "rejected_count": 3},
            "fetched_at": "2026-12-19T00:00:00Z",
        },
    )
    g_empty = client.get(f"/api/papers/{pid}/gaps", headers=h).json()
    assert g_empty["status"] == "no_relevant_papers"
    assert g_empty["structured_gaps"] == []
    assert g_empty["candidate_gaps"] == []

    # Case B: Only 1 relevant paper -> insufficient_evidence, zero invented gaps
    monkeypatch.setattr(
        scholarly,
        "related_for",
        lambda *a, **k: {
            "queries": ["smart grid load forecasting"],
            "works": [{
                "id": "SG1", "title": "Smart Grid Load Forecasting with Attention", "year": 2024,
                "url": "https://doi.org/10.1000/sg1", "topics": ["Smart Grid"],
                "abstract": "Transformer models improve smart grid load forecasting accuracy.",
                "relevance_score": 0.62, "source": "OpenAlex",
            }],
            "source": "OpenAlex",
            "source_status": {"OpenAlex": "ok (1)"},
            "retrieval_diagnostics": {"relevant_count": 1, "rejected_count": 2},
            "fetched_at": "2026-12-19T00:00:00Z",
        },
    )
    g_one = client.get(f"/api/papers/{pid}/gaps?refresh=true", headers=h)
    assert g_one.status_code == 200
    # Refresh via /related first to update cached works
    client.get(f"/api/papers/{pid}/related?refresh=true", headers=h)
    g_one_data = client.get(f"/api/papers/{pid}/gaps", headers=h).json()
    assert g_one_data["status"] == "insufficient_evidence"
    assert g_one_data["structured_gaps"] == []

    # Case C: API failure -> HTTP 502
    def fail_rel(*a, **k):
        raise scholarly.ScholarlyError("OpenAlex timeout")
    monkeypatch.setattr(scholarly, "related_for", fail_rel)
    r_err = client.get(f"/api/papers/{pid}/related?refresh=true", headers=h)
    assert r_err.status_code == 502


def test_frontend_research_gaps_states_present():
    js = (Path(__file__).resolve().parents[2] / "frontend" / "js" / "views-paper.js").read_text(encoding="utf-8")
    for marker in ("no_relevant_papers", "insufficient_evidence", "structured_gaps", "relevant_papers", "not proof of originality", "field_status", "decisions", "domain_keyphrases"):
        assert marker in js


def test_universal_multi_domain_and_user_isolation(monkeypatch):
    # User A: Agriculture / Remote Sensing
    rA = client.post("/api/auth/register", json={"email": "agri@test.edu", "password": "longenough1", "name": "Agri"})
    if rA.status_code == 409:
        rA = client.post("/api/auth/login", json={"email": "agri@test.edu", "password": "longenough1"})
    hA = {"Authorization": "Bearer " + rA.json()["token"]}

    # User B: Economics / Policy
    rB = client.post("/api/auth/register", json={"email": "econ@test.edu", "password": "longenough1", "name": "Econ"})
    if rB.status_code == 409:
        rB = client.post("/api/auth/login", json={"email": "econ@test.edu", "password": "longenough1"})
    hB = {"Authorization": "Bearer " + rB.json()["token"]}

    agri_pdf = _make_pdf_bytes([
        "Sentinel-2 Remote Sensing for Soil Nitrogen Estimation in Wheat Fields",
        "Abstract",
        "Precision agriculture requires non-destructive estimation of soil nitrogen in wheat crops.",
        "We evaluate multispectral Sentinel-2 satellite imagery using Random Forest and PLSR.",
        "Keywords: precision agriculture, soil nitrogen, Sentinel-2, remote sensing, wheat",
        "1. Introduction",
        "Nitrogen fertilizer management remains challenging across heterogeneous farmland.",
        "2. Methodology",
        "We calibrate spectral vegetation indices from the CropMonitor dataset using ABAQUS and Sentinel-2.",
    ] + ["Soil nitrogen remote sensing spectral calibration in wheat fields."] * 25)

    econ_pdf = _make_pdf_bytes([
        "Carbon Tax Policy and Manufacturing Employment: A Difference-in-Differences Analysis",
        "Abstract",
        "We examine the causal impact of regional carbon tax policy on manufacturing employment.",
        "Using panel data from the WorldBank dataset, we apply difference-in-differences estimation.",
        "Keywords: carbon tax, manufacturing employment, difference-in-differences, environmental economics",
        "1. Introduction",
        "Labor market effects of climate policy remain debated in empirical economics.",
        "2. Methodology",
        "We estimate two-way fixed effects regressions on the Eurostat database.",
    ] + ["Carbon tax policy manufacturing employment empirical panel regression."] * 25)

    pA = client.post("/api/papers", headers=hA, files={"file": ("agri.pdf", agri_pdf, "application/pdf")}).json()
    pB = client.post("/api/papers", headers=hB, files={"file": ("econ.pdf", econ_pdf, "application/pdf")}).json()

    # Cross-user isolation: User B cannot access User A's paper
    assert client.get(f"/api/papers/{pA['id']}/gaps", headers=hB).status_code == 404

    # Mock OpenAlex-like works per domain and verify independent domain profiles + filtering
    agri_works = [
        {
            "id": "AG1", "title": "Wheat Nitrogen Retrieval Using Sentinel-2 Vegetation Indices", "year": 2024,
            "url": "https://doi.org/10.1000/ag1", "topics": ["Precision Agriculture", "Soil Spectroscopy"],
            "abstract": "Sentinel-2 bands estimate wheat soil nitrogen, though cloud cover and cross-season generalization remain limited.",
            "source": "OpenAlex", "cited_by": 18,
        },
        {
            "id": "AG2", "title": "Multispectral Remote Sensing of Crop Nitrogen Status", "year": 2023,
            "url": "https://doi.org/10.1000/ag2", "topics": ["Precision Agriculture", "Soil Spectroscopy"],
            "abstract": "Using the AgriBench dataset, spectral models face limitations under varying soil moisture conditions.",
            "source": "OpenAlex", "cited_by": 11,
        },
        {
            "id": "OFF_CYBER", "title": "Post-Quantum Lattice Cryptography for Network Routers", "year": 2024,
            "url": "https://doi.org/10.1000/cyber", "topics": ["Post-Quantum Cryptography"],
            "abstract": "Lattice-based key exchange secures internet backbone routers against quantum adversaries.",
            "source": "OpenAlex", "cited_by": 40,
        },
    ]
    monkeypatch.setattr(
        scholarly,
        "related_for",
        lambda title, kw, abs_t, **k: {
            "queries": scholarly.build_queries(title, kw, abs_t),
            "works": scholarly.score_and_filter_works(agri_works, title, kw, abs_t)[0],
            "source": "OpenAlex",
            "source_status": {"OpenAlex": "ok (3)"},
            "retrieval_diagnostics": scholarly.score_and_filter_works(agri_works, title, kw, abs_t)[1],
            "fetched_at": "2026-12-19T00:00:00Z",
        },
    )
    gA = client.get(f"/api/papers/{pA['id']}/gaps", headers=hA).json()
    assert gA["status"] == "ok"
    assert gA["domain_profile"]["domain_keyphrases"]
    assert all("Cryptography" not in rp["title"] for rp in gA["relevant_papers"])
    assert gA["structured_gaps"]

    # Now User B gets Economics literature and rejects Lung Histopathology paper
    econ_works = [
        {
            "id": "EC1", "title": "Employment Effects of Carbon Pricing in European Manufacturing", "year": 2024,
            "url": "https://doi.org/10.1000/ec1", "topics": ["Environmental Economics", "Labor Markets"],
            "abstract": "Carbon tax policies show mixed employment effects in manufacturing; future work must examine regional heterogeneity.",
            "source": "OpenAlex", "cited_by": 22,
        },
        {
            "id": "EC2", "title": "Carbon Taxation and Industrial Competitiveness: Panel Evidence", "year": 2023,
            "url": "https://doi.org/10.1000/ec2", "topics": ["Environmental Economics", "Labor Markets"],
            "abstract": "Using the OECD panel dataset, difference-in-differences estimates face limitations from energy price shocks.",
            "source": "OpenAlex", "cited_by": 16,
        },
        {
            "id": "OFF_MED", "title": "CNN Classification of Lung Histopathology Images", "year": 2024,
            "url": "https://doi.org/10.1000/med", "topics": ["Lung Histopathology"],
            "abstract": "Convolutional neural networks classify lung adenocarcinoma slides.",
            "source": "OpenAlex", "cited_by": 30,
        },
    ]
    monkeypatch.setattr(
        scholarly,
        "related_for",
        lambda title, kw, abs_t, **k: {
            "queries": scholarly.build_queries(title, kw, abs_t),
            "works": scholarly.score_and_filter_works(econ_works, title, kw, abs_t)[0],
            "source": "OpenAlex",
            "source_status": {"OpenAlex": "ok (3)"},
            "retrieval_diagnostics": scholarly.score_and_filter_works(econ_works, title, kw, abs_t)[1],
            "fetched_at": "2026-12-19T00:00:00Z",
        },
    )
    gB = client.get(f"/api/papers/{pB['id']}/gaps", headers=hB).json()
    assert gB["status"] == "ok"
    assert all("Histopathology" not in rp["title"] for rp in gB["relevant_papers"])
    assert gB["structured_gaps"]



def test_retrieval_statistics_reconcile_and_objective_distinction():
    from unittest.mock import patch
    from app import parsing, scholarly

    # 1. Explicit vs inferred vs missing objective extraction across abstract/intro/method
    explicit_text = (
        "Abstract\nWe study soil moisture.\n"
        "1. Introduction\nBackground text here.\n"
        "2. Methodology\nOur main objective is to calibrate low-cost moisture sensors across clay soils.\n"
    )
    st_exp = parsing.extract_structured_elements(explicit_text, {"introduction": "Background text here.", "method": "Our main objective is to calibrate low-cost moisture sensors across clay soils."}, "We study soil moisture.")
    assert st_exp["objectives_origin"] == "extracted"
    assert "calibrate low-cost moisture sensors" in st_exp["research_objectives"]

    inferred_text = (
        "Abstract\nWe investigate crop yield stability.\n"
        "1. Introduction\nWe present a seasonal regression model.\n"
    )
    st_inf = parsing.extract_structured_elements(inferred_text, {"introduction": "We present a seasonal regression model."}, "We investigate crop yield stability.")
    assert st_inf["objectives_origin"] == "inferred"

    st_miss = parsing.extract_structured_elements("General background only.", {}, "")
    assert st_miss["objectives_origin"] == "missing"
    assert st_miss["research_objectives"] == ""

    # 2. Retrieval statistics reconciliation: duplicates + accepted + manual_review + rejected == total_retrieved
    sample_works = [
        {"id": "W1", "title": "Soil Moisture Sensor Calibration in Clay", "year": 2024, "doi": "https://doi.org/10.1000/s1", "url": "https://doi.org/10.1000/s1", "abstract": "Calibrating low-cost soil moisture sensors in clay soils.", "topics": ["Soil", "Agriculture"], "cited_by": 10, "source": "OpenAlex", "sources": ["OpenAlex"]},
        {"id": "W1_DUP", "title": "Soil Moisture Sensor Calibration in Clay", "year": 2024, "doi": "https://doi.org/10.1000/s1", "url": "https://doi.org/10.1000/s1", "abstract": "", "topics": ["Soil"], "cited_by": 10, "source": "Crossref", "sources": ["Crossref"]},
        {"id": "W2_IRR", "title": "Quantum Cryptography over Optical Fibers", "year": 2023, "doi": "https://doi.org/10.1000/q1", "url": "https://doi.org/10.1000/q1", "abstract": "Quantum key distribution over optical fiber networks.", "topics": ["Quantum Cryptography"], "cited_by": 5, "source": "OpenAlex", "sources": ["OpenAlex"]},
    ]
    with patch("app.scholarly.search_works", return_value=sample_works), \
         patch("app.scholarly.search_crossref", return_value=[]), \
         patch("app.scholarly.search_semantic_scholar", return_value=[]):
        res = scholarly.related_for("Soil Moisture Sensor Calibration", ["soil moisture", "sensors", "clay"], "Calibrating soil moisture sensors in clay soils.")
    d = res["retrieval_diagnostics"]
    assert d["total_retrieved"] == d["duplicates_removed"] + d["accepted_count"] + d["manual_review_count"] + d["rejected_count"]
    assert d["duplicates_removed"] >= 1
    assert d["rejected_count"] >= 1
