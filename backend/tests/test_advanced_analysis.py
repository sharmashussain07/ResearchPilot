import io
import os
import tempfile
import subprocess
import sys
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/adv.db"
subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=Path(__file__).resolve().parents[1], check=True)

from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas
from app import config, routes_core
config.UPLOAD_DIR = Path(_tmp) / "uploads"
config.UPLOAD_DIR.mkdir(exist_ok=True)
routes_core.UPLOAD_DIR = config.UPLOAD_DIR
from app.main import app
from app import llm, parsing
from app.schemas import AnalysisReport

client = TestClient(app)


def make_multipage_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)

    # Page 1: Title, Abstract, Keywords, Introduction
    y = 780
    for line in [
        "Robust Graph Learning Under Noisy Labels",
        "Abstract",
        "Graph neural networks suffer significant accuracy degradation when node labels contain noise.",
        "This paper proposes EdgeFilter, a robust training framework that reweights unreliable edges.",
        "We evaluate EdgeFilter on three benchmark datasets and demonstrate consistent F1 improvements.",
        "Our results outperform strong baselines under symmetric and asymmetric label noise settings.",
        "Keywords: graph neural networks, noisy labels, robust learning, node classification",
        "1. Introduction",
        "However, the problem of noisy labels in citation graphs remains an open challenge.",
        "In this paper we aim to answer research question RQ1: how does edge reweighting affect robustness?",
        "Our main contributions are a novel weighting objective and an ablation study across datasets.",
        "Unlike existing methods, EdgeFilter estimates reliability jointly with node embeddings [1] [2].",
        "Previous work ignores structural correlation across noisy neighborhoods [3] [4] [5].",
    ]:
        c.drawString(50, y, line)
        y -= 18
    c.showPage()

    # Page 2: Methodology, Dataset, Experimental Setup
    y = 780
    for line in [
        "2. Related Work",
        "Existing approaches address label noise through loss correction and sample selection [1] [2].",
        "Recent studies evaluate robust learning under synthetic perturbations [3] [4] [5] [6].",
        "3. Methodology",
        "We assume label corruption is conditionally independent across distant hops in the graph.",
        "We use the Cora dataset and a citation benchmark dataset with standard train/test splits.",
        "Hyperparameters include learning rate 0.01, batch size 64, and random seed 42.",
        "Code is publicly available at github.com/example/edgefilter for full reproducibility.",
        "Baselines include GCN, GraphSAGE, and label smoothing compared against our framework.",
    ]:
        c.drawString(50, y, line)
        y -= 18
    c.showPage()

    # Page 3: Results, Discussion, Limitations, Conclusion, References
    y = 780
    for line in [
        "4. Results",
        "Accuracy and F1 are reported with standard deviation ± 0.4 across five repeated runs.",
        "EdgeFilter outperforms state-of-the-art baselines (p < 0.05) in Table 1, Figure 1, and Figure 2.",
        "An ablation study confirms edge weighting drives most of the observed improvement.",
        "5. Limitations",
        "Limitations include evaluation only on small homophilic graphs and synthetic noise patterns.",
        "6. Conclusion",
        "We proposed EdgeFilter for robust graph neural networks under noisy labels and showed gains.",
        "References",
        "[1] A. Author, Graph learning under noise, 2023.",
        "[2] B. Author, Robust GNN benchmarks, 2024.",
        "[3] C. Author, Citation graph theory, 2021.",
        "[4] D. Author, Label smoothing limits, 2022.",
        "[5] E. Author, Neighborhood correlation, 2025.",
    ]:
        c.drawString(50, y, line)
        y -= 18
    c.save()
    return buf.getvalue()


def make_scanned_pdf() -> bytes:
    """Valid PDF with zero extractable text (simulates image-only scanned PDF)."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.rect(50, 50, 400, 600)
    c.showPage()
    c.save()
    return buf.getvalue()


def get_headers(email="adv@test.edu"):
    r = client.post("/api/auth/register", json={"email": email, "password": "longenough1", "name": "Adv"})
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": email, "password": "longenough1"})
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_pdf_pages_schema_and_history():
    h = get_headers()

    # Analysis status endpoint must never expose API keys
    st = client.get("/api/analysis/status", headers=h).json()
    assert "llm_configured" in st and "weights" in st
    assert all("key" not in k.lower() for k in st.keys())

    # Scanned PDF should fail cleanly with OCR guidance
    bad = client.post("/api/papers", headers=h, files={"file": ("scan.pdf", make_scanned_pdf(), "application/pdf")}).json()
    assert bad["latest"]["status"] == "Failed"
    assert "scanned" in bad["latest"]["error"].lower() or "ocr" in bad["latest"]["error"].lower()

    # Multi-page PDF upload & structured understanding
    p = client.post("/api/papers", headers=h, files={"file": ("paper.pdf", make_multipage_pdf(), "application/pdf")}).json()
    assert p["latest"]["status"] in ("Ready", "Needs attention")
    pid = p["id"]

    # Run rules evaluation twice with different weights -> saved in AnalysisRun history
    r1 = client.post(f"/api/papers/{pid}/analyze", headers=h, json={"mode": "rules"}).json()
    rep1 = r1["latest"]["report"]
    # Validate strictly against Pydantic schema
    validated = AnalysisReport.model_validate(rep1)
    assert validated.engine == "rules-2.0"
    assert len(validated.evaluation_dimensions) == 8
    assert validated.structured_understanding.detected_sections
    assert validated.structured_understanding.section_pages.get("method") == 2

    # Ensure page numbers are attached to evidence
    all_pages = {pg for cat in validated.categories for c in cat.checks for pg in c.page_numbers}
    assert 1 in all_pages or 2 in all_pages or 3 in all_pages

    # Second run with custom weights
    r2 = client.post(
        f"/api/papers/{pid}/analyze",
        headers=h,
        json={"mode": "rules", "weights": {"problem": 30, "novelty": 10, "methodology": 20, "experiments": 20, "structure": 10, "literature": 10}},
    ).json()
    assert r2["analysis_run_id"] != r1["analysis_run_id"]

    # History list & single fetch
    runs = client.get(f"/api/papers/{pid}/reports", headers=h).json()
    assert len(runs) >= 2
    fetched = client.get(f"/api/papers/{pid}/reports/{r1['analysis_run_id']}", headers=h).json()
    assert fetched["report"]["overall"] == rep1["overall"]

    # Compare endpoint
    cmp = client.get(f"/api/papers/{pid}/compare", headers=h).json()
    assert "overall_delta" in cmp and len(cmp["category_deltas"]) == 6


def test_llm_grounding_and_fallback(monkeypatch):
    h = get_headers("llm@test.edu")
    p = client.post("/api/papers", headers=h, files={"file": ("llm.pdf", make_multipage_pdf(), "application/pdf")}).json()
    pid = p["id"]

    # Simulate configured Gemini provider with one REAL verbatim quote and one FABRICATED quote
    monkeypatch.setattr(llm, "configured_provider", lambda: ("gemini", "gemini-2.5-flash"))
    monkeypatch.setattr(
        llm,
        "complete_json",
        lambda sys, usr: (
            {
                "dimensions": [
                    {
                        "key": "research_clarity",
                        "score": 82,
                        "explanation": "Problem and objective are clearly stated.",
                        "strengths": ["Clear objective"],
                        "weaknesses": [],
                        "missing_information": [],
                        "recommendations": [],
                        "evidence": [
                            {
                                "description": "Explicitly states the noisy label challenge",
                                "section": "introduction",
                                "quote": "the problem of noisy labels in citation graphs remains an open challenge",
                                "confidence": "high",
                                "recommendation": "",
                            },
                            {
                                "description": "Fabricated claim",
                                "section": "results",
                                "quote": "this sentence does not exist anywhere in the uploaded manuscript",
                                "confidence": "high",
                                "recommendation": "Fix it",
                            },
                        ],
                    }
                ]
            },
            "gemini",
            "gemini-2.5-flash",
        ),
    )

    out = client.post(f"/api/papers/{pid}/analyze", headers=h, json={"mode": "auto"}).json()
    rep = AnalysisReport.model_validate(out["latest"]["report"])
    assert rep.llm_status == "used"
    assert rep.engine == "llm:gemini:gemini-2.5-flash"
    clarity = next(d for d in rep.evaluation_dimensions if d.key == "research_clarity")
    assert clarity.score == 82
    assert clarity.evidence[0].verified is True
    assert clarity.evidence[0].page_no == 1
    assert clarity.evidence[1].verified is False
    assert clarity.evidence[1].quote == ""

    # Simulate LLM failure -> graceful fallback to rules-2.0
    monkeypatch.setattr(llm, "complete_json", lambda sys, usr: (_ for _ in ()).throw(llm.LLMError("timeout")))
    out2 = client.post(f"/api/papers/{pid}/analyze", headers=h, json={"mode": "auto"}).json()
    rep2 = AnalysisReport.model_validate(out2["latest"]["report"])
    assert rep2.llm_status == "fallback_error"
    assert rep2.engine == "rules-2.0"


def test_quote_verifier():
    text = "Page one intro sentence about noisy labels. Page two methodology with GCN baseline."
    pages = [
        {"page_no": 1, "text": "Page one intro sentence about noisy labels."},
        {"page_no": 2, "text": "Page two methodology with GCN baseline."},
    ]
    ok, pg = parsing.verify_quote_in_text("methodology with GCN baseline", text, pages)
    assert ok is True and pg == 2
    bad, pg2 = parsing.verify_quote_in_text("completely invented passage", text, pages)
    assert bad is False and pg2 is None
