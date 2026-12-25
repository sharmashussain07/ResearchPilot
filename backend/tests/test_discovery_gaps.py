import io
import os
import tempfile
import subprocess
import sys
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/disc.db"
subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=Path(__file__).resolve().parents[1], check=True)

from docx import Document
from fastapi.testclient import TestClient
from app import config, routes_core
config.UPLOAD_DIR = Path(_tmp) / "uploads"
config.UPLOAD_DIR.mkdir(exist_ok=True)
routes_core.UPLOAD_DIR = config.UPLOAD_DIR
from app.main import app
from app import scholarly
from app.db import SessionLocal
from app.models import EmbeddingCache

client = TestClient(app)


def make_docx(title: str, abstract: str, method: str, results: str) -> bytes:
    d = Document()
    d.core_properties.title = title
    for h, b in [
        ("Abstract", abstract),
        ("1. Introduction", f"The problem in this area remains challenging. We propose a framework to solve it. {abstract}"),
        ("2. Methodology", method),
        ("3. Results", results),
        ("4. Conclusion", f"We conclude that our approach works well. {abstract}"),
    ]:
        d.add_paragraph(h)
        d.add_paragraph(b)
    d.add_paragraph("Background context sentence for minimum length. " * 40)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def auth_headers():
    r = client.post("/api/auth/register", json={"email": "disc@test.edu", "password": "longenough1", "name": "Disc"})
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": "disc@test.edu", "password": "longenough1"})
    return {"Authorization": "Bearer " + r.json()["token"]}


TOPICS = [
    {
        "title": "Robust Graph Neural Networks for Noisy Citation Labels",
        "abstract": "Graph neural networks lose accuracy under noisy node labels. We propose edge reweighting on Cora.",
        "method": "We train a GCN baseline on the Cora dataset with cross-entropy loss and random seeds.",
        "results": "Accuracy improves by 3% on Cora compared to standard GCN.",
        "works": [
            {
                "id": "W1", "title": "Label Noise in Citation Graphs", "year": 2024, "doi": "https://doi.org/10.1000/gnn1",
                "url": "https://doi.org/10.1000/gnn1", "venue": "ICLR", "authors": ["A. Kim"], "cited_by": 20,
                "source": "OpenAlex", "topics": ["Graph Neural Networks", "Calibrated Uncertainty"],
                "abstract": "GCN models outperform baselines on CiteSeer, however our method is limited to small static graphs and future work remains open?",
            },
            {
                "id": "cr:10.1000/gnn2", "title": "GraphSAGE Under Adversarial Noise", "year": 2023, "doi": "https://doi.org/10.1000/gnn2",
                "url": "https://doi.org/10.1000/gnn2", "venue": "NeurIPS", "authors": ["B. Lee"], "cited_by": 15,
                "source": "Crossref", "topics": ["Graph Neural Networks", "Calibrated Uncertainty"],
                "abstract": "GraphSAGE degrades under heavy label noise. Limitations include high memory overhead on large benchmarks like PubMed.",
            },
        ],
    },
    {
        "title": "Clinical Summarization of Discharge Notes with Language Models",
        "abstract": "Automated summarization of clinical discharge notes reduces physician burden on MIMIC-III records.",
        "method": "We fine-tune a Transformer model on MIMIC-III clinical text using ROUGE evaluation.",
        "results": "Our Transformer achieves strong ROUGE scores on MIMIC-III discharge summaries.",
        "works": [
            {
                "id": "W2", "title": "Factual Errors in Clinical Note Generation", "year": 2025, "doi": "https://doi.org/10.1000/med1",
                "url": "https://doi.org/10.1000/med1", "venue": "ACL", "authors": ["C. Patel"], "cited_by": 30,
                "source": "Semantic Scholar", "topics": ["Medical Summarization", "Hallucination Mitigation"],
                "abstract": "BERT and GPT models improve readability on MIMIC-IV, but factual hallucinations degrade clinical safety. How to verify summaries reliably?",
            },
            {
                "id": "W3", "title": "Evaluating RAG for Hospital Records", "year": 2024, "doi": "https://doi.org/10.1000/med2",
                "url": "https://doi.org/10.1000/med2", "venue": "JAMIA", "authors": ["D. Chen"], "cited_by": 12,
                "source": "OpenAlex", "topics": ["Medical Summarization", "Hallucination Mitigation"],
                "abstract": "RAG outperforms standalone models on PubMedQA. Limitations include latency and scarcity of annotated hospital corpora.",
            },
        ],
    },
    {
        "title": "Long-Horizon Temperature Forecasting Using Deep Time Series",
        "abstract": "Accurate multi-step temperature forecasting supports regional grid planning and drought preparedness.",
        "method": "We compare an LSTM baseline against seasonal naive models across ten weather stations.",
        "results": "RMSE decreases across 7-day forecast horizons compared to classical baselines.",
        "works": [
            {
                "id": "W4", "title": "Diffusion Models for Weather Prediction", "year": 2025, "doi": "https://doi.org/10.1000/clim1",
                "url": "https://doi.org/10.1000/clim1", "venue": "Nature Comm", "authors": ["E. Ross"], "cited_by": 40,
                "source": "OpenAlex", "topics": ["Climate Forecasting", "Uncertainty Quantification"],
                "abstract": "Diffusion models outperform deterministic baselines, though future work must resolve calibration uncertainty across extreme events.",
            },
            {
                "id": "W5", "title": "Calibration Failures in Deep Forecasting", "year": 2023, "doi": "https://doi.org/10.1000/clim2",
                "url": "https://doi.org/10.1000/clim2", "venue": "JMLR", "authors": ["F. Diaz"], "cited_by": 22,
                "source": "Crossref", "topics": ["Climate Forecasting", "Uncertainty Quantification"],
                "abstract": "Deep ensembles show no significant improvement under distribution shift. Limitations include limited sensor coverage.",
            },
        ],
    },
]


def test_discovery_status_and_dedupe(monkeypatch):
    h = auth_headers()
    st = client.get("/api/discovery/status", headers=h).json()
    assert "embedding_engine" in st and "vector_store" in st
    assert "semantic_scholar_key_configured" in st
    assert set(st["sources"]) == {"OpenAlex", "Crossref", "Semantic Scholar"}

    duped = scholarly._dedupe_works([
        {"id": "W1", "title": "Graph Paper", "doi": "https://doi.org/10.1000/abc", "abstract": "", "cited_by": 5, "source": "OpenAlex"},
        {"id": "cr:1", "title": "Graph Paper!", "doi": "10.1000/ABC", "abstract": "Full abstract from Crossref.", "cited_by": 12, "venue": "ICLR", "source": "Crossref"},
        {"id": "s2:1", "title": "Unique Paper", "doi": None, "source": "Semantic Scholar"},
    ])
    assert len(duped) == 2
    assert duped[0]["abstract"] == "Full abstract from Crossref."
    assert duped[0]["cited_by"] == 12
    assert duped[0]["venue"] == "ICLR"
    assert duped[0]["sources"] == ["OpenAlex", "Crossref"]

    # Verify x-api-key header is sent only when configured on backend
    captured = {}
    def fake_get(url, params=None, headers=None, timeout=12, retries=1):
        captured["headers"] = headers or {}
        return {"data": [{"paperId": "P1", "title": "S2 Paper", "year": 2024, "url": "https://semanticscholar.org/p/1", "authors": [{"name": "A. Lee"}], "citationCount": 4}]}
    monkeypatch.setattr(scholarly, "_cached_get", fake_get)
    monkeypatch.setattr(scholarly.config, "SEMANTIC_SCHOLAR_API_KEY", "test-s2-secret")
    res = scholarly.search_semantic_scholar("graph learning")
    assert captured["headers"].get("x-api-key") == "test-s2-secret"
    assert res[0]["source"] == "Semantic Scholar"

    # Verify DOI route validation
    assert client.get("/api/discovery/verify-doi?doi=invalid", headers=h).status_code == 502


def test_three_research_topics_similarity_gaps_graph(monkeypatch):
    h = auth_headers()
    for t in TOPICS:
        monkeypatch.setattr(
            scholarly,
            "related_for",
            lambda *a, ws=t["works"], ttl=t["title"], **k: {
                "queries": [ttl],
                "works": ws,
                "source": ", ".join(sorted({w["source"] for w in ws})),
                "source_status": {"OpenAlex": "ok"},
                "fetched_at": "2026-12-19T00:00:00Z",
            },
        )
        p = client.post(
            "/api/papers",
            headers=h,
            files={"file": ("p.docx", make_docx(t["title"], t["abstract"], t["method"], t["results"]), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        ).json()
        pid = p["id"]

        # Multi-aspect similarity
        sim = client.get(f"/api/papers/{pid}/similarity", headers=h).json()
        assert set(sim["aspects_compared"]) == {"topic", "problem", "methodology", "dataset", "contribution"}
        assert sim["comparisons"] and "not proof of plagiarism" in sim["disclaimer"].lower()
        assert set(sim["comparisons"][0]["scores"].keys()) == {"topic", "problem", "methodology", "dataset", "contribution"}

        # Rich research gaps
        g = client.get(f"/api/papers/{pid}/gaps", headers=h).json()
        assert g["structured_gaps"]
        gap_types = {x["gap_type"] for x in g["structured_gaps"]}
        assert "underexplored_topic" in gap_types
        if t["title"].startswith(("Robust Graph", "Long-Horizon")):
            assert "repeated_limitation" in gap_types
        for item in g["structured_gaps"]:
            assert item["supporting_papers"] and item["evidence_passages"] and item["limitations"]
            assert item["source_type"] == "heuristic_candidate_gap"

        # Graph-ready relationship JSON
        gr = client.get(f"/api/papers/{pid}/graph", headers=h).json()
        node_types = {n["type"] for n in gr["nodes"]}
        assert {"manuscript", "paper", "topic", "gap"}.issubset(node_types)
        assert gr["edges"]

    # Confirm persistent embedding cache stored entries in SQLite
    db = SessionLocal()
    try:
        assert db.query(EmbeddingCache).count() >= 3
    finally:
        db.close()
