import os, tempfile, io
import subprocess
import sys
from pathlib import Path
from datetime import date
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/t.db"
subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=Path(__file__).resolve().parents[1], check=True)
from fastapi.testclient import TestClient
from docx import Document
from app import config, routes_core
config.UPLOAD_DIR = Path(_tmp) / "uploads"
config.UPLOAD_DIR.mkdir(exist_ok=True)
routes_core.UPLOAD_DIR = config.UPLOAD_DIR
from app.main import app
from app import scholarly, availability

client = TestClient(app)

SAMPLE = {
 "Abstract": "Graph neural networks struggle with noisy labels, a challenge that remains open. We propose a robust training method that reweights edges and evaluate it on three benchmark datasets. Our approach outperforms baselines by 3.1 points accuracy. " * 2,
 "Keywords: graph neural networks, noisy labels, robust learning": "",
 "1. Introduction": "However, the problem of label noise in graphs is a major challenge. We propose EdgeRobust. Our main contributions are a new loss and a benchmark study. Unlike existing approaches, we reweight edges. This paper aims to answer research question RQ1 about robustness. [1] [2] [3]. See Figure 1, Figure 2, Table 1.",
 "2. Related Work": "Previous studies [1], [2], [3] address noise. Existing methods ignore graph structure [4] [5]. " * 5,
 "3. Methodology": "We use the Cora dataset and a dataset of citations. Hyperparameters include learning rate 0.01 and random seed 42. We assume labels are independent. Code is available at github.com/x/y. Baselines include GCN.",
 "4. Results": "Accuracy and F1 are reported with standard deviation ± 0.4 over repeated runs. Our method outperforms the state-of-the-art baseline (p < 0.05). Ablation shows edges matter. Table 2 and Figure 3 summarize. Limitations include small graphs.",
 "5. Conclusion": "We proposed a robust method for graph neural networks with noisy labels and showed it outperforms baselines.",
 "References": "[1] A. Author, Graph learning, 2022.\n[2] B. Author, Noisy labels, 2021.\n[3] C. Author, Robust GNN, 2023.\n[4] D. Author, Edges, 2019.\n[5] E. Author, Survey, 2024.",
}


def make_docx():
    d = Document()
    d.core_properties.title = "EdgeRobust: Robust Graph Neural Network Training under Noisy Labels"
    for h, body in SAMPLE.items():
        d.add_paragraph(h)
        if body:
            for chunk in body.split("\n"):
                d.add_paragraph(chunk)
    # pad length
    d.add_paragraph("Filler sentence for length. " * 200)
    b = io.BytesIO(); d.save(b); return b.getvalue()


def auth():
    r = client.post("/api/auth/register", json={"email": "a@b.co", "password": "longenough1", "name": "A"})
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": "a@b.co", "password": "longenough1"})
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_flow(monkeypatch):
    h = auth()
    assert client.get("/api/papers").status_code == 401
    r = client.post("/api/papers", headers=h, files={"file": ("p.docx", make_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["latest"]["status"] in ("Ready", "Needs attention"), p["latest"]
    assert "EdgeRobust" in p["title"] and "graph neural networks" in p["keywords"]
    pid = p["id"]
    r = client.post(f"/api/papers/{pid}/analyze", headers=h).json()
    rep = r["latest"]["report"]
    assert rep["overall"] is not None and rep["coverage"] >= 90
    assert {c["key"] for c in rep["categories"]} == {"problem", "novelty", "methodology", "experiments", "structure", "literature"}
    assert all("acceptance" not in str(rep["overall"]) for _ in [0])
    assert client.get(f"/api/papers/{pid}/reviewer", headers=h).status_code == 200

    # bad uploads
    assert client.post("/api/papers", headers=h, files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 400
    assert client.post("/api/papers", headers=h, files={"file": ("x.pdf", b"not a pdf", "application/pdf")}).status_code == 400

    # isolation
    r2 = client.post("/api/auth/register", json={"email": "c@d.co", "password": "longenough1"}).json()
    assert client.get(f"/api/papers/{pid}", headers={"Authorization": "Bearer " + r2["token"]}).status_code == 404

    # mocked scholarly
    works = [{"id": f"W{i}", "title": f"Robust graph learning {i}", "year": 2023, "doi": None, "url": "https://x/%d" % i,
              "type": "article", "venue": "Journal of Graphs", "venue_id": "S1", "venue_type": "journal", "authors": ["Z"],
              "abstract": "graph neural networks noisy labels", "topics": ["Graph Theory", "Adversarial ML"], "cited_by": 3} for i in range(3)]
    monkeypatch.setattr(scholarly, "related_for", lambda *a, **k: {"queries": ["q"], "works": works, "source": "OpenAlex", "fetched_at": "now"})
    src = {"id": "S1", "name": "Journal of Graphs", "type": "journal", "publisher": "Pub", "issn_l": "1234-5678", "issn": ["1234-5678"],
           "homepage": "https://example.org", "is_oa": False, "in_doaj": False, "works_count": 900, "cited_by": 10, "apc_usd": None,
           "country": "US", "topics": ["Graph neural networks"], "openalex_url": "u"}
    monkeypatch.setattr(scholarly, "get_sources", lambda ids: [src])
    monkeypatch.setattr(scholarly, "search_sources", lambda *a, **k: [])
    g = client.get(f"/api/papers/{pid}/gaps", headers=h).json()
    assert g["overlaps"] and "limits" in g
    v = client.get(f"/api/papers/{pid}/venues", headers=h).json()["venues"][0]
    assert v["suitability"]["score"] is not None and v["suitability"]["unchecked"]
    assert v["suitability"]["components"]["contribution_fit"] is None
    monkeypatch.setattr(availability, "check_url", lambda url: {"status": "Open", "source_url": url, "observed_deadline": "2099-01-01", "evidence": "deadline", "note": "n", "checked_at": "x", "timezone": ""})
    c = client.post("/api/venues/check", headers=h, json={"venue_id": "S1", "url": "https://example.org"}).json()
    assert c["status"] == "Open"
    v2 = client.get(f"/api/papers/{pid}/venues", headers=h).json()["venues"][0]
    assert v2["suitability"]["components"]["availability"] == 100

    # tracker
    s = client.post("/api/submissions", headers=h, json={"paper_id": pid, "venue_name": "Journal of Graphs", "deadline": "2099-01-01"}).json()
    s = client.patch(f"/api/submissions/{s['id']}", headers=h, json={"status": "Submitted", "note": "sent"}).json()
    assert [x["status"] for x in s["history"]] == ["Planned", "Submitted"]
    assert client.patch(f"/api/submissions/{s['id']}", headers=h, json={"status": "Bogus"}).status_code == 400
    assert client.get("/api/dashboard", headers=h).json()["upcoming"]

    # version
    r = client.post(f"/api/papers/{pid}/versions", headers=h, files={"file": ("p2.docx", make_docx(), "application/octet-stream")}).json()
    assert [x["version_no"] for x in r["versions"]] == [1, 2]


def test_classifier():
    t = date(2026, 12, 18)
    assert availability.classify("Call for papers. Submission deadline: 15 March 2027. Submit your paper.", t)[0] == "Open"
    assert availability.classify("Paper submission deadline: 1 March 2026", t)[0] == "Closed"
    assert availability.classify("We accept submissions on a rolling basis.", t)[0] == "Continuous submission"
    assert availability.classify("Submissions are closed for this issue.", t)[0] == "Closed"
    assert availability.classify("Submissions will open on 1 February 2027.", t)[0] == "Upcoming"
    assert availability.classify("Welcome to our journal. About the editors.", t)[0] == "Unverified"


def test_ssrf():
    r = availability.check_url("http://127.0.0.1:8000/")
    assert r["status"] == "Unverified" and "public" in r["note"]
