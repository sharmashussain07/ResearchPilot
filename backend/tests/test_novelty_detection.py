"""Comprehensive tests for Phase 4 Evidence-Based Novelty Detection."""
from __future__ import annotations

from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from app import novelty, scholarly
from app.db import SessionLocal
from app.main import app
from app.models import Paper, PaperVersion, User
from app.security import make_token, hash_password


DISCIPLINE_CASES = [
    ("Artificial Intelligence", "We propose a novel graph transformer architecture for code synthesis.", "artificial intelligence, graph transformer"),
    ("Agriculture", "We apply remote sensing indices to smallholder wheat yield prediction.", "agriculture, crop yield, remote sensing"),
    ("Healthcare", "We validate a clinical triage protocol across three regional emergency departments.", "healthcare, clinical triage, emergency"),
    ("Mechanical Engineering", "We design a hybrid blade cooling channel for gas turbines.", "mechanical engineering, turbine, thermal"),
    ("Civil Engineering", "We combine finite element modeling with acoustic sensors for bridge crack detection.", "civil engineering, bridge, structural"),
    ("Business Management", "We examine supply chain resilience strategies across mid-sized manufacturing firms.", "business management, supply chain"),
    ("Psychology", "We replicate prior cognitive load findings using a randomized behavioral study.", "psychology, cognitive load, behavioral"),
    ("Environmental Science", "We model watershed nitrate runoff under shifting monsoon rainfall patterns.", "environmental science, watershed, nitrate"),
    ("Literature", "We analyze modernist narrative framing and archival correspondence in post-war novels.", "literature, narrative, modernist"),
    ("Theoretical research", "We prove Theorem 1 establishing tight convergence bounds for convex optimization.", "theoretical, convergence bounds, theorem"),
]


@pytest.mark.parametrize("domain,contrib_sent,kw_str", DISCIPLINE_CASES)
def test_novelty_understanding_across_ten_disciplines(domain, contrib_sent, kw_str):
    kws = [k.strip() for k in kw_str.split(",")]
    mock_works = [
        {
            "id": "W1",
            "title": f"Prior Study in {domain}",
            "year": 2023,
            "doi": "https://doi.org/10.1000/prior1",
            "url": "https://doi.org/10.1000/prior1",
            "venue": "Journal of Research",
            "authors": ["A. Author"],
            "abstract": f"This prior study examines {kws[0]} and {kws[-1]} in detail.",
            "topics": [domain, kws[0]],
            "cited_by": 25,
            "source": "OpenAlex",
            "sources": ["OpenAlex"],
        },
        {
            "id": "W1_DUP",
            "title": f"Prior Study in {domain}",
            "year": 2023,
            "doi": "https://doi.org/10.1000/prior1",
            "url": "https://doi.org/10.1000/prior1",
            "venue": "Journal of Research",
            "authors": ["A. Author"],
            "abstract": "",
            "topics": [domain],
            "cited_by": 25,
            "source": "Crossref",
            "sources": ["Crossref"],
        },
    ]

    text = (
        f"Abstract\n{contrib_sent} Unlike prior studies, we address domain-specific constraints.\n"
        f"1. Introduction\nOur main contribution is clear: {contrib_sent}\n"
        f"2. Methodology\nWe describe the study design and evaluation protocol for {kws[0]}.\n"
        f"3. Results\nOur findings demonstrate consistent behavior across {kws[-1]}.\n"
        f"4. Conclusion\nThis work advances {domain}.\n"
    )

    with SessionLocal() as db:
        u = User(email=f"nov_{domain[:6].lower().replace(' ', '')}@example.com", password_hash=hash_password("Pass12345!"))
        db.add(u)
        db.flush()
        p = Paper(user_id=u.id, title=f"{domain} Research Manuscript", abstract=contrib_sent, keywords=kws)
        v = PaperVersion(
            version_no=1,
            filename="manuscript.pdf",
            path="/tmp/manuscript.pdf",
            status="Ready",
            text=text,
            sections={"introduction": contrib_sent, "method": text, "results": text, "conclusion": text},
            meta={"pages_data": [{"page_no": 1, "text": text}]},
        )
        p.versions.append(v)
        db.add(p)
        db.commit()

        with patch("app.scholarly.search_works", return_value=mock_works), \
             patch("app.scholarly.search_crossref", return_value=[]):
            rep = novelty.analyze_paper_novelty(db, paper=p, version=v, use_llm=False, refresh=True)

        assert rep["paper_id"] == p.id
        assert rep["coverage"]["duplicates_removed"] >= 1
        assert rep["coverage"]["relevant_papers_selected"] >= 1
        assert len(rep["contributions"]) >= 1
        assert rep["contributions"][0]["verified"] is True
        assert rep["closest_prior_work"][0]["full_text_available"] is False
        assert "100 minus" not in rep["summary"].lower()


def test_novelty_api_failure_and_missing_abstract_disclosure():
    with SessionLocal() as db:
        u = User(email="nov_fail@example.com", password_hash=hash_password("Pass12345!"))
        db.add(u)
        db.flush()
        text = "Abstract\nWe propose a new combination of sensor fusion and wavelets for fault detection.\n1. Introduction\nOur main contribution integrates wavelets with acoustic sensors."
        p = Paper(user_id=u.id, title="Sensor Fusion Study", abstract=text, keywords=["sensor fusion", "wavelets"])
        v = PaperVersion(version_no=1, filename="sf.pdf", path="/tmp/sf.pdf", status="Ready", text=text, sections={"introduction": text}, meta={})
        p.versions.append(v)
        db.add(p)
        db.commit()

        with patch("app.scholarly.search_works", side_effect=scholarly.ScholarlyError("API down")), \
             patch("app.scholarly.search_crossref", side_effect=scholarly.ScholarlyError("API down")):
            rep = novelty.analyze_paper_novelty(db, paper=p, version=v, use_llm=False, refresh=True)

        assert rep["overall_assessment"] == "insufficient_evidence"
        assert rep["overall_score"] is None
        assert len(rep["contributions"]) >= 1
        assert rep["contributions"][0]["classification"] == "Insufficient evidence"


def test_novelty_routes_user_and_version_isolation_and_caching():
    client = TestClient(app)
    with SessionLocal() as db:
        u1 = User(email="nov_u1@example.com", password_hash=hash_password("Pass12345!"))
        u2 = User(email="nov_u2@example.com", password_hash=hash_password("Pass12345!"))
        db.add_all([u1, u2])
        db.flush()
        t1 = "Abstract\nWe propose a new architecture for crop disease detection.\n1. Introduction\nOur main contribution is a lightweight detector."
        t2 = "Abstract\nWe prove convergence bounds for stochastic gradient descent.\n1. Introduction\nOur main contribution is Theorem 1."
        p = Paper(user_id=u1.id, title="Crop Disease Detector", abstract=t1, keywords=["agriculture", "crop disease"])
        v1 = PaperVersion(version_no=1, filename="v1.pdf", path="/tmp/v1.pdf", status="Ready", text=t1, sections={"introduction": t1}, meta={})
        v2 = PaperVersion(version_no=2, filename="v2.pdf", path="/tmp/v2.pdf", status="Ready", text=t2, sections={"introduction": t2}, meta={})
        p.versions.extend([v1, v2])
        db.add(p)
        db.commit()
        pid, u1_id, u2_id = p.id, u1.id, u2.id

    tok1 = make_token(u1_id)
    tok2 = make_token(u2_id)
    h1 = {"Authorization": f"Bearer {tok1}"}
    h2 = {"Authorization": f"Bearer {tok2}"}

    # Before analysis
    r0 = client.get(f"/api/papers/{pid}/novelty", headers=h1)
    assert r0.status_code == 200
    assert r0.json()["status"] == "not_analyzed"

    # Cross-user isolation
    assert client.get(f"/api/papers/{pid}/novelty", headers=h2).status_code == 404
    assert client.post(f"/api/papers/{pid}/novelty/analyze", headers=h2).status_code == 404

    mock_work = [{
        "id": "W_CROP",
        "title": "Deep Learning for Crop Disease Detection",
        "year": 2024,
        "doi": "https://doi.org/10.1000/crop",
        "url": "https://doi.org/10.1000/crop",
        "venue": "Computers and Electronics in Agriculture",
        "authors": ["J. Farmer"],
        "abstract": "Crop disease detection using neural networks on leaf images.",
        "topics": ["Agriculture", "Crop Disease"],
        "cited_by": 10,
        "source": "OpenAlex",
        "sources": ["OpenAlex"],
    }]
    with patch("app.scholarly.search_works", return_value=mock_work), \
         patch("app.scholarly.search_crossref", return_value=[]):
        r_v1 = client.post(f"/api/papers/{pid}/novelty/analyze?version=1", headers=h1)
        assert r_v1.status_code == 200
        assert r_v1.json()["version_no"] == 1

        # Cached GET returns v1
        r_get_v1 = client.get(f"/api/papers/{pid}/novelty?version=1", headers=h1)
        assert r_get_v1.status_code == 200
        assert r_get_v1.json()["version_no"] == 1

        # v2 is independent
        r_get_v2 = client.get(f"/api/papers/{pid}/novelty?version=2", headers=h1)
        assert r_get_v2.status_code == 200
        assert r_get_v2.json()["status"] == "not_analyzed"

        # Comparisons endpoint
        r_cmp = client.get(f"/api/papers/{pid}/novelty/comparisons?version=1", headers=h1)
        assert r_cmp.status_code == 200
        assert len(r_cmp.json()["closest_prior_work"]) >= 1

        # Refresh endpoint
        r_ref = client.post(f"/api/papers/{pid}/novelty/refresh?version=1", headers=h1)
        assert r_ref.status_code == 200

        # Readiness report integrates novelty_assessment
        r_rep = client.post(f"/api/papers/{pid}/analyze?version=1", headers=h1)
        assert r_rep.status_code == 200
        run_id = r_rep.json()["analysis_run_id"]
        r_run = client.get(f"/api/papers/{pid}/reports/{run_id}", headers=h1)
        assert r_run.status_code == 200
        assert r_run.json()["report"]["novelty_assessment"]["literature_count"] >= 1


def test_novelty_tab_removed_and_integrated_in_readiness_report():
    from pathlib import Path
    src = Path(__file__).resolve().parents[2].joinpath("frontend", "js", "views-paper.js").read_text(encoding="utf-8")
    assert '["novelty", "Novelty Analysis"]' not in src
    assert 'if (tab === "novelty")' in src
    assert "_noveltyBreakdownHtml(r)" in src
    assert "function renderNovelty(" not in src
