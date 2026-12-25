"""Phase 4 accuracy audit regression tests, 5-run consistency, Gemini comparison, and faculty metrics."""
from __future__ import annotations

import csv
import io
from unittest.mock import patch

from app import analysis, config, evaluation_metrics, scientific_embeddings


def _sample_empirical_ctx() -> dict:
    text = (
        "1. Introduction\n"
        "Automated weed detection in smallholder maize fields remains challenging under variable lighting. "
        "In this study we investigate whether lightweight spectral indices improve early-stage weed segmentation.\n"
        "2. Related Work\n"
        "Unlike prior RGB-only approaches, our method integrates red-edge reflectance.\n"
        "3. Methodology\n"
        "We collected 1,800 annotated field images across three farms (80/20 split, random seed 42, AdamW lr=1e-4).\n"
        "4. Results\n"
        "We compared against U-Net and SegFormer baselines (Table 1, Fig. 1). Mean IoU was 0.81 ± 0.03 across 5 independent runs "
        "with paired Wilcoxon test (p = 0.004) and 5-fold cross-validation.\n"
        "5. Limitations\n"
        "Limitations include single-region soil backgrounds and lack of nocturnal imaging.\n"
        "6. Conclusion\n"
        "Spectral indices improve weed segmentation accuracy under variable field lighting.\n"
    )
    return {
        "title": "Spectral Indices for Smallholder Maize Weed Segmentation",
        "abstract": (
            "Automated weed detection in smallholder maize fields remains challenging under variable lighting. "
            "We investigate whether red-edge spectral indices improve early-stage weed segmentation across 1,800 field images. " * 2
        ),
        "keywords": ["precision agriculture", "weed segmentation", "spectral indices"],
        "text": text,
        "sections": {
            "introduction": "Automated weed detection in smallholder maize fields remains challenging. In this study we investigate whether lightweight spectral indices improve early-stage weed segmentation.",
            "related": "Unlike prior RGB-only approaches, our method integrates red-edge reflectance.",
            "method": "We collected 1,800 annotated field images across three farms (80/20 split, random seed 42, AdamW lr=1e-4).",
            "results": "We compared against U-Net and SegFormer baselines (Table 1, Fig. 1). Mean IoU was 0.81 ± 0.03 across 5 independent runs with paired Wilcoxon test (p = 0.004) and 5-fold cross-validation.",
            "limitations": "Limitations include single-region soil backgrounds and lack of nocturnal imaging.",
            "conclusion": "Spectral indices improve weed segmentation accuracy under variable field lighting.",
        },
        "references": [{"text": f"[{i}] Author. Weed study {i}. 2023.", "year": 2023} for i in range(1, 7)],
        "meta": {},
    }


def test_implicit_rq_arbitrary_cutoffs_and_double_penalty_fixes():
    ctx = _sample_empirical_ctx()
    rep = analysis.run(ctx, mode="rules")
    chks = {c["id"]: c for cat in rep["categories"] for c in cat["checks"]}

    # Implicit RQ ("we investigate whether...") receives partial credit instead of 0
    assert chks["rq"]["passed"] is True
    assert chks["rq"]["evidence_status"] == "Partially supported"
    assert chks["rq"]["credit"] == 0.5

    # No arbitrary 3000-word or 12-ref cutoff when no venue target is configured
    assert chks["length"]["evidence_status"] == "Not applicable"
    assert chks["ref_count"]["passed"] is True

    # Variance (SD) reported -> confidence_intervals not double-penalized
    assert chks["variance"]["passed"] is True
    assert chks["confidence_intervals"]["evidence_status"] == "Not applicable"

    # Non-ML empirical paper without "ablation" should not be penalized for lacking ML ablations
    assert chks["ablation"]["evidence_status"] == "Not applicable"


def test_qualitative_methodology_dynamic_applicability():
    qual_text = (
        "1. Introduction\nWe examine how rural nurses experience telemedicine adoption.\n"
        "2. Methodology\nWe conducted 28 semi-structured interviews and applied thematic analysis using NVivo.\n"
        "3. Findings\nThree core themes emerged regarding workflow trust and bandwidth constraints.\n"
        "4. Limitations\nLimitations include single-province sampling.\n"
        "5. Conclusion\nTelemedicine adoption depends on reliable local triage support.\n"
    )
    ctx = {
        "title": "Rural Nurse Perspectives on Telemedicine Adoption",
        "abstract": "We examine how rural nurses experience telemedicine adoption through 28 semi-structured interviews and thematic analysis. " * 3,
        "keywords": ["telemedicine", "qualitative", "nursing"],
        "text": qual_text,
        "sections": {"introduction": qual_text, "method": qual_text, "results": qual_text, "limitations": "Limitations include single-province sampling.", "conclusion": "Telemedicine adoption depends on reliable local triage support."},
        "references": [{"text": f"[{i}] Author. Telehealth {i}. 2022.", "year": 2022} for i in range(1, 6)],
        "meta": {},
    }
    rep = analysis.run(ctx, mode="rules")
    chks = {c["id"]: c for cat in rep["categories"] for c in cat["checks"]}
    assert chks["ablation"]["evidence_status"] == "Not applicable"
    assert chks["cross_val"]["evidence_status"] == "Not applicable"
    assert chks["stats_sig"]["evidence_status"] == "Not applicable"


def test_five_run_scoring_consistency_and_gemini_comparison(monkeypatch):
    ctx = _sample_empirical_ctx()
    related = [{"title": "RGB Weed Detection in Maize", "abstract": "CNN weed segmentation in maize fields."}]

    # 5-run consistency on identical inputs & cached literature
    runs = [analysis.run(ctx, related=related, mode="rules") for _ in range(5)]
    overalls = [r["overall"] for r in runs]
    assert len(set(overalls)) == 1
    for r in runs[1:]:
        assert [c["score"] for c in r["categories"]] == [c["score"] for c in runs[0]["categories"]]
        assert r["quality_profile"]["check_summary"] == runs[0]["quality_profile"]["check_summary"]

    # Gemini-enabled vs Gemini-disabled comparison (Gemini bounded to +/-5 max)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "AIzaDummyKey")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    extreme_llm = {
        "dimensions": [
            {"key": "research_clarity", "score": 100, "explanation": "Clear.", "strengths": [], "weaknesses": [], "missing_information": [], "recommendations": [], "evidence": [{"description": "Aim", "quote": "In this study we investigate whether lightweight spectral indices improve early-stage weed segmentation.", "section": "introduction", "confidence": "high"}]},
            {"key": "methodology_quality", "score": 15, "explanation": "Harsh.", "strengths": [], "weaknesses": [], "missing_information": [], "recommendations": [], "evidence": []},
        ]
    }
    with patch("app.llm.complete_json", return_value=(extreme_llm, "gemini", "gemini-3.5-flash-lite")):
        rep_llm = analysis.run(ctx, related=related, mode="auto")

    det_scores = {c["key"]: c["score"] for c in runs[0]["categories"]}
    llm_scores = {c["key"]: c["score"] for c in rep_llm["categories"]}
    for k in det_scores:
        assert abs(llm_scores[k] - det_scores[k]) <= 5
    # Verify SPECTER2 also runs cleanly on the same manuscript + related paper
    sp_ranked, sp_diag = scientific_embeddings.rerank_works_by_specter2(ctx["title"], ctx["abstract"], related)
    assert sp_diag["used"] is True
    assert len(sp_ranked) == 1


def test_faculty_csv_template_and_alignment_metrics(tmp_path):
    csv_path = tmp_path / "faculty_eval_template.csv"
    content = evaluation_metrics.generate_faculty_evaluation_csv(
        [
            {"manuscript_id": "M1", "title": "Maize Weed Segmentation", "discipline": "Agriculture"},
            {"manuscript_id": "M2", "title": "Rural Telemedicine Study", "discipline": "Healthcare"},
        ],
        output_path=csv_path,
    )
    assert csv_path.exists()
    rows = list(csv.reader(io.StringIO(content)))
    assert rows[0] == evaluation_metrics.FACULTY_CSV_HEADERS
    assert rows[1][:3] == ["M1", "Maize Weed Segmentation", "Agriculture"]
    assert rows[1][3:] == ["", "", "", "", "", "", "", ""]

    # Synthetic alignment metric verification (clearly synthetic unit-test values)
    m_perfect = evaluation_metrics.compute_alignment_metrics([60, 70, 80, 90], [60, 70, 80, 90])
    assert m_perfect["mae"] == 0.0
    assert m_perfect["rmse"] == 0.0
    assert m_perfect["spearman_rho"] == 1.0

    m_diff = evaluation_metrics.compute_alignment_metrics([65, 70, 85, 90], [60, 75, 80, 95])
    assert m_diff["mae"] == 5.0
    assert m_diff["rmse"] == 5.0
    assert m_diff["spearman_rho"] == 1.0
