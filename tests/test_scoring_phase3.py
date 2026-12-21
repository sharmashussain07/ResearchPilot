"""Phase 3 regression tests: weighted scoring reconciliation, novelty sync, check counts, Gemini 503 fallback, and false-negative fixes."""
from __future__ import annotations

from unittest.mock import patch
import httpx
import pytest

from app import analysis, config, evidence, llm, scoring_engine


def test_weighted_score_and_novelty_reconciliation():
    rep = {
        "overall": 57,
        "coverage": 100,
        "band": "Developing",
        "weights": {"problem": 20, "novelty": 20, "methodology": 20, "experiments": 20, "structure": 10, "literature": 10},
        "categories": [
            {"key": "problem", "weight": 20, "score": 75, "checks": [{"passed": True, "evidence_status": "Supported", "weight": 1}]},
            {"key": "novelty", "weight": 20, "score": 43, "checks": [{"passed": True, "evidence_status": "Partially supported", "weight": 1}]},
            {"key": "methodology", "weight": 20, "score": 57, "checks": [{"passed": False, "evidence_status": "Insufficient evidence", "weight": 1}]},
            {"key": "experiments", "weight": 20, "score": 42, "checks": [{"passed": False, "evidence_status": "Contradicted", "weight": 1}]},
            {"key": "structure", "weight": 10, "score": 83, "checks": [{"passed": True, "evidence_status": "Supported", "weight": 1}]},
            {"key": "literature", "weight": 10, "score": 50, "checks": [{"passed": None, "evidence_status": "Unassessed", "weight": 1}]},
        ],
        "quality_profile": {},
    }
    nov_data = {
        "overall_assessment": "incremental_improvement",
        "overall_label": "Incremental Improvement",
        "overall_score": 67,
        "confidence": "medium",
        "summary": "Extends prior work with calibrated weighting.",
        "coverage": {"relevant_papers_selected": 6},
    }
    out = scoring_engine.reconcile_report_with_novelty(rep, nov_data)
    nov_cat = next(c for c in out["categories"] if c["key"] == "novelty")
    assert nov_cat["score"] == 55  # round((43 + 67) / 2)
    # 0.2*75 + 0.2*55 + 0.2*57 + 0.2*42 + 0.1*83 + 0.1*50 = 59.1 -> round = 59
    assert out["quality_profile"]["raw_overall"] == 59.1
    assert out["overall"] == 59

    cs = out["quality_profile"]["check_summary"]
    assert cs["supported_count"] == 2
    assert cs["partially_supported_count"] == 1
    assert cs["passing_count"] == 3
    assert cs["needs_improvement_count"] == 2
    assert cs["unassessed_count"] == 1


def test_gemini_503_retry_sanitization_and_local_fallback(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "AIzaFakeSecretKeyForTest123456")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "LLM_MAX_RETRIES", 2)

    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key=AIzaFakeSecretKeyForTest123456")
    resp_503 = httpx.Response(503, headers={"Retry-After": "0"}, request=req)
    err_503 = httpx.HTTPStatusError("503 Service Unavailable for url https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key=AIzaFakeSecretKeyForTest123456", request=req, response=resp_503)

    ctx = {
        "title": "Soil Moisture Forecasting",
        "abstract": "We study soil moisture forecasting across 120 farms using radar imagery and linear models. " * 4,
        "keywords": ["soil", "radar"],
        "text": (
            "1. Introduction\nOur objective is to estimate root-zone soil moisture.\n"
            "2. Methodology\nWe describe the 120-farm dataset and sensor calibration protocol.\n"
            "3. Results\nWe compare against two linear baselines (Table 1, Fig. 1).\n"
            "4. Limitations\nLimitations include single-season sampling and lack of multi-year radar orbits.\n"
        ),
        "sections": {
            "introduction": "Our objective is to estimate root-zone soil moisture.",
            "method": "We describe the 120-farm dataset and sensor calibration protocol.",
            "results": "We compare against two linear baselines (Table 1, Fig. 1).",
            "limitations": "Limitations include single-season sampling and lack of multi-year radar orbits.",
        },
        "references": [{"text": "[1] Doe 2023", "year": 2023}],
        "meta": {},
    }

    with patch("app.llm._call_gemini", side_effect=err_503) as mocked, patch("time.sleep"):
        rep = analysis.run(ctx, mode="auto")

    assert mocked.call_count == 3  # 1 initial + 2 retries
    assert rep["llm_status"] == "fallback_error"
    assert "AIzaFakeSecretKeyForTest123456" not in rep["llm_note"]
    assert "generativelanguage.googleapis.com" not in rep["llm_note"]
    diag = rep["quality_profile"]["ml_diagnostics"]
    assert diag["nli_inference_count"] > 0
    assert diag["evaluation_engine"] == "hybrid-nli+rules-2.0"
    assert diag["processing_duration_ms"] >= 0


def test_false_negatives_dataset_baselines_limitations_fixed():
    # Dataset exists even when external dataset is missing; baseline exists even with negative outcome; dedicated Limitations exists
    text = (
        "1. Introduction\nWe investigate crop disease detection.\n"
        "2. Methodology\nWe describe the benchmark dataset of 2,400 leaf images with 80/20 splits. "
        "Note that an external dataset was not tested in this study.\n"
        "3. Results\nWe compared our proposed model against ResNet-50 and MobileNet baselines; "
        "although our model did not outperform ResNet-50 on F1, it reduced inference latency by 55%.\n"
        "4. Limitations\nLimitations of this study include single-region lighting conditions, seasonal bias, and lack of field deployment.\n"
    )
    secs = {
        "introduction": "We investigate crop disease detection.",
        "method": "We describe the benchmark dataset of 2,400 leaf images with 80/20 splits. Note that an external dataset was not tested in this study.",
        "results": "We compared our proposed model against ResNet-50 and MobileNet baselines; although our model did not outperform ResNet-50 on F1, it reduced inference latency by 55%.",
        "limitations": "Limitations of this study include single-region lighting conditions, seasonal bias, and lack of field deployment.",
    }
    ctx = {"title": "Crop Disease Detection", "abstract": "We study leaf disease classification on 2,400 images. " * 5, "keywords": ["crop"], "text": text, "sections": secs, "references": [], "meta": {}}
    rep1 = analysis.run(ctx, mode="rules")
    rep2 = analysis.run(ctx, mode="rules")
    assert rep1["overall"] == rep2["overall"]

    chks = {c["id"]: c for cat in rep1["categories"] for c in cat["checks"]}
    assert chks["data"]["passed"] is True
    assert chks["baselines"]["passed"] is True
    assert chks["limits"]["passed"] is True

    # Check count reconciliation across all categories
    cs = rep1["quality_profile"]["check_summary"]
    all_chks = [c for cat in rep1["categories"] for c in cat["checks"]]
    assert cs["passing_count"] == sum(1 for c in all_chks if c["passed"] is True)
    assert cs["needs_improvement_count"] == sum(1 for c in all_chks if c["passed"] is False)


def test_gemini_enabled_overlay_and_domain_aware_non_experimental(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "AIzaDummyKey")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")

    theo_text = (
        "1. Introduction\nWe present a theoretical framework and conceptual analysis of institutional accountability.\n"
        "2. Theoretical Analysis\nTheorem 1 establishes equilibrium uniqueness under bounded rationality assumptions.\n"
        "3. Limitations\nLimitations include stylized assumptions regarding symmetric information across actors.\n"
        "4. Conclusion\nOur conceptual framework clarifies regulatory design.\n"
    )
    ctx = {
        "title": "Theoretical Institutional Accountability",
        "abstract": "We present a theoretical analysis of institutional accountability under bounded rationality. " * 5,
        "keywords": ["governance", "theory"],
        "text": theo_text,
        "sections": {"introduction": theo_text, "method": theo_text, "limitations": "Limitations include stylized assumptions regarding symmetric information across actors.", "conclusion": "Our conceptual framework clarifies regulatory design."},
        "references": [{"text": f"[{i}] Author. Paper {i}. 2023.", "year": 2023} for i in range(1, 13)],
        "meta": {},
    }
    fake_llm = {
        "dimensions": [
            {"key": "research_clarity", "score": 80, "explanation": "Clear theoretical framing.", "strengths": ["Clear framing"], "weaknesses": [], "missing_information": [], "recommendations": [], "evidence": [{"description": "Framing", "quote": "We present a theoretical framework and conceptual analysis of institutional accountability.", "section": "introduction", "confidence": "high"}]},
        ]
    }
    with patch("app.llm.complete_json", return_value=(fake_llm, "gemini", "gemini-3.5-flash-lite")):
        rep = analysis.run(ctx, mode="auto")

    assert rep["llm_status"] == "used"
    exp_cat = next(c for c in rep["categories"] if c["key"] == "experiments")
    # Non-experimental paper should have ablation/baselines/stats marked Not applicable, not penalized as False
    exp_chks = {c["id"]: c for c in exp_cat["checks"]}
    assert exp_chks["ablation"]["evidence_status"] == "Not applicable"
    assert exp_chks["baselines"]["evidence_status"] == "Not applicable"
    assert rep["quality_profile"]["ml_diagnostics"]["evaluation_engine"] == "llm:gemini:gemini-3.5-flash-lite+nli"
