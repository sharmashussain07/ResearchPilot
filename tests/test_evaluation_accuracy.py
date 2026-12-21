"""Regression tests for context-aware evidence validation, scoring consistency, and AI overlay guardrails."""
from __future__ import annotations

from app import analysis, evidence


def _check_by_id(report: dict, check_id: str) -> dict:
    for cat in report["categories"]:
        for chk in cat["checks"]:
            if chk["id"] == check_id:
                return chk
    raise KeyError(f"Check {check_id} not found")


def test_negation_future_work_and_prior_work_are_not_awarded_pass():
    text = (
        "Abstract\n"
        "We present a conceptual study of crop yield forecasting across regional farms.\n"
        "1. Introduction\n"
        "Our objective is to examine forecasting errors across seasons. "
        "Unlike prior work, we focus on smallholder plots.\n"
        "2. Methodology\n"
        "We used a linear baseline on 200 farm records with dataset splits.\n"
        "3. Results\n"
        "We report RMSE of 0.42 on the dataset. "
        "Statistical testing was not performed. "
        "Future work should include ablation studies. "
        "Multiple experimental runs are required. "
        "Previous researchers performed cross-validation in earlier studies.\n"
        "4. Limitations\n"
        "Standard deviation and confidence intervals were not reported.\n"
        "5. Conclusion\n"
        "Crop yield forecasting shows promising baseline behavior.\n"
    )
    ctx = {
        "title": "Crop Yield Forecasting",
        "abstract": "We present a conceptual study of crop yield forecasting across regional farms.",
        "keywords": ["agriculture", "forecasting"],
        "text": text,
        "sections": {
            "introduction": "Our objective is to examine forecasting errors across seasons.",
            "method": "We used a linear baseline on 200 farm records with dataset splits.",
            "results": "We report RMSE of 0.42 on the dataset. Statistical testing was not performed. Future work should include ablation studies. Multiple experimental runs are required. Previous researchers performed cross-validation in earlier studies.",
            "limitations": "Standard deviation and confidence intervals were not reported.",
            "conclusion": "Crop yield forecasting shows promising baseline behavior.",
        },
        "references": [{"text": f"[{i}] Author. Crop study. 2023.", "year": 2023} for i in range(1, 10)],
        "meta": {},
    }
    rep = analysis.run(ctx, mode="rules")

    assert _check_by_id(rep, "stats_sig")["passed"] is False
    assert _check_by_id(rep, "stats_sig")["evidence_status"] == "Contradicted"
    assert _check_by_id(rep, "ablation")["passed"] is False
    assert _check_by_id(rep, "repeated_runs")["passed"] is False
    assert _check_by_id(rep, "cross_val")["passed"] is False
    assert _check_by_id(rep, "variance")["passed"] is False
    assert _check_by_id(rep, "confidence_intervals")["passed"] is False
    assert len(rep["contradictions"]) >= 1


def test_completed_independent_runs_and_std_pass():
    text = (
        "Abstract\nWe evaluate a forecasting model on 500 clinical records.\n"
        "1. Introduction\nIn this paper we propose an interpretable risk score.\n"
        "2. Methodology\nWe describe the dataset of 500 patients, random seed 42, and hyperparameters.\n"
        "3. Results\nThe authors conducted five independent runs and reported mean and standard deviation (0.88 ± 0.02). "
        "Paired t-test confirmed significance (p < 0.01). We also performed 5-fold cross-validation and ablation analysis.\n"
        "4. Limitations\nLimitations include single-center retrospective data.\n"
        "5. Conclusion\nOur interpretable risk score improves clinical prediction.\n"
    )
    ctx = {
        "title": "Clinical Risk Scoring",
        "abstract": "We evaluate a forecasting model on 500 clinical records.",
        "keywords": ["healthcare", "risk"],
        "text": text,
        "sections": {
            "introduction": text,
            "method": text,
            "results": text,
            "limitations": "Limitations include single-center retrospective data.",
            "conclusion": "Our interpretable risk score improves clinical prediction.",
        },
        "references": [{"text": f"[{i}] Doe. Study. 2024.", "year": 2024} for i in range(1, 14)],
        "meta": {},
    }
    rep = analysis.run(ctx, mode="rules")
    assert _check_by_id(rep, "repeated_runs")["passed"] is True
    assert _check_by_id(rep, "variance")["passed"] is True
    assert _check_by_id(rep, "stats_sig")["passed"] is True
    assert _check_by_id(rep, "cross_val")["passed"] is True
    assert _check_by_id(rep, "ablation")["passed"] is True


def test_contradictory_statements_prevent_pass():
    res = evidence.evaluate_pattern_evidence(
        "We conducted ablation studies on the model. However, ablation studies were not conducted for the baseline.",
        r"\bablation\b",
    )
    assert res["status"] == "Contradicted"
    assert res["passed"] is False
    assert res["credit"] == 0.0


def test_non_experimental_paper_excludes_empirical_checks():
    text = (
        "Abstract\nThis paper presents a theoretical analysis and formal theorem on market equilibrium.\n"
        "1. Introduction\nWe examine price convergence under bounded rationality.\n"
        "2. Methodology\nTheorem 1 and its proof establish convergence bounds under convexity assumptions.\n"
        "3. Conclusion\nOur theoretical framework clarifies equilibrium stability.\n"
    )
    ctx = {
        "title": "Equilibrium Convergence Bounds",
        "abstract": "This paper presents a theoretical analysis and formal theorem on market equilibrium.",
        "keywords": ["economics", "equilibrium"],
        "text": text,
        "sections": {
            "introduction": "We examine price convergence under bounded rationality.",
            "method": "Theorem 1 and its proof establish convergence bounds under convexity assumptions.",
            "conclusion": "Our theoretical framework clarifies equilibrium stability.",
        },
        "references": [{"text": f"[{i}] Smith. Econ. 2022.", "year": 2022} for i in range(1, 13)],
        "meta": {},
    }
    rep = analysis.run(ctx, mode="rules")
    assert _check_by_id(rep, "ablation")["passed"] is None
    assert _check_by_id(rep, "ablation")["evidence_status"] == "Not applicable"
    assert _check_by_id(rep, "stats_sig")["passed"] is None


def test_llm_overlay_cannot_inflate_scores_with_missing_or_contradicted_evidence():
    text = (
        "Abstract\nWell-written overview of a software framework.\n"
        "1. Introduction\nWe present a well-structured framework.\n"
        "2. Methodology\nWe describe the dataset.\n"
        "3. Results\nAccuracy is 80%. Statistical testing was not performed. Ablation studies were not conducted.\n"
        "4. Conclusion\nThe framework is promising.\n"
    )
    ctx = {
        "title": "Framework Study",
        "abstract": "Well-written overview of a software framework.",
        "keywords": ["software", "framework"],
        "text": text,
        "sections": {"introduction": text, "method": text, "results": text, "conclusion": text},
        "references": [],
        "meta": {},
    }
    base = analysis._run_rules(ctx)
    inflated_llm = {
        "dimensions": [
            {
                "key": k,
                "score": 96,
                "explanation": "Strong writing and clarity.",
                "strengths": ["Clear prose"],
                "weaknesses": [],
                "missing_information": [],
                "recommendations": [],
                "evidence": [{"description": "Claim", "section": "results", "quote": "", "confidence": "high"}],
            }
            for k, _, _ in analysis.DIMENSION_SPECS
        ]
    }
    overlaid = analysis._apply_llm_overlay(base, inflated_llm, ctx, "gemini", "gemini-3.5-flash-lite")
    exp_cat = next(c for c in overlaid.categories if c.key == "experiments")
    assert exp_cat.score is not None and exp_cat.score <= 60
    assert overlaid.overall is not None and overlaid.overall < 75
    assert overlaid.quality_profile["manuscript_completeness"] >= overlaid.quality_profile["scientific_rigor"]


def test_repeated_analysis_consistency_and_strength_ordering():
    weak_ctx = {
        "title": "Weak Draft",
        "abstract": "Short.",
        "keywords": [],
        "text": "Short draft. Statistical testing was not performed. Future work should include ablation.",
        "sections": {},
        "references": [],
        "meta": {},
    }
    strong_text = (
        "Abstract\n" + " ".join(["We propose a novel validated architecture with clear problem framing and empirical gains."] * 14) + "\n"
        "1. Introduction\nOur main contribution is a calibrated estimator. Unlike prior studies, we provide theoretical bounds and RQ1.\n"
        "2. Related Work\nIn contrast to earlier methods, our approach addresses domain shift limitations.\n"
        "3. Methodology\nWe describe the dataset (1,200 samples), random seed 7, hyperparameters, and assumptions.\n"
        "4. Results\nWe compare against 3 baselines (Table 1, Fig. 1). Five independent runs yielded 91.2% ± 0.4% F1, "
        "95% CI [90.8, 91.6], p < 0.001, 5-fold cross-validation, ablation study, and external validation.\n"
        "5. Limitations\nLimitations include compute cost.\n"
        "6. Conclusion\nOur validated architecture outperforms baselines with calibrated uncertainty.\n"
    )
    strong_ctx = {
        "title": "Strong Validated Study",
        "abstract": " ".join(["We propose a novel validated architecture with clear problem framing and empirical gains."] * 14),
        "keywords": ["machine learning", "validation", "calibration", "ablation"],
        "text": strong_text,
        "sections": {
            "introduction": strong_text,
            "related": "In contrast to earlier methods, our approach addresses domain shift limitations.",
            "method": strong_text,
            "results": strong_text,
            "limitations": "Limitations include compute cost.",
            "conclusion": "Our validated architecture outperforms baselines with calibrated uncertainty.",
        },
        "references": [{"text": f"[{i}] Author. Paper {i}. 2024.", "year": 2024} for i in range(1, 16)],
        "meta": {},
    }
    r_weak_1 = analysis.run(weak_ctx, mode="rules")
    r_weak_2 = analysis.run(weak_ctx, mode="rules")
    r_strong = analysis.run(strong_ctx, related=[{"title": "Prior Baseline", "abstract": "Earlier baseline study"}], mode="rules")

    assert r_weak_1["overall"] == r_weak_2["overall"]
    assert r_strong["overall"] > r_weak_1["overall"]
    assert r_strong["priority_fixes"] == [] or r_strong["priority_fixes"][0]["priority"] != "critical"
    assert r_weak_1["priority_fixes"][0]["priority"] in ("critical", "high")
