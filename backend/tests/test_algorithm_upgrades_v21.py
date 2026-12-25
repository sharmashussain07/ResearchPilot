"""Regression tests for ResearchPilot v2.1 algorithm upgrades."""
from __future__ import annotations

from app import analysis, contributions, evidence, literature_comparison, novelty, scoring_engine
from app.schemas import ExtractedContribution, PriorWorkComparison, ResearchUnderstanding


def test_six_epistemic_experiment_distinctions():
    """Verify distinct assessments for completed, negated, prior, future, and negative-outcome statements."""
    pat = r"\b(?:experiment|method|evaluated|evaluation|significant)\b"

    r_done = evidence.evaluate_pattern_evidence("We conducted the experiment and evaluated the method on three benchmarks.", pat)
    assert r_done["status"] == "Supported" and r_done["passed"] is True

    r_neg = evidence.evaluate_pattern_evidence("The experiment was not performed due to compute limits.", pat)
    assert r_neg["status"] == "Contradicted" and r_neg["passed"] is False

    r_prior = evidence.evaluate_pattern_evidence("Previous researchers performed the experiment in 2021 (Smith et al.).", pat)
    assert r_prior["status"] == "Insufficient evidence" and r_prior["passed"] is False

    r_future = evidence.evaluate_pattern_evidence("Future work should perform the experiment on larger cohorts.", pat)
    assert r_future["status"] == "Insufficient evidence" and r_future["passed"] is False

    r_null = evidence.evaluate_pattern_evidence("The experiment did not produce significant results across folds.", pat)
    assert r_null["status"] == "Supported" and r_null["passed"] is True

    r_fail = evidence.evaluate_pattern_evidence("Our method was evaluated but failed to improve performance over the baseline.", pat)
    assert r_fail["status"] == "Supported" and r_fail["passed"] is True


def test_domain_and_research_type_criteria_selection():
    """Non-ML disciplines must not be penalized for ML-specific ablation/cross-validation checks."""
    hum_text = (
        "Abstract\nThis humanities study conducts a close reading and historiographical archival analysis "
        "of nineteenth-century parliamentary rhetoric. We examine how metaphors of sovereignty evolved.\n\n"
        "Introduction\nIn this paper we investigate rhetorical shifts across 40 archival pamphlets.\n\n"
        "Methodology\nWe apply hermeneutic discourse analysis to primary archival manuscripts.\n\n"
        "Conclusion\nOur findings illuminate ideological transitions in early modern discourse."
    )
    ctx_hum = {
        "title": "Archival Rhetoric of Sovereignty",
        "abstract": hum_text.split("\n\n")[0],
        "keywords": ["rhetoric", "archival analysis", "historiography"],
        "text": hum_text,
        "sections": {
            "introduction": hum_text,
            "method": "We apply hermeneutic discourse analysis to primary archival manuscripts.",
            "conclusion": "Our findings illuminate ideological transitions in early modern discourse.",
        },
        "references": [],
        "meta": {},
    }
    rep = analysis._run_rules(ctx_hum, related=None)
    exp_cat = next(c for c in rep.categories if c.key == "experiments")
    ablation_chk = next(ch for ch in exp_cat.checks if ch.id == "ablation")
    cross_val_chk = next(ch for ch in exp_cat.checks if ch.id == "cross_val")
    assert ablation_chk.evidence_status == "Not applicable"
    assert cross_val_chk.evidence_status == "Not applicable"

    u, _, _ = contributions.extract_research_and_contributions(ctx_hum, use_llm=False)
    assert u.research_type == "humanities"
    assert u.research_domain == "Humanities & Literature"


def test_contribution_extraction_excludes_limitations_and_distinguishes_status():
    """Limitation sentences must never be extracted as positive contributions."""
    text = (
        "Abstract\nWe propose a hybrid attention network for soil moisture forecasting. "
        "Experimental results show a 14% RMSE reduction over LSTM baselines (Table 1).\n\n"
        "Introduction\nOur main contribution is a lightweight multi-scale attention module for sparse sensor grids.\n\n"
        "Limitations\nA key limitation of our study is that we did not evaluate winter frost conditions."
    )
    ctx = {
        "title": "Hybrid Attention for Soil Moisture",
        "abstract": text.split("\n\n")[0],
        "keywords": ["soil moisture", "attention"],
        "text": text,
        "sections": {
            "introduction": "Our main contribution is a lightweight multi-scale attention module for sparse sensor grids.",
            "results": "Experimental results show a 14% RMSE reduction over LSTM baselines (Table 1).",
            "limitations": "A key limitation of our study is that we did not evaluate winter frost conditions.",
        },
        "references": [],
        "meta": {},
    }
    u, contribs, _ = contributions.extract_research_and_contributions(ctx, use_llm=False)
    assert len(contribs) >= 1
    assert all("limitation" not in c.quote.lower() for c in contribs)
    assert any(c.statement_status == "Explicitly stated" for c in contribs)
    assert len(u.author_limitations) >= 1


def test_novelty_reconciliation_idempotent_and_no_hardcoded_scores():
    """Reconciling novelty twice must yield identical scores and resolve missing-contribution contradictions."""
    rep_dict = {
        "overall": 65,
        "coverage": 100,
        "band": "Developing",
        "weights": {"problem": 20, "novelty": 20, "methodology": 20, "experiments": 20, "structure": 10, "literature": 10},
        "categories": [
            {
                "key": "novelty",
                "label": "Novelty & Contribution",
                "weight": 20,
                "score": 40,
                "checks": [
                    {"id": "contribution", "label": "Contributions are stated", "passed": False, "weight": 2, "evidence_status": "Insufficient evidence", "evidence": []},
                    {"id": "differentiation", "label": "Differences from prior work are stated", "passed": False, "weight": 2, "evidence_status": "Insufficient evidence", "evidence": []},
                    {"id": "lit_coverage_novelty", "label": "Positioned against retrieved related literature", "passed": None, "weight": 1, "evidence_status": "Insufficient evidence", "evidence": []},
                ],
            }
        ],
    }
    nov_data = {
        "overall_assessment": "incremental_contribution",
        "overall_label": "Incremental Contribution Positioned Against Prior Work",
        "overall_score": 68,
        "confidence": "medium",
        "summary": "Extracted 2 grounded contributions and compared against 5 works.",
        "contributions": [
            {"id": "c1", "title": "C1", "quote": "We propose X.", "statement_status": "Explicitly stated"},
            {"id": "c2", "title": "C2", "quote": "We evaluate Y.", "statement_status": "Implicitly described"},
        ],
        "coverage": {"relevant_papers_selected": 5, "papers_with_abstracts": 4, "evidence_coverage": "strong"},
        "internal_metrics": {"contribution_reporting_quality": 80, "contribution_evidence_support": 70, "external_literature_novelty": 64},
    }
    once = scoring_engine.reconcile_report_with_novelty(rep_dict, nov_data)
    score_after_one = once["overall"]
    nov_score_one = once["categories"][0]["score"]
    contrib_chk = next(c for c in once["categories"][0]["checks"] if c["id"] == "contribution")
    diff_chk = next(c for c in once["categories"][0]["checks"] if c["id"] == "differentiation")
    assert contrib_chk["passed"] is True
    assert diff_chk["passed"] is False  # Author differentiation must remain separate from system retrieval

    twice = scoring_engine.reconcile_report_with_novelty(once, nov_data)
    assert twice["overall"] == score_after_one
    assert twice["categories"][0]["score"] == nov_score_one


def test_novelty_insufficient_literature_never_fabricates_score():
    u = ResearchUnderstanding(research_domain="Healthcare & Medicine", research_problem="Early sepsis detection.")
    c = ExtractedContribution(id="c1", title="C1", description="We propose a sepsis score.", verified=True)
    c_out = novelty._classify_contribution_rules(c, [], u, has_lit=False)
    assert c_out.classification == "Insufficient evidence"
    assert c_out.prior_work_relationship == "Insufficient evidence"
    dims = novelty._evaluate_novelty_dimensions(understanding=u, contributions_list=[c_out], comparisons=[], has_lit=False, ctx={"text": ""})
    ext_scores = [d.score for d in dims if d.key != "problem_originality" and d.score is not None]
    assert ext_scores == []


def test_bm25_and_rrf_ranking():
    docs = [
        "Deep learning for thoracic pneumonia detection on pediatric chest radiographs.",
        "Macroeconomic volatility forecasting in emerging equity markets.",
        "Pneumonia classification in chest X-ray images using convolutional networks.",
    ]
    scores = literature_comparison.bm25_scores("chest X-ray pneumonia convolutional networks", docs)
    assert len(scores) == 3
    assert scores[2] > scores[1] and scores[0] > scores[1]

    fused = literature_comparison.reciprocal_rank_fusion([[2, 0, 1], [0, 2, 1]], k=60)
    assert fused[0] > fused[1] and fused[2] > fused[1]


def test_confidence_independent_and_priority_fix_structured():
    ctx = {
        "title": "Sample Study",
        "abstract": "We investigate neural pruning on CIFAR-10 and achieve 92% accuracy across 5 seeds.",
        "keywords": ["pruning", "efficiency"],
        "text": "Abstract\nWe investigate neural pruning.\nIntroduction\nWe propose a pruning criterion.\nMethod\nWe use CIFAR-10.\nResults\nAccuracy is 92% ± 0.4%.",
        "sections": {"introduction": "We propose a pruning criterion.", "method": "We use CIFAR-10.", "results": "Accuracy is 92% ± 0.4%."},
        "references": [],
        "meta": {},
    }
    rep = analysis._run_rules(ctx, related=None)
    assert "confidence_breakdown" in rep.quality_profile
    assert rep.quality_profile["assessment_confidence"] == "low"  # no external literature
    assert all(pf.recommendation_type in ("writing", "experimental", "methodological", "literature") for pf in rep.priority_fixes)
