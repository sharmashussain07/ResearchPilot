"""Tests and 60-pair synthetic evaluation benchmark for local NLI evidence verification."""
from __future__ import annotations

import os
import time
import tracemalloc
import pytest

from app import analysis, config, evidence, nli_engine


@pytest.fixture(autouse=True)
def _restore_nli_config(monkeypatch):
    yield
    monkeypatch.setattr(config, "NLI_ENABLED", True)
    nli_engine.reset_nli_cache()


def test_nli_status_and_real_inference():
    status = nli_engine.nli_status()
    assert status["nli_enabled"] is True

    ent = nli_engine.predict(
        "The authors performed five independent trials and reported mean and standard deviation.",
        "The study performed repeated experimental runs.",
    )
    assert ent is not None
    assert ent.active_engine in ("onnxruntime-cpu", "torch-cpu", "torch-cuda")
    assert ent.predicted_label == "entailment"
    assert ent.entailment_score > 0.75

    con = nli_engine.predict(
        "Statistical significance testing was not performed due to small sample size.",
        "The study performed statistical significance testing.",
    )
    assert con is not None
    assert con.predicted_label == "contradiction"
    assert con.contradiction_score > 0.75

    neu = nli_engine.predict(
        "The dataset was collected from three public hospitals between 2021 and 2023.",
        "The study performed a controlled ablation analysis.",
    )
    assert neu is not None
    assert neu.predicted_label == "neutral"


def test_context_aware_negation_future_and_prior_work():
    # Negation
    res_neg = evidence.evaluate_claim_with_nli(
        "Methodology: We trained a model. Limitations: Statistical significance testing was not performed.",
        "The study performed statistical significance testing.",
        pattern=r"statistical(?:ly)?\s+significan",
    )
    assert res_neg["passed"] is False
    assert res_neg["status"] == "Contradicted"

    # Future work
    res_fut = evidence.evaluate_claim_with_nli(
        "Conclusion: Future research should include external validation on an independent cohort.",
        "The study performed external or out-of-distribution validation.",
        pattern=r"external validation|independent cohort",
    )
    assert res_fut["passed"] is False
    assert res_fut["credit"] == 0.0

    # Prior work attribution
    res_prior = evidence.evaluate_claim_with_nli(
        "Related Work: Previous studies by Smith et al. (2022) performed 10-fold cross-validation. We evaluate on a single split.",
        "The study performed cross-validation.",
        pattern=r"cross[- ]validation",
    )
    assert res_prior["passed"] is False


def test_multi_passage_and_negative_experimental_outcome():
    # Valid completed experiment despite a negative outcome
    text_neg_outcome = (
        "Experiments: We compared our proposed model against three baseline methods on the benchmark dataset. "
        "Although our model did not outperform the strongest baseline on accuracy, it reduced latency by 40%."
    )
    res = evidence.evaluate_claim_with_nli(
        text_neg_outcome,
        "The study performed baseline or comparator evaluations.",
        pattern=r"baseline|compared",
    )
    assert res["passed"] is True
    assert res["status"] in ("Supported", "Partially supported")

    # Multi-passage: unrelated negative sentence should not invalidate valid support
    text_multi = (
        "Experiments: We conducted five independent runs with distinct random seeds and report mean and standard deviation. "
        "Note that hyperparameter search was not performed over learning rate schedules."
    )
    res_multi = evidence.evaluate_claim_with_nli(
        text_multi,
        "The study performed repeated independent experimental runs or trials.",
        pattern=r"independent\s+runs|random\s+seeds",
    )
    assert res_multi["passed"] is True


def test_nli_disabled_fallback(monkeypatch):
    monkeypatch.setattr(config, "NLI_ENABLED", False)
    nli_engine.reset_nli_cache()
    pred = nli_engine.predict("We ran five trials.", "The study performed repeated trials.")
    assert pred is None

    # Hybrid evaluator falls back cleanly to rule-based without crashing
    res = evidence.evaluate_claim_with_nli(
        "We performed five independent runs and report mean and standard deviation.",
        "The study performed repeated independent experimental runs.",
        pattern=r"independent\s+runs",
    )
    assert res["nli_used"] is False
    assert res["passed"] is True


def test_nli_abstention_on_ambiguous_evidence():
    pred = nli_engine.predict(
        "The authors observed moderate performance variations across subsets.",
        "The study performed stratified cross-validation.",
        confidence_threshold=0.95,
    )
    # Either neutral or abstained when confidence < 0.95
    assert pred.predicted_label == "neutral" or pred.abstained is True


def test_user_and_version_isolation_in_analysis():
    paper_v1 = {
        "title": "Crop Yield Forecasting",
        "abstract": "We study maize yield forecasting across 200 farms using weather data and linear models. " * 6,
        "text": (
            "Introduction\nWe investigate maize yield forecasting. Our objective is to predict seasonal yield.\n"
            "Method\nWe collected data from 200 farms. Statistical significance testing was not performed.\n"
            "Results\nRMSE was 0.42.\nConclusion\nWe conclude weather drives yield.\nReferences\n[1] Doe 2020."
        ),
        "sections": {"introduction": "We investigate...", "method": "We collected...", "results": "RMSE was 0.42."},
        "references": [{"text": "[1] Doe 2020", "year": 2020}],
        "keywords": ["agriculture", "yield"],
    }
    paper_v2 = {
        **paper_v1,
        "text": (
            "Introduction\nWe investigate maize yield forecasting. Our objective is to predict seasonal yield.\n"
            "Method\nWe collected data from 200 farms. We performed paired t-tests (p < 0.01) and 5-fold cross-validation.\n"
            "Results\nRMSE was 0.31 ± 0.04 across 5 independent runs.\nConclusion\nWe conclude weather drives yield.\nReferences\n[1] Doe 2020."
        ),
    }
    rep1 = analysis._run_rules(paper_v1, [])
    rep2 = analysis._run_rules(paper_v2, [])
    c1 = {c.id: c for cat in rep1.categories for c in cat.checks}
    c2 = {c.id: c for cat in rep2.categories for c in cat.checks}
    assert c1["stats_sig"].passed is False
    assert c2["stats_sig"].passed is True
    assert rep1.quality_profile["nli_status"]["nli_enabled"] is True


# ── Separate 60-Pair Synthetic Multi-Discipline Evaluation Benchmark ─────────
# Clearly labeled synthetic evaluation data kept strictly out of production logic.
SYNTHETIC_EVAL_60: list[dict] = [
    # === 20 ENTAILMENT ===
    {"domain": "AI", "label": "entailment", "pattern": r"baseline|compared", "premise": "We compared our transformer architecture against three strong baseline models on GLUE.", "hypothesis": "The study performed baseline or comparator evaluations."},
    {"domain": "AI", "label": "entailment", "pattern": r"ablation", "premise": "Table 4 presents a controlled ablation study removing the attention gate and residual projection.", "hypothesis": "The study performed a controlled ablation or sensitivity analysis."},
    {"domain": "Healthcare", "label": "entailment", "pattern": r"p\s*[<=>]|t-test|statistical", "premise": "A paired Wilcoxon signed-rank test confirmed statistical significance (p = 0.003) between cohorts.", "hypothesis": "The study performed statistical significance testing."},
    {"domain": "Healthcare", "label": "entailment", "pattern": r"external validation|independent cohort", "premise": "We externally validated the diagnostic model on an independent multi-center cohort of 1,200 patients.", "hypothesis": "The study performed external or out-of-distribution validation."},
    {"domain": "Agriculture", "label": "entailment", "pattern": r"cross[- ]validation", "premise": "Soil moisture prediction models were evaluated using 5-fold stratified cross-validation across regions.", "hypothesis": "The study performed cross-validation."},
    {"domain": "Agriculture", "label": "entailment", "pattern": r"standard deviation|±", "premise": "Crop yield estimates are reported as mean ± standard deviation across four growing seasons.", "hypothesis": "The study reported variance or dispersion such as standard deviation."},
    {"domain": "Engineering", "label": "entailment", "pattern": r"confidence interval|CI", "premise": "Thermal efficiency gains are reported with 95% confidence intervals across all load regimes.", "hypothesis": "The study reported confidence intervals."},
    {"domain": "Engineering", "label": "entailment", "pattern": r"runs|trials", "premise": "Each structural stress simulation was repeated across five independent runs with randomized boundary perturbations.", "hypothesis": "The study performed repeated independent experimental runs or trials."},
    {"domain": "Management", "label": "entailment", "pattern": r"limitations?", "premise": "In Section 6, we explicitly discuss the limitations of self-reported survey responses and cross-sectional sampling.", "hypothesis": "The manuscript explicitly discusses its limitations."},
    {"domain": "Management", "label": "entailment", "pattern": r"dataset|corpus|respondents", "premise": "We surveyed 412 supply-chain managers across 18 manufacturing firms using a validated Likert instrument.", "hypothesis": "The manuscript describes the dataset, corpus, or study materials used."},
    {"domain": "Psychology", "label": "entailment", "pattern": r"hypothes[ie]s|research question", "premise": "We test Hypothesis H1 that cognitive load mediates decision fatigue under time pressure.", "hypothesis": "The manuscript states specific research questions or hypotheses."},
    {"domain": "Psychology", "label": "entailment", "pattern": r"reproducib|protocol", "premise": "Full stimulus protocols, scoring scripts, and anonymized trial data are publicly archived on OSF.", "hypothesis": "The manuscript provides reproducibility details such as hyperparameters, protocols, or code availability."},
    {"domain": "Environmental", "label": "entailment", "pattern": r"objective|aim", "premise": "The objective of this study is to quantify urban heat-island mitigation from coastal wetlands.", "hypothesis": "The manuscript states an explicit research objective or aim."},
    {"domain": "Environmental", "label": "entailment", "pattern": r"metrics|RMSE|MAE", "premise": "Model calibration was quantified using RMSE, MAE, and Nash-Sutcliffe efficiency.", "hypothesis": "The study defined and reported quantitative evaluation metrics."},
    {"domain": "Literature", "label": "entailment", "pattern": r"differs? from|in contrast to", "premise": "In contrast to earlier formalist readings, our analysis centers postcolonial archival correspondence.", "hypothesis": "The manuscript explains how this work differs from prior research."},
    {"domain": "Literature", "label": "entailment", "pattern": r"contributions?", "premise": "Our primary contribution is a critical edition and thematic taxonomy of 45 previously uncatalogued letters.", "hypothesis": "The authors state the contributions of this study."},
    {"domain": "Theoretical", "label": "entailment", "pattern": r"assum", "premise": "We explicitly assume Lipschitz continuity of the gradient and convex feasible sets throughout Theorem 1.", "hypothesis": "The manuscript states its assumptions or scope."},
    {"domain": "Theoretical", "label": "entailment", "pattern": r"proof|theorem", "premise": "Theorem 2 provides a formal convergence proof supporting our sample-complexity contribution.", "hypothesis": "The study provides empirical or theoretical evidence supporting its contribution claims."},
    {"domain": "AI", "label": "entailment", "pattern": r"baseline|compared", "premise": "We compared our graph network against GCN and GAT baselines; although it did not outperform GAT, it used 60% less memory.", "hypothesis": "The study performed baseline or comparator evaluations."},
    {"domain": "Healthcare", "label": "entailment", "pattern": r"problem|gap", "premise": "A critical gap remains in early sepsis detection for rural clinics lacking continuous telemetry.", "hypothesis": "The manuscript states a research problem or gap."},

    # === 20 CONTRADICTION ===
    {"domain": "AI", "label": "contradiction", "pattern": r"ablation", "premise": "An ablation study was not performed in this work due to compute constraints.", "hypothesis": "The study performed a controlled ablation or sensitivity analysis."},
    {"domain": "AI", "label": "contradiction", "pattern": r"statistical|p-value", "premise": "We did not perform statistical significance testing on the benchmark accuracy differences.", "hypothesis": "The study performed statistical significance testing."},
    {"domain": "Healthcare", "label": "contradiction", "pattern": r"external validation", "premise": "No external validation was conducted; all patients were drawn from a single clinic.", "hypothesis": "The study performed external or out-of-distribution validation."},
    {"domain": "Healthcare", "label": "contradiction", "pattern": r"confidence interval", "premise": "Confidence intervals were not computed for the reported sensitivity and specificity values.", "hypothesis": "The study reported confidence intervals."},
    {"domain": "Agriculture", "label": "contradiction", "pattern": r"cross[- ]validation", "premise": "Cross-validation was omitted; we trained and tested on a single fixed 80/20 split.", "hypothesis": "The study performed cross-validation."},
    {"domain": "Agriculture", "label": "contradiction", "pattern": r"baseline", "premise": "No baseline models were evaluated in this preliminary field report.", "hypothesis": "The study performed baseline or comparator evaluations."},
    {"domain": "Engineering", "label": "contradiction", "pattern": r"repeated|runs", "premise": "Only a single experimental run was executed per prototype without repeated trials.", "hypothesis": "The study performed repeated independent experimental runs or trials."},
    {"domain": "Engineering", "label": "contradiction", "pattern": r"standard deviation|variance", "premise": "Variance and standard deviation were not measured across the sensor readings.", "hypothesis": "The study reported variance or dispersion such as standard deviation."},
    {"domain": "Management", "label": "contradiction", "pattern": r"reproducib|code|data", "premise": "Neither the survey dataset nor the analysis code can be shared or reproduced due to NDA restrictions.", "hypothesis": "The manuscript provides reproducibility details such as hyperparameters, protocols, or code availability."},
    {"domain": "Management", "label": "contradiction", "pattern": r"hypothes[ie]s", "premise": "This exploratory note does not formulate or test any formal hypotheses.", "hypothesis": "The manuscript states specific research questions or hypotheses."},
    {"domain": "Psychology", "label": "contradiction", "pattern": r"statistical", "premise": "Statistical hypothesis testing was skipped because of the pilot sample size.", "hypothesis": "The study performed statistical significance testing."},
    {"domain": "Psychology", "label": "contradiction", "pattern": r"external validation", "premise": "We did not test generalization on an independent external participant sample.", "hypothesis": "The study performed external or out-of-distribution validation."},
    {"domain": "Environmental", "label": "contradiction", "pattern": r"ablation|sensitivity", "premise": "A sensitivity analysis of the runoff parameters was not conducted.", "hypothesis": "The study performed a controlled ablation or sensitivity analysis."},
    {"domain": "Environmental", "label": "contradiction", "pattern": r"metrics", "premise": "No quantitative evaluation metrics were computed for the qualitative site maps.", "hypothesis": "The study defined and reported quantitative evaluation metrics."},
    {"domain": "Literature", "label": "contradiction", "pattern": r"limitations?", "premise": "This essay does not include a discussion of methodological limitations.", "hypothesis": "The manuscript explicitly discusses its limitations."},
    {"domain": "Theoretical", "label": "contradiction", "pattern": r"empirical|proof", "premise": "No formal proof or empirical experiment is provided for Conjecture 3.", "hypothesis": "The study provides empirical or theoretical evidence supporting its contribution claims."},
    {"domain": "AI", "label": "contradiction", "pattern": r"cross[- ]validation", "premise": "We did not use k-fold cross-validation in any of our experiments.", "hypothesis": "The study performed cross-validation."},
    {"domain": "Healthcare", "label": "contradiction", "pattern": r"repeated|runs", "premise": "Repeated independent runs were not carried out during model training.", "hypothesis": "The study performed repeated independent experimental runs or trials."},
    {"domain": "Engineering", "label": "contradiction", "pattern": r"ablation", "premise": "Component ablation was excluded from the experimental protocol.", "hypothesis": "The study performed a controlled ablation or sensitivity analysis."},
    {"domain": "Management", "label": "contradiction", "pattern": r"baseline", "premise": "We did not compare our framework against any baseline benchmark.", "hypothesis": "The study performed baseline or comparator evaluations."},

    # === 20 NEUTRAL / INSUFFICIENT ===
    {"domain": "AI", "label": "neutral", "pattern": r"ablation", "premise": "Future work should include controlled ablation experiments on the memory module.", "hypothesis": "The study performed a controlled ablation or sensitivity analysis."},
    {"domain": "AI", "label": "neutral", "pattern": r"cross[- ]validation", "premise": "Previous studies by Chen et al. (2023) performed 10-fold cross-validation on ImageNet.", "hypothesis": "The study performed cross-validation."},
    {"domain": "Healthcare", "label": "neutral", "pattern": r"external validation", "premise": "External validation on multi-center cohorts remains an important direction for future research.", "hypothesis": "The study performed external or out-of-distribution validation."},
    {"domain": "Healthcare", "label": "neutral", "pattern": r"statistical", "premise": "Clinical guidelines emphasize careful interpretation of observational biomarker trends.", "hypothesis": "The study performed statistical significance testing."},
    {"domain": "Agriculture", "label": "neutral", "pattern": r"baseline", "premise": "Drip irrigation has been widely adopted across arid agricultural basins since 2010.", "hypothesis": "The study performed baseline or comparator evaluations."},
    {"domain": "Agriculture", "label": "neutral", "pattern": r"confidence interval", "premise": "Future trials will compute 95% confidence intervals across additional soil types.", "hypothesis": "The study reported confidence intervals."},
    {"domain": "Engineering", "label": "neutral", "pattern": r"repeated|runs", "premise": "Prior researchers conducted three independent wind-tunnel trials on similar airfoils.", "hypothesis": "The study performed repeated independent experimental runs or trials."},
    {"domain": "Engineering", "label": "neutral", "pattern": r"variance", "premise": "Aluminum alloys exhibit favorable strength-to-weight ratios in aerospace frames.", "hypothesis": "The study reported variance or dispersion such as standard deviation."},
    {"domain": "Management", "label": "neutral", "pattern": r"reproducib", "premise": "Open science initiatives encourage transparent reporting in organizational research.", "hypothesis": "The manuscript provides reproducibility details such as hyperparameters, protocols, or code availability."},
    {"domain": "Management", "label": "neutral", "pattern": r"dataset", "premise": "Digital transformation has reshaped global retail logistics over the past decade.", "hypothesis": "The manuscript describes the dataset, corpus, or study materials used."},
    {"domain": "Psychology", "label": "neutral", "pattern": r"ablation", "premise": "Participants completed a 15-minute Stroop task in a quiet laboratory booth.", "hypothesis": "The study performed a controlled ablation or sensitivity analysis."},
    {"domain": "Psychology", "label": "neutral", "pattern": r"external validation", "premise": "Earlier meta-analyses examined replication rates across social psychology journals.", "hypothesis": "The study performed external or out-of-distribution validation."},
    {"domain": "Environmental", "label": "neutral", "pattern": r"statistical", "premise": "Satellite imagery provides high-resolution coverage of coastal mangrove ecosystems.", "hypothesis": "The study performed statistical significance testing."},
    {"domain": "Environmental", "label": "neutral", "pattern": r"runs", "premise": "Multiple experimental runs are recommended for future hydrological calibration studies.", "hypothesis": "The study performed repeated independent experimental runs or trials."},
    {"domain": "Literature", "label": "neutral", "pattern": r"cross[- ]validation", "premise": "Modernist poetry frequently employs fragmented syntax and shifting narrative voices.", "hypothesis": "The study performed cross-validation."},
    {"domain": "Theoretical", "label": "neutral", "pattern": r"metrics", "premise": "Hilbert spaces generalize Euclidean geometry to infinite-dimensional inner product spaces.", "hypothesis": "The study defined and reported quantitative evaluation metrics."},
    {"domain": "AI", "label": "neutral", "pattern": r"confidence interval", "premise": "Transformer models have achieved strong results across natural language benchmarks.", "hypothesis": "The study reported confidence intervals."},
    {"domain": "Healthcare", "label": "neutral", "pattern": r"ablation", "premise": "Electronic health records contain both structured codes and unstructured clinical notes.", "hypothesis": "The study performed a controlled ablation or sensitivity analysis."},
    {"domain": "Engineering", "label": "neutral", "pattern": r"cross[- ]validation", "premise": "Finite element meshes were exported in standard VTK format for visualization.", "hypothesis": "The study performed cross-validation."},
    {"domain": "Management", "label": "neutral", "pattern": r"statistical", "premise": "Other authors have applied structural equation modeling to employee retention surveys.", "hypothesis": "The study performed statistical significance testing."},
]


def _compute_metrics(y_true: list[str], y_pred: list[str], abstained: int = 0) -> dict:
    labels = ["entailment", "contradiction", "neutral"]
    idx = {l: i for i, l in enumerate(labels)}
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for t, p in zip(y_true, y_pred):
        cm[idx[t]][idx[p]] += 1
    correct = sum(cm[i][i] for i in range(3))
    total = len(y_true)
    acc = correct / total if total else 0.0
    precisions, recalls, f1s = [], [], []
    for i in range(3):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(3) if r != i)
        fn = sum(cm[i][c] for c in range(3) if c != i)
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0
        precisions.append(pr)
        recalls.append(rc)
        f1s.append(f1)
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(sum(precisions) / 3, 4),
        "macro_recall": round(sum(recalls) / 3, 4),
        "macro_f1": round(sum(f1s) / 3, 4),
        "confusion_matrix": cm,
        "abstention_rate": round(abstained / total, 4) if total else 0.0,
    }


def _map_status_to_3class(res: dict) -> str:
    st = res.get("status")
    if st in ("Supported", "Partially supported"):
        return "entailment"
    if st == "Contradicted":
        return "contradiction"
    return "neutral"


def test_60_pair_evaluation_benchmark():
    assert len(SYNTHETIC_EVAL_60) == 60
    y_true = [row["label"] for row in SYNTHETIC_EVAL_60]

    # A. Rule-based only
    t0 = time.perf_counter()
    pred_rules = [
        _map_status_to_3class(evidence.evaluate_pattern_evidence(row["premise"], row["pattern"], allow_weak_signal=False))
        for row in SYNTHETIC_EVAL_60
    ]
    t_rules = time.perf_counter() - t0
    m_rules = _compute_metrics(y_true, pred_rules)

    # B. NLI-only (measure load time + peak traced memory + batch inference time)
    nli_engine.reset_nli_cache()
    tracemalloc.start()
    t_load_0 = time.perf_counter()
    _ = nli_engine.predict(SYNTHETIC_EVAL_60[0]["premise"], SYNTHETIC_EVAL_60[0]["hypothesis"])
    t_load = time.perf_counter() - t_load_0

    t1 = time.perf_counter()
    nli_out = nli_engine.predict_batch([(r["premise"], r["hypothesis"]) for r in SYNTHETIC_EVAL_60])
    t_nli = time.perf_counter() - t1
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pred_nli = ["neutral" if r.abstained else r.predicted_label for r in nli_out]
    abst_nli = sum(1 for r in nli_out if r.abstained)
    m_nli = _compute_metrics(y_true, pred_nli, abstained=abst_nli)

    # C. Hybrid rule-based + NLI
    t2 = time.perf_counter()
    pred_hybrid = []
    abst_hybrid = 0
    for row in SYNTHETIC_EVAL_60:
        res = evidence.evaluate_claim_with_nli(
            row["premise"],
            row["hypothesis"],
            pattern=row["pattern"],
            allow_weak_signal=False,
        )
        pred_hybrid.append(_map_status_to_3class(res))
        if any(d.get("abstained") for d in res.get("nli_details", [])):
            abst_hybrid += 1
    t_hybrid = time.perf_counter() - t2
    m_hybrid = _compute_metrics(y_true, pred_hybrid, abstained=abst_hybrid)

    st = nli_engine.nli_status()
    print("\n=== NLI 60-PAIR SYNTHETIC EVALUATION BENCHMARK ===")
    print(
        f"Engine: {st['active_engine']} | Model: {st['active_model']} | "
        f"Model Load Time: {st['load_time_ms']}ms | Peak RSS: {st['peak_rss_mb']} MB | "
        f"Traced Mem: {peak_traced_bytes / (1024*1024):.2f} MB"
    )
    print(f"Rule-based : {m_rules} | time={t_rules:.3f}s")
    print(f"NLI-only   : {m_nli} | time={t_nli:.3f}s")
    print(f"Hybrid     : {m_hybrid} | time={t_hybrid:.3f}s")

    # Report actual comparative metrics without forcing artificial outcomes
    assert m_hybrid["accuracy"] >= 0.80
    assert m_hybrid["macro_f1"] >= 0.80
    assert m_nli["accuracy"] > 0.50
