"""Reproducible Scientific Validation & Benchmarking Script for ResearchPilot v2.1.

Benchmarks:
1. Retrieval baselines (TF-IDF, BM25, SPECTER2, Legacy Hybrid 0.7/0.3, Improved Hybrid BM25+SPECTER2+RRF)
   across 30 multi-discipline queries: Precision@5, Recall@10, MRR, nDCG@10, runtime, peak RSS.
2. Evidence & Epistemic Classification (Rule-based v1 vs Hybrid NLI+Context v2.1)
   across labeled multi-discipline statements: Precision, Recall, F1, Confusion Matrix, MAE, RMSE, Spearman rho.
3. Generates SVG evaluation graphs in `docs/evaluation_graphs/` and a markdown summary.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import psutil

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import embeddings, evaluation_metrics, evidence, literature_comparison, scientific_embeddings
from tests.test_scientific_embeddings import _build_30_query_collection, _eval_ranking


LABELED_EPISTEMIC_CASES = [
    ("We conducted 5-fold cross-validation and compared against three baselines.", r"\b(?:cross[- ]validation|baseline|compared)\b", 1),
    ("The method was evaluated on ImageNet but failed to improve top-1 accuracy.", r"\b(?:evaluated|method|accuracy)\b", 1),
    ("The experiment did not produce statistically significant results (p = 0.42).", r"\b(?:experiment|significant)\b", 1),
    ("The ablation study was not performed due to hardware constraints.", r"\b(?:ablation|performed)\b", 0),
    ("Future work should perform cross-validation on multi-center cohorts.", r"\b(?:cross[- ]validation|perform)\b", 0),
    ("Previous researchers (Smith et al., 2021) evaluated this baseline on CIFAR-10.", r"\b(?:evaluated|baseline)\b", 0),
    ("If such experiments were conducted, they might reveal stronger effects.", r"\b(?:experiments|conducted)\b", 0),
    ("We report mean ± standard deviation (0.84 ± 0.02) across five random seeds.", r"\b(?:standard deviation|seeds)\b", 1),
    ("No statistical significance testing was conducted in this preliminary note.", r"\b(?:statistical|significance|conducted)\b", 0),
    ("Our qualitative thematic analysis of 24 interviews identified three core themes.", r"\b(?:analysis|interviews|identified)\b", 1),
]


def _clf_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def _svg_bar_chart(title: str, labels: list[str], series: list[tuple[str, list[float], str]], out_path: Path) -> None:
    width, height = 760, 360
    margin_l, margin_r, margin_t, margin_b = 70, 30, 55, 75
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    n_groups = len(labels)
    n_series = len(series)
    group_w = plot_w / max(1, n_groups)
    bar_w = min(34.0, (group_w * 0.72) / max(1, n_series))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Segoe UI, Arial" font-size="16" font-weight="600" fill="#1e293b">{title}</text>',
        f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{width - margin_r}" y2="{margin_t + plot_h}" stroke="#94a3b8" stroke-width="1.5"/>',
        f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#94a3b8" stroke-width="1.5"/>',
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = margin_t + plot_h * (1.0 - tick)
        lines.append(f'<line x1="{margin_l}" y1="{y:.1f}" x2="{width - margin_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{margin_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="11" fill="#64748b">{tick:.2f}</text>')

    for gi, lbl in enumerate(labels):
        gx = margin_l + gi * group_w + (group_w - n_series * bar_w) / 2.0
        for si, (sname, vals, color) in enumerate(series):
            val = max(0.0, min(1.0, float(vals[gi])))
            bh = val * plot_h
            bx = gx + si * bar_w
            by = margin_t + plot_h - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            lines.append(f'<text x="{bx + (bar_w - 2)/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="9.5" fill="#334155">{val:.2f}</text>')
        lines.append(f'<text x="{margin_l + (gi + 0.5)*group_w:.1f}" y="{margin_t + plot_h + 20}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11.5" fill="#1e293b">{lbl}</text>')

    # Legend
    lx = margin_l
    for sname, _, color in series:
        lines.append(f'<rect x="{lx}" y="{height - 26}" width="12" height="12" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{lx + 16}" y="{height - 16}" font-family="Segoe UI, Arial" font-size="11" fill="#334155">{sname}</text>')
        lx += 135

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    proc = psutil.Process()
    queries, corpus = _build_30_query_collection()
    corpus_texts = [f"{d['title']}. {d['abstract']}".strip() for d in corpus]
    corpus_ids = [d["id"] for d in corpus]

    # 1. TF-IDF
    t0 = time.perf_counter()
    tfidf_m = []
    tfidf_sims_all = []
    for q in queries:
        qt = f"{q['title']}. {q['abstract']}".strip()
        sims = embeddings._tfidf_pairwise([qt], corpus_texts)[0]
        tfidf_sims_all.append(sims)
        tfidf_m.append(_eval_ranking([corpus_ids[i] for i in np.argsort(-sims)], q["relevant"]))
    t_tfidf = time.perf_counter() - t0

    # 2. BM25
    t1 = time.perf_counter()
    bm25_m = []
    bm25_sims_all = []
    for q in queries:
        qt = f"{q['title']}. {q['abstract']}".strip()
        scores = np.array(literature_comparison.bm25_scores(qt, corpus_texts), dtype=float)
        bm25_sims_all.append(scores)
        bm25_m.append(_eval_ranking([corpus_ids[i] for i in np.argsort(-scores)], q["relevant"]))
    t_bm25 = time.perf_counter() - t1

    # 3. SPECTER2 + Hybrid + Improved Hybrid (BM25 + SPECTER2 + RRF)
    t2 = time.perf_counter()
    c_res = scientific_embeddings.embed_documents(corpus, db=None)
    q_res = scientific_embeddings.embed_documents(queries, db=None)
    t_sp_embed = time.perf_counter() - t2
    c_vecs = [r.vector for r in c_res]

    sp_m, leg_hy_m, rrf_hy_m = [], [], []
    for qi, q in enumerate(queries):
        qv = q_res[qi].vector
        sp_sims = np.array([scientific_embeddings.cosine_similarity(qv, cv) for cv in c_vecs])
        tf_sims = tfidf_sims_all[qi]
        bm_sims = bm25_sims_all[qi]

        sp_order_idx = list(np.argsort(-sp_sims))
        bm_order_idx = list(np.argsort(-bm_sims))
        tf_order_idx = list(np.argsort(-tf_sims))

        sp_m.append(_eval_ranking([corpus_ids[i] for i in sp_order_idx], q["relevant"]))
        leg_hy = 0.7 * sp_sims + 0.3 * tf_sims
        leg_hy_m.append(_eval_ranking([corpus_ids[i] for i in np.argsort(-leg_hy)], q["relevant"]))

        rrf_scores = literature_comparison.reciprocal_rank_fusion([sp_order_idx, bm_order_idx, tf_order_idx], k=60)
        rrf_order_idx = sorted(range(len(corpus)), key=lambda i: rrf_scores.get(i, 0.0), reverse=True)
        rrf_hy_m.append(_eval_ranking([corpus_ids[i] for i in rrf_order_idx], q["relevant"]))

    def _avg(ms):
        arr = np.mean(ms, axis=0)
        return {
            "P@5": round(float(arr[0]), 4),
            "R@10": round(float(arr[1]), 4),
            "MRR": round(float(arr[2]), 4),
            "nDCG@10": round(float(arr[3]), 4),
        }

    ret_summary = {
        "TF-IDF": {**_avg(tfidf_m), "time_s": round(t_tfidf, 3)},
        "BM25": {**_avg(bm25_m), "time_s": round(t_bm25, 3)},
        "SPECTER2": {**_avg(sp_m), "time_s": round(t_sp_embed, 3)},
        "Legacy Hybrid (0.7 SP + 0.3 TF-IDF)": _avg(leg_hy_m),
        "Improved Hybrid (SPECTER2 + BM25 + RRF)": _avg(rrf_hy_m),
    }

    # 4. Epistemic Evidence Classification (Naive Regex vs Improved Context+NLI)
    import re
    y_true = [c[2] for c in LABELED_EPISTEMIC_CASES]
    y_naive = [1 if re.search(pat, txt, re.I) else 0 for txt, pat, _ in LABELED_EPISTEMIC_CASES]
    y_v21 = [
        1 if evidence.evaluate_claim_with_nli(txt, "The study performed this activity.", pattern=pat, use_nli=True)["passed"] else 0
        for txt, pat, _ in LABELED_EPISTEMIC_CASES
    ]
    clf_naive = _clf_metrics(y_true, y_naive)
    clf_v21 = _clf_metrics(y_true, y_v21)

    # 5. Alignment metrics (MAE, RMSE, Spearman) on epistemic binary scores vs ground truth
    align_naive = evaluation_metrics.compute_alignment_metrics([float(x) for x in y_naive], [float(x) for x in y_true])
    align_v21 = evaluation_metrics.compute_alignment_metrics([float(x) for x in y_v21], [float(x) for x in y_true])

    peak_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    graphs_dir = ROOT_DIR / "docs" / "evaluation_graphs"
    _svg_bar_chart(
        "30-Query Scientific Retrieval Benchmark (TF-IDF vs BM25 vs SPECTER2 vs RRF)",
        ["P@5", "R@10", "MRR", "nDCG@10"],
        [
            ("TF-IDF", [ret_summary["TF-IDF"][k] for k in ("P@5", "R@10", "MRR", "nDCG@10")], "#94a3b8"),
            ("BM25", [ret_summary["BM25"][k] for k in ("P@5", "R@10", "MRR", "nDCG@10")], "#64748b"),
            ("SPECTER2", [ret_summary["SPECTER2"][k] for k in ("P@5", "R@10", "MRR", "nDCG@10")], "#3b82f6"),
            ("RRF Hybrid", [ret_summary["Improved Hybrid (SPECTER2 + BM25 + RRF)"][k] for k in ("P@5", "R@10", "MRR", "nDCG@10")], "#10b981"),
        ],
        graphs_dir / "retrieval_benchmark.svg",
    )
    _svg_bar_chart(
        "Epistemic Evidence Verification (Naive Keyword vs Improved NLI+Context v2.1)",
        ["Precision", "Recall", "F1-score"],
        [
            ("Naive Keyword", [clf_naive["precision"], clf_naive["recall"], clf_naive["f1"]], "#f59e0b"),
            ("Improved v2.1", [clf_v21["precision"], clf_v21["recall"], clf_v21["f1"]], "#10b981"),
        ],
        graphs_dir / "epistemic_classification.svg",
    )

    print("=== RETRIEVAL BENCHMARK ===")
    for k, v in ret_summary.items():
        print(f"  {k}: {v}")
    print("=== EPISTEMIC CLASSIFICATION ===")
    print(f"  Naive Keyword: {clf_naive} | align={align_naive}")
    print(f"  Improved v2.1: {clf_v21} | align={align_v21}")
    print(f"=== SYSTEM ===\n  Peak RSS: {peak_rss_mb} MB | Graphs saved to: {graphs_dir}")


if __name__ == "__main__":
    main()
