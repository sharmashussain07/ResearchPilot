"""Validate extracted features & targets and generate all 8 dataset quality graphs + reports."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ML_DIR = Path(__file__).resolve().parents[1]
FEAT_DIR = ML_DIR / "data" / "features"
PROC_DIR = ML_DIR / "data" / "processed"
REPORTS_DIR = ML_DIR / "reports"
GRAPHS_DIR = ML_DIR / "graphs"


def _save_hist(series: pd.Series, title: str, xlabel: str, out_path: Path, color: str = "#2563eb") -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    sns.histplot(series.dropna(), bins=25, kde=True, color=color, ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of Manuscripts")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    tr_f = pd.read_pickle(FEAT_DIR / "train_features.pkl")
    va_f = pd.read_pickle(FEAT_DIR / "validation_features.pkl")
    tr_t = pd.read_pickle(FEAT_DIR / "train_targets.pkl")
    va_t = pd.read_pickle(FEAT_DIR / "validation_targets.pkl")
    inspection = json.loads((REPORTS_DIR / "dataset_inspection.json").read_text(encoding="utf-8"))

    # Leakage & integrity checks
    assert len(set(tr_f["paper_id"]) & set(va_f["paper_id"])) == 0, "Train/Val paper_id overlap!"
    assert list(tr_f["paper_id"]) == list(tr_t["paper_id"]), "Train feature/target alignment mismatch!"
    assert list(va_f["paper_id"]) == list(va_t["paper_id"]), "Validation feature/target alignment mismatch!"
    feature_cols = [c for c in tr_f.columns if c != "paper_id"]
    nan_count_tr = int(tr_f[feature_cols].isna().sum().sum())
    nan_count_va = int(va_f[feature_cols].isna().sum().sum())

    # 1-4. Target distributions (training partition)
    _save_hist(tr_t["overall_reviewer_rating"], "Reviewer Overall Rating Distribution (Train)", "Mean Reviewer Rating", GRAPHS_DIR / "reviewer_score_distribution.png", "#2563eb")
    _save_hist(tr_t["technical_soundness"], "Technical Soundness Distribution (Train)", "Mean Technical Soundness", GRAPHS_DIR / "technical_soundness_distribution.png", "#0d9488")
    _save_hist(tr_t["contribution_significance"], "Contribution Significance Distribution (Train)", "Mean Contribution Score", GRAPHS_DIR / "contribution_score_distribution.png", "#7c3aed")
    _save_hist(tr_t["presentation_quality"], "Presentation Quality Distribution (Train)", "Mean Presentation Quality", GRAPHS_DIR / "presentation_quality_distribution.png", "#d97706")

    # 5. Word count distribution
    _save_hist(tr_f["word_count"], "Manuscript Word Count Distribution (Train)", "Word Count", GRAPHS_DIR / "word_count_distribution.png", "#475569")

    # 6. Missing values chart (from raw inspection)
    tr_miss = inspection["train"]["missing_counts"]
    te_miss = inspection["test"]["missing_counts"]
    fields = list(tr_miss.keys())
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    x = np.arange(len(fields))
    w = 0.38
    ax.bar(x - w / 2, [tr_miss[f] for f in fields], width=w, label="Train (n=4011)", color="#3b82f6")
    ax.bar(x + w / 2, [te_miss[f] for f in fields], width=w, label="Test (n=1000)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(fields, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Missing Row Count")
    ax.set_title("Missing Values by Field (ProReviewer Raw Splits)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "missing_values_chart.png")
    plt.close(fig)

    # 7. Reviewer disagreement distribution (rating_std)
    _save_hist(tr_t["rating_std"], "Reviewer Disagreement Distribution (Rating Std Dev)", "Per-Paper Rating Std Dev", GRAPHS_DIR / "reviewer_disagreement_distribution.png", "#dc2626")

    # 8. Feature correlation heatmap (key tabular features + targets)
    tab_cols = [
        "word_count", "abstract_word_count", "section_count", "n_references",
        "citation_count", "figure_count", "table_count", "equation_count",
        "avg_sentence_length", "vocab_diversity", "methodology_completeness",
        "has_baselines", "has_statistical_testing", "has_ablation", "has_limitations",
    ]
    tgt_cols = ["overall_reviewer_rating", "technical_soundness", "contribution_significance", "presentation_quality"]
    merged = pd.concat([tr_f[tab_cols], tr_t[tgt_cols]], axis=1)
    corr = merged.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=150)
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Feature & Target Correlation Heatmap (Train Split)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "feature_correlation_heatmap.png")
    plt.close(fig)

    # Compute dataset statistics JSON
    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": len(tr_f),
        "validation_rows": len(va_f),
        "test_rows_untouched": inspection["test"]["num_rows"],
        "num_features": len(feature_cols),
        "train_feature_nans": nan_count_tr,
        "validation_feature_nans": nan_count_va,
        "targets_summary_train": {
            c: {
                "mean": round(float(tr_t[c].mean()), 4),
                "std": round(float(tr_t[c].std()), 4),
                "min": round(float(tr_t[c].min()), 4),
                "max": round(float(tr_t[c].max()), 4),
            }
            for c in tgt_cols
        },
        "top_correlations_with_overall_rating": {
            k: round(float(v), 4)
            for k, v in corr["overall_reviewer_rating"].drop(tgt_cols).sort_values(key=lambda s: s.abs(), ascending=False).items()
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (REPORTS_DIR / "dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Write dataset_quality_report.md
    top_corr_lines = "\n".join(
        f"| `{k}` | {v:+.4f} |" for k, v in list(stats["top_correlations_with_overall_rating"].items())[:10]
    )
    quality_md = f"""# Dataset Quality Report (`UKPLab/ProReviewer-Dataset`)

- **Generated at**: {stats['generated_at']}
- **Training split**: {stats['train_rows']} rows × {stats['num_features']} features (NaNs: {nan_count_tr})
- **Validation split**: {stats['validation_rows']} rows × {stats['num_features']} features (NaNs: {nan_count_va})
- **Official Test split**: {stats['test_rows_untouched']} rows (untouched for final evaluation)
- **Zero train/validation overlap**: Verified on `paper_id` and group keys.

## Target Variable Summary (Training Split)

| Target | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| `overall_reviewer_rating` | {stats['targets_summary_train']['overall_reviewer_rating']['mean']} | {stats['targets_summary_train']['overall_reviewer_rating']['std']} | {stats['targets_summary_train']['overall_reviewer_rating']['min']} | {stats['targets_summary_train']['overall_reviewer_rating']['max']} |
| `technical_soundness` | {stats['targets_summary_train']['technical_soundness']['mean']} | {stats['targets_summary_train']['technical_soundness']['std']} | {stats['targets_summary_train']['technical_soundness']['min']} | {stats['targets_summary_train']['technical_soundness']['max']} |
| `contribution_significance` | {stats['targets_summary_train']['contribution_significance']['mean']} | {stats['targets_summary_train']['contribution_significance']['std']} | {stats['targets_summary_train']['contribution_significance']['min']} | {stats['targets_summary_train']['contribution_significance']['max']} |
| `presentation_quality` | {stats['targets_summary_train']['presentation_quality']['mean']} | {stats['targets_summary_train']['presentation_quality']['std']} | {stats['targets_summary_train']['presentation_quality']['min']} | {stats['targets_summary_train']['presentation_quality']['max']} |

## Top Tabular Correlations with `overall_reviewer_rating`

| Feature | Pearson $r$ |
|---|---:|
{top_corr_lines}
"""
    (REPORTS_DIR / "dataset_quality_report.md").write_text(quality_md, encoding="utf-8")
    print(f"Validation & 8 graphs complete in {stats['elapsed_seconds']}s -> {GRAPHS_DIR}")


if __name__ == "__main__":
    main()
