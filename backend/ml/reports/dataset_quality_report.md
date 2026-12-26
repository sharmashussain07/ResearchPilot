# Dataset Quality Report (`UKPLab/ProReviewer-Dataset`)

- **Generated at**: 2026-12-25T06:12:03.182349+00:00
- **Training split**: 3409 rows × 798 features (NaNs: 0)
- **Validation split**: 602 rows × 798 features (NaNs: 0)
- **Official Test split**: 1000 rows (untouched for final evaluation)
- **Zero train/validation overlap**: Verified on `paper_id` and group keys.

## Target Variable Summary (Training Split)

| Target | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| `overall_reviewer_rating` | 5.066 | 0.9565 | 1.0 | 8.0 |
| `technical_soundness` | 2.6575 | 0.388 | 1.25 | 4.0 |
| `contribution_significance` | 2.4317 | 0.4052 | 1.0 | 3.8 |
| `presentation_quality` | 2.7074 | 0.4298 | 1.25 | 4.0 |

## Top Tabular Correlations with `overall_reviewer_rating`

| Feature | Pearson $r$ |
|---|---:|
| `word_count` | +0.1689 |
| `has_limitations` | -0.0688 |
| `equation_count` | -0.0472 |
| `figure_count` | -0.0415 |
| `table_count` | -0.0403 |
| `avg_sentence_length` | +0.0379 |
| `has_ablation` | +0.0193 |
| `methodology_completeness` | -0.0181 |
| `has_baselines` | -0.0165 |
| `abstract_word_count` | -0.0126 |
