"""Faculty Evaluation CSV Template & Alignment Metrics (MAE, RMSE, Spearman).

Generates a blank CSV template for independent faculty scoring and computes
alignment metrics between ResearchPilot scores and real faculty scores.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Iterable


FACULTY_CSV_HEADERS = [
    "manuscript_id",
    "title",
    "discipline",
    "research_clarity",
    "novelty",
    "methodology",
    "experiments",
    "structure",
    "literature",
    "overall",
    "reviewer_comments",
]


def generate_faculty_evaluation_csv(
    manuscripts: Iterable[dict] | None = None,
    output_path: Path | None = None,
) -> str:
    """Generate a faculty evaluation CSV template with blank reviewer score columns."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FACULTY_CSV_HEADERS)
    for m in manuscripts or []:
        writer.writerow([
            m.get("manuscript_id", ""),
            m.get("title", ""),
            m.get("discipline", ""),
            "",  # research_clarity (0-100)
            "",  # novelty (0-100)
            "",  # methodology (0-100)
            "",  # experiments (0-100)
            "",  # structure (0-100)
            "",  # literature (0-100)
            "",  # overall (0-100)
            "",  # reviewer_comments
        ])
    content = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    return content


def _average_ranks(values: list[float]) -> list[float]:
    """Compute 1-based average ranks (handling ties) for Spearman correlation."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return max(-1.0, min(1.0, num / (dx * dy)))


def compute_alignment_metrics(predicted: list[float], faculty: list[float]) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, and Spearman rank correlation between predicted and faculty scores."""
    if len(predicted) != len(faculty) or not predicted:
        raise ValueError("predicted and faculty score lists must be non-empty and equal length.")
    n = len(predicted)
    diffs = [float(p) - float(f) for p, f in zip(predicted, faculty)]
    mae = sum(abs(d) for d in diffs) / n
    rmse = math.sqrt(sum(d * d for d in diffs) / n)
    spearman = _pearson(_average_ranks([float(p) for p in predicted]), _average_ranks([float(f) for f in faculty]))
    return {
        "n": n,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "spearman_rho": round(spearman, 4) if spearman is not None else None,
    }
