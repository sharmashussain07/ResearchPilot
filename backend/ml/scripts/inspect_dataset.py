"""Inspect UKPLab/ProReviewer-Dataset nested schema, rating scales, missing values, and duplicates."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

ML_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ML_DIR / "data" / "raw"
REPORTS_DIR = ML_DIR / "reports"


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def _parse_semicolon_floats(val: Any) -> list[float]:
    if val is None:
        return []
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [float(val)] if math.isfinite(float(val)) else []
    out: list[float] = []
    for part in str(val).split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            f = float(part)
            if math.isfinite(f):
                out.append(f)
        except ValueError:
            continue
    return out


def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "missing": None, "min": None, "max": None, "mean": None, "std": None, "median": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "median": round(float(np.median(arr)), 4),
    }


def inspect_split(split_name: str, gz_path: Path) -> tuple[dict[str, Any], dict[str, set[str]]]:
    n_rows = 0
    missing = {
        "paper_id": 0,
        "title": 0,
        "markdown": 0,
        "reviews": 0,
        "rating_avg": 0,
        "soundness_avg": 0,
        "contribution_avg": 0,
        "presentation_avg": 0,
        "confidence_avg": 0,
        "primary_area": 0,
    }
    vals: dict[str, list[float]] = {
        "rating_avg": [],
        "soundness_avg": [],
        "contribution_avg": [],
        "presentation_avg": [],
        "confidence_avg": [],
        "review_count": [],
        "word_count": [],
        "rating_individual": [],
        "soundness_individual": [],
        "contribution_individual": [],
        "presentation_individual": [],
    }
    venues: dict[str, int] = {}
    seen_pids: set[str] = set()
    seen_titles: set[str] = set()
    seen_hashes: set[str] = set()
    dup_pids = 0
    dup_titles = 0
    dup_hashes = 0

    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            n_rows += 1
            pid = str(row.get("paper_id") or "").strip()
            title = str(row.get("title") or "").strip()
            md = str(row.get("markdown") or "").strip()
            reviews = row.get("reviews") or []
            scores = row.get("scores") or {}
            meta = row.get("metadata") or {}

            if not pid:
                missing["paper_id"] += 1
            else:
                if pid in seen_pids:
                    dup_pids += 1
                seen_pids.add(pid)

            if not title:
                missing["title"] += 1
            else:
                nt = _norm_title(title)
                if nt in seen_titles:
                    dup_titles += 1
                seen_titles.add(nt)

            if not md:
                missing["markdown"] += 1
            else:
                mh = hashlib.sha256(md.encode("utf-8")).hexdigest()
                if mh in seen_hashes:
                    dup_hashes += 1
                seen_hashes.add(mh)
                vals["word_count"].append(float(len(md.split())))

            if not reviews:
                missing["reviews"] += 1
            vals["review_count"].append(float(len(reviews)))

            area = str(meta.get("primary_area") or "").strip()
            if not area:
                missing["primary_area"] += 1
            venue = str(meta.get("venue") or "unknown").strip()
            venues[venue] = venues.get(venue, 0) + 1

            for k in ("rating_avg", "soundness_avg", "contribution_avg", "presentation_avg", "confidence_avg"):
                v = scores.get(k)
                if v is None or (isinstance(v, float) and not math.isfinite(v)):
                    missing[k] += 1
                else:
                    vals[k].append(float(v))

            vals["rating_individual"].extend(_parse_semicolon_floats(scores.get("rating")))
            vals["soundness_individual"].extend(_parse_semicolon_floats(scores.get("soundness")))
            vals["contribution_individual"].extend(_parse_semicolon_floats(scores.get("contribution")))
            vals["presentation_individual"].extend(_parse_semicolon_floats(scores.get("presentation")))

    summary = {
        "split": split_name,
        "num_rows": n_rows,
        "missing_counts": missing,
        "duplicates_within_split": {
            "duplicate_paper_ids": dup_pids,
            "duplicate_normalized_titles": dup_titles,
            "duplicate_markdown_hashes": dup_hashes,
        },
        "top_venues": dict(sorted(venues.items(), key=lambda kv: -kv[1])[:10]),
        "distributions": {k: _stats(v) for k, v in vals.items()},
    }
    id_sets = {"paper_ids": seen_pids, "titles": seen_titles, "hashes": seen_hashes}
    return summary, id_sets


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_sum, train_ids = inspect_split("train", RAW_DIR / "train.jsonl.gz")
    test_sum, test_ids = inspect_split("test", RAW_DIR / "test.jsonl.gz")

    cross_split_dups = {
        "shared_paper_ids": len(train_ids["paper_ids"] & test_ids["paper_ids"]),
        "shared_normalized_titles": len(train_ids["titles"] & test_ids["titles"]),
        "shared_markdown_hashes": len(train_ids["hashes"] & test_ids["hashes"]),
    }

    report = {
        "train": train_sum,
        "test": test_sum,
        "cross_split_overlap": cross_split_dups,
    }
    out_path = REPORTS_DIR / "dataset_inspection.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Inspection report saved -> {out_path}")
    print(f"Train rows: {train_sum['num_rows']} | Test rows: {test_sum['num_rows']}")
    print(f"Train missing: {train_sum['missing_counts']}")
    print(f"Test missing : {test_sum['missing_counts']}")
    print(f"Cross-split overlap: {cross_split_dups}")
    for k in ("rating_avg", "soundness_avg", "contribution_avg", "presentation_avg", "confidence_avg"):
        print(f"  Train {k}: {train_sum['distributions'][k]}")
        print(f"  Test  {k}: {test_sum['distributions'][k]}")


if __name__ == "__main__":
    main()
