"""Preprocess UKPLab/ProReviewer-Dataset: normalize text, extract sections & targets, group-split train/val."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import parsing

ML_DIR = BACKEND_DIR / "ml"
RAW_DIR = ML_DIR / "data" / "raw"
PROC_DIR = ML_DIR / "data" / "processed"
REPORTS_DIR = ML_DIR / "reports"


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def _parse_semicolon_floats(val: Any) -> list[float]:
    if val is None:
        return []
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


def _normalize_markdown(md: str) -> str:
    """Normalize whitespace and markdown formatting while preserving math, numbers, and section boundaries."""
    txt = (md or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    # Normalize markdown headings (# 1. Introduction -> 1. Introduction) for section splitter compatibility
    txt = re.sub(r"(?m)^#{1,6}\s+", "", txt)
    # Collapse >2 consecutive blank lines
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def _extract_sections_extended(text: str) -> tuple[dict[str, str], str]:
    """Identify standard academic sections + abstract."""
    secs = parsing.split_sections(text)
    abstract = parsing.find_abstract(text, secs)
    if abstract and "abstract" not in secs:
        secs["abstract"] = abstract
    # Ensure experiments alias if experimental_setup or results present
    if "experiments" not in secs and secs.get("experimental_setup"):
        secs["experiments"] = secs["experimental_setup"]
    return secs, abstract


def main() -> None:
    t0 = time.perf_counter()
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load test titles/ids solely for leakage check & test_manifest.json (never modified or used in training)
    test_titles: set[str] = set()
    test_hashes: set[str] = set()
    test_count = 0
    with gzip.open(RAW_DIR / "test.jsonl.gz", "rt", encoding="utf-8") as tfh:
        for line in tfh:
            if not line.strip():
                continue
            row = json.loads(line)
            test_count += 1
            test_titles.add(_norm_title(row.get("title") or ""))
            md = str(row.get("markdown") or "").strip()
            if md:
                test_hashes.add(hashlib.sha256(md.encode("utf-8")).hexdigest())

    records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    low_quality_logs: list[dict[str, Any]] = []
    seen_train_hashes: set[str] = set()
    dup_within_train = 0
    cross_test_title_overlap = 0

    with gzip.open(RAW_DIR / "train.jsonl.gz", "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            pid = str(row.get("paper_id") or f"row_{idx}").strip()
            arxiv_id = str(row.get("arxiv_id") or "").strip()
            title = str(row.get("title") or "").strip()
            raw_md = str(row.get("markdown") or "")
            proc_txt = _normalize_markdown(raw_md)
            words = len(proc_txt.split())
            scores = row.get("scores") or {}
            reviews = row.get("reviews") or []

            # Validate targets
            overall = scores.get("rating_avg")
            soundness = scores.get("soundness_avg")
            contribution = scores.get("contribution_avg")
            presentation = scores.get("presentation_avg")
            if None in (overall, soundness, contribution, presentation) or words < 150:
                excluded.append({
                    "paper_id": pid,
                    "title": title[:100],
                    "words": words,
                    "reason": "missing_targets" if words >= 150 else f"insufficient_text ({words} words)",
                })
                continue

            md_hash = hashlib.sha256(proc_txt.encode("utf-8")).hexdigest()
            if md_hash in seen_train_hashes:
                dup_within_train += 1
                excluded.append({"paper_id": pid, "title": title[:100], "words": words, "reason": "exact_duplicate_in_train"})
                continue
            seen_train_hashes.add(md_hash)

            nt = _norm_title(title)
            if nt and nt in test_titles:
                cross_test_title_overlap += 1
                low_quality_logs.append({"paper_id": pid, "note": "normalized_title_matches_test_split_kept_separate"})

            if words < 500:
                low_quality_logs.append({"paper_id": pid, "words": words, "note": "short_manuscript_under_500_words"})

            secs, abstract = _extract_sections_extended(proc_txt)
            refs = parsing.parse_references(secs)

            r_list = _parse_semicolon_floats(scores.get("rating"))
            s_list = _parse_semicolon_floats(scores.get("soundness"))
            c_list = _parse_semicolon_floats(scores.get("contribution"))
            p_list = _parse_semicolon_floats(scores.get("presentation"))

            group_key = arxiv_id or nt or pid
            records.append({
                "paper_id": pid,
                "arxiv_id": arxiv_id,
                "group_key": group_key,
                "title": title,
                "abstract": abstract,
                "raw_markdown": raw_md,
                "processed_text": proc_txt,
                "text_hash": md_hash,
                "word_count": words,
                "section_keys": sorted(secs.keys()),
                "sections": secs,
                "n_references": len(refs),
                # Targets & evaluation metadata (strictly separated from features downstream)
                "overall_reviewer_rating": float(overall),
                "technical_soundness": float(soundness),
                "contribution_significance": float(contribution),
                "presentation_quality": float(presentation),
                "rating_std": round(float(np.std(r_list)), 4) if len(r_list) > 1 else 0.0,
                "soundness_std": round(float(np.std(s_list)), 4) if len(s_list) > 1 else 0.0,
                "contribution_std": round(float(np.std(c_list)), 4) if len(c_list) > 1 else 0.0,
                "presentation_std": round(float(np.std(p_list)), 4) if len(p_list) > 1 else 0.0,
                "confidence_avg": float(scores.get("confidence_avg") or 0.0),
                "review_count": len(reviews),
            })

    # Paper-group-aware train / validation split (85% train, 15% validation)
    groups = [r["group_key"] for r in records]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(gss.split(records, groups=groups))

    train_out = PROC_DIR / "train_processed.jsonl.gz"
    val_out = PROC_DIR / "validation_processed.jsonl.gz"

    with gzip.open(train_out, "wt", encoding="utf-8") as ftr:
        for i in train_idx:
            ftr.write(json.dumps(records[i], ensure_ascii=False) + "\n")
    with gzip.open(val_out, "wt", encoding="utf-8") as fval:
        for i in val_idx:
            fval.write(json.dumps(records[i], ensure_ascii=False) + "\n")

    test_manifest = {
        "dataset_id": "UKPLab/ProReviewer-Dataset",
        "split": "test",
        "num_rows": test_count,
        "raw_parquet_path": str(RAW_DIR / "test.parquet"),
        "raw_jsonl_gz_path": str(RAW_DIR / "test.jsonl.gz"),
        "untouched_for_final_eval": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (PROC_DIR / "test_manifest.json").write_text(json.dumps(test_manifest, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    report_md = f"""# Preprocessing Report

- **Generated at**: {datetime.now(timezone.utc).isoformat()}
- **Source**: `UKPLab/ProReviewer-Dataset` (`train` split = 4,011 rows; `test` split = {test_count} rows untouched)
- **Usable manuscripts**: {len(records)}
- **Excluded manuscripts**: {len(excluded)}
- **Exact duplicates within train**: {dup_within_train}
- **Cross-split normalized title matches**: {cross_test_title_overlap}
- **Low-quality / short manuscript warnings**: {len(low_quality_logs)}
- **Train split count**: {len(train_idx)} (85%, group-aware on `arxiv_id` / normalized title / `paper_id`)
- **Validation split count**: {len(val_idx)} (15%, zero group overlap with train)
- **Processing time**: {elapsed}s
"""
    (REPORTS_DIR / "preprocessing_report.md").write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
