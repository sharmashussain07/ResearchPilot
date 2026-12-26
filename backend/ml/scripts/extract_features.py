"""Extract structural, writing, research-evidence, and SPECTER2 semantic features.

Strictly prevents data leakage (uses only manuscript text, title, and abstract).
Supports --pilot N for CPU/RAM benchmarking and checkpointed resume for full runs.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, Truncation

ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

ML_DIR = BACKEND_DIR / "ml"
PROC_DIR = ML_DIR / "data" / "processed"
FEAT_DIR = ML_DIR / "data" / "features"
CKPT_DIR = FEAT_DIR / "checkpoints"

SPECTER2_DIM = 768
SPECTER2_REPO = "zuliaio/specter2-proximity-onnx"
_SP_SESS = None
_SP_TOK = None
_SP_INPUTS: set[str] = set()


def _get_specter2():
    global _SP_SESS, _SP_TOK, _SP_INPUTS
    if _SP_SESS is not None:
        return _SP_SESS, _SP_TOK, _SP_INPUTS
    try:
        model_path = hf_hub_download(repo_id=SPECTER2_REPO, filename="model_int8.onnx")
    except Exception:
        model_path = hf_hub_download(repo_id=SPECTER2_REPO, filename="model.onnx")
    tok_path = hf_hub_download(repo_id=SPECTER2_REPO, filename="tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    tok.truncation = Truncation(max_length=512)
    _SP_TOK = tok.compile()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _SP_SESS = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    _SP_INPUTS = {i.name for i in _SP_SESS.get_inputs()}
    return _SP_SESS, _SP_TOK, _SP_INPUTS


def _embed_specter2_batch(docs: list[dict[str, str]]) -> list[list[float]]:
    sess, tok, input_names = _get_specter2()
    encs = [tok.encode((d["title"], d["abstract"]) if d["abstract"] else d["title"]) for d in docs]
    max_len = max(len(e.ids) for e in encs)
    bs = len(encs)
    ids_arr = np.zeros((bs, max_len), dtype=np.int64)
    mask_arr = np.zeros((bs, max_len), dtype=np.int64)
    ttype_arr = np.zeros((bs, max_len), dtype=np.int64)
    for i, e in enumerate(encs):
        L = len(e.ids)
        ids_arr[i, :L] = e.ids
        mask_arr[i, :L] = e.attention_mask
        if e.type_ids:
            ttype_arr[i, :L] = e.type_ids[:L]
    feed = {"input_ids": ids_arr, "attention_mask": mask_arr}
    if "token_type_ids" in input_names:
        feed["token_type_ids"] = ttype_arr
    cls_vecs = sess.run(None, feed)[0][:, 0, :]
    out: list[list[float]] = []
    for row in cls_vecs:
        arr = np.asarray(row, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0 and np.isfinite(arr).all():
            out.append((arr / norm).tolist())
        else:
            out.append([0.0] * SPECTER2_DIM)
    return out


_NEGATION_RE = re.compile(r"\b(?:not|never|no|without|lacks?|absent|omitted|did\s+not|was\s+not|were\s+not|failed\s+to)\b", re.I)
_FUTURE_RE = re.compile(r"\b(?:future\s+work|in\s+(?:the\s+)?future|will\s+be|should\s+be|remains?\s+to\s+be)\b", re.I)
_PRIOR_RE = re.compile(r"\b(?:previous\s+(?:work|studies|researchers)|prior\s+(?:work|studies)|et\s+al\.)\b", re.I)
_CURRENT_RE = re.compile(r"\b(?:we|our|this\s+(?:paper|study|work)|conducted|performed|evaluated|proposed|achieved|Table\s+\d+)\b", re.I)


def _epistemic_credit(body: str, pattern: str) -> float:
    pat_re = re.compile(pattern, re.I)
    has_weak = False
    for sent in re.split(r"(?<=[.!?])\s+", body):
        if len(sent) < 15 or not pat_re.search(sent):
            continue
        if _FUTURE_RE.search(sent):
            continue
        if _PRIOR_RE.search(sent) and not _CURRENT_RE.search(sent):
            continue
        if _NEGATION_RE.search(sent) and not re.search(r"\b(?:did\s+not\s+(?:outperform|improve)|no\s+statistically\s+significant)\b", sent, re.I):
            continue
        if _CURRENT_RE.search(sent):
            return 1.0
        has_weak = True
    return 0.5 if has_weak else 0.0

# Patterns aligned with ResearchPilot v2.1 (context-aware epistemic evaluation)
_PATTERNS = {
    "has_objective": r"\b(?:we (?:propose|present|introduce|develop|investigate|study|aim|examine)|this (?:paper|study|work) (?:proposes|presents|aims|investigates)|objective|aim of)\b",
    "has_contribution": r"(?:our|main|key|major|primary) contributions?|contributions? of this|\bnovel\b|first (?:to|study|work)",
    "has_dataset": r"data ?set|corpus|participants|samples?\b|benchmark data|cohort",
    "has_reproducibility": r"hyper-?parameter|learning rate|implementation details|github\.com|open[- ]source|random seed|reproducib",
    "has_assumptions": r"assum(?:e|ption)|out of scope|boundary condition",
    "has_baselines": r"baseline|compared (?:with|against|to)|state[- ]of[- ]the[- ]art|benchmark|control group",
    "has_statistical_testing": r"p\s*[<=>]\s*0?\.\d+|statistical(?:ly)?\s+(?:test(?:ing|s)?|significan(?:ce|t))|t-test|ANOVA|Wilcoxon|Mann[- ]Whitney",
    "has_experimental_evidence": r"(?:empirical(?:ly)?|outperform|gain of|improves? over|Table\s+\d+|accuracy|F1|AUROC|RMSE|MAE)",
    "has_ablation": r"\bablation\b|sensitivity analysis|component removal|without (?:the )?(?:proposed|module|component)",
    "has_limitations": r"\blimitations?\b|threats to validity|shortcomings?",
}


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1
    vowels = "aeiouy"
    count = 0
    prev_v = False
    for ch in w:
        is_v = ch in vowels
        if is_v and not prev_v:
            count += 1
        prev_v = is_v
    if w.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def _extract_tabular_features(rec: dict[str, Any]) -> dict[str, float]:
    txt = rec.get("processed_text") or ""
    abstract = rec.get("abstract") or ""
    secs = set(rec.get("section_keys") or [])
    body = txt[:45000]  # Bounded window for fast, consistent CPU feature extraction

    words_list = re.findall(r"[A-Za-z0-9']+", body)
    n_words = float(rec.get("word_count") or len(txt.split()))
    abs_words = float(len(abstract.split())) if abstract else 0.0

    # Structural
    cites = len(re.findall(r"\[\d+(?:[,\u2013-]\s*\d+)*\]|\([A-Z][A-Za-z-]+(?: et al\.)?,? \d{4}[a-z]?\)", body))
    figs = len(re.findall(r"\b(?:Fig\.?|Figure)\s*\d+", body, re.I))
    tabs = len(re.findall(r"\bTable\s*\d+", body, re.I))
    eqs = len(re.findall(r"(?:\$\$[^$]{2,}\$\$|\\begin\{(?:equation|align)\*?\})|\(\d+\)\s*$", body, re.M))

    # Writing
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.strip()) >= 12]
    avg_sent_len = float(np.mean([len(s.split()) for s in sents])) if sents else 0.0
    sample_toks = [w.lower() for w in words_list[:2000]]
    vocab_div = (len(set(sample_toks)) / len(sample_toks)) if sample_toks else 0.0

    # Flesch Reading Ease on first 300 words
    flesch_words = words_list[:300]
    flesch_sents = max(1, len([s for s in re.split(r"[.!?]+", " ".join(flesch_words)) if s.strip()]))
    if flesch_words:
        sylls = sum(_count_syllables(w) for w in flesch_words)
        flesch = 206.835 - 1.015 * (len(flesch_words) / flesch_sents) - 84.6 * (sylls / len(flesch_words))
    else:
        flesch = 0.0

    paras = [p.strip() for p in body.split("\n\n") if len(p.strip().split()) >= 10]
    para_count = float(len(paras))
    avg_para_len = float(np.mean([len(p.split()) for p in paras])) if paras else 0.0

    feats: dict[str, float] = {
        "word_count": n_words,
        "abstract_word_count": abs_words,
        "section_count": float(len(secs)),
        "n_references": float(rec.get("n_references") or 0),
        "citation_count": float(cites),
        "figure_count": float(figs),
        "table_count": float(tabs),
        "equation_count": float(eqs),
        "avg_sentence_length": round(avg_sent_len, 4),
        "vocab_diversity": round(vocab_div, 4),
        "flesch_reading_ease": round(flesch, 4),
        "paragraph_count": para_count,
        "avg_paragraph_length": round(avg_para_len, 4),
        "has_abstract_section": 1.0 if ("abstract" in secs or abs_words >= 40) else 0.0,
        "has_intro_section": 1.0 if "introduction" in secs else 0.0,
        "has_method_section": 1.0 if "method" in secs else 0.0,
        "has_results_section": 1.0 if "results" in secs else 0.0,
        "has_conclusion_section": 1.0 if "conclusion" in secs else 0.0,
        "has_references_section": 1.0 if "references" in secs else 0.0,
    }

    # Research evidence features (context-aware epistemic credits: 1.0, 0.5, 0.0)
    for fname, pat in _PATTERNS.items():
        feats[fname] = _epistemic_credit(body, pat)

    feats["methodology_completeness"] = round(
        (feats["has_method_section"] + feats["has_dataset"] + feats["has_reproducibility"] + feats["has_assumptions"]) / 4.0,
        4,
    )
    return feats


def _load_specter2_ckpt(ckpt_path: Path) -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    if ckpt_path.exists():
        with gzip.open(ckpt_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    cache[obj["paper_id"]] = obj["vec"]
    return cache


def _process_split(
    split_label: str,
    in_gz: Path,
    *,
    limit: int | None = None,
    batch_size: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    sp_ckpt_path = CKPT_DIR / f"{split_label}_specter2.jsonl.gz"
    sp_cache = _load_specter2_ckpt(sp_ckpt_path)

    rows_tab: list[dict[str, Any]] = []
    rows_tgt: list[dict[str, Any]] = []
    pending_sp_docs: list[dict[str, Any]] = []

    with gzip.open(in_gz, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if limit is not None and idx >= limit:
                break
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec["paper_id"]
            tab = _extract_tabular_features(rec)
            tab["paper_id"] = pid
            rows_tab.append(tab)

            rows_tgt.append({
                "paper_id": pid,
                "overall_reviewer_rating": rec["overall_reviewer_rating"],
                "technical_soundness": rec["technical_soundness"],
                "contribution_significance": rec["contribution_significance"],
                "presentation_quality": rec["presentation_quality"],
                "rating_std": rec["rating_std"],
                "soundness_std": rec["soundness_std"],
                "contribution_std": rec["contribution_std"],
                "presentation_std": rec["presentation_std"],
                "confidence_avg": rec["confidence_avg"],
                "review_count": rec["review_count"],
            })

            if pid not in sp_cache:
                pending_sp_docs.append({
                    "paper_id": pid,
                    "title": rec.get("title") or "",
                    "abstract": rec.get("abstract") or (rec.get("processed_text") or "")[:1500],
                })

    # Compute missing SPECTER2 embeddings in length-sorted small CPU batches & append to checkpoint
    if pending_sp_docs:
        pending_sp_docs.sort(key=lambda d: len(d["title"]) + len(d["abstract"]))
        with gzip.open(sp_ckpt_path, "at", encoding="utf-8") as ck_f:
            for start in range(0, len(pending_sp_docs), batch_size):
                chunk = pending_sp_docs[start : start + batch_size]
                vecs = _embed_specter2_batch(chunk)
                for doc, vec in zip(chunk, vecs):
                    sp_cache[doc["paper_id"]] = vec
                    ck_f.write(json.dumps({"paper_id": doc["paper_id"], "vec": [round(x, 6) for x in vec]}) + "\n")
                ck_f.flush()
                if (start // batch_size) % 25 == 0:
                    print(f"  [{split_label}] SPECTER2 embedded {min(start + batch_size, len(pending_sp_docs))}/{len(pending_sp_docs)} new papers", flush=True)

    # Assemble feature DataFrame (tabular + 768 SPECTER2 dims)
    sp_cols = [f"specter2_{i:03d}" for i in range(SPECTER2_DIM)]
    sp_matrix = np.asarray([sp_cache[r["paper_id"]] for r in rows_tab], dtype=np.float32)

    df_tab = pd.DataFrame(rows_tab)
    df_sp = pd.DataFrame(sp_matrix, columns=sp_cols)
    df_feat = pd.concat([df_tab, df_sp], axis=1)
    df_tgt = pd.DataFrame(rows_tgt)
    return df_feat, df_tgt


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ML features for ProReviewer-Dataset")
    parser.add_argument("--pilot", type=int, default=0, help="Run training-only pilot on N papers")
    parser.add_argument("--batch-size", type=int, default=8, help="SPECTER2 CPU batch size")
    args = parser.parse_args()

    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    t0 = time.perf_counter()

    if args.pilot > 0:
        print(f"Running {args.pilot}-paper training-only pilot...")
        df_f, df_t = _process_split("train", PROC_DIR / "train_processed.jsonl.gz", limit=args.pilot, batch_size=args.batch_size)
        elapsed = round(time.perf_counter() - t0, 2)
        rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
        print(f"PILOT COMPLETE: rows={len(df_f)}, features={df_f.shape[1] - 1}, time={elapsed}s ({len(df_f)/max(0.01, elapsed):.2f} papers/s), peak_rss={rss_mb} MB")
        return

    print("Extracting full training features...")
    tr_f, tr_t = _process_split("train", PROC_DIR / "train_processed.jsonl.gz", batch_size=args.batch_size)
    print("Extracting full validation features...")
    va_f, va_t = _process_split("validation", PROC_DIR / "validation_processed.jsonl.gz", batch_size=args.batch_size)

    # Save compressed CSV.GZ & Pickle (pure Python/pandas, immune to Windows App Control pyarrow block)
    tr_f.to_csv(FEAT_DIR / "train_features.csv.gz", index=False, compression="gzip")
    va_f.to_csv(FEAT_DIR / "validation_features.csv.gz", index=False, compression="gzip")
    tr_t.to_csv(FEAT_DIR / "train_targets.csv.gz", index=False, compression="gzip")
    va_t.to_csv(FEAT_DIR / "validation_targets.csv.gz", index=False, compression="gzip")

    tr_f.to_pickle(FEAT_DIR / "train_features.pkl")
    va_f.to_pickle(FEAT_DIR / "validation_features.pkl")
    tr_t.to_pickle(FEAT_DIR / "train_targets.pkl")
    va_t.to_pickle(FEAT_DIR / "validation_targets.pkl")

    feature_cols = [c for c in tr_f.columns if c != "paper_id"]
    schema = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "id_column": "paper_id",
        "num_features": len(feature_cols),
        "tabular_features": [c for c in feature_cols if not c.startswith("specter2_")],
        "specter2_dim": SPECTER2_DIM,
        "targets": ["overall_reviewer_rating", "technical_soundness", "contribution_significance", "presentation_quality"],
        "evaluation_metadata": ["rating_std", "soundness_std", "contribution_std", "presentation_std", "confidence_avg", "review_count"],
        "train_rows": len(tr_f),
        "validation_rows": len(va_f),
    }
    (FEAT_DIR / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    print(f"FULL EXTRACTION COMPLETE: train={len(tr_f)}, val={len(va_f)}, features={len(feature_cols)}, time={elapsed}s, peak_rss={rss_mb} MB")


if __name__ == "__main__":
    main()
