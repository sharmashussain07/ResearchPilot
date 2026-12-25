"""Local Natural Language Inference (NLI) Service for Evidence Verification.

Loads a pretrained 3-class NLI cross-encoder once per process:
- Uses PyTorch + Transformers when available and permitted by the OS.
- Uses ONNX Runtime (CPUExecutionProvider) + SentencePiece with the ONNX export
  of cross-encoder/nli-deberta-v3-small (Xenova/nli-deberta-v3-small) when
  PyTorch native DLLs are unavailable or blocked.

Never silently substitutes keyword matching when NLI is unavailable.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

from . import config

logger = logging.getLogger("researchpilot.nli")

_load_lock = threading.Lock()
_backend: dict[str, Any] | None = None
_load_attempted = False
_load_error = ""
_load_time_ms = 0.0
_peak_rss_mb = 0.0

_PREDICTION_CACHE: dict[str, dict] = {}
_CACHE_MAX = 2048


@dataclass(frozen=True)
class NLIResult:
    premise: str
    hypothesis: str
    predicted_label: str  # entailment | contradiction | neutral
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    confidence: float
    abstained: bool
    model_name: str
    active_engine: str

    def to_dict(self) -> dict:
        return asdict(self)


def _current_rss_mb() -> float:
    try:
        import psutil  # type: ignore

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return 0.0


def _normalize_label_map(id2label: dict) -> dict[int, str]:
    out: dict[int, str] = {}
    for k, v in (id2label or {}).items():
        idx = int(k)
        lbl = str(v).strip().lower()
        if "entail" in lbl:
            out[idx] = "entailment"
        elif "contra" in lbl:
            out[idx] = "contradiction"
        else:
            out[idx] = "neutral"
    return out


def _load_model_once() -> dict[str, Any] | None:
    global _backend, _load_attempted, _load_error, _load_time_ms, _peak_rss_mb
    if not config.NLI_ENABLED:
        _load_error = "NLI_ENABLED=false"
        return None
    if _backend is not None:
        return _backend
    with _load_lock:
        if _backend is not None:
            return _backend
        if _load_attempted:
            return None
        _load_attempted = True
        started = time.perf_counter()

        # 1. Try PyTorch + Transformers when permitted
        try:
            import torch  # type: ignore
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(config.NLI_MODEL)
            mdl = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL)
            mdl.eval()
            label_map = _normalize_label_map(mdl.config.id2label)
            _backend = {
                "engine": f"pytorch-{config.NLI_DEVICE}",
                "model_name": config.NLI_MODEL,
                "tokenizer": tok,
                "model": mdl,
                "torch": torch,
                "label_map": label_map,
            }
            _load_time_ms = round((time.perf_counter() - started) * 1000, 1)
            _peak_rss_mb = max(_peak_rss_mb, _current_rss_mb())
            logger.info("Loaded NLI model %s via %s in %.1f ms", config.NLI_MODEL, _backend["engine"], _load_time_ms)
            return _backend
        except Exception as torch_exc:
            logger.info("PyTorch NLI unavailable (%s); trying ONNX Runtime.", torch_exc.__class__.__name__)

        # 2. ONNX Runtime + SentencePiece (CPUExecutionProvider)
        try:
            import onnxruntime as ort  # type: ignore
            import sentencepiece as spm  # type: ignore
            from huggingface_hub import hf_hub_download  # type: ignore

            onnx_repo = config.NLI_ONNX_MODEL
            if config.NLI_MODEL != "cross-encoder/nli-deberta-v3-small" and "/" in config.NLI_MODEL:
                # Allow custom ONNX repo if user configured one directly
                try:
                    hf_hub_download(config.NLI_MODEL, "onnx/model_quantized.onnx")
                    onnx_repo = config.NLI_MODEL
                except Exception:
                    pass

            cfg_path = hf_hub_download(onnx_repo, "config.json")
            spm_path = hf_hub_download(onnx_repo, "spm.model")
            onnx_path = hf_hub_download(onnx_repo, "onnx/model_quantized.onnx")

            with open(cfg_path, "r", encoding="utf-8") as fh:
                cfg_json = json.load(fh)
            label_map = _normalize_label_map(cfg_json.get("id2label") or {})
            sp = spm.SentencePieceProcessor(model_file=spm_path)

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

            cls_id = sp.piece_to_id("[CLS]")
            sep_id = sp.piece_to_id("[SEP]")
            pad_id = sp.piece_to_id("[PAD]")
            if cls_id < 0:
                cls_id = 1
            if sep_id < 0:
                sep_id = 2
            if pad_id < 0:
                pad_id = 0

            _backend = {
                "engine": "onnxruntime-cpu",
                "model_name": onnx_repo,
                "sp": sp,
                "session": sess,
                "label_map": label_map,
                "cls_id": cls_id,
                "sep_id": sep_id,
                "pad_id": pad_id,
            }
            _load_time_ms = round((time.perf_counter() - started) * 1000, 1)
            _peak_rss_mb = max(_peak_rss_mb, _current_rss_mb())
            logger.info("Loaded NLI model %s via onnxruntime-cpu in %.1f ms", onnx_repo, _load_time_ms)
            return _backend
        except Exception as ort_exc:
            _load_error = f"{ort_exc.__class__.__name__}: {str(ort_exc)[:180]}"
            logger.warning("Failed to load NLI model: %s", _load_error)
            return None


def reset_nli_cache() -> None:
    """Clear prediction cache (and optionally inspect fresh state in tests)."""
    _PREDICTION_CACHE.clear()


def nli_status() -> dict:
    """Report NLI model status, active engine, load time, and RAM usage."""
    return {
        "nli_enabled": config.NLI_ENABLED,
        "configured_model": config.NLI_MODEL,
        "onnx_model": config.NLI_ONNX_MODEL,
        "loaded": _backend is not None,
        "active_engine": _backend["engine"] if _backend else "unavailable",
        "active_model": _backend["model_name"] if _backend else None,
        "load_time_ms": _load_time_ms,
        "peak_rss_mb": _peak_rss_mb or _current_rss_mb(),
        "confidence_threshold": config.NLI_CONFIDENCE_THRESHOLD,
        "batch_size": config.NLI_BATCH_SIZE,
        "max_length": config.NLI_MAX_LENGTH,
        "cache_size": len(_PREDICTION_CACHE),
        "error": _load_error,
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _encode_onnx_batch(bk: dict[str, Any], pairs: list[tuple[str, str]], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    sp = bk["sp"]
    cls_id, sep_id, pad_id = bk["cls_id"], bk["sep_id"], bk["pad_id"]
    seqs: list[list[int]] = []
    for prem, hyp in pairs:
        h_ids = sp.encode(hyp or "", out_type=int)[: max(16, max_len // 3)]
        prem_budget = max(16, max_len - len(h_ids) - 3)
        p_ids = sp.encode(prem or "", out_type=int)
        if len(p_ids) > prem_budget:
            # Preserve head + tail of premise so trailing negations or qualifiers are not lost
            head_n = prem_budget // 2
            tail_n = prem_budget - head_n
            p_ids = p_ids[:head_n] + p_ids[-tail_n:]
        seqs.append([cls_id] + p_ids + [sep_id] + h_ids + [sep_id])

    width = max(len(s) for s in seqs)
    inp = np.full((len(seqs), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = s
        mask[i, : len(s)] = 1
    return inp, mask


def predict_batch(
    pairs: list[tuple[str, str]],
    *,
    batch_size: int | None = None,
    confidence_threshold: float | None = None,
) -> list[NLIResult]:
    """Run batched 3-class NLI inference on (premise, hypothesis) pairs."""
    if not pairs:
        return []
    bk = _load_model_once()
    if bk is None:
        return []

    thresh = float(confidence_threshold if confidence_threshold is not None else config.NLI_CONFIDENCE_THRESHOLD)
    bsize = max(1, int(batch_size or config.NLI_BATCH_SIZE))
    model_name = bk["model_name"]
    engine = bk["engine"]
    label_map: dict[int, str] = bk["label_map"]

    results: list[NLIResult | None] = [None] * len(pairs)
    uncached_idx: list[int] = []

    for i, (prem, hyp) in enumerate(pairs):
        ckey = hashlib.sha256(f"{model_name}::{prem}||{hyp}".encode("utf-8")).hexdigest()
        hit = _PREDICTION_CACHE.get(ckey)
        if hit is not None:
            conf = hit["confidence"]
            results[i] = NLIResult(
                premise=prem,
                hypothesis=hyp,
                predicted_label=hit["predicted_label"],
                entailment_score=hit["entailment_score"],
                contradiction_score=hit["contradiction_score"],
                neutral_score=hit["neutral_score"],
                confidence=conf,
                abstained=conf < thresh,
                model_name=model_name,
                active_engine=engine,
            )
        else:
            uncached_idx.append(i)

    for start in range(0, len(uncached_idx), bsize):
        chunk_idx = uncached_idx[start : start + bsize]
        chunk_pairs = [pairs[i] for i in chunk_idx]

        if engine.startswith("pytorch"):
            torch = bk["torch"]
            tok = bk["tokenizer"]
            mdl = bk["model"]
            enc = tok(
                [p for p, _ in chunk_pairs],
                [h for _, h in chunk_pairs],
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=config.NLI_MAX_LENGTH,
            )
            with torch.inference_mode():
                logits = mdl(**enc).logits.cpu().numpy()
        else:
            inp, mask = _encode_onnx_batch(bk, chunk_pairs, config.NLI_MAX_LENGTH)
            logits = bk["session"].run(["logits"], {"input_ids": inp, "attention_mask": mask})[0]

        probs_mat = _softmax(np.asarray(logits, dtype=np.float32))
        for row_idx, orig_idx in enumerate(chunk_idx):
            prem, hyp = pairs[orig_idx]
            row = probs_mat[row_idx]
            scores = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
            for cls_i, prob in enumerate(row.tolist()):
                lbl = label_map.get(cls_i, "neutral")
                scores[lbl] = round(float(prob), 4)
            pred_lbl = max(scores, key=lambda k: scores[k])
            conf = round(float(scores[pred_lbl]), 4)

            if len(_PREDICTION_CACHE) >= _CACHE_MAX:
                _PREDICTION_CACHE.clear()
            ckey = hashlib.sha256(f"{model_name}::{prem}||{hyp}".encode("utf-8")).hexdigest()
            _PREDICTION_CACHE[ckey] = {
                "predicted_label": pred_lbl,
                "entailment_score": scores["entailment"],
                "contradiction_score": scores["contradiction"],
                "neutral_score": scores["neutral"],
                "confidence": conf,
            }

            results[orig_idx] = NLIResult(
                premise=prem,
                hypothesis=hyp,
                predicted_label=pred_lbl,
                entailment_score=scores["entailment"],
                contradiction_score=scores["contradiction"],
                neutral_score=scores["neutral"],
                confidence=conf,
                abstained=conf < thresh,
                model_name=model_name,
                active_engine=engine,
            )

    return [r for r in results if r is not None]


def predict(premise: str, hypothesis: str, *, confidence_threshold: float | None = None) -> NLIResult | None:
    """Classify a single (premise, hypothesis) pair."""
    res = predict_batch([(premise, hypothesis)], confidence_threshold=confidence_threshold)
    return res[0] if res else None


async def predict_batch_async(
    pairs: list[tuple[str, str]],
    *,
    batch_size: int | None = None,
    confidence_threshold: float | None = None,
) -> list[NLIResult]:
    """Run NLI batch inference in a worker thread without blocking the FastAPI event loop."""
    return await asyncio.to_thread(
        predict_batch,
        pairs,
        batch_size=batch_size,
        confidence_threshold=confidence_threshold,
    )
