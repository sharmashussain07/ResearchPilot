"""Scientific Document Embedding Service (AllenAI SPECTER2 + Proximity Adapter via ONNX Runtime).

Design & Environment Notes:
- Uses `zuliaio/specter2-proximity-onnx`, an Apache-2.0 single-file ONNX export of
  `allenai/specter2_base` with the `allenai/specter2` proximity adapter merged.
- Executes locally on CPU via `onnxruntime` (`CPUExecutionProvider`) + `tokenizers`
  so it works even when PyTorch's native `_C` DLL is blocked by Windows App Control.
- Formats inputs according to official SPECTER2 guidance: `[CLS] title [SEP] abstract [SEP]`,
  preserving separation between title and abstract and recording `title_only` / `truncated`
  coverage metadata without fabricating missing abstracts.
- Never mislabels MiniLM, TF-IDF, or hashed vectors as SPECTER2.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from . import config
from .models import EmbeddingCache

logger = logging.getLogger("researchpilot.scientific_embeddings")

SPECTER2_DIM = 768
CHROMA_COLLECTION = "researchpilot_specter2_768"

_load_lock = threading.Lock()
_infer_lock = threading.Lock()
_backend: dict[str, Any] | None = None
_load_attempted = False
_load_error = ""
_load_time_ms = 0.0
_last_inference_ms = 0.0
_peak_rss_mb = 0.0

_MEM_CACHE: dict[str, dict[str, Any]] = {}
_MEM_CACHE_MAX = 4096


@dataclass(frozen=True)
class ScientificEmbeddingResult:
    vector: np.ndarray | None
    model_name: str
    adapter_name: str
    quantization: str
    dim: int
    input_coverage: str  # "title+abstract" | "title_only" | "empty"
    truncated: bool
    content_hash: str
    cached: bool
    active_runtime: str
    error: str | None = None


def _current_rss_mb() -> float:
    try:
        import psutil  # type: ignore
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return 0.0


def _available_ram_mb() -> float | None:
    try:
        import psutil  # type: ignore
        return round(psutil.virtual_memory().available / (1024 * 1024), 1)
    except Exception:
        return None


def _content_hash(model_id: str, quant: str, title: str, abstract: str) -> str:
    payload = f"{model_id}::{quant}::{(title or '').strip()}||{(abstract or '').strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _set_tokenizer_truncation(tok: Any, max_length: int | None) -> None:
    """Configure truncation across tokenizers versions (0.x and 1.x)."""
    if max_length is None:
        if hasattr(tok, "no_truncation"):
            tok.no_truncation()
        else:
            tok.truncation = None
    else:
        if hasattr(tok, "enable_truncation"):
            tok.enable_truncation(max_length=max_length)
        else:
            from tokenizers import Truncation  # type: ignore

            tok.truncation = Truncation(max_length=int(max_length))


def _load_model_once() -> dict[str, Any] | None:
    global _backend, _load_attempted, _load_error, _load_time_ms, _peak_rss_mb
    if not config.SCIENTIFIC_EMBEDDINGS_ENABLED:
        return None
    if _backend is not None:
        return _backend
    with _load_lock:
        if _backend is not None:
            return _backend
        if _load_attempted and _load_error:
            return None
        _load_attempted = True

        avail = _available_ram_mb()
        if avail is not None and avail < config.SCIENTIFIC_MIN_FREE_RAM_MB:
            _load_error = f"Insufficient free RAM ({avail} MB < {config.SCIENTIFIC_MIN_FREE_RAM_MB} MB)"
            logger.warning(_load_error)
            return None

        t0 = time.perf_counter()
        try:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            import onnxruntime as ort  # type: ignore
            from huggingface_hub import hf_hub_download  # type: ignore
            from tokenizers import Tokenizer  # type: ignore

            repo = config.SCIENTIFIC_ONNX_MODEL
            # Prefer INT8 file if explicitly present in repo/local path; otherwise FP32 model.onnx
            quant_used = "fp32"
            model_file = "model.onnx"
            if config.SCIENTIFIC_QUANTIZATION == "int8":
                try:
                    model_path = hf_hub_download(repo_id=repo, filename="model_int8.onnx")
                    quant_used = "int8"
                    model_file = "model_int8.onnx"
                except Exception:
                    model_path = hf_hub_download(repo_id=repo, filename="model.onnx")
                    quant_used = "fp32"
            else:
                model_path = hf_hub_download(repo_id=repo, filename="model.onnx")

            tok_path = hf_hub_download(repo_id=repo, filename="tokenizer.json")
            tok = Tokenizer.from_file(tok_path)
            if hasattr(tok, "compile"):
                _set_tokenizer_truncation(tok, None)
                tok_raw = tok.compile()
                _set_tokenizer_truncation(tok, config.SCIENTIFIC_MAX_LENGTH)
                tok_trunc = tok.compile()
            else:
                _set_tokenizer_truncation(tok, config.SCIENTIFIC_MAX_LENGTH)
                tok_raw = tok
                tok_trunc = tok

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = config.SCIENTIFIC_CPU_THREADS
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            input_names = {inp.name for inp in sess.get_inputs()}
            _backend = {
                "runtime": "onnxruntime-cpu",
                "model_name": config.SCIENTIFIC_MODEL,
                "adapter_name": config.SCIENTIFIC_ADAPTER,
                "onnx_repo": repo,
                "model_file": model_file,
                "quantization": quant_used,
                "dim": SPECTER2_DIM,
                "session": sess,
                "tokenizer": tok_trunc,
                "tokenizer_raw": tok_raw,
                "input_names": input_names,
            }
            _load_time_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            _peak_rss_mb = max(_peak_rss_mb, _current_rss_mb())
            _load_error = ""
            logger.info(
                "Loaded SPECTER2 ONNX (%s, %s) in %.1f ms (RSS %.1f MB)",
                repo, quant_used, _load_time_ms, _peak_rss_mb,
            )
            return _backend
        except Exception as exc:
            _load_error = f"{exc.__class__.__name__}: {exc}"
            logger.warning("Failed to load SPECTER2 ONNX model: %s", _load_error)
            _backend = None
            return None


def unload_model() -> None:
    """Release the loaded ONNX session to free memory when idle."""
    global _backend, _load_attempted, _load_error
    with _load_lock:
        _backend = None
        _load_attempted = False
        _load_error = ""


def clear_memory_cache() -> None:
    _MEM_CACHE.clear()


def scientific_status() -> dict[str, Any]:
    """Return diagnostics without exposing secrets or private manuscript text."""
    return {
        "enabled": config.SCIENTIFIC_EMBEDDINGS_ENABLED,
        "configured_model": config.SCIENTIFIC_MODEL,
        "configured_adapter": config.SCIENTIFIC_ADAPTER,
        "onnx_repo": config.SCIENTIFIC_ONNX_MODEL,
        "active_model": _backend["model_name"] if _backend else None,
        "active_adapter": _backend["adapter_name"] if _backend else None,
        "loaded": _backend is not None,
        "inference_runtime": _backend["runtime"] if _backend else "unavailable",
        "quantization": _backend["quantization"] if _backend else config.SCIENTIFIC_QUANTIZATION,
        "embedding_dim": _backend["dim"] if _backend else SPECTER2_DIM,
        "cache_enabled": config.SCIENTIFIC_CACHE_ENABLED,
        "memory_cache_size": len(_MEM_CACHE),
        "cpu_threads": config.SCIENTIFIC_CPU_THREADS,
        "batch_size": config.SCIENTIFIC_BATCH_SIZE,
        "max_length": config.SCIENTIFIC_MAX_LENGTH,
        "fallback_active": _backend is None,
        "load_time_ms": _load_time_ms,
        "last_inference_ms": _last_inference_ms,
        "peak_rss_mb": _peak_rss_mb or _current_rss_mb(),
        "error": _load_error or None,
    }


def cosine_similarity(a: np.ndarray | list[float] | None, b: np.ndarray | list[float] | None) -> float:
    """Safe cosine similarity handling empty vectors, NaNs/Infs, and mismatched dimensions."""
    if a is None or b is None:
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.ndim != 1 or vb.ndim != 1 or va.size == 0 or va.shape != vb.shape:
        return 0.0
    if not (np.isfinite(va).all() and np.isfinite(vb).all()):
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    val = float(np.dot(va, vb) / (na * nb))
    return max(-1.0, min(1.0, val))


def _validate_and_normalize(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != SPECTER2_DIM or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return None
    return arr / norm


def _prepare_pair(title: str, abstract: str) -> tuple[str, str, str]:
    t = (title or "").strip()
    a = (abstract or "").strip()
    if t and a:
        return t, a, "title+abstract"
    if t:
        return t, "", "title_only"
    if a:
        return "", a, "abstract_only"
    return "", "", "empty"


def embed_documents(
    docs: list[dict[str, Any]],
    *,
    db: Session | None = None,
    batch_size: int | None = None,
) -> list[ScientificEmbeddingResult]:
    """Generate or retrieve cached SPECTER2 embeddings for scientific documents.

    Each item in `docs` may contain: `title`, `abstract`, `user_id`, `paper_id`,
    `version_id`, `doi`, `external_id`.
    """
    global _last_inference_ms, _peak_rss_mb
    if not docs:
        return []

    bk = _load_model_once()
    if bk is None:
        return [
            ScientificEmbeddingResult(
                vector=None,
                model_name=config.SCIENTIFIC_MODEL,
                adapter_name=config.SCIENTIFIC_ADAPTER,
                quantization=config.SCIENTIFIC_QUANTIZATION,
                dim=SPECTER2_DIM,
                input_coverage=_prepare_pair(d.get("title", ""), d.get("abstract", ""))[2],
                truncated=False,
                content_hash="",
                cached=False,
                active_runtime="unavailable",
                error=_load_error or "SPECTER2 disabled or unavailable",
            )
            for d in docs
        ]

    model_key = f"{bk['model_name']}+{bk['adapter_name']}"
    quant = bk["quantization"]
    prepared: list[tuple[str, str, str, str]] = []
    for d in docs:
        t, a, cov = _prepare_pair(d.get("title", ""), d.get("abstract", ""))
        chash = _content_hash(model_key, quant, t, a) if cov != "empty" else ""
        prepared.append((t, a, cov, chash))

    results: list[ScientificEmbeddingResult | None] = [None] * len(docs)
    missing_indices: list[int] = []

    # 1. Check in-memory cache and SQLite EmbeddingCache
    db_hashes_to_check: list[str] = []
    for idx, (t, a, cov, chash) in enumerate(prepared):
        if cov == "empty":
            results[idx] = ScientificEmbeddingResult(
                vector=None, model_name=bk["model_name"], adapter_name=bk["adapter_name"],
                quantization=quant, dim=SPECTER2_DIM, input_coverage="empty",
                truncated=False, content_hash="", cached=False, active_runtime=bk["runtime"],
                error="Empty title and abstract",
            )
            continue
        if config.SCIENTIFIC_CACHE_ENABLED and chash in _MEM_CACHE:
            hit = _MEM_CACHE[chash]
            results[idx] = ScientificEmbeddingResult(
                vector=hit["vector"], model_name=bk["model_name"], adapter_name=bk["adapter_name"],
                quantization=quant, dim=SPECTER2_DIM, input_coverage=cov,
                truncated=hit["truncated"], content_hash=chash, cached=True, active_runtime=bk["runtime"],
            )
        else:
            db_hashes_to_check.append(chash)
            missing_indices.append(idx)

    if config.SCIENTIFIC_CACHE_ENABLED and db is not None and db_hashes_to_check:
        rows = db.scalars(select(EmbeddingCache).where(EmbeddingCache.content_hash.in_(db_hashes_to_check))).all()
        db_map = {r.content_hash: r for r in rows}
        still_missing: list[int] = []
        for idx in missing_indices:
            t, a, cov, chash = prepared[idx]
            row = db_map.get(chash)
            if row is not None and int(row.dim) == SPECTER2_DIM:
                vec = _validate_and_normalize(np.asarray(row.vector, dtype=np.float32))
                if vec is not None:
                    _MEM_CACHE[chash] = {"vector": vec, "truncated": False}
                    results[idx] = ScientificEmbeddingResult(
                        vector=vec, model_name=bk["model_name"], adapter_name=bk["adapter_name"],
                        quantization=quant, dim=SPECTER2_DIM, input_coverage=cov,
                        truncated=False, content_hash=chash, cached=True, active_runtime=bk["runtime"],
                    )
                    continue
            still_missing.append(idx)
        missing_indices = still_missing

    # 2. Run batched ONNX inference for uncached documents
    if missing_indices:
        tok = bk["tokenizer"]
        tok_raw = bk.get("tokenizer_raw", tok)
        sess = bk["session"]
        input_names = bk["input_names"]
        bsize = max(1, int(batch_size or config.SCIENTIFIC_BATCH_SIZE))
        t_inf = time.perf_counter()

        with _infer_lock:
            for start in range(0, len(missing_indices), bsize):
                chunk_idxs = missing_indices[start : start + bsize]
                encs = []
                trunc_flags = []
                for idx in chunk_idxs:
                    t, a, _, _ = prepared[idx]
                    # Check pre-truncation length for honest truncation reporting
                    if tok_raw is tok:
                        _set_tokenizer_truncation(tok, None)
                        raw_enc = tok.encode(t, a if a else None)
                        is_trunc = len(raw_enc.ids) > config.SCIENTIFIC_MAX_LENGTH
                        trunc_flags.append(is_trunc)
                        _set_tokenizer_truncation(tok, config.SCIENTIFIC_MAX_LENGTH)
                        encs.append(tok.encode(t, a if a else None))
                    else:
                        raw_enc = tok_raw.encode((t, a) if a else t)
                        is_trunc = len(raw_enc.ids) > config.SCIENTIFIC_MAX_LENGTH
                        trunc_flags.append(is_trunc)
                        encs.append(tok.encode((t, a) if a else t))

                max_len = max(len(e.ids) for e in encs)
                bs = len(encs)
                ids_arr = np.zeros((bs, max_len), dtype=np.int64)
                mask_arr = np.zeros((bs, max_len), dtype=np.int64)
                ttype_arr = np.zeros((bs, max_len), dtype=np.int64)
                for row_i, e in enumerate(encs):
                    L = len(e.ids)
                    ids_arr[row_i, :L] = e.ids
                    mask_arr[row_i, :L] = e.attention_mask
                    if e.type_ids:
                        ttype_arr[row_i, :L] = e.type_ids[:L]

                feed: dict[str, np.ndarray] = {"input_ids": ids_arr, "attention_mask": mask_arr}
                if "token_type_ids" in input_names:
                    feed["token_type_ids"] = ttype_arr

                out = sess.run(None, feed)[0]  # [batch, seq, 768]
                cls_vecs = out[:, 0, :]

                for row_i, idx in enumerate(chunk_idxs):
                    t, a, cov, chash = prepared[idx]
                    vec = _validate_and_normalize(cls_vecs[row_i])
                    is_trunc = trunc_flags[row_i]
                    if vec is None:
                        results[idx] = ScientificEmbeddingResult(
                            vector=None, model_name=bk["model_name"], adapter_name=bk["adapter_name"],
                            quantization=quant, dim=SPECTER2_DIM, input_coverage=cov,
                            truncated=is_trunc, content_hash=chash, cached=False, active_runtime=bk["runtime"],
                            error="Invalid or zero embedding vector",
                        )
                        continue
                    if config.SCIENTIFIC_CACHE_ENABLED:
                        if len(_MEM_CACHE) >= _MEM_CACHE_MAX:
                            _MEM_CACHE.clear()
                        _MEM_CACHE[chash] = {"vector": vec, "truncated": is_trunc}
                        if db is not None:
                            if db.scalar(select(EmbeddingCache).where(EmbeddingCache.content_hash == chash)) is None:
                                db.add(EmbeddingCache(
                                    content_hash=chash,
                                    model=f"{model_key}:{quant}",
                                    dim=SPECTER2_DIM,
                                    vector=[round(float(x), 6) for x in vec.tolist()],
                                ))
                    results[idx] = ScientificEmbeddingResult(
                        vector=vec, model_name=bk["model_name"], adapter_name=bk["adapter_name"],
                        quantization=quant, dim=SPECTER2_DIM, input_coverage=cov,
                        truncated=is_trunc, content_hash=chash, cached=False, active_runtime=bk["runtime"],
                    )

        if config.SCIENTIFIC_CACHE_ENABLED and db is not None:
            try:
                db.commit()
            except Exception:
                db.rollback()
        _last_inference_ms = round((time.perf_counter() - t_inf) * 1000.0, 1)
        _peak_rss_mb = max(_peak_rss_mb, _current_rss_mb())

    return [r for r in results if r is not None]


def embed_document(
    title: str,
    abstract: str = "",
    *,
    db: Session | None = None,
    **meta: Any,
) -> ScientificEmbeddingResult:
    """Convenience wrapper for single-document SPECTER2 embedding."""
    return embed_documents([{"title": title, "abstract": abstract, **meta}], db=db)[0]


async def embed_documents_async(
    docs: list[dict[str, Any]],
    *,
    db: Session | None = None,
    batch_size: int | None = None,
) -> list[ScientificEmbeddingResult]:
    """Run SPECTER2 embedding off the FastAPI event loop."""
    return await asyncio.to_thread(embed_documents, docs, db=db, batch_size=batch_size)


def rerank_works_by_specter2(
    query_title: str,
    query_abstract: str,
    works: list[dict[str, Any]],
    *,
    db: Session | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute SPECTER2 semantic similarity between a manuscript and candidate works.

    Returns (works_with_scores_sorted, diagnostics). Never modifies work metadata
    or fabricates abstracts; falls back cleanly if SPECTER2 is unavailable.
    """
    if not works:
        return [], {"used": False, "reason": "no_works", "status": scientific_status()}

    all_docs = [{"title": query_title, "abstract": query_abstract}] + [
        {"title": w.get("title", ""), "abstract": w.get("abstract", ""), "doi": w.get("doi")}
        for w in works
    ]
    res_list = embed_documents(all_docs, db=db)
    q_res = res_list[0]
    if q_res.vector is None:
        return list(works), {"used": False, "reason": q_res.error or "unavailable", "status": scientific_status()}

    scored: list[dict[str, Any]] = []
    hits = 0
    for w, w_res in zip(works, res_list[1:]):
        sim = cosine_similarity(q_res.vector, w_res.vector) if w_res.vector is not None else 0.0
        if w_res.cached:
            hits += 1
        item = dict(w)
        item["specter2_similarity"] = round(max(0.0, sim), 4)
        item["specter2_coverage"] = w_res.input_coverage
        scored.append(item)

    scored.sort(key=lambda x: x.get("specter2_similarity", 0.0), reverse=True)
    return scored, {
        "used": True,
        "model": f"{q_res.model_name}+{q_res.adapter_name}",
        "runtime": q_res.active_runtime,
        "quantization": q_res.quantization,
        "query_coverage": q_res.input_coverage,
        "query_truncated": q_res.truncated,
        "cache_hits": hits,
        "total_candidates": len(works),
    }


def invalidate_specter2_cache(db: Session | None = None) -> int:
    """Clear in-memory and SQLite SPECTER2 cache entries."""
    clear_memory_cache()
    if db is None:
        return 0
    res = db.execute(delete(EmbeddingCache).where(EmbeddingCache.model.like("allenai/specter2%")))
    db.commit()
    return int(res.rowcount or 0)
