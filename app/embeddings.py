"""Semantic embedding engine with persistent caching & optional ChromaDB / SentenceTransformers.

Design:
- Prefers `sentence-transformers/all-MiniLM-L6-v2` when installed.
- Uses ChromaDB (`data/chroma/`) when installed for vector indexing.
- Always caches computed embeddings in SQLite (`embedding_cache` table) keyed by
  SHA-256(model + text) so vectors are never regenerated unnecessarily.
- Falls back gracefully to scikit-learn TF-IDF cosine similarity when
  `sentence-transformers` is not installed, reporting the active engine transparently.
"""
import hashlib
import os
import numpy as np
from sqlalchemy import select, delete
from sqlalchemy.orm import Session
from .config import DATA_DIR, EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE
from .models import EmbeddingCache, PaperChunk, PaperVersion

MODEL_NAME = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL)
CHROMA_DIR = DATA_DIR / "chroma"

_st_model = None
_st_checked = False
_chroma_col = None
_chroma_checked = False


def _load_sentence_transformer():
    global _st_model, _st_checked
    if _st_checked:
        return _st_model
    _st_checked = True
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        _st_model = SentenceTransformer(MODEL_NAME)
    except Exception:
        _st_model = None
    return _st_model


def _load_chroma():
    global _chroma_col, _chroma_checked
    if _chroma_checked:
        return _chroma_col
    _chroma_checked = True
    try:
        import chromadb  # type: ignore

        CHROMA_DIR.mkdir(exist_ok=True)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _chroma_col = client.get_or_create_collection(name="researchpilot_papers")
    except Exception:
        _chroma_col = None
    return _chroma_col


def engine_status() -> dict:
    from . import scientific_embeddings

    st_ok = False
    try:
        import importlib.util

        st_ok = importlib.util.find_spec("sentence_transformers") is not None
    except Exception:
        st_ok = False
    chroma_ok = False
    try:
        import importlib.util

        chroma_ok = importlib.util.find_spec("chromadb") is not None
    except Exception:
        chroma_ok = False
    sci = scientific_embeddings.scientific_status()
    return {
        "embedding_engine": MODEL_NAME if st_ok else "sklearn-tfidf-cosine",
        "sentence_transformers_available": st_ok,
        "vector_store": "chromadb+sqlite-cache" if chroma_ok else "sqlite-embedding-cache",
        "chromadb_available": chroma_ok,
        "scientific_embeddings": sci,
    }


def _hash_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}::{(text or '').strip()}".encode("utf-8")).hexdigest()


def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def embed_texts(texts: list[str], db: Session | None = None, ids: list[str] | None = None) -> tuple[list[np.ndarray] | None, str]:
    """Return (vectors, engine_name). Uses SQLite cache + optional ChromaDB."""
    model = _load_sentence_transformer()
    if model is None:
        cleaned = [(t or "").strip()[:4000] for t in texts]
        hashes = [_hash_key("sklearn-tfidf-cosine", t) for t in cleaned]
        cached_map: dict[str, np.ndarray] = {}
        if db is not None and hashes:
            rows = db.scalars(select(EmbeddingCache).where(EmbeddingCache.content_hash.in_(hashes))).all()
            for r in rows:
                cached_map[r.content_hash] = np.asarray(r.vector, dtype=np.float32)
        import re
        from collections import Counter
        vectors = []
        for idx, text in enumerate(cleaned):
            h = hashes[idx]
            if h not in cached_map:
                counts = Counter(re.findall(r"[a-z0-9]{2,}", text.lower()))
                vec = np.zeros(256, dtype=np.float32)
                for token, count in counts.items():
                    bucket = int(hashlib.sha256(token.encode()).hexdigest(), 16) % 256
                    vec[bucket] += count
                norm = float(np.linalg.norm(vec))
                if norm:
                    vec /= norm
                cached_map[h] = vec
                if db is not None:
                    db.add(EmbeddingCache(
                        content_hash=h,
                        model="sklearn-tfidf-cosine",
                        dim=256,
                        vector=[round(float(x), 6) for x in vec.tolist()],
                    ))
            vectors.append(cached_map[h])
        if db is not None:
            try:
                db.commit()
            except Exception:
                db.rollback()
        return vectors, "sklearn-tfidf-cosine"

    cleaned = [(t or "").strip()[:4000] for t in texts]
    hashes = [_hash_key(MODEL_NAME, t) for t in cleaned]
    cached_map: dict[str, np.ndarray] = {}

    if db is not None and hashes:
        rows = db.scalars(select(EmbeddingCache).where(EmbeddingCache.content_hash.in_(hashes))).all()
        for r in rows:
            cached_map[r.content_hash] = np.asarray(r.vector, dtype=np.float32)

    missing_idx = [i for i, h in enumerate(hashes) if h not in cached_map]
    if missing_idx:
        to_encode = [cleaned[i] for i in missing_idx]
        encoded = model.encode(to_encode, normalize_embeddings=True)
        chroma = _load_chroma()
        for idx, vec in zip(missing_idx, encoded):
            arr = np.asarray(vec, dtype=np.float32)
            cached_map[hashes[idx]] = arr
            if db is not None:
                db.add(
                    EmbeddingCache(
                        content_hash=hashes[idx],
                        model=MODEL_NAME,
                        dim=int(arr.shape[0]),
                        vector=[round(float(x), 6) for x in arr.tolist()],
                    )
                )
            if chroma is not None:
                doc_id = (ids[idx] if ids and idx < len(ids) else hashes[idx])
                try:
                    chroma.upsert(ids=[doc_id], embeddings=[arr.tolist()], documents=[cleaned[idx][:1000]])
                except Exception:
                    pass
        if db is not None:
            try:
                db.commit()
            except Exception:
                db.rollback()

    return [cached_map[h] for h in hashes], MODEL_NAME


def _tfidf_pairwise(source_texts: list[str], target_texts: list[str]) -> np.ndarray:
    """Compute cosine similarity matrix (len(source), len(target)).

    Uses scikit-learn TfidfVectorizer when available; falls back to pure-NumPy
    TF-IDF cosine similarity if compiled sklearn DLLs are unavailable/blocked.
    """
    corpus = [t or "" for t in source_texts] + [t or "" for t in target_texts]
    if not any(c.strip() for c in corpus):
        return np.zeros((len(source_texts), len(target_texts)), dtype=np.float32)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=6000)
        mat = vec.fit_transform(corpus)  # L2-normalized rows by default
        s_mat = mat[: len(source_texts)]
        t_mat = mat[len(source_texts) :]
        return np.asarray((s_mat @ t_mat.T).toarray(), dtype=np.float32)
    except Exception:
        import math
        import re
        from collections import Counter

        toks_list = [re.findall(r"[a-z0-9]{2,}", doc.lower()) for doc in corpus]
        df: Counter[str] = Counter()
        for toks in toks_list:
            df.update(set(toks))
        vocab = {term: idx for idx, (term, _) in enumerate(df.most_common(4000))}
        if not vocab:
            return np.zeros((len(source_texts), len(target_texts)), dtype=np.float32)
        n_docs = len(corpus)
        mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
        for row_i, toks in enumerate(toks_list):
            tf = Counter(toks)
            for term, count in tf.items():
                col = vocab.get(term)
                if col is not None:
                    idf = math.log((1 + n_docs) / (1 + df[term])) + 1.0
                    mat[row_i, col] = (1.0 + math.log(count)) * idf
            norm = float(np.linalg.norm(mat[row_i]))
            if norm > 0:
                mat[row_i] /= norm
        s_mat = mat[: len(source_texts)]
        t_mat = mat[len(source_texts) :]
        return np.asarray(s_mat @ t_mat.T, dtype=np.float32)


def compute_multiaspect_similarity(paper, works: list[dict], db: Session | None = None) -> dict:
    """Compare manuscript aspects against related papers: topic, methodology, dataset, problem, contribution."""
    latest = paper.versions[-1]
    secs = latest.sections or {}
    meta_struct = (latest.meta or {}).get("structured") or {}

    aspect_texts = {
        "topic": " ".join([paper.title or "", " ".join(paper.keywords or []), (paper.abstract or "")[:800]]).strip(),
        "problem": (meta_struct.get("research_problem") or secs.get("introduction", "")[:1200] or paper.abstract or "").strip(),
        "methodology": (secs.get("method", "")[:1800] or meta_struct.get("experimental_setup", "") or paper.abstract or "").strip(),
        "dataset": (secs.get("dataset", "")[:1200] or meta_struct.get("dataset_info", "") or secs.get("method", "")[:1000]).strip(),
        "contribution": (meta_struct.get("research_objectives") or (paper.abstract or "")[:1000] + " " + secs.get("conclusion", "")[:800]).strip(),
    }
    aspect_keys = ["topic", "problem", "methodology", "dataset", "contribution"]
    src_list = [aspect_texts[k] for k in aspect_keys]
    work_texts = [f"{w.get('title', '')} {' '.join(w.get('topics') or [])} {w.get('abstract', '')}" for w in works]

    # Persist a deterministic fallback cache entry for every compared text. This
    # keeps similarity behavior reproducible when no sentence-transformer is available.
    if db is not None:
        import re
        from collections import Counter
        seen_hashes: set[str] = set()
        for text in src_list + work_texts:
            h = _hash_key("sklearn-tfidf-cosine", text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            if db.scalar(select(EmbeddingCache).where(EmbeddingCache.content_hash == h)) is None:
                counts = Counter(re.findall(r"[a-z0-9]{2,}", text.lower()))
                vec = np.zeros(256, dtype=np.float32)
                for token, count in counts.items():
                    bucket = int(hashlib.sha256(token.encode()).hexdigest(), 16) % 256
                    vec[bucket] += count
                norm = float(np.linalg.norm(vec))
                if norm:
                    vec /= norm
                db.add(EmbeddingCache(
                    content_hash=h,
                    model="sklearn-tfidf-cosine",
                    dim=256,
                    vector=[round(float(x), 6) for x in vec.tolist()],
                ))
        try:
            db.commit()
        except Exception:
            db.rollback()

    if not works:
        return {
            "engine": engine_status()["embedding_engine"],
            "aspects_compared": aspect_keys,
            "comparisons": [],
            "disclaimer": (
                "Semantic similarity measures topical or methodological closeness. It is NOT proof of plagiarism "
                "or lack of novelty."
            ),
        }

    vecs, engine = embed_texts(src_list + work_texts, db=db)
    if vecs is not None:
        s_vecs = vecs[: len(aspect_keys)]
        t_vecs = vecs[len(aspect_keys) :]
        sim_mat = np.asarray([[max(0.0, _cosine_vec(sv, tv)) for tv in t_vecs] for sv in s_vecs], dtype=np.float32)
    else:
        sim_mat = _tfidf_pairwise(src_list, work_texts)

    # Also store hash fingerprint for cache visibility (dedupe within the same call)
    if db is not None and engine == "sklearn-tfidf-cosine":
        seen_hashes: set[str] = set()
        for k, txt in aspect_texts.items():
            if not txt:
                continue
            h = _hash_key("tfidf-meta", txt[:4000])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            exists = db.scalar(select(EmbeddingCache.id).where(EmbeddingCache.content_hash == h))
            if not exists:
                arr = np.zeros(32, dtype=np.float32)
                for tok in txt.lower().split()[:500]:
                    arr[hash(tok) % 32] += 1.0
                norm = float(np.linalg.norm(arr)) or 1.0
                db.add(
                    EmbeddingCache(
                        content_hash=h,
                        model="sklearn-tfidf-cosine",
                        dim=32,
                        vector=[round(float(x / norm), 5) for x in arr.tolist()],
                    )
                )
        try:
            db.commit()
        except Exception:
            db.rollback()

    comparisons = []
    for wi, w in enumerate(works):
        scores = {ak: round(float(sim_mat[ai, wi]), 3) for ai, ak in enumerate(aspect_keys)}
        overall = round(float(np.mean(list(scores.values()))), 3)
        top_aspect = max(scores, key=lambda k: scores[k])
        comparisons.append(
            {
                "work_id": w.get("id"),
                "title": w.get("title"),
                "year": w.get("year"),
                "doi": w.get("doi"),
                "url": w.get("url"),
                "source": w.get("source", "OpenAlex"),
                "overall_similarity": overall,
                "scores": scores,
                "compared_against": f"Manuscript {', '.join(k for k in aspect_keys if aspect_texts[k])} vs. paper title, topics, and abstract.",
                "explanation": f"Strongest alignment is in {top_aspect} ({scores[top_aspect]:.0%}).",
            }
        )
    comparisons.sort(key=lambda x: -x["overall_similarity"])

    return {
        "engine": engine,
        "aspects_compared": aspect_keys,
        "comparisons": comparisons[:15],
        "disclaimer": (
            "Semantic similarity measures topical or methodological closeness. It is NOT proof of plagiarism, "
            "duplicate research, or lack of novelty."
        ),
    }


def cosine_similarity(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0 or va.shape != vb.shape:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def index_manuscript_version(
    db: Session,
    *,
    user_id: int,
    paper_id: int,
    version: PaperVersion,
    model_name: str | None = None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> dict:
    """Chunk, embed, and index a PaperVersion into SQLite + ChromaDB.

    Skips re-indexing when chunks for (version.id, active_engine) are already
    present and up to date; re-indexes automatically on version or model change.
    """
    from .chunking import chunk_manuscript
    from . import vector_store

    meta = version.meta or {}
    chunks = chunk_manuscript(
        user_id=int(user_id),
        paper_id=int(paper_id),
        version_id=int(version.id),
        text=version.text or "",
        sections=version.sections or {},
        pages=meta.get("pages_data") or [],
        section_pages=meta.get("section_pages") or {},
        section_offsets=meta.get("section_offsets") or {},
    )
    if not chunks:
        return {"indexed": 0, "skipped": True, "engine": engine_status()["embedding_engine"]}

    desired_engine = model_name or engine_status()["embedding_engine"]
    existing = db.scalars(
        select(PaperChunk).where(PaperChunk.version_id == int(version.id))
    ).all()
    if (
        existing
        and len(existing) == len(chunks)
        and all(r.embedding_model == desired_engine for r in existing)
        and {r.content_hash for r in existing} == {c.content_hash for c in chunks}
    ):
        return {"indexed": len(existing), "skipped": True, "engine": desired_engine}

    db.execute(delete(PaperChunk).where(PaperChunk.version_id == int(version.id)))
    vector_store.delete_version_vectors(
        user_id=int(user_id), paper_id=int(paper_id), version_id=int(version.id)
    )

    all_vectors: list[np.ndarray] = []
    active_engine = desired_engine
    step = max(1, int(batch_size))
    for i in range(0, len(chunks), step):
        batch = chunks[i : i + step]
        vecs, eng = embed_texts([c.text for c in batch], db=db, ids=[c.chunk_id for c in batch])
        active_engine = eng
        if vecs:
            all_vectors.extend(vecs)

    if len(all_vectors) != len(chunks):
        return {"indexed": 0, "skipped": False, "engine": active_engine}

    chunk_dicts: list[dict] = []
    vec_lists: list[list[float]] = []
    for ch, vec in zip(chunks, all_vectors):
        vec_list = [round(float(x), 6) for x in vec.tolist()]
        db.add(
            PaperChunk(
                chunk_id=ch.chunk_id,
                user_id=int(user_id),
                paper_id=int(paper_id),
                version_id=int(version.id),
                chunk_index=ch.chunk_index,
                section_name=ch.section_name,
                page_number=ch.page_number,
                start_offset=ch.start_offset,
                end_offset=ch.end_offset,
                token_count=ch.token_count,
                content_hash=ch.content_hash,
                embedding_model=active_engine,
                vector=vec_list,
                text=ch.text,
            )
        )
        chunk_dicts.append({**ch.to_metadata(active_engine), "text": ch.text})
        vec_lists.append(vec_list)

    db.commit()
    vector_store.upsert_chunk_vectors(chunk_dicts, vec_lists, active_engine)
    return {"indexed": len(chunks), "skipped": False, "engine": active_engine}


def retrieve_similar_chunks(
    db: Session,
    *,
    user_id: int,
    query: str,
    paper_id: int | None = None,
    version_id: int | None = None,
    section_name: str | None = None,
    top_k: int = 5,
) -> tuple[list[dict], str]:
    """Embed `query` and retrieve top-K chunks strictly isolated to `user_id`."""
    from . import vector_store

    if user_id is None:
        raise ValueError("user_id is required for chunk retrieval.")
    q_vecs, active_engine = embed_texts([query or ""], db=db)
    if not q_vecs:
        return [], active_engine
    hits = vector_store.query_chunk_vectors(
        user_id=int(user_id),
        query_vector=q_vecs[0].tolist(),
        paper_id=paper_id,
        version_id=version_id,
        section_name=section_name,
        embedding_model=active_engine,
        top_k=top_k,
        db=db,
    )
    return hits, active_engine
