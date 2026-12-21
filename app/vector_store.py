"""Persistent vector database wrapper (ChromaDB with SQLite fallback).

Enforces strict user_id and manuscript version_id isolation on every query
and deletes associated vectors when papers, versions, or accounts are removed.
"""
from __future__ import annotations

from typing import Any
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import DATA_DIR
from .models import PaperChunk

CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION_NAME = "researchpilot_chunks"

_chroma_client = None
_chroma_col = None
_chroma_checked = False


def get_chroma_collection():
    """Return persistent ChromaDB collection if chromadb is available, else None."""
    global _chroma_client, _chroma_col, _chroma_checked
    if _chroma_checked:
        return _chroma_col
    _chroma_checked = True
    try:
        import chromadb  # type: ignore

        CHROMA_DIR.mkdir(exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _chroma_col = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception:
        _chroma_col = None
    return _chroma_col


def reset_chroma_cache() -> None:
    """Reset cached client/collection handle (useful for tests)."""
    global _chroma_client, _chroma_col, _chroma_checked
    _chroma_client = None
    _chroma_col = None
    _chroma_checked = False


def upsert_chunk_vectors(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    embedding_model: str,
) -> int:
    """Upsert chunk embeddings + isolation metadata into ChromaDB."""
    col = get_chroma_collection()
    if col is None or not chunks or not embeddings:
        return 0

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, Any]] = []
    vecs: list[list[float]] = []

    for ch, vec in zip(chunks, embeddings):
        uid = int(ch["user_id"])
        pid = int(ch["paper_id"])
        vid = int(ch["version_id"])
        cid = str(ch["chunk_id"])
        ids.append(cid)
        docs.append(str(ch["text"]))
        vecs.append([float(x) for x in vec])
        metas.append({
            "user_id": uid,
            "paper_id": pid,
            "version_id": vid,
            "chunk_id": cid,
            "section_name": str(ch.get("section_name") or "body"),
            "page_number": int(ch["page_number"]) if ch.get("page_number") is not None else -1,
            "embedding_model": str(embedding_model),
        })

    col.upsert(ids=ids, embeddings=vecs, documents=docs, metadatas=metas)
    return len(ids)


def _build_where_filter(
    *,
    user_id: int,
    paper_id: int | None = None,
    version_id: int | None = None,
    section_name: str | None = None,
    embedding_model: str | None = None,
) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = [{"user_id": int(user_id)}]
    if paper_id is not None:
        clauses.append({"paper_id": int(paper_id)})
    if version_id is not None:
        clauses.append({"version_id": int(version_id)})
    if section_name:
        clauses.append({"section_name": str(section_name)})
    if embedding_model:
        clauses.append({"embedding_model": str(embedding_model)})
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def query_chunk_vectors(
    *,
    user_id: int,
    query_vector: list[float],
    paper_id: int | None = None,
    version_id: int | None = None,
    section_name: str | None = None,
    embedding_model: str | None = None,
    top_k: int = 5,
    db: Session | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-K chunk hits strictly scoped to `user_id` (and optional paper/version)."""
    if user_id is None:
        raise ValueError("user_id is required for vector retrieval.")

    col = get_chroma_collection()
    if col is not None:
        where = _build_where_filter(
            user_id=int(user_id),
            paper_id=paper_id,
            version_id=version_id,
            section_name=section_name,
            embedding_model=embedding_model,
        )
        try:
            res = col.query(
                query_embeddings=[[float(x) for x in query_vector]],
                n_results=max(1, int(top_k)),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            ids_row = (res.get("ids") or [[]])[0]
            docs_row = (res.get("documents") or [[]])[0]
            metas_row = (res.get("metadatas") or [[]])[0]
            dists_row = (res.get("distances") or [[]])[0]

            hits: list[dict[str, Any]] = []
            for cid, doc, meta, dist in zip(ids_row, docs_row, metas_row, dists_row):
                # Extra defense-in-depth ownership & version check
                if int(meta.get("user_id", -1)) != int(user_id):
                    continue
                if version_id is not None and int(meta.get("version_id", -1)) != int(version_id):
                    continue
                page_raw = meta.get("page_number", -1)
                page_no = int(page_raw) if isinstance(page_raw, int) and page_raw >= 1 else None
                score = max(0.0, min(1.0, 1.0 - float(dist)))
                hits.append({
                    "chunk_id": cid,
                    "user_id": int(meta["user_id"]),
                    "paper_id": int(meta["paper_id"]),
                    "version_id": int(meta["version_id"]),
                    "section_name": meta.get("section_name", "body"),
                    "page_number": page_no,
                    "embedding_model": meta.get("embedding_model", ""),
                    "text": doc or "",
                    "score": round(score, 4),
                    "backend": "chromadb",
                })
            return hits
        except Exception:
            pass

    # Fallback to SQLite PaperChunk rows if Chroma is unavailable
    if db is None:
        return []
    q = select(PaperChunk).where(PaperChunk.user_id == int(user_id))
    if paper_id is not None:
        q = q.where(PaperChunk.paper_id == int(paper_id))
    if version_id is not None:
        q = q.where(PaperChunk.version_id == int(version_id))
    if section_name:
        q = q.where(PaperChunk.section_name == str(section_name))
    rows = db.scalars(q).all()

    q_arr = np.asarray(query_vector, dtype=np.float32)
    q_norm = float(np.linalg.norm(q_arr))
    scored: list[dict[str, Any]] = []
    for row in rows:
        if not row.vector:
            continue
        v_arr = np.asarray(row.vector, dtype=np.float32)
        if v_arr.shape != q_arr.shape:
            continue
        v_norm = float(np.linalg.norm(v_arr))
        sim = float(np.dot(q_arr, v_arr) / (q_norm * v_norm)) if (q_norm and v_norm) else 0.0
        scored.append({
            "chunk_id": row.chunk_id,
            "user_id": int(row.user_id),
            "paper_id": int(row.paper_id),
            "version_id": int(row.version_id),
            "section_name": row.section_name,
            "page_number": row.page_number,
            "embedding_model": row.embedding_model,
            "text": row.text,
            "score": round(max(0.0, min(1.0, sim)), 4),
            "backend": "sqlite-fallback",
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[: max(1, int(top_k))]


def delete_paper_vectors(*, user_id: int, paper_id: int) -> None:
    col = get_chroma_collection()
    if col is None:
        return
    try:
        col.delete(where={"$and": [{"user_id": int(user_id)}, {"paper_id": int(paper_id)}]})
    except Exception:
        pass


def delete_version_vectors(*, user_id: int, paper_id: int, version_id: int) -> None:
    col = get_chroma_collection()
    if col is None:
        return
    try:
        col.delete(
            where={"$and": [{"user_id": int(user_id)}, {"paper_id": int(paper_id)}, {"version_id": int(version_id)}]}
        )
    except Exception:
        pass


def delete_user_vectors(*, user_id: int) -> None:
    col = get_chroma_collection()
    if col is None:
        return
    try:
        col.delete(where={"user_id": int(user_id)})
    except Exception:
        pass
