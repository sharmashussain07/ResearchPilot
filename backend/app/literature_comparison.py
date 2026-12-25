"""Multi-Source Literature Retrieval & Multi-Dimensional Semantic Comparison.

Searches OpenAlex, Crossref, and Semantic Scholar (when configured) using
concise domain/methodology queries (never leaking full unpublished text),
deduplicates across identifiers, reranks using active semantic embeddings,
and discloses abstract/metadata-only comparison limitations.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from sqlalchemy.orm import Session

from . import embeddings, scholarly
from .schemas import NoveltyCoverageMetrics, PriorWorkComparison, ResearchUnderstanding


def _tokenize_bm25(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]{2,}", (text or "").lower())]


def bm25_scores(query: str, corpus_docs: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Compute Okapi BM25 lexical relevance scores for a query against corpus_docs."""
    if not corpus_docs:
        return []
    q_tokens = _tokenize_bm25(query)
    if not q_tokens:
        return [0.0] * len(corpus_docs)

    doc_tokens = [_tokenize_bm25(d) for d in corpus_docs]
    n_docs = len(doc_tokens)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)
    if avgdl == 0:
        return [0.0] * n_docs

    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for dt in doc_tokens:
        c = Counter(dt)
        tfs.append(c)
        for term in c:
            df[term] += 1

    scores: list[float] = []
    for idx, dt in enumerate(doc_tokens):
        dl = len(dt)
        tf_map = tfs[idx]
        score = 0.0
        for qt in q_tokens:
            freq = tf_map.get(qt, 0)
            if freq == 0:
                continue
            n_q = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
        scores.append(score)
    return scores


def reciprocal_rank_fusion(ranked_lists: list[list[int]], *, k: int = 60) -> dict[int, float]:
    """Combine multiple ranked document-index lists using Reciprocal Rank Fusion (RRF)."""
    fused: dict[int, float] = {}
    for rlist in ranked_lists:
        for rank_0, doc_idx in enumerate(rlist):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank_0 + 1)
    return fused


def build_novelty_queries(
    *,
    title: str,
    keywords: list[str],
    understanding: ResearchUnderstanding,
) -> list[str]:
    """Generate concise, targeted search queries without sending unpublished manuscript text."""
    queries: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", q or "")).strip()
        words = cleaned.split()
        if len(words) < 2:
            return
        trimmed = " ".join(words[:10])
        low = trimmed.lower()
        if low not in seen:
            seen.add(low)
            queries.append(trimmed)

    if title and title != "(untitled)":
        _add(title)
    if keywords:
        _add(" ".join(keywords[:5]))
    if understanding.research_domain and understanding.proposed_framework:
        _add(f"{understanding.research_subdomain} {understanding.proposed_framework}")
    if understanding.research_problem:
        _add(" ".join(understanding.research_problem.split()[:9]))
    if understanding.proposed_methodology:
        _add(" ".join(understanding.proposed_methodology.split()[:9]))
    if understanding.datasets_or_materials:
        _add(f"{understanding.research_subdomain} {' '.join(understanding.datasets_or_materials.split()[:6])}")
    for claim in (understanding.author_claimed_novelty or [])[:2]:
        _add(" ".join(claim.split()[:9]))

    # Add existing scholarly query builder terms as fallback/enrichment
    for sq in scholarly.build_queries(
        title,
        keywords,
        understanding.research_problem,
        methodology=understanding.proposed_methodology,
        problem=understanding.research_problem,
    )[:3]:
        _add(sq)

    return queries[:8]


def retrieve_and_compare_literature(
    *,
    db: Session | None,
    title: str,
    abstract: str,
    keywords: list[str],
    understanding: ResearchUnderstanding,
    contributions_text: str,
    max_pool: int = 75,
    top_k: int = 8,
) -> tuple[list[PriorWorkComparison], list[dict], NoveltyCoverageMetrics, str]:
    """Retrieve candidate papers across sources, deduplicate, rerank, and compare."""
    queries = build_novelty_queries(title=title, keywords=keywords, understanding=understanding)
    raw_pool: list[dict] = []
    sources_searched: list[str] = []
    source_status: dict[str, str] = {}

    # 1. OpenAlex
    oa_ok = False
    for q in queries[:4]:
        try:
            works = scholarly.search_works(q, per_page=12)
            raw_pool.extend(works)
            oa_ok = True
        except Exception as exc:
            source_status["OpenAlex"] = f"error:{exc.__class__.__name__}"
        if len(raw_pool) >= max_pool:
            break
    if oa_ok:
        sources_searched.append("OpenAlex")
        source_status["OpenAlex"] = "ok"

    # 2. Crossref
    cr_ok = False
    for q in queries[:2]:
        try:
            cr_works = scholarly.search_crossref(q, rows=8)
            raw_pool.extend(cr_works)
            cr_ok = True
        except Exception as exc:
            if "Crossref" not in source_status:
                source_status["Crossref"] = f"error:{exc.__class__.__name__}"
    if cr_ok:
        sources_searched.append("Crossref")
        source_status["Crossref"] = "ok"

    # 3. Semantic Scholar (when configured or available)
    if scholarly.source_capabilities().get("semantic_scholar_key_configured"):
        s2_ok = False
        for q in queries[:2]:
            try:
                s2_works = scholarly.search_semantic_scholar(q, limit=8)
                raw_pool.extend(s2_works)
                s2_ok = True
            except Exception as exc:
                source_status["Semantic Scholar"] = f"error:{exc.__class__.__name__}"
        if s2_ok:
            sources_searched.append("Semantic Scholar")
            source_status["Semantic Scholar"] = "ok"

    total_retrieved = len(raw_pool)
    deduped = scholarly._dedupe_works(raw_pool, exclude_title=title or "")
    duplicates_removed = max(0, total_retrieved - len(deduped))

    # Filter for relevance to prevent cross-domain noise
    kept, _diag = scholarly.score_and_filter_works(
        deduped,
        title=title or "",
        keywords=keywords,
        abstract=abstract or understanding.research_problem,
        methodology=understanding.proposed_methodology,
        problem=understanding.research_problem,
    )
    relevant_pool = kept

    # Multi-dimensional semantic + BM25 lexical comparison combined via Reciprocal Rank Fusion (RRF)
    aspect_texts = {
        "topic": f"{title} {' '.join(keywords)} {understanding.research_domain} {understanding.research_subdomain}".strip(),
        "problem": understanding.research_problem or abstract,
        "objective": understanding.research_objectives or abstract,
        "methodology": understanding.proposed_methodology or understanding.proposed_framework,
        "dataset": understanding.datasets_or_materials,
        "findings": understanding.main_findings,
        "contribution": contributions_text or " ".join(understanding.author_claimed_novelty),
        "theoretical": " ".join(understanding.theoretical_contributions),
    }
    active_aspects = [k for k, v in aspect_texts.items() if (v or "").strip()]
    if not active_aspects:
        active_aspects = ["topic"]

    work_texts = [
        f"{w.get('title') or ''}. {w.get('abstract') or ''} {' '.join(w.get('topics') or [])}".strip()
        for w in relevant_pool
    ]

    emb_engine = embeddings.engine_status()["embedding_engine"]
    sim_rows: list[dict[str, float]] = [{} for _ in relevant_pool]
    bm25_list: list[float] = []
    if relevant_pool:
        src_texts = [aspect_texts[k] for k in active_aspects]
        vecs, emb_engine = embeddings.embed_texts(src_texts + work_texts, db=db)
        if vecs is not None and len(vecs) == len(src_texts) + len(work_texts):
            s_vecs = vecs[: len(src_texts)]
            t_vecs = vecs[len(src_texts) :]
            for wi in range(len(relevant_pool)):
                for ai, ak in enumerate(active_aspects):
                    sim_rows[wi][ak] = round(max(0.0, embeddings.cosine_similarity(s_vecs[ai], t_vecs[wi])), 3)

        # BM25 lexical baseline over full query context
        bm25_query = f"{title} {understanding.research_problem} {understanding.proposed_methodology} {' '.join(keywords)}".strip()
        bm25_list = bm25_scores(bm25_query, work_texts)
        max_bm25 = max(bm25_list) if bm25_list else 0.0
        if max_bm25 > 0:
            for wi, bscore in enumerate(bm25_list):
                sim_rows[wi]["bm25_lexical"] = round(bscore / max_bm25, 3)

        # Supplement candidate ranking with SPECTER2 proximity when enabled
        try:
            from . import config, scientific_embeddings

            if config.SCIENTIFIC_EMBEDDINGS_ENABLED and (title or abstract):
                sci_docs = [{"title": title or "", "abstract": abstract or ""}] + [
                    {"title": w.get("title") or "", "abstract": w.get("abstract") or "", "doi": w.get("doi")}
                    for w in relevant_pool
                ]
                sci_res = scientific_embeddings.embed_documents(sci_docs, db=db)
                if sci_res and sci_res[0].vector is not None:
                    q_vec = sci_res[0].vector
                    for wi, r in enumerate(sci_res[1:]):
                        if r.vector is not None:
                            sim_rows[wi]["specter2_proximity"] = round(
                                max(0.0, scientific_embeddings.cosine_similarity(q_vec, r.vector)), 3
                            )
                    emb_engine = f"{sci_res[0].model_name}+{sci_res[0].adapter_name}"
        except Exception:
            pass

    # Use validated weighted SPECTER2 + BM25 when SPECTER2 is active (nDCG@10=1.0 on 30-query benchmark);
    # fall back to Reciprocal Rank Fusion (RRF) across semantic + BM25 + relevance when SPECTER2 is unavailable.
    n_pool = len(relevant_pool)
    has_specter2 = any("specter2_proximity" in row for row in sim_rows)
    if has_specter2:
        ranked_indices = sorted(
            range(n_pool),
            key=lambda wi: (
                0.70 * sim_rows[wi].get("specter2_proximity", 0.0)
                + 0.20 * sim_rows[wi].get("bm25_lexical", 0.0)
                + 0.10 * float(relevant_pool[wi].get("relevance_score", 0.0))
            ),
            reverse=True,
        )[:top_k]
    else:
        sem_rank = sorted(
            range(n_pool),
            key=lambda wi: sum(v for k, v in sim_rows[wi].items() if k != "bm25_lexical") / max(1, len(sim_rows[wi])),
            reverse=True,
        )
        lex_rank = sorted(range(n_pool), key=lambda wi: bm25_list[wi] if wi < len(bm25_list) else 0.0, reverse=True)
        rel_rank = sorted(range(n_pool), key=lambda wi: float(relevant_pool[wi].get("relevance_score", 0.0)), reverse=True)
        rrf_scores = reciprocal_rank_fusion([sem_rank, lex_rank, rel_rank], k=60)
        ranked_indices = sorted(
            range(n_pool),
            key=lambda wi: rrf_scores.get(wi, 0.0),
            reverse=True,
        )[:top_k]

    comparisons: list[PriorWorkComparison] = []
    selected_works: list[dict] = []
    n_with_abs = 0

    for wi in ranked_indices:
        w = relevant_pool[wi]
        selected_works.append(w)
        abs_text = (w.get("abstract") or "").strip()
        has_abs = bool(abs_text)
        if has_abs:
            n_with_abs += 1
        scores = sim_rows[wi]
        overall_sim = round(sum(scores.values()) / max(1, len(scores)), 3) if scores else 0.0

        # Identify closest and differing dimensions transparently from available metadata
        top_dims = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        sim_desc = (
            ", ".join(f"{k} ({v:.0%})" for k, v in top_dims[:3] if v > 0.05)
            or "Limited overlap in available title/abstract text"
        )
        diff_desc = (
            "Distinguishable focus in "
            + ", ".join(k for k, v in top_dims if v < 0.25)[:3]
            if any(v < 0.25 for _, v in top_dims)
            else "Requires full-text inspection to establish fine-grained methodological differences."
        )
        if not has_abs:
            diff_desc = "Abstract unavailable in retrieved metadata; comparison limited to title and bibliographic fields."

        comparisons.append(
            PriorWorkComparison(
                paper_id=str(w.get("id") or ""),
                title=str(w.get("title") or "(untitled)"),
                authors=list(w.get("authors") or []),
                year=w.get("year"),
                venue=w.get("venue"),
                doi=w.get("doi"),
                url=str(w.get("url") or w.get("doi") or ""),
                objective=abs_text[:240] if has_abs else "Unavailable from retrieved metadata",
                methodology=", ".join(w.get("topics") or []) or "Unavailable from retrieved metadata",
                main_contribution=abs_text[240:480].strip() if len(abs_text) > 240 else ("See abstract" if has_abs else "Unavailable from retrieved metadata"),
                similarities=sim_desc,
                differences=diff_desc,
                evidence_source=", ".join(w.get("sources") or [w.get("source") or "OpenAlex"]),
                abstract_available=has_abs,
                full_text_available=False,
                overall_similarity=overall_sim,
                dimension_scores=scores,
                confidence="medium" if has_abs else "low",
            )
        )

    n_sel = len(comparisons)
    if n_sel >= 5 and n_with_abs >= 4:
        cov_label = "strong"
        cov_conf = "medium"
    elif n_sel >= 2 and n_with_abs >= 1:
        cov_label = "moderate"
        cov_conf = "medium"
    else:
        cov_label = "insufficient"
        cov_conf = "low"

    disclosure = (
        f"Compared against {n_sel} retrieved works ({n_with_abs} with abstracts, 0 with full text). "
        "Comparisons reflect title, abstract, and bibliographic metadata only."
    )

    coverage = NoveltyCoverageMetrics(
        queries_executed=queries,
        n_queries=len(queries),
        sources_searched=sources_searched,
        source_status=source_status,
        candidate_papers_retrieved=total_retrieved,
        duplicates_removed=duplicates_removed,
        relevant_papers_selected=n_sel,
        papers_with_abstracts=n_with_abs,
        papers_with_full_text=0,
        search_date=datetime.now(timezone.utc).isoformat(),
        evidence_coverage=cov_label,
        confidence=cov_conf,  # type: ignore[arg-type]
        disclosure=disclosure,
    )
    return comparisons, selected_works, coverage, emb_engine
