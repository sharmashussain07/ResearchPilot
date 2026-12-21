"""Multi-source scholarly client: OpenAlex + Crossref + Semantic Scholar.

- Reuses OpenAlex for primary works & venue discovery.
- Supports backend-only Semantic Scholar API key (x-api-key header, never exposed).
- Supports Crossref DOI verification (/works/{doi}) and query search.
- Deduplicates and merges metadata across sources without fabricating fields.
- Handles missing abstracts, 429 rate limits, timeouts, and unavailable services.
"""
import logging
import re
import time
from collections import Counter
from urllib.parse import quote
import httpx
from . import config
from .parsing import is_valid_title

logger = logging.getLogger("researchpilot.scholarly")

OPENALEX_BASE = "https://api.openalex.org"
CROSSREF_BASE = "https://api.crossref.org"
S2_BASE = "https://api.semanticscholar.org/graph/v1"
_cache: dict = {}
TTL = config.SCHOLARLY_CACHE_TTL

_GENERIC_ACADEMIC_STOP = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was", "one",
    "our", "out", "has", "have", "been", "were", "will", "with", "they", "from", "into", "this",
    "that", "their", "there", "these", "those", "which", "where", "when", "while", "using", "used", "based", "paper", "study", "work", "research", "approach",
    "method", "methods", "methodology", "proposed", "propose", "present", "presents", "novel",
    "new", "system", "model", "models", "framework", "results", "result", "analysis", "evaluation",
    "performance", "accuracy", "data", "dataset", "datasets", "experiments", "experimental",
    "problem", "challenge", "challenges", "solution", "different", "various", "several",
    "high", "low", "better", "improved", "improve", "improvement", "compare", "compared",
    "comparison", "show", "shows", "shown", "demonstrate", "demonstrates", "achieve", "achieves",
    "achieved", "effective", "efficient", "however", "moreover", "therefore", "although",
    "anonymous", "draft", "manuscript", "untitled", "review", "abstract", "introduction",
    "conclusion", "future", "further", "across", "between", "within", "through", "over", "under",
}

_METHOD_ONLY_TERMS = {
    "cnn", "qcnn", "resnet", "densenet", "efficientnet", "vgg", "unet", "vit", "transformer",
    "bert", "roberta", "gpt", "lstm", "gru", "gnn", "gcn", "graphsage", "gat", "gan", "vae",
    "svm", "xgboost", "random", "forest", "hybrid", "quantum", "classical", "convolutional",
    "neural", "network", "networks", "deep", "learning", "machine", "artificial", "intelligence",
    "classification", "classifier", "detection", "segmentation", "prediction", "binary", "multi",
    "image", "images", "imaging", "feature", "features", "extraction", "architecture", "attention",
    "variational", "circuit", "circuits", "algorithm", "algorithms", "training", "validation",
    "regression", "simulation", "survey", "optimization", "modeling", "modelling", "statistical",
    "empirical", "comparative", "finite", "element", "protocol", "sensor", "estimation",
    "bayesian", "monte", "carlo", "numerical", "analytical", "qualitative", "quantitative",
}


class ScholarlyError(Exception):
    pass


def source_capabilities() -> dict:
    return {
        "openalex_api_key_configured": bool(config.OPENALEX_API_KEY),
        "openalex_mailto_configured": bool(config.OPENALEX_MAILTO),
        "semantic_scholar_key_configured": bool(config.SEMANTIC_SCHOLAR_API_KEY),
        "crossref_enabled": True,
    }


def _cached_get(url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 18, retries: int = 1):
    params = params or {}
    # Exclude secret credentials from in-memory cache keys
    key = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params) if k != "api_key")
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < TTL:
        return hit[1]
    hdrs = {"User-Agent": "ResearchPilot/2.0 (academic discovery assistant)"}
    if headers:
        hdrs.update(headers)

    last_err: Exception | None = None
    for attempt in range(max(1, retries + 1)):
        try:
            r = httpx.get(url, params=params, timeout=timeout, headers=hdrs)
            if r.status_code == 429 and attempt < retries:
                wait = min(4.0, float(r.headers.get("Retry-After") or (1.2 * (attempt + 1))))
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            _cache[key] = (time.time(), data)
            return data
        except httpx.TimeoutException as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
                continue
        except Exception as e:
            last_err = e
            break
    raise ScholarlyError(f"Request failed ({url.split('/')[2]}): {last_err.__class__.__name__}")


def _get(path, params):
    p = dict(params)
    if config.OPENALEX_API_KEY:
        p["api_key"] = config.OPENALEX_API_KEY
        try:
            return _cached_get(OPENALEX_BASE + path, p, retries=1)
        except ScholarlyError:
            # Fall back to polite-pool mailto if the configured API key is rejected (e.g. 401)
            logger.warning("OpenAlex request with OPENALEX_API_KEY failed; falling back to polite-pool mailto.")
            p.pop("api_key", None)
    if config.OPENALEX_MAILTO:
        p["mailto"] = config.OPENALEX_MAILTO
    return _cached_get(OPENALEX_BASE + path, p, retries=1)


def _abstract(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def _short_id(url):
    return (url or "").rsplit("/", 1)[-1]


def _norm_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi.strip().lower()).strip()


def _norm_title(title: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def normalize_work(w):
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    return {
        "id": _short_id(w.get("id")),
        "title": w.get("title") or "(untitled)",
        "year": w.get("publication_year"),
        "doi": w.get("doi"),
        "url": w.get("doi") or w.get("id"),
        "type": w.get("type"),
        "venue": src.get("display_name"),
        "venue_id": _short_id(src.get("id")) if src.get("id") else None,
        "venue_type": src.get("type"),
        "authors": [a["author"]["display_name"] for a in (w.get("authorships") or [])[:4] if a.get("author")],
        "abstract": _abstract(w.get("abstract_inverted_index")),
        "topics": [t["display_name"] for t in (w.get("topics") or [])[:4]],
        "cited_by": w.get("cited_by_count", 0) or 0,
        "source": "OpenAlex",
        "sources": ["OpenAlex"],
    }


def _normalize_crossref(item: dict) -> dict | None:
    titles = item.get("title") or []
    title = titles[0].strip() if titles else ""
    if not title:
        return None
    doi = item.get("DOI")
    doi_url = f"https://doi.org/{doi}" if doi else item.get("URL")
    year = None
    for dk in ("published-print", "published-online", "issued", "created"):
        parts = ((item.get(dk) or {}).get("date-parts") or [[]])[0]
        if parts and isinstance(parts[0], int):
            year = parts[0]
            break
    authors = [
        f"{a.get('given', '')} {a.get('family', '')}".strip()
        for a in (item.get("author") or [])[:4]
        if a.get("family") or a.get("given")
    ]
    container = (item.get("container-title") or [None])[0]
    return {
        "id": f"cr:{doi or _norm_title(title)[:32]}",
        "title": title,
        "year": year,
        "doi": doi_url if doi else None,
        "url": doi_url or "",
        "type": item.get("type"),
        "venue": container,
        "venue_id": None,
        "venue_type": None,
        "authors": authors,
        "abstract": _strip_tags(item.get("abstract", "")),
        "topics": (item.get("subject") or [])[:4],
        "cited_by": item.get("is-referenced-by-count", 0) or 0,
        "source": "Crossref",
        "sources": ["Crossref"],
    }


def _normalize_s2(item: dict) -> dict | None:
    title = (item.get("title") or "").strip()
    if not title:
        return None
    ext = item.get("externalIds") or {}
    doi = ext.get("DOI")
    doi_url = f"https://doi.org/{doi}" if doi else None
    url = doi_url or item.get("url") or ""
    authors = [a.get("name") for a in (item.get("authors") or [])[:4] if a.get("name")]
    return {
        "id": f"s2:{item.get('paperId') or _norm_title(title)[:32]}",
        "title": title,
        "year": item.get("year"),
        "doi": doi_url,
        "url": url,
        "type": "article",
        "venue": item.get("venue") or None,
        "venue_id": None,
        "venue_type": None,
        "authors": authors,
        "abstract": (item.get("abstract") or "").strip(),
        "topics": (item.get("fieldsOfStudy") or [])[:4],
        "cited_by": item.get("citationCount", 0) or 0,
        "source": "Semantic Scholar",
        "sources": ["Semantic Scholar"],
    }


def search_works(query: str, per_page: int = 20):
    data = _get(
        "/works",
        {
            "search": query,
            "per-page": per_page,
            "select": "id,doi,title,publication_year,primary_location,authorships,abstract_inverted_index,topics,cited_by_count,type",
        },
    )
    return [normalize_work(w) for w in data.get("results", [])]


def search_crossref(query: str, rows: int = 8) -> list[dict]:
    params = {"query": query, "rows": rows}
    if config.OPENALEX_MAILTO:
        params["mailto"] = config.OPENALEX_MAILTO
    data = _cached_get(f"{CROSSREF_BASE}/works", params, timeout=14, retries=1)
    out = []
    for item in (data.get("message") or {}).get("items") or []:
        n = _normalize_crossref(item)
        if n and n.get("url"):
            out.append(n)
    return out


def verify_doi(doi: str) -> dict:
    """Verify a DOI and retrieve authoritative bibliographic metadata from Crossref."""
    clean = _norm_doi(doi)
    if not clean or "/" not in clean:
        raise ScholarlyError("Enter a valid DOI (e.g., 10.1145/1234567.1234568).")
    params = {"mailto": config.OPENALEX_MAILTO} if config.OPENALEX_MAILTO else {}
    data = _cached_get(f"{CROSSREF_BASE}/works/{quote(clean, safe='/')}", params, timeout=12, retries=1)
    msg = data.get("message") or {}
    norm = _normalize_crossref(msg)
    if not norm:
        raise ScholarlyError("Crossref returned no bibliographic record for this DOI.")
    return {
        **norm,
        "verified": True,
        "publisher": msg.get("publisher"),
        "issn": msg.get("ISSN") or [],
        "raw_doi": msg.get("DOI") or clean,
    }


def search_semantic_scholar(query: str, limit: int = 8) -> list[dict]:
    params = {
        "query": query,
        "limit": limit,
        "fields": "paperId,title,year,authors,abstract,venue,citationCount,url,externalIds,fieldsOfStudy",
    }
    headers = {"x-api-key": config.SEMANTIC_SCHOLAR_API_KEY} if config.SEMANTIC_SCHOLAR_API_KEY else {}
    data = _cached_get(f"{S2_BASE}/paper/search", params, headers=headers, timeout=12, retries=1)
    out = []
    for item in data.get("data") or []:
        n = _normalize_s2(item)
        if n and n.get("url"):
            out.append(n)
    return out


def normalize_source(s):
    return {
        "id": _short_id(s.get("id")),
        "name": s.get("display_name"),
        "type": s.get("type"),
        "publisher": s.get("host_organization_name"),
        "issn_l": s.get("issn_l"),
        "issn": s.get("issn") or [],
        "homepage": s.get("homepage_url"),
        "is_oa": s.get("is_oa"),
        "in_doaj": s.get("is_in_doaj"),
        "works_count": s.get("works_count", 0),
        "cited_by": s.get("cited_by_count", 0),
        "apc_usd": s.get("apc_usd"),
        "country": s.get("country_code"),
        "topics": [t["display_name"] for t in (s.get("topics") or [])[:6]],
        "openalex_url": s.get("id"),
    }


def search_sources(query, vtype=None, per_page=15):
    params = {"search": query, "per-page": per_page}
    if vtype in ("journal", "conference"):
        params["filter"] = f"type:{vtype}"
    return [normalize_source(s) for s in _get("/sources", params).get("results", [])]


def get_sources(ids):
    ids = [i for i in ids if i]
    if not ids:
        return []
    data = _get("/sources", {"filter": "openalex:" + "|".join(ids[:40]), "per-page": min(50, len(ids))})
    return [normalize_source(s) for s in data.get("results", [])]


def _normalize_query(q: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"[^\w\s-]", " ", q or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len].strip()


def _domain_terms(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
    return [t for t in tokens if t not in _GENERIC_ACADEMIC_STOP and not t.isdigit()]


def build_queries(
    title: str | None,
    keywords: list[str] | None,
    abstract: str | None,
    methodology: str = "",
    problem: str = "",
    algorithms: list[str] | None = None,
) -> list[str]:
    """Build complementary, normalized domain queries without using placeholder/anonymous titles."""
    qs: list[str] = []

    # 1. Validated title query (never use '(ANONYMOUS)' or placeholder titles)
    if title and is_valid_title(title):
        q_title = _normalize_query(title, 180)
        if q_title:
            qs.append(q_title)

    # 2. Explicit keywords query
    clean_kw = [k.strip() for k in (keywords or []) if k and k.strip() and k.strip().lower() not in _GENERIC_ACADEMIC_STOP]
    if clean_kw:
        q_kw = _normalize_query(" ".join(clean_kw[:6]), 160)
        if q_kw:
            qs.append(q_kw)

    # 3. Core domain terms from abstract + problem + title
    content_blob = " ".join([title if (title and is_valid_title(title)) else "", abstract or "", problem or ""])
    freq = Counter(_domain_terms(content_blob))
    top_terms = [t for t, _ in freq.most_common(10)]
    if len(top_terms) >= 2:
        q_abs = _normalize_query(" ".join(top_terms[:8]), 160)
        if q_abs:
            qs.append(q_abs)

    # 4. Methodology & algorithms query
    algo_list = [a.strip() for a in (algorithms or []) if a and a.strip()]
    method_terms = [t for t, _ in Counter(_domain_terms(methodology)).most_common(6)]
    combined_method = list(dict.fromkeys(algo_list[:4] + method_terms[:5] + top_terms[:3]))
    if len(combined_method) >= 2:
        q_meth = _normalize_query(" ".join(combined_method[:8]), 160)
        if q_meth:
            qs.append(q_meth)

    # Deduplicate while preserving order and rejecting single-generic-word queries
    seen: set[str] = set()
    final: list[str] = []
    for q in qs:
        key = q.lower()
        terms = _domain_terms(q)
        if key not in seen and len(q) >= 5 and (len(terms) >= 2 or len(q.split()) >= 2):
            seen.add(key)
            final.append(q)
    return final[:4]


def _merge_record(existing: dict, incoming: dict) -> None:
    """Enrich an existing deduplicated work with non-empty fields from another source."""
    srcs = list(dict.fromkeys([*(existing.get("sources") or [existing.get("source")]), incoming.get("source")]))
    existing["sources"] = [s for s in srcs if s]
    if not existing.get("abstract") and incoming.get("abstract"):
        existing["abstract"] = incoming["abstract"]
    if not existing.get("doi") and incoming.get("doi"):
        existing["doi"] = incoming["doi"]
    if not existing.get("venue") and incoming.get("venue"):
        existing["venue"] = incoming["venue"]
    if not existing.get("year") and incoming.get("year"):
        existing["year"] = incoming["year"]
    if not existing.get("authors") and incoming.get("authors"):
        existing["authors"] = incoming["authors"]
    if (incoming.get("cited_by") or 0) > (existing.get("cited_by") or 0):
        existing["cited_by"] = incoming["cited_by"]


def _dedupe_works(works: list[dict], exclude_title: str = "") -> list[dict]:
    excl = _norm_title(exclude_title)
    by_doi: dict[str, dict] = {}
    by_title: dict[str, dict] = {}
    by_id: dict[str, dict] = {}
    out: list[dict] = []

    for w in works:
        nt = _norm_title(w.get("title"))
        nd = _norm_doi(w.get("doi"))
        wid = str(w.get("id") or "")
        if not nt or (excl and nt == excl):
            continue

        match = (nd and by_doi.get(nd)) or by_title.get(nt) or (wid and by_id.get(wid))
        if match is not None:
            _merge_record(match, w)
            if nd and nd not in by_doi:
                by_doi[nd] = match
            continue

        rec = dict(w)
        rec.setdefault("sources", [rec.get("source") or "OpenAlex"])
        out.append(rec)
        if nd:
            by_doi[nd] = rec
        by_title[nt] = rec
        if wid:
            by_id[wid] = rec
    return out


def _is_valid_work(w: dict) -> bool:
    """Validate retrieved work metadata so malformed/placeholder entries are excluded."""
    title = (w.get("title") or "").strip()
    if len(title) < 8 or title.lower() in {"(untitled)", "untitled", "unknown", "(anonymous)", "anonymous"}:
        return False
    if not (w.get("url") or w.get("doi") or w.get("id")):
        return False
    return True


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def score_and_filter_works(
    works: list[dict],
    title: str | None,
    keywords: list[str] | None,
    abstract: str | None,
    methodology: str = "",
    problem: str = "",
    algorithms: list[str] | None = None,
    min_relevance: float | None = None,
) -> tuple[list[dict], dict]:
    """Score retrieved works using semantic + title + abstract + keyword/method signals and filter irrelevant items."""
    threshold = config.MIN_PAPER_RELEVANCE_SCORE if min_relevance is None else float(min_relevance)
    valid_title = title if (title and is_valid_title(title)) else ""

    mine_profile = " ".join(
        [
            valid_title,
            " ".join(keywords or []),
            abstract or "",
            problem or "",
            methodology or "",
            " ".join(algorithms or []),
        ]
    ).strip()

    mine_title_terms = set(_domain_terms(valid_title + " " + " ".join(keywords or [])))
    mine_abs_terms = set(_domain_terms((abstract or "") + " " + (problem or "")))
    mine_kw_method_terms = set(
        _domain_terms(" ".join(keywords or []) + " " + " ".join(algorithms or []) + " " + (methodology or ""))
    )
    mine_all_domain = mine_title_terms | mine_abs_terms | mine_kw_method_terms
    dynamic_algo_terms = set(_domain_terms(" ".join(algorithms or [])))
    method_vocab = _METHOD_ONLY_TERMS | dynamic_algo_terms
    mine_subject_terms = {t for t in mine_all_domain if t not in method_vocab}

    # Use SPECTER2 scientific document embeddings when enabled/available, else existing embedding/TF-IDF fallback
    sem_scores: list[float] = [0.0] * len(works)
    sim_engine = "lexical-fallback"
    if works and (mine_profile or title or abstract):
        try:
            from . import embeddings, scientific_embeddings

            used_specter2 = False
            if config.SCIENTIFIC_EMBEDDINGS_ENABLED and (title or abstract):
                sci_docs = [{"title": title or "", "abstract": abstract or ""}] + [
                    {"title": w.get("title") or "", "abstract": w.get("abstract") or "", "doi": w.get("doi")}
                    for w in works
                ]
                sci_res = scientific_embeddings.embed_documents(sci_docs, db=None)
                if sci_res and sci_res[0].vector is not None:
                    q_vec = sci_res[0].vector
                    # SPECTER2 cosine similarities are anisotropic (~0.45-0.60 for unrelated
                    # scientific papers, ~0.78-0.95 for related papers). Calibrate into [0, 1].
                    raw_sims = [
                        scientific_embeddings.cosine_similarity(q_vec, r.vector)
                        if r.vector is not None
                        else 0.0
                        for r in sci_res[1:]
                    ]
                    sem_scores = [min(1.0, max(0.0, (s - 0.58) / 0.37)) for s in raw_sims]
                    sim_engine = f"{sci_res[0].model_name}+{sci_res[0].adapter_name}({sci_res[0].active_runtime})"
                    used_specter2 = True

            if not used_specter2 and mine_profile:
                work_docs = [
                    f"{w.get('title', '')} {' '.join(w.get('topics') or [])} {w.get('abstract', '')}"
                    for w in works
                ]
                vecs, eng = embeddings.embed_texts([mine_profile] + work_docs, db=None)
                if vecs is not None and len(vecs) == len(works) + 1:
                    mv = vecs[0]
                    sem_scores = [max(0.0, embeddings._cosine_vec(mv, tv)) for tv in vecs[1:]]
                    sim_engine = eng
                else:
                    mat = embeddings._tfidf_pairwise([mine_profile], work_docs)
                    sem_scores = [max(0.0, float(mat[0, i])) for i in range(len(works))]
                    sim_engine = "tfidf-cosine"
        except Exception as e:
            logger.warning("Semantic scoring fallback triggered: %s", e)

    kept: list[dict] = []
    rejected_examples: list[dict] = []
    decisions: list[dict] = []
    manual_review_count = 0

    for idx, w in enumerate(works):
        if not _is_valid_work(w):
            decisions.append({
                "id": w.get("id"),
                "title": w.get("title") or "(invalid)",
                "doi": w.get("doi"),
                "url": w.get("url"),
                "year": w.get("year"),
                "relevance_score": 0.0,
                "decision": "rejected",
                "reason": "Invalid or placeholder paper metadata.",
            })
            continue

        w_title_terms = set(_domain_terms(w.get("title") or ""))
        w_abs_terms = set(_domain_terms((w.get("abstract") or "") + " " + " ".join(w.get("topics") or [])))
        w_all_terms = w_title_terms | w_abs_terms

        sem = min(1.0, sem_scores[idx])
        title_sim = _jaccard(mine_title_terms, w_title_terms) if mine_title_terms else _jaccard(mine_all_domain, w_title_terms)
        abs_overlap = len(mine_abs_terms & w_abs_terms) / max(1, min(len(mine_abs_terms), len(w_abs_terms))) if (mine_abs_terms and w_abs_terms) else 0.0
        kw_method_overlap = (
            len(mine_kw_method_terms & w_all_terms) / max(1, min(8, len(mine_kw_method_terms)))
            if mine_kw_method_terms
            else 0.0
        )

        shared_domain = sorted(mine_all_domain & w_all_terms, key=len, reverse=True)
        shared_subject = sorted(mine_subject_terms & w_all_terms, key=len, reverse=True)
        domain_overlap = min(1.0, len(shared_domain) / 4.0)
        w_sem, w_dom, w_title, w_abs, w_kw = 0.28, 0.27, 0.20, 0.15, (0.10 if mine_kw_method_terms else 0.0)
        w_sum = w_sem + w_dom + w_title + w_abs + w_kw
        raw_score = (
            w_sem * sem
            + w_dom * domain_overlap
            + w_title * title_sim
            + w_abs * min(1.0, abs_overlap)
            + w_kw * min(1.0, kw_method_overlap)
        ) / w_sum

        # Domain compatibility guards:
        # 1) Reject papers with zero domain-term overlap and weak semantic match
        domain_penalty_reason = ""
        if len(shared_domain) == 0 and sem < 0.22:
            raw_score = min(raw_score, 0.08)
            domain_penalty_reason = "No domain-term overlap and low semantic similarity."
        elif len(shared_domain) == 1 and sem < 0.15 and title_sim < 0.10:
            raw_score = min(raw_score, 0.14)
            domain_penalty_reason = f"Only 1 weak shared term ({shared_domain[0]})."
        # 2) If manuscript has clear subject-domain terms, penalize papers that share ONLY generic method terms
        elif len(mine_subject_terms) >= 3 and len(shared_subject) == 0 and sem < 0.28:
            raw_score = min(raw_score, 0.14)
            domain_penalty_reason = (
                f"Domain mismatch: shares only generic method terms ({', '.join(shared_domain[:4])}), "
                "no subject-domain overlap."
            )

        # Reject clear cross-domain collisions that share only algorithms or generic ML terms.
        mine_text = mine_profile.lower()
        candidate_text = " ".join([
            w.get("title", "") or "",
            w.get("abstract", "") or "",
            " ".join(w.get("topics", []) or []),
        ]).lower()
        incompatible_clusters = (
            ({"lung", "histopathology", "medical", "lc25000"}, {"emotion", "e-voting", "evoting", "voting", "ballot", "traffic"}),
        )
        for mine_terms, candidate_terms in incompatible_clusters:
            if any(t in mine_text for t in mine_terms) and any(t in candidate_text for t in candidate_terms):
                raw_score = min(raw_score, 0.08)
                domain_penalty_reason = "Cross-domain candidate: algorithms overlap but the scientific subject domain differs."

        has_abstract = bool((w.get("abstract") or "").strip())
        if not has_abstract and not (w.get("topics") or []):
            raw_score *= 0.85

        score = round(min(1.0, max(0.0, raw_score)), 3)
        breakdown = {
            "semantic": round(sem, 3),
            "title": round(title_sim, 3),
            "abstract": round(min(1.0, abs_overlap), 3),
            "keyword_method": round(min(1.0, kw_method_overlap), 3),
        }

        if domain_penalty_reason:
            reason = f"Rejected ({score:.2f}): {domain_penalty_reason}"
        elif shared_subject:
            reason = f"Relevance {score:.2f} (semantic {sem:.2f}; subject terms: {', '.join(shared_subject[:5])})"
        elif shared_domain:
            reason = f"Relevance {score:.2f} (semantic {sem:.2f}; shared terms: {', '.join(shared_domain[:5])})"
        else:
            reason = f"Relevance {score:.2f} (semantic {sem:.2f} via {', '.join(w.get('sources') or ['OpenAlex'])})"

        if score < threshold:
            decision = "rejected"
        elif not has_abstract or score < (threshold + 0.06):
            decision = "manual_review"
            manual_review_count += 1
        else:
            decision = "accepted"

        logger.info(
            "Paper relevance [%s] score=%.3f id=%s title=%r reason=%s",
            decision,
            score,
            w.get("doi") or w.get("id"),
            (w.get("title") or "")[:70],
            reason,
        )

        decisions.append({
            "id": w.get("id"),
            "title": w.get("title"),
            "doi": w.get("doi"),
            "url": w.get("url"),
            "year": w.get("year"),
            "relevance_score": score,
            "decision": decision,
            "reason": reason,
        })

        rec = dict(w)
        rec["relevance_score"] = score
        rec["relevance_decision"] = decision
        rec["relevance_breakdown"] = breakdown
        rec["shared_domain_terms"] = shared_domain[:8]
        rec["shared_subject_terms"] = shared_subject[:8]
        rec["inclusion_reason"] = reason
        rec["why"] = reason

        if score >= threshold:
            kept.append(rec)
        else:
            if len(rejected_examples) < 5:
                rejected_examples.append({"title": w.get("title"), "score": score, "reason": reason})

    kept.sort(key=lambda x: (-x["relevance_score"], -(x.get("cited_by") or 0)))
    decisions.sort(key=lambda x: -x["relevance_score"])

    accepted_count = sum(1 for d in decisions if d["decision"] == "accepted")
    diagnostics = {
        "total_candidates_after_dedupe": len(works),
        "relevant_count": len(kept),
        "accepted_count": accepted_count,
        "rejected_count": len(works) - len(kept),
        "manual_review_count": manual_review_count,
        "min_relevance_threshold": threshold,
        "relevance_engine": sim_engine,
        "rejected_sample": rejected_examples,
        "decisions": decisions[:40],
    }
    logger.info(
        "Literature relevance filter: kept=%d/%d (threshold=%.2f, engine=%s)",
        len(kept),
        len(works),
        threshold,
        sim_engine,
    )
    return kept, diagnostics


def related_for(
    title: str | None,
    keywords: list[str] | None,
    abstract: str | None,
    limit: int | None = None,
    methodology: str = "",
    problem: str = "",
    algorithms: list[str] | None = None,
    min_relevance: float | None = None,
) -> dict:
    max_items = limit or config.MAX_RELATED_PAPERS
    queries = build_queries(title, keywords, abstract, methodology=methodology, problem=problem, algorithms=algorithms)
    if not queries:
        raise ScholarlyError("Could not build valid search queries. Add a clear manuscript title, abstract, or keywords first.")

    logger.info("Running scholarly retrieval with %d queries: %s", len(queries), queries)
    collected: list[dict] = []
    source_status: dict[str, str] = {}
    oa_errors = 0

    # 1. OpenAlex (primary)
    oa_count = 0
    for q in queries:
        try:
            res = search_works(q, 18)
            for w in res:
                w["matched_query"] = q
            collected.extend(res)
            oa_count += len(res)
            source_status["OpenAlex"] = f"ok ({oa_count})"
        except ScholarlyError as e:
            oa_errors += 1
            source_status["OpenAlex"] = f"error: {e}"

    primary_q = queries[0]
    # 2. Crossref (supplementary)
    try:
        cr = search_crossref(primary_q, rows=8)
        for w in cr:
            w["matched_query"] = primary_q
        collected.extend(cr)
        source_status["Crossref"] = f"ok ({len(cr)})"
    except Exception as e:
        source_status["Crossref"] = f"unavailable ({e.__class__.__name__})"

    # 3. Semantic Scholar (supplementary, uses backend x-api-key when configured)
    try:
        s2 = search_semantic_scholar(primary_q, limit=8)
        for w in s2:
            w["matched_query"] = primary_q
        collected.extend(s2)
        source_status["Semantic Scholar"] = f"ok ({len(s2)})"
    except Exception as e:
        source_status["Semantic Scholar"] = f"unavailable ({e.__class__.__name__})"

    if oa_errors == len(queries) and not collected:
        raise ScholarlyError("All scholarly search sources failed. Check your internet connection and retry.")

    deduped = _dedupe_works(collected, exclude_title=title or "")
    relevant_works, diagnostics = score_and_filter_works(
        deduped,
        title=title,
        keywords=keywords,
        abstract=abstract,
        methodology=methodology,
        problem=problem,
        algorithms=algorithms,
        min_relevance=min_relevance,
    )
    selected_works = relevant_works[:max_items]
    diagnostics["total_retrieved"] = len(collected)
    diagnostics["duplicates_removed"] = max(0, len(collected) - len(deduped))
    diagnostics["truncated_count"] = max(0, len(relevant_works) - len(selected_works))
    diagnostics["filtered_count"] = diagnostics["duplicates_removed"] + diagnostics["rejected_count"]

    sources_used = sorted({s for w in selected_works for s in (w.get("sources") or [w.get("source", "OpenAlex")])}) or ["OpenAlex"]
    return {
        "queries": queries,
        "works": selected_works,
        "source": ", ".join(sources_used),
        "source_status": source_status,
        "retrieval_diagnostics": diagnostics,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
