"""Multi-source scholarly client: OpenAlex + Crossref + Semantic Scholar.

- Reuses OpenAlex for primary works & venue discovery.
- Supports backend-only Semantic Scholar API key (x-api-key header, never exposed).
- Supports Crossref DOI verification (/works/{doi}) and query search.
- Deduplicates and merges metadata across sources without fabricating fields.
- Handles missing abstracts, 429 rate limits, timeouts, and unavailable services.
"""
import re
import time
from urllib.parse import quote
import httpx
from . import config

OPENALEX_BASE = "https://api.openalex.org"
CROSSREF_BASE = "https://api.crossref.org"
S2_BASE = "https://api.semanticscholar.org/graph/v1"
_cache: dict = {}
TTL = 3600


class ScholarlyError(Exception):
    pass


def source_capabilities() -> dict:
    return {
        "openalex_mailto_configured": bool(config.OPENALEX_MAILTO),
        "semantic_scholar_key_configured": bool(config.SEMANTIC_SCHOLAR_API_KEY),
        "crossref_enabled": True,
    }


def _cached_get(url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 18, retries: int = 1):
    params = params or {}
    key = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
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


def build_queries(title, keywords, abstract):
    qs = []
    if title:
        qs.append(re.sub(r"[^\w\s-]", " ", title)[:200].strip())
    if keywords:
        qs.append(" ".join(keywords[:6]).strip())
    if not qs and abstract:
        qs.append(" ".join(abstract.split()[:25]).strip())
    return [q for q in qs if q]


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


def related_for(title, keywords, abstract, limit=30):
    queries = build_queries(title, keywords, abstract)
    if not queries:
        raise ScholarlyError("Add a title, abstract or keywords first.")

    collected: list[dict] = []
    source_status: dict[str, str] = {}
    oa_errors = 0

    # 1. OpenAlex (primary)
    for q in queries:
        try:
            res = search_works(q, 18)
            for w in res:
                w["matched_query"] = q
            collected.extend(res)
            source_status["OpenAlex"] = f"ok ({sum(1 for x in collected if x.get('source') == 'OpenAlex')})"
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

    works = _dedupe_works(collected, exclude_title=title or "")

    mine = set(re.findall(r"[a-z]{4,}", " ".join([title or "", " ".join(keywords or []), abstract or ""]).lower()))
    for w in works:
        theirs = set(re.findall(r"[a-z]{4,}", ((w.get("title") or "") + " " + (w.get("abstract") or "")).lower()))
        shared = sorted(mine & theirs, key=len, reverse=True)[:6]
        w["why"] = ("Shares terms: " + ", ".join(shared)) if shared else f"Returned by {', '.join(w.get('sources') or ['OpenAlex'])} query."
        w["_score"] = len(mine & theirs) / max(1, len(mine))
    works.sort(key=lambda w: -w["_score"])
    for w in works:
        w.pop("_score", None)

    sources_used = sorted({s for w in works for s in (w.get("sources") or [w.get("source", "OpenAlex")])}) or ["OpenAlex"]
    return {
        "queries": queries,
        "works": works[:limit],
        "source": ", ".join(sources_used),
        "source_status": source_status,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
