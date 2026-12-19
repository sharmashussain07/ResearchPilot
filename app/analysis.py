"""Advanced evidence-backed manuscript analysis (LLM + rule-based fallback).

Every check and finding is grounded in the manuscript text:
- Exact PDF page numbers are attached whenever a passage can be located.
- LLM quotations are verified verbatim against the manuscript text; any quote
  that cannot be located is explicitly flagged as unverified.
- All outputs are validated against Pydantic schemas (app/schemas.py).
- Internal readiness indicators are NOT validated predictors of acceptance.
"""
import re
from datetime import datetime, timezone
from . import config, llm
from .parsing import find_page_for_quote, verify_quote_in_text, extract_structured_elements
from .schemas import (
    AnalysisReport,
    CategoryReport,
    CheckItem,
    DimensionDelta,
    DimensionEvaluation,
    EvidenceFinding,
    PriorityFix,
    ReportCompareOut,
    StructuredUnderstanding,
)

LABELS = {
    "problem": "Research problem and clarity",
    "novelty": "Novelty and contribution",
    "methodology": "Methodology",
    "experiments": "Experiments and results",
    "structure": "Structure and writing",
    "literature": "Literature review",
}

DIMENSION_SPECS = [
    ("research_clarity", "Research clarity", "problem"),
    ("novelty_contribution", "Novelty and contribution", "novelty"),
    ("literature_review", "Literature review quality", "literature"),
    ("methodology_quality", "Methodology quality", "methodology"),
    ("experimental_design", "Experimental design", "experiments"),
    ("results_discussion", "Results and discussion", "experiments"),
    ("structure_writing", "Structure and academic writing", "structure"),
    ("formatting_references", "Formatting and references", "structure"),
]

STOP = set(
    "the of and to in a is for on with that by as are this we be an or from at it can which has have been was were "
    "not their our these using used use based also such than more most into over between both each other its may will".split()
)

CORE_SECTIONS = ("abstract", "introduction", "related", "method", "results", "discussion", "limitations", "conclusion", "references")

DISCLAIMER = (
    "Internal readiness indicator based on manuscript text evidence. It is not a validated "
    "predictor of publication acceptance and not a substitute for expert peer review."
)

LLM_SYSTEM_PROMPT = """You are a rigorous, fair academic peer-review assistant evaluating a research manuscript.
Return ONLY valid JSON matching the exact schema requested.

CRITICAL GROUNDING RULES:
1. NEVER invent, paraphrase, or fabricate manuscript quotes.
2. Every quote in `evidence` must be copied verbatim (15-240 characters) from the provided manuscript text.
3. If evidence for a claim cannot be found, set `quote` to "" and `description` explaining that it could not be verified.
4. Be honest and balanced: do not inflate scores or claim publication acceptance probability.
5. Evaluate all 8 dimensions using integers 0-100:
   research_clarity, novelty_contribution, literature_review, methodology_quality,
   experimental_design, results_discussion, structure_writing, formatting_references.

Required JSON schema:
{
  "dimensions": [
    {
      "key": "research_clarity",
      "score": 0,
      "explanation": "Concise rationale grounded in the manuscript.",
      "strengths": ["..."],
      "weaknesses": ["..."],
      "missing_information": ["..."],
      "recommendations": ["Actionable fix..."],
      "evidence": [
        {
          "description": "What this passage demonstrates or lacks",
          "section": "introduction",
          "quote": "Verbatim substring from manuscript",
          "confidence": "high|medium|low",
          "recommendation": "Specific improvement if needed"
        }
      ]
    }
  ]
}"""


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z-]{2,}", (text or "").lower()) if w not in STOP}


def sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", clean) if 25 < len(s) < 600]


def hit(text: str, pattern: str, limit: int = 2) -> list[str]:
    out = []
    for s in sentences(text):
        if re.search(pattern, s, re.I):
            out.append(s[:260] + ("…" if len(s) > 260 else ""))
            if len(out) >= limit:
                break
    return out


def _make_check(
    cid: str,
    label: str,
    passed: bool | None,
    evidence: list[str],
    advice: str,
    weight: int = 1,
    section: str | None = None,
    pages: list[dict] | None = None,
    confidence: str = "medium",
) -> CheckItem:
    page_nums: list[int] = []
    findings: list[EvidenceFinding] = []
    for ev in evidence:
        pg = find_page_for_quote(ev, pages or [])
        if pg and pg not in page_nums:
            page_nums.append(pg)
        findings.append(
            EvidenceFinding(
                description=label if passed else f"Observed signal related to: {label}",
                section=section,
                quote=ev,
                page_no=pg,
                verified=bool(passed is not None and ev),
                confidence=confidence,  # type: ignore[arg-type]
                recommendation="" if passed else advice,
            )
        )
    if passed is False and not findings:
        findings.append(
            EvidenceFinding(
                description=f"No supporting passage located for: {label}",
                section=section,
                quote="",
                page_no=None,
                verified=False,
                confidence="low",
                recommendation=advice,
            )
        )
    return CheckItem(
        id=cid,
        label=label,
        passed=passed,
        evidence=evidence,
        advice=advice,
        weight=weight,
        section=section,
        page_numbers=sorted(page_nums),
        verified=True if (passed and evidence) else (False if passed is False else None),
        confidence=confidence,  # type: ignore[arg-type]
        findings=findings,
    )


def _pat_check(cid, label, text, pattern, advice, weight=1, section=None, min_hits=1, pages=None):
    ev = hit(text, pattern, limit=max(2, min_hits))
    return _make_check(cid, label, len(ev) >= min_hits, ev, advice, weight, section, pages, confidence="medium")


def _build_structured(ctx: dict) -> StructuredUnderstanding:
    sec = ctx.get("sections") or {}
    meta = ctx.get("meta") or {}
    abstract = ctx.get("abstract") or ""
    structured = meta.get("structured") or extract_structured_elements(ctx.get("text", ""), sec, abstract)
    detected = list(sec.keys())
    if abstract and "abstract" not in detected:
        detected.insert(0, "abstract")
    missing = [s for s in CORE_SECTIONS if s not in detected]
    return StructuredUnderstanding(
        title=ctx.get("title") or "",
        abstract=abstract[:1500],
        keywords=list(ctx.get("keywords") or []),
        research_problem=structured.get("research_problem", ""),
        research_objectives=structured.get("research_objectives", ""),
        research_questions=list(structured.get("research_questions") or []),
        dataset_info=structured.get("dataset_info", ""),
        experimental_setup=structured.get("experimental_setup", ""),
        evaluation_metrics=list(structured.get("evaluation_metrics") or []),
        results_summary=structured.get("results_summary", ""),
        limitations_summary=structured.get("limitations_summary", ""),
        future_work=structured.get("future_work", ""),
        domain_profile=dict(structured.get("domain_profile") or {}),
        detected_sections=detected,
        missing_sections=missing,
        section_pages={k: int(v) for k, v in (meta.get("section_pages") or {}).items() if v},
    )


def _normalize_weights(weights_override: dict | None) -> dict[str, float]:
    base = dict(config.READINESS_WEIGHTS)
    if weights_override:
        for k, v in weights_override.items():
            if k in base:
                try:
                    base[k] = max(0.0, float(v))
                except (TypeError, ValueError):
                    pass
    return base


def _build_dimensions_from_categories(categories: list[CategoryReport], sec: dict) -> list[DimensionEvaluation]:
    cat_map = {c.key: c for c in categories}

    def pick(cat_key: str, check_ids: set[str] | None = None) -> tuple[int | None, list[CheckItem]]:
        cat = cat_map.get(cat_key)
        if not cat:
            return None, []
        chks = [k for k in cat.checks if check_ids is None or k.id in check_ids]
        scored = [k for k in chks if k.passed is not None]
        if not scored:
            return None, chks
        got = sum(k.weight for k in scored if k.passed)
        pos = sum(k.weight for k in scored)
        return (round(100 * got / pos) if pos else None), chks

    specs = [
        ("research_clarity", "Research clarity", "problem", None),
        ("novelty_contribution", "Novelty and contribution", "novelty", None),
        ("literature_review", "Literature review quality", "literature", None),
        ("methodology_quality", "Methodology quality", "methodology", {"method_sec", "data", "repro", "assumptions"}),
        ("experimental_design", "Experimental design", "methodology", {"baselines", "data", "repro"}),
        ("results_discussion", "Results and discussion", "experiments", None),
        ("structure_writing", "Structure and academic writing", "structure", {"core", "align", "length"}),
        ("formatting_references", "Formatting and references", "structure", {"keywords", "refstyle"}),
    ]
    out: list[DimensionEvaluation] = []
    for key, label, cat_key, ids in specs:
        score, chks = pick(cat_key, ids)
        strengths = [k.label for k in chks if k.passed is True]
        weaknesses = [k.label for k in chks if k.passed is False]
        unassessed = [k.label for k in chks if k.passed is None]
        recs = [k.advice for k in chks if k.passed is False and k.advice]
        findings = [f for k in chks for f in k.findings]
        expl = (
            f"{len(strengths)} of {len(strengths) + len(weaknesses)} assessed criteria found in manuscript text."
            if (strengths or weaknesses)
            else "Insufficient text signals to assess this dimension."
        )
        if key == "results_discussion" and "discussion" not in sec:
            expl += " No dedicated Discussion heading was detected."
        out.append(
            DimensionEvaluation(
                key=key,
                label=label,
                score=score,
                explanation=expl,
                strengths=strengths,
                weaknesses=weaknesses,
                missing_information=weaknesses + unassessed,
                recommendations=recs,
                evidence=findings[:6],
            )
        )
    return out


def _run_rules(ctx: dict, related: list | None = None, weights_override: dict | None = None) -> AnalysisReport:
    text = ctx.get("text") or ""
    sec = ctx.get("sections") or {}
    abstract = ctx.get("abstract") or ""
    refs = ctx.get("references") or []
    pages = (ctx.get("meta") or {}).get("pages_data") or []
    weights = _normalize_weights(weights_override)

    body = text.split("\nReferences")[0] if "\nReferences" in text else text
    intro = sec.get("introduction", "") or body[:4000]
    nwords = len(text.split())
    year = datetime.now().year
    cats: dict[str, list[CheckItem]] = {}

    # --- Problem and clarity
    aw = len(abstract.split())
    cats["problem"] = [
        _make_check(
            "abstract_len", "Abstract present and a usable length (80–350 words)",
            80 <= aw <= 350 if aw else False,
            [f"Abstract is {aw} words."] if aw else [],
            "Add or tighten the abstract to 150–250 words covering problem, method, and key result.",
            2, "abstract", pages, confidence="high",
        ),
        _pat_check(
            "problem", "Problem or gap is stated", abstract + " " + intro,
            r"\b(problem|challenge|gap|limitation|lack|remains|difficult|however|open question)\b",
            "State the specific problem or gap in the first paragraph of the introduction.",
            2, "introduction", pages=pages,
        ),
        _pat_check(
            "objective", "Objective or aim is explicit", abstract + " " + intro,
            r"\b(we (propose|present|introduce|develop|investigate|study|aim|examine)|this (paper|study|work|article) (proposes|presents|aims|investigates|examines|introduces)|objective|aim of)\b",
            "Add one sentence beginning 'In this paper we…' that names the objective.",
            2, "introduction", pages=pages,
        ),
        _pat_check(
            "rq", "Research question or hypothesis is named", body,
            r"research question|hypothes[ie]s|\bRQ\s?\d",
            "Name your research questions or hypotheses explicitly.",
            1, "introduction", pages=pages,
        ),
        _make_check(
            "intro", "Introduction section detected", "introduction" in sec,
            [], "Add a clearly headed Introduction.", 1, "introduction", pages, confidence="high",
        ),
    ]

    # --- Novelty
    nov = [
        _pat_check(
            "contribution", "Contributions are stated", body,
            r"(our|main|key|major|primary) contributions?|contributions? of this|we (make|summari[sz]e|claim)|\bnovel\b|first (to|study|work)|to the best of our knowledge",
            "List 2–4 concrete contributions at the end of the introduction.",
            2, "introduction", pages=pages,
        ),
        _pat_check(
            "differentiation", "Differences from prior work are stated", body,
            r"unlike|in contrast to|differs? from|compared (to|with) (prior|previous|existing)|existing (methods|approaches|work|studies)|previous (work|studies)",
            "Say explicitly how this work differs from the closest prior papers.",
            2, "related", pages=pages,
        ),
    ]
    if related:
        mine = words((ctx.get("title") or "") + " " + abstract)
        best, best_p = 0.0, None
        for p in related:
            theirs = words(p["title"] + " " + p.get("abstract", ""))
            j = len(mine & theirs) / max(1, len(mine | theirs))
            if j > best:
                best, best_p = j, p
        nov.append(
            _make_check(
                "overlap", "No retrieved paper has very high lexical overlap", best < 0.45,
                [f"Closest retrieved paper: “{best_p['title']}” (word overlap {best:.0%})."] if best_p else [],
                "Read the closest papers and state precisely what you add. Lexical overlap is not proof of prior work.",
                1, "related", pages, confidence="low",
            )
        )
    else:
        nov.append(
            _make_check(
                "overlap", "Comparison with retrieved related work", None, [],
                "Run the literature search to compare against related papers.",
                1, "related", pages, confidence="low",
            )
        )
    cats["novelty"] = nov

    # --- Methodology
    cats["methodology"] = [
        _make_check("method_sec", "Method section detected", "method" in sec, [], "Add a Method/Methodology section.", 2, "method", pages, confidence="high"),
        _pat_check(
            "data", "Data or participants are described", body,
            r"data ?set|corpus|participants|samples?\b|collected|respondents|benchmark data",
            "Describe the data: source, size, splits, and preprocessing.",
            2, "method", pages=pages,
        ),
        _pat_check(
            "baselines", "Baselines or comparators are named", body,
            r"baseline|compared (with|against|to)|state[- ]of[- ]the[- ]art|benchmark",
            "Compare against at least one recognised baseline.",
            2, "results", pages=pages,
        ),
        _pat_check(
            "repro", "Reproducibility details are given", body,
            r"hyper-?parameter|learning rate|implementation details|code (is )?(publicly )?available|github\.com|open[- ]source|random seed|software version|protocol",
            "Report hyperparameters, software versions and share code/data if possible.",
            2, "method", pages=pages,
        ),
        _pat_check(
            "assumptions", "Assumptions or scope are stated", body,
            r"assum(e|ption)|we (do not|don't) consider|scope of|out of scope",
            "State assumptions and what is out of scope.",
            1, "method", pages=pages,
        ),
    ]

    # --- Experiments and results
    nfig = len(re.findall(r"\b(?:Table|Fig\.?|Figure)\s*\d+", body))
    cats["experiments"] = [
        _make_check("results_sec", "Results/Experiments section detected", "results" in sec, [], "Add a Results section.", 2, "results", pages, confidence="high"),
        _pat_check(
            "metrics", "Evaluation metrics are named", body,
            r"accuracy|precision|recall|\bF1\b|\bAUC\b|RMSE|\bMAE\b|BLEU|error rate|effect size|mean (squared|absolute)",
            "Name the metrics and justify why they fit the task.",
            2, "results", pages=pages,
        ),
        _pat_check(
            "stats", "Statistical support or variance is reported", body,
            r"p\s*[<=>]\s*0?\.\d+|confidence interval|standard deviation|±|\bstd\b|significan|t-test|ANOVA|cross-validation|repeated runs|seeds",
            "Report variance, confidence intervals or significance tests.",
            2, "results", pages=pages,
        ),
        _pat_check(
            "ablation", "Ablation, sensitivity or comparison analysis", body,
            r"ablation|sensitivity|outperform|improv(es|ement) over",
            "Add an ablation or sensitivity analysis.",
            1, "results", pages=pages,
        ),
        _pat_check(
            "limits", "Limitations are discussed", body,
            r"limitations?|threats to validity|shortcoming|future work",
            "Add a limitations paragraph.",
            1, "limitations", pages=pages,
        ),
        _make_check(
            "figs", "Tables/figures are referenced in the text", nfig >= 3,
            [f"{nfig} table/figure references found."],
            "Reference every table and figure in the text.",
            1, "results", pages, confidence="medium",
        ),
    ]

    # --- Structure and writing
    core = [k for k in ("abstract", "introduction", "method", "results", "conclusion") if k in sec or (k == "abstract" and abstract)]
    conc = sec.get("conclusion", "")
    ov = len(words(abstract) & words(conc)) / max(1, min(len(words(abstract)), len(words(conc)))) if abstract and conc else None
    numeric = len([1 for r in refs if re.match(r"\[?\d+[\].]", r["text"])])
    authoryear = len(refs) - numeric
    cats["structure"] = [
        _make_check(
            "core", "Core sections present (abstract, intro, method, results, conclusion)", len(core) >= 5,
            [f"Found: {', '.join(core) or 'none'}"],
            "Add the missing sections or use standard headings.",
            2, None, pages, confidence="high",
        ),
        _make_check(
            "keywords", "Keywords listed", bool(ctx.get("keywords")),
            [", ".join(ctx["keywords"])] if ctx.get("keywords") else [],
            "Add 4–6 keywords.",
            1, "abstract", pages, confidence="high",
        ),
        _make_check(
            "align", "Abstract and conclusion share key terms", None if ov is None else ov >= 0.25,
            [] if ov is None else [f"Term overlap {ov:.0%}."],
            "Make the conclusion answer what the abstract promised.",
            1, "conclusion", pages, confidence="medium",
        ),
        _make_check(
            "refstyle", "Reference style is consistent", None if not refs else (min(numeric, authoryear) <= 0.2 * len(refs)),
            [f"{numeric} numeric, {authoryear} other."] if refs else [],
            "Use one reference style throughout.",
            1, "references", pages, confidence="medium",
        ),
        _make_check(
            "length", "Length is typical for a full paper (3,000–15,000 words)", 3000 <= nwords <= 15000,
            [f"{nwords} words."],
            "Check the target venue's length limits.",
            1, None, pages, confidence="high",
        ),
    ]

    # --- Literature review
    years = [r["year"] for r in refs if r.get("year")]
    recent = sum(1 for y in years if y >= year - 5)
    cites = len(re.findall(r"\[\d+(?:[,\u2013-]\s*\d+)*\]|\([A-Z][A-Za-z-]+(?: et al\.)?,? \d{4}[a-z]?\)", body))
    cats["literature"] = [
        _make_check("rel_sec", "Related work / literature review section detected", "related" in sec, [], "Add a Related Work section.", 2, "related", pages, confidence="high"),
        _make_check("ref_count", "Reference list has at least 15 entries", len(refs) >= 15, [f"{len(refs)} references parsed."], "Broaden the literature base (or fix reference parsing if this looks wrong).", 2, "references", pages, confidence="high"),
        _make_check(
            "recent", "At least 30% of references are from the last 5 years",
            None if len(years) < 5 else recent / len(years) >= 0.3,
            [f"{recent} of {len(years)} dated references are {year - 5} or later."] if years else [],
            "Cite recent work in your area.",
            1, "references", pages, confidence="medium",
        ),
        _make_check("intext", "In-text citations are used (5+)", cites >= 5, [f"{cites} in-text citations detected."], "Support claims with citations in the text.", 1, "related", pages, confidence="medium"),
    ]

    # --- Scoring
    categories: list[CategoryReport] = []
    num, den, total_w = 0.0, 0.0, 0.0
    for key, checks in cats.items():
        w = float(weights.get(key, 0))
        total_w += w
        scored = [c for c in checks if c.passed is not None]
        got = sum(c.weight for c in scored if c.passed)
        possible = sum(c.weight for c in scored)
        score = round(100 * got / possible) if possible else None
        if score is not None:
            num += w * score
            den += w
        failed = [c for c in scored if not c.passed]
        passed_list = [c.label for c in scored if c.passed]
        unassessed = [c.label for c in checks if c.passed is None]
        rationale = (
            f"{len(scored) - len(failed)} of {len(scored)} expected elements were found in the text."
            if scored
            else "Nothing could be assessed."
        )
        categories.append(
            CategoryReport(
                key=key,
                label=LABELS[key],
                weight=w,
                score=score,
                confidence="low" if key == "novelty" else "medium",
                rationale=rationale,
                explanation=rationale,
                strengths=passed_list,
                weaknesses=[c.label for c in failed],
                missing=[c.label for c in failed],
                missing_info=[c.label for c in failed] + unassessed,
                unassessed=unassessed,
                recommendations=[c.advice for c in failed if c.advice],
                checks=checks,
            )
        )

    fixes = sorted(
        [(c, cat.label) for cat in categories for c in cat.checks if c.passed is False],
        key=lambda x: -x[0].weight,
    )[:8]
    overall = round(num / den) if den else None
    coverage = round(100 * den / total_w) if total_w else 0
    band = None if overall is None else ("Strong" if overall >= 75 else "Developing" if overall >= 50 else "Needs work")

    return AnalysisReport(
        overall=overall,
        coverage=coverage,
        band=band,  # type: ignore[arg-type]
        categories=categories,
        evaluation_dimensions=_build_dimensions_from_categories(categories, sec),
        priority_fixes=[
            PriorityFix(
                category=lab,
                check=c.label,
                advice=c.advice,
                section=c.section,
                page_no=c.page_numbers[0] if c.page_numbers else None,
            )
            for c, lab in fixes
        ],
        structured_understanding=_build_structured(ctx),
        weights=weights,
        analysis_version=config.ANALYSIS_VERSION,
        engine="rules-2.0",
        llm_status="not_configured",
        generated_at=datetime.now(timezone.utc).isoformat(),
        disclaimer=DISCLAIMER,
    )


def _prepare_llm_prompt(ctx: dict, related: list | None = None) -> str:
    title = ctx.get("title") or "(untitled)"
    abstract = ctx.get("abstract") or ""
    keywords = ", ".join(ctx.get("keywords") or [])
    text = ctx.get("text") or ""
    # Smart truncation for large PDFs: keep start (title/intro/method) + tail (results/discussion/conclusion)
    max_chars = max(6000, config.LLM_MAX_CHARS)
    if len(text) > max_chars:
        head = text[: int(max_chars * 0.65)]
        tail = text[-int(max_chars * 0.35) :]
        body_excerpt = head + "\n\n[... middle section truncated for length ...]\n\n" + tail
    else:
        body_excerpt = text

    rel_summary = ""
    if related:
        rel_lines = []
        for w in related[:6]:
            doi_s = f" | DOI: {w.get('doi')}" if w.get("doi") else ""
            abs_s = f" — {(w.get('abstract') or '')[:180]}" if w.get("abstract") else ""
            rel_lines.append(f"- {w.get('title')} ({w.get('year') or 'n.d.'}{doi_s}){abs_s}")
        rel_summary = "\n\nVerified retrieved related papers:\n" + "\n".join(rel_lines)

    return (
        "INSTRUCTIONS: Ground every finding in the manuscript text or verified retrieved papers below. "
        "Never invent DOIs, citations, datasets, or experimental results.\n\n"
        f"TITLE: {title}\n"
        f"KEYWORDS: {keywords or 'none listed'}\n"
        f"ABSTRACT: {abstract or 'not detected'}\n"
        f"{rel_summary}\n\n"
        f"MANUSCRIPT TEXT:\n{body_excerpt}"
    )


def _find_unverified_dois(texts: list[str], full_text: str, refs: list[dict], related: list | None) -> list[str]:
    known = set(re.findall(r"10\.\d{4,9}/[^\s,;)\]]+", full_text.lower()))
    for r in refs or []:
        if isinstance(r, dict) and r.get("doi"):
            known.add(str(r["doi"]).lower().rstrip("."))
    for w in related or []:
        if isinstance(w, dict) and w.get("doi"):
            d = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(w["doi"]).lower()).rstrip(".")
            known.add(d)
    bad = []
    for t in texts:
        for m in re.findall(r"10\.\d{4,9}/[^\s,;)\]]+", (t or "").lower()):
            clean = m.rstrip(".")
            if clean not in known and clean not in bad:
                bad.append(clean)
    return bad


def _apply_llm_overlay(
    base: AnalysisReport, raw_json: dict, ctx: dict, provider: str, model: str, related: list | None = None
) -> AnalysisReport:
    full_text = ctx.get("text") or ""
    pages = (ctx.get("meta") or {}).get("pages_data") or []
    dim_by_key = {d.get("key"): d for d in (raw_json.get("dimensions") or []) if isinstance(d, dict)}

    new_dims: list[DimensionEvaluation] = []
    for key, label, _cat_key in DIMENSION_SPECS:
        raw_d = dim_by_key.get(key)
        if not raw_d:
            # Keep rule-based dimension if LLM omitted it
            existing = next((x for x in base.evaluation_dimensions if x.key == key), None)
            if existing:
                new_dims.append(existing)
            continue
        score = raw_d.get("score")
        if isinstance(score, (int, float)):
            score = max(0, min(100, round(score)))
        else:
            score = None
        verified_ev: list[EvidenceFinding] = []
        for item in (raw_d.get("evidence") or [])[:6]:
            if not isinstance(item, dict):
                continue
            quote = str(item.get("quote") or "").strip()
            ok, pg = verify_quote_in_text(quote, full_text, pages) if quote else (False, None)
            desc = str(item.get("description") or "").strip()
            if quote and not ok:
                desc = f"{desc} (Note: quote could not be verified verbatim in manuscript text.)".strip()
            conf = str(item.get("confidence") or "medium").lower()
            if conf not in ("high", "medium", "low"):
                conf = "medium"
            verified_ev.append(
                EvidenceFinding(
                    description=desc or "Manuscript observation",
                    section=item.get("section") or None,
                    quote=quote if ok else "",
                    page_no=pg,
                    verified=ok,
                    confidence=conf if ok else "low",  # type: ignore[arg-type]
                    recommendation=str(item.get("recommendation") or "").strip(),
                )
            )
        new_dims.append(
            DimensionEvaluation(
                key=key,
                label=label,
                score=score,
                explanation=str(raw_d.get("explanation") or "").strip(),
                strengths=[str(x) for x in (raw_d.get("strengths") or [])][:6],
                weaknesses=[str(x) for x in (raw_d.get("weaknesses") or [])][:6],
                missing_information=[str(x) for x in (raw_d.get("missing_information") or [])][:6],
                recommendations=[str(x) for x in (raw_d.get("recommendations") or [])][:6],
                evidence=verified_ev,
            )
        )

    # Blend LLM dimension scores into the 6 weighted categories cleanly
    dim_map = {d.key: d for d in new_dims}
    cat_to_dims = {
        "problem": ["research_clarity"],
        "novelty": ["novelty_contribution"],
        "literature": ["literature_review"],
        "methodology": ["methodology_quality", "experimental_design"],
        "experiments": ["results_discussion"],
        "structure": ["structure_writing", "formatting_references"],
    }
    num, den, total_w = 0.0, 0.0, 0.0
    updated_cats: list[CategoryReport] = []
    for cat in base.categories:
        linked = [dim_map[k] for k in cat_to_dims.get(cat.key, []) if k in dim_map]
        scores = [d.score for d in linked if d.score is not None]
        new_score = round(sum(scores) / len(scores)) if scores else cat.score
        w = float(base.weights.get(cat.key, cat.weight))
        total_w += w
        if new_score is not None:
            num += w * new_score
            den += w
        expl = " ".join(d.explanation for d in linked if d.explanation) or cat.explanation
        strengths = [s for d in linked for s in d.strengths] or cat.strengths
        weaknesses = [w_ for d in linked for w_ in d.weaknesses] or cat.weaknesses
        recs = [r_ for d in linked for r_ in d.recommendations] or cat.recommendations
        missing_i = [m for d in linked for m in d.missing_information] or cat.missing_info
        updated_cats.append(
            cat.model_copy(
                update={
                    "score": new_score,
                    "explanation": expl,
                    "rationale": expl[:280],
                    "strengths": strengths[:6],
                    "weaknesses": weaknesses[:6],
                    "missing_info": missing_i[:6],
                    "recommendations": recs[:6],
                    "confidence": "medium",
                }
            )
        )

    overall = round(num / den) if den else base.overall
    coverage = round(100 * den / total_w) if total_w else base.coverage
    band = None if overall is None else ("Strong" if overall >= 75 else "Developing" if overall >= 50 else "Needs work")

    llm_texts = [d.explanation for d in new_dims] + [w_ for d in new_dims for w_ in d.weaknesses] + [r_ for d in new_dims for r_ in d.recommendations]
    unverified_dois = _find_unverified_dois(llm_texts, full_text, ctx.get("references") or [], related)
    note = f"Evaluated with {provider} ({model}); quotations verified against manuscript text."
    if unverified_dois:
        note += f" Warning: unverified DOI citation(s) flagged ({', '.join(unverified_dois[:3])})."

    return base.model_copy(
        update={
            "overall": overall,
            "coverage": coverage,
            "band": band,
            "categories": updated_cats,
            "evaluation_dimensions": new_dims,
            "engine": f"llm:{provider}:{model}",
            "llm_provider": provider,
            "llm_model": model,
            "llm_status": "used",
            "llm_note": note,
        }
    )


def run(
    ctx: dict,
    related: list | None = None,
    mode: str = "auto",
    weights_override: dict | None = None,
) -> dict:
    """Run evidence-backed manuscript evaluation. Returns a Pydantic-validated dict."""
    base = _run_rules(ctx, related=related, weights_override=weights_override)

    if mode == "rules":
        report = base.model_copy(update={"llm_status": "disabled", "llm_note": "Rule-based evaluation requested."})
        return report.model_dump()

    prov, model = llm.configured_provider()
    if not prov:
        note = "No LLM API key configured on the server; used rule-based evaluation (rules-2.0)."
        report = base.model_copy(update={"llm_status": "not_configured", "llm_note": note})
        return report.model_dump()

    try:
        raw_json, used_prov, used_model = llm.complete_json(LLM_SYSTEM_PROMPT, _prepare_llm_prompt(ctx, related))
        report = _apply_llm_overlay(base, raw_json, ctx, used_prov, used_model, related=related)
        # Re-validate complete schema
        return AnalysisReport.model_validate(report.model_dump()).model_dump()
    except Exception as e:
        note = f"LLM evaluation unavailable ({e.__class__.__name__}: {str(e)[:140]}). Fell back to rules-2.0."
        report = base.model_copy(
            update={"llm_status": "fallback_error", "llm_provider": prov, "llm_model": model, "llm_note": note}
        )
        return report.model_dump()


def compare_reports(before: dict, after: dict, from_ver: int, to_ver: int, from_id: int | None = None, to_id: int | None = None) -> dict:
    """Compare two saved analysis reports and highlight score deltas and check improvements."""
    b_cats = {c["key"]: c for c in before.get("categories", [])}
    a_cats = {c["key"]: c for c in after.get("categories", [])}
    deltas = []
    for key in LABELS:
        bc = b_cats.get(key, {})
        ac = a_cats.get(key, {})
        bs, as_ = bc.get("score"), ac.get("score")
        deltas.append(
            DimensionDelta(
                key=key,
                label=LABELS[key],
                before=bs,
                after=as_,
                delta=(as_ - bs) if (bs is not None and as_ is not None) else None,
            )
        )

    def check_map(rep):
        return {k["id"]: k for c in rep.get("categories", []) for k in c.get("checks", [])}

    bm, am = check_map(before), check_map(after)
    newly_passed, newly_failed, unchanged_failed = [], [], []
    for cid, ac in am.items():
        bc = bm.get(cid)
        if ac.get("passed") is True and bc and bc.get("passed") is False:
            newly_passed.append(ac.get("label", cid))
        elif ac.get("passed") is False and bc and bc.get("passed") is True:
            newly_failed.append(ac.get("label", cid))
        elif ac.get("passed") is False and bc and bc.get("passed") is False:
            unchanged_failed.append(ac.get("label", cid))

    bo, ao = before.get("overall"), after.get("overall")
    od = (ao - bo) if (bo is not None and ao is not None) else None
    summary = (
        f"Overall readiness changed from {bo if bo is not None else 'n/a'} to {ao if ao is not None else 'n/a'}"
        + (f" ({od:+d} points)." if od is not None else ".")
    )
    if newly_passed:
        summary += f" {len(newly_passed)} check(s) newly passed."
    if newly_failed:
        summary += f" {len(newly_failed)} check(s) regressed."

    return ReportCompareOut(
        from_report_id=from_id,
        to_report_id=to_id,
        from_version=from_ver,
        to_version=to_ver,
        from_engine=before.get("engine", "rules-1.0"),
        to_engine=after.get("engine", "rules-2.0"),
        overall_before=bo,
        overall_after=ao,
        overall_delta=od,
        coverage_before=before.get("coverage", 0),
        coverage_after=after.get("coverage", 0),
        category_deltas=deltas,
        newly_passed=newly_passed,
        newly_failed=newly_failed,
        unchanged_failed=unchanged_failed,
        summary=summary,
    ).model_dump()


def reviewer_questions(report: dict) -> list[dict]:
    templates = {
        "problem": "What exactly is the problem, and why do existing solutions fail to address it?",
        "objective": "What is the single objective of this work, and how will we know it was met?",
        "rq": "Which research questions or hypotheses does this paper test?",
        "contribution": "What are the concrete contributions beyond prior work?",
        "differentiation": "How does this differ from the closest published approach?",
        "overlap": "The closest retrieved paper looks similar. What do you add beyond it?",
        "data": "Where does the data come from, how large is it, and how was it split?",
        "baselines": "Why were these baselines chosen, and are stronger ones available?",
        "repro": "Could another group reproduce this? Are code, data and hyperparameters available?",
        "assumptions": "What assumptions must hold for the results to generalise?",
        "metrics": "Why are these metrics appropriate for the task?",
        "stats": "Are the differences statistically significant? How much do results vary across runs?",
        "ablation": "Which component of the method contributes most? Where is the ablation?",
        "limits": "Under what conditions does the method fail?",
        "ref_count": "Is the related literature adequately covered?",
        "recent": "Have recent developments in this area been considered?",
        "rel_sec": "Where is the positioning against related work?",
    }
    out = []
    seen_q: set[str] = set()
    for cat in report.get("categories", []):
        for c in cat.get("checks", []):
            if c.get("passed") is False and c.get("id") in templates:
                q_txt = templates[c["id"]]
                seen_q.add(q_txt)
                out.append(
                    {
                        "section": c.get("section") or "general",
                        "question": q_txt,
                        "basis": c["label"],
                        "category": cat["label"],
                    }
                )

    # Manuscript-grounded questions derived from extracted structured understanding
    su = report.get("structured_understanding") or {}
    if su.get("dataset_info"):
        q = f"How representative is the data described ({su['dataset_info'][:90]}…) of real-world deployment conditions, and could selection bias affect the conclusions?"
        if q not in seen_q:
            out.append({"section": "method", "question": q, "basis": "Extracted dataset/corpus description", "category": "Methodology"})
    if su.get("limitations_summary"):
        q = "Given the limitations acknowledged in the manuscript, which threat to validity most strongly constrains the main findings?"
        if q not in seen_q:
            out.append({"section": "discussion", "question": q, "basis": "Manuscript limitations section", "category": "Limitations & Reproducibility"})
    if su.get("evaluation_metrics"):
        q = f"Why are {', '.join(su['evaluation_metrics'][:4])} sufficient to capture failure modes and practical tradeoffs in this domain?"
        if q not in seen_q:
            out.append({"section": "results", "question": q, "basis": "Reported evaluation metrics", "category": "Experiments & Results"})
    return out
