"""Advanced evidence-backed manuscript analysis (LLM + rule-based fallback).

Every check and finding is grounded in the manuscript text:
- Exact PDF page numbers are attached whenever a passage can be located.
- LLM quotations are verified verbatim against the manuscript text; any quote
  that cannot be located is explicitly flagged as unverified.
- All outputs are validated against Pydantic schemas (app/schemas.py).
- Internal readiness indicators are NOT validated predictors of acceptance.
"""
import re
import time
from datetime import datetime, timezone
from . import config, llm, nli_engine, scoring_engine, scientific_embeddings
from .evidence import evaluate_claim_with_nli, evaluate_pattern_evidence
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
    evidence_status: str | None = None,
    credit: float | None = None,
) -> CheckItem:
    if evidence_status is None:
        if passed is None:
            evidence_status = "Not applicable"
        elif passed:
            evidence_status = "Supported"
        else:
            evidence_status = "Insufficient evidence"
    if credit is None:
        if passed is None:
            credit = None
        elif evidence_status == "Partially supported":
            credit = 0.5
        elif passed:
            credit = 1.0
        else:
            credit = 0.0

    page_nums: list[int] = []
    findings: list[EvidenceFinding] = []
    for ev in evidence:
        pg = find_page_for_quote(ev, pages or [])
        if pg and pg not in page_nums:
            page_nums.append(pg)
        findings.append(
            EvidenceFinding(
                description=label if passed else f"{evidence_status}: {label}",
                section=section,
                quote=ev,
                page_no=pg,
                verified=bool(passed is not None and ev),
                confidence=confidence,  # type: ignore[arg-type]
                evidence_status=evidence_status,  # type: ignore[arg-type]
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
                evidence_status=evidence_status,  # type: ignore[arg-type]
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
        evidence_status=evidence_status,  # type: ignore[arg-type]
        credit=credit,
        findings=findings,
    )


def _ctx_check(
    cid: str,
    label: str,
    text: str,
    pattern: str,
    advice: str,
    weight: int = 1,
    section: str | None = None,
    pages: list[dict] | None = None,
    allow_weak_signal: bool = True,
    contradictions_out: list[dict] | None = None,
    hypothesis: str | None = None,
    sections: dict | None = None,
    use_nli: bool = True,
    nli_calls_out: list[int] | None = None,
) -> CheckItem:
    if hypothesis:
        res = evaluate_claim_with_nli(
            text,
            hypothesis,
            pattern=pattern,
            sections=sections,
            pages=pages,
            allow_weak_signal=allow_weak_signal,
            use_nli=use_nli,
        )
        if nli_calls_out is not None and res.get("nli_used"):
            nli_calls_out.append(len(res.get("nli_details") or []))
    else:
        res = evaluate_pattern_evidence(text, pattern, allow_weak_signal=allow_weak_signal)
    if res.get("contradiction") and contradictions_out is not None:
        contradictions_out.append({
            "check_id": cid,
            "check_label": label,
            "section": section,
            **res["contradiction"],
        })
    conf = "high" if res["status"] == "Supported" else ("low" if res["status"] == "Insufficient evidence" else "medium")
    return _make_check(
        cid,
        label,
        res["passed"],
        res["evidence"],
        advice,
        weight,
        section,
        pages,
        confidence=conf,
        evidence_status=res["status"],
        credit=res["credit"],
    )


def _pat_check(cid, label, text, pattern, advice, weight=1, section=None, min_hits=1, pages=None):
    return _ctx_check(cid, label, text, pattern, advice, weight=weight, section=section, pages=pages)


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
        got = sum(k.weight * (k.credit if k.credit is not None else (1.0 if k.passed else 0.0)) for k in scored)
        pos = sum(k.weight for k in scored)
        return (round(100 * got / pos) if pos else None), chks

    specs = [
        ("research_clarity", "Research clarity", "problem", None),
        ("novelty_contribution", "Novelty and contribution", "novelty", None),
        ("literature_review", "Literature review quality", "literature", None),
        ("methodology_quality", "Methodology quality", "methodology", {"method_sec", "data", "repro", "assumptions"}),
        ("experimental_design", "Experimental design", "experiments", {"baselines", "ablation", "cross_val", "external_val", "repeated_runs"}),
        ("results_discussion", "Results and discussion", "experiments", {"results_sec", "metrics", "stats_sig", "variance", "confidence_intervals", "limits", "figs"}),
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


_FORMATTING_CHECK_IDS = {"keywords", "refstyle", "figs", "length"}

_WHY_IT_MATTERS = {
    "abstract_len": "A concise, complete abstract helps reviewers and indexing services grasp the problem, method, and findings.",
    "problem": "Without an explicit problem statement, the motivation and significance of the study remain unclear.",
    "objective": "Clear research objectives define what the manuscript sets out to establish or build.",
    "rq": "Explicit research questions or hypotheses anchor the evaluation and prevent post-hoc framing.",
    "intro": "An Introduction situates the work and guides readers into the research context.",
    "contribution": "Reviewers need concrete, verifiable contribution claims to judge scholarly value.",
    "differentiation": "Explicit comparison against closest prior work demonstrates awareness of the state of the art.",
    "novelty_evidence": "Contribution claims without supporting theoretical or empirical evidence appear unsubstantiated.",
    "lit_coverage_novelty": "Evaluating novelty without retrieved literature limits confidence in positioning.",
    "method_sec": "A dedicated Methodology section is essential for evaluating validity and reproducibility.",
    "data": "Transparent description of data, participants, or corpus is required to assess bias and generalizability.",
    "repro": "Missing hyperparameters, protocols, or software details prevent independent reproduction.",
    "assumptions": "Stating assumptions and scope clarifies the boundary conditions under which findings hold.",
    "results_sec": "A Results section is required to inspect empirical outcomes directly.",
    "baselines": "Without baseline comparisons, claimed improvements cannot be contextualized.",
    "metrics": "Clearly defined evaluation metrics ensure quantitative claims are interpretable.",
    "stats_sig": "Missing statistical significance testing prevents distinguishing real effects from random variation.",
    "variance": "Reporting point estimates without variance or dispersion hides measurement uncertainty.",
    "repeated_runs": "Single-run results can reflect lucky initialization or sampling rather than reliable performance.",
    "cross_val": "Cross-validation reduces overfitting risk on limited datasets.",
    "confidence_intervals": "Confidence intervals quantify the precision of reported effect estimates.",
    "external_val": "External or out-of-distribution validation tests whether findings generalize beyond the training source.",
    "ablation": "Without ablation or sensitivity analysis, it is unclear which components drive reported gains.",
    "limits": "Explicitly discussing limitations demonstrates scientific rigor and balanced interpretation.",
    "rel_sec": "A dedicated Related Work section establishes scholarly context and research positioning.",
    "ref_count": "Sufficient reference coverage grounds the work in relevant foundational and current literature.",
    "recent": "Citing recent developments ensures the study engages with current state of the art.",
    "intext": "In-text citations substantiate background claims and attribute prior work accurately.",
    "critical_cmp": "Critical comparison synthesizes prior work rather than merely listing citations.",
}


def _detect_paper_profile(text: str, sec: dict, abstract: str) -> dict:
    """Detect research type and applicable evaluation criteria across academic disciplines."""
    from . import contributions

    rtype = contributions._detect_research_type(text, sec, abstract)
    domain, _ = contributions._infer_domain(text, [], {})
    crit = contributions.get_applicable_criteria_profile(rtype, domain, text, sec)
    return {
        "research_type": rtype,
        "research_domain": domain,
        "is_empirical": crit["is_empirical"],
        "is_non_experimental": not crit["is_empirical"],
        "is_review": rtype in {"systematic_review", "survey", "meta_analysis"},
        "is_theoretical": rtype in {"theoretical", "mathematical"},
        "is_qualitative": crit["is_qualitative"],
        "is_ml_or_ablation": crit["is_ml"],
        "needs_baselines": crit["needs_baselines"],
        "needs_metrics": crit["needs_metrics"],
        "needs_ablation": crit["needs_ablation"],
        "needs_statistical_testing": crit["needs_statistical_testing"],
        "needs_variance_or_ci": crit["needs_variance_or_ci"],
        "needs_cross_val": crit["needs_cross_val"],
        "needs_repeated_runs": crit["needs_repeated_runs"],
        "needs_external_val": crit["needs_external_val"],
    }


def _build_priority_fixes(categories: list[CategoryReport], contradictions: list[dict]) -> list[PriorityFix]:
    """Rank critical scientific/methodological weaknesses above formatting items with personalized guidance."""
    _exp_ids = {"baselines", "metrics", "ablation", "stats_sig", "variance", "repeated_runs", "cross_val", "confidence_intervals", "external_val"}
    _meth_ids = {"data", "repro", "assumptions"}
    _lit_ids = {"rel_sec", "ref_count", "recent", "intext", "critical_cmp", "differentiation", "lit_coverage_novelty"}
    _suggested_wording = {
        "rq": "Example: 'RQ1: To what extent does [proposed method] improve [target outcome] compared to [baseline]?'",
        "objective": "Example: 'In this study, we propose [method] to address [specific gap] and evaluate it on [dataset/setting].'",
        "contribution": "Example: 'Our main contributions are threefold: (1) ..., (2) ..., and (3) ...'",
        "differentiation": "Example: 'Unlike [Prior Work], which assumes [constraint], our approach [specific difference].'",
        "limits": "Example: 'Limitations: This study is constrained by [sample/scope/assumption], which may affect [generalizability].'",
        "assumptions": "Example: 'We assume [boundary condition] and treat [out-of-scope aspect] as outside the present study.'",
    }

    items: list[tuple[int, PriorityFix]] = []
    for cat in categories:
        for c in cat.checks:
            if c.passed is not False:
                continue
            is_contradicted = c.evidence_status == "Contradicted"
            is_fmt = c.id in _FORMATTING_CHECK_IDS
            if is_contradicted:
                prio = "critical"
                rank = 0
            elif not is_fmt and c.weight >= 2:
                prio = "high"
                rank = 1
            elif not is_fmt:
                prio = "medium"
                rank = 2
            else:
                prio = "low"
                rank = 3

            if c.id in _exp_ids:
                rec_type = "experimental"
                req_research = True
            elif c.id in _meth_ids:
                rec_type = "methodological"
                req_research = True
            elif c.id in _lit_ids:
                rec_type = "literature"
                req_research = True
            else:
                rec_type = "writing"
                req_research = c.id == "novelty_evidence"

            ev_str = c.evidence[0] if c.evidence else "No supporting passage located in the manuscript."
            weakness = (
                f"Contradicted or unperformed: {c.label}"
                if is_contradicted
                else f"Missing or insufficient evidence: {c.label}"
            )
            items.append(
                (
                    rank * 10 - c.weight,
                    PriorityFix(
                        category=cat.label,
                        check=c.label,
                        advice=c.advice,
                        section=c.section,
                        page_no=c.page_numbers[0] if c.page_numbers else None,
                        weakness=weakness,
                        evidence=ev_str,
                        why_it_matters=_WHY_IT_MATTERS.get(c.id, "Addressing this gap strengthens evaluation rigor."),
                        priority=prio,  # type: ignore[arg-type]
                        recommendation_type=rec_type,  # type: ignore[arg-type]
                        requires_additional_research=req_research,
                        suggested_wording=_suggested_wording.get(c.id, ""),
                    ),
                )
            )
    items.sort(key=lambda x: x[0])
    return [pf for _, pf in items[:10]]


def _compute_quality_profile(
    categories: list[CategoryReport],
    coverage: int,
    overall: int | None,
    contradictions: list[dict],
    related: list | None,
    *,
    nwords: int = 0,
    n_sections: int = 0,
) -> dict:
    """Distinguish manuscript completeness, scientific rigor, contribution, and independent confidence."""
    cat_map = {c.key: c for c in categories}
    struct_s = cat_map["structure"].score if "structure" in cat_map else None
    prob_s = cat_map["problem"].score if "problem" in cat_map else None
    meth_s = cat_map["methodology"].score if "methodology" in cat_map else None
    exp_s = cat_map["experiments"].score if "experiments" in cat_map else None
    nov_s = cat_map["novelty"].score if "novelty" in cat_map else None
    lit_s = cat_map["literature"].score if "literature" in cat_map else None

    comp_vals = [x for x in (struct_s, prob_s) if x is not None]
    rigor_vals = [x for x in (meth_s, exp_s) if x is not None]
    contrib_vals = [x for x in (nov_s, lit_s) if x is not None]

    all_checks = [c for cat in categories for c in cat.checks if c.passed is not None]
    supported_cnt = sum(1 for c in all_checks if c.evidence_status == "Supported")
    partial_cnt = sum(1 for c in all_checks if c.evidence_status == "Partially supported")
    contradicted_cnt = len(contradictions)
    ev_quality = round(100 * (supported_cnt + 0.5 * partial_cnt) / max(1, len(all_checks))) if all_checks else None

    # Confidence is calculated independently of paper quality score:
    # combines evidence coverage, extraction quality, agreement, literature availability, and NLI availability.
    nli_st = nli_engine.nli_status()
    lit_abs = sum(1 for w in (related or []) if isinstance(w, dict) and (w.get("abstract") or "").strip())
    extraction_ok = (nwords >= 400 and n_sections >= 2) if (nwords or n_sections) else True
    conf_score = 0.0
    conf_score += 0.40 * (min(100, coverage) / 100.0)
    conf_score += 0.20 * (1.0 if extraction_ok else 0.35)
    conf_score += 0.15 * (1.0 if (related and lit_abs >= 2) else (0.5 if related else 0.0))
    conf_score += 0.15 * (1.0 if contradicted_cnt == 0 else max(0.0, 1.0 - 0.3 * contradicted_cnt))
    conf_score += 0.10 * (1.0 if nli_st.get("loaded") else 0.4)
    conf = "high" if (coverage >= 80 and conf_score >= 0.78 and contradicted_cnt == 0 and related) else (
        "medium" if (coverage >= 50 and conf_score >= 0.52 and (related or extraction_ok)) else "low"
    )
    return {
        "manuscript_completeness": round(sum(comp_vals) / len(comp_vals)) if comp_vals else None,
        "scientific_rigor": round(sum(rigor_vals) / len(rigor_vals)) if rigor_vals else None,
        "research_contribution": round(sum(contrib_vals) / len(contrib_vals)) if contrib_vals else None,
        "evidence_quality": ev_quality,
        "publication_readiness": overall,
        "assessment_confidence": conf,
        "confidence_breakdown": {
            "score": round(conf_score, 3),
            "coverage_pct": coverage,
            "extraction_adequate": extraction_ok,
            "literature_count": len(related or []),
            "literature_with_abstracts": lit_abs,
            "contradictions_detected": contradicted_cnt,
            "nli_model_loaded": bool(nli_st.get("loaded")),
            "minimum_coverage_met": coverage >= 40,
        },
        "contradictions_detected": contradicted_cnt,
        "note": "Well-structured writing (completeness) does not substitute for empirical/methodological rigor. Confidence is independent of paper quality.",
    }


def _assess_novelty(body: str, nov_checks: list[CheckItem], related: list | None) -> dict:
    contrib_ok = any(c.id == "contribution" and c.passed for c in nov_checks)
    diff_ok = any(c.id == "differentiation" and c.passed for c in nov_checks)
    ev_ok = any(c.id == "novelty_evidence" and c.passed for c in nov_checks)
    low = (body or "").lower()

    if not related:
        classification = "insufficient_evidence"
        confidence = "low"
        summary = "Relevant external literature was not retrieved; novelty cannot be reliably positioned."
    elif contrib_ok and diff_ok and ev_ok:
        if re.search(r"\b(?:new (?:architecture|algorithm|method|framework|formulation|theorem)|methodological innovation)\b", low):
            classification = "methodological_innovation"
        elif re.search(r"\b(?:first (?:to|study|application)|new application|apply|applied to)\b", low):
            classification = "new_application"
        else:
            classification = "incremental_improvement"
        confidence = "medium"
        summary = f"Contribution claims and differentiation are supported against {len(related)} retrieved papers."
    elif contrib_ok or diff_ok:
        classification = "incremental_improvement" if diff_ok else "established_methods"
        confidence = "low"
        summary = "Contribution or differentiation is partially stated, but supporting evidence or literature positioning is incomplete."
    else:
        classification = "insufficient_evidence"
        confidence = "low"
        summary = "No clear differentiation from prior work or substantiated contribution claims were found."

    return {
        "classification": classification,
        "confidence": confidence,
        "literature_count": len(related or []),
        "summary": summary,
    }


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
    profile = _detect_paper_profile(text, sec, abstract)
    contradictions: list[dict] = []
    cats: dict[str, list[CheckItem]] = {}

    # --- Problem and clarity
    aw = len(abstract.split())
    # Implicit research question fallback when explicit RQ/hypothesis label is absent
    rq_chk = _ctx_check(
        "rq", "Research question or hypothesis is named", body,
        r"research question|hypothes[ie]s|\bRQ\s?\d",
        "Name your research questions or hypotheses explicitly.",
        1, "introduction", pages=pages, contradictions_out=contradictions,
        hypothesis="The manuscript states specific research questions or hypotheses.", sections=sec,
    )
    if rq_chk.passed is False and rq_chk.evidence_status != "Contradicted":
        imp_m = re.search(
            r"[^.!?]{15,240}\b(?:we\s+(?:investigate|examine|test)\s+(?:whether|how)|"
            r"this\s+(?:study|paper)\s+(?:examines|investigates)\s+(?:whether|how|the\s+effect)|"
            r"aims?\s+to\s+(?:determine|investigate|examine))\b[^.!?]*[.!?]",
            abstract + " " + intro,
            re.I,
        )
        if imp_m:
            rq_chk = _make_check(
                "rq",
                "Research question or hypothesis is named",
                True,
                [imp_m.group(0).strip()],
                "Consider numbering explicit research questions (RQ1, RQ2) or formal hypotheses.",
                1,
                "introduction",
                pages,
                confidence="medium",
                evidence_status="Partially supported",
                credit=0.5,
            )

    cats["problem"] = [
        _make_check(
            "abstract_len", "Abstract present and a usable length (80–350 words)",
            80 <= aw <= 350 if aw else False,
            [f"Abstract is {aw} words."] if aw else [],
            "Add or tighten the abstract to 150–250 words covering problem, method, and key result.",
            2, "abstract", pages, confidence="high",
        ),
        _ctx_check(
            "problem", "Problem or gap is stated", abstract + " " + intro,
            r"\b(problem|challenge|gap|limitation|lack|remains|difficult|however|open question)\b",
            "State the specific problem or gap in the first paragraph of the introduction.",
            2, "introduction", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript states a research problem or gap.", sections=sec,
        ),
        _ctx_check(
            "objective", "Objective or aim is explicit", abstract + " " + intro,
            r"\b(we (propose|present|introduce|develop|investigate|study|aim|examine)|this (paper|study|work|article) (proposes|presents|aims|investigates|examines|introduces)|objective|aim of)\b",
            "Add one sentence beginning 'In this paper we…' that names the objective.",
            2, "introduction", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript states an explicit research objective or aim.", sections=sec,
        ),
        rq_chk,
        _make_check(
            "intro", "Introduction section detected", "introduction" in sec,
            [], "Add a clearly headed Introduction.", 1, "introduction", pages, confidence="high",
        ),
    ]

    # --- Novelty (never uses low lexical overlap as proof of originality)
    nov = [
        _ctx_check(
            "contribution", "Contributions are stated", body,
            r"(our|main|key|major|primary) contributions?|contributions? of this|we (make|summari[sz]e|claim)|\bnovel\b|first (to|study|work)|to the best of our knowledge",
            "List 2–4 concrete contributions at the end of the introduction.",
            2, "introduction", pages=pages, contradictions_out=contradictions,
            hypothesis="The authors state the contributions of this study.", sections=sec,
        ),
        _ctx_check(
            "differentiation", "Differences from prior work are stated", body,
            r"unlike|in contrast to|differs? from|compared (to|with) (prior|previous|existing)|distinguish(?:es)? (?:our|this) (?:work|approach|method)",
            "Say explicitly how this work differs from the closest prior papers.",
            2, "related", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript explains how this work differs from prior research.", sections=sec,
        ),
        _ctx_check(
            "novelty_evidence", "Contribution claims are backed by theoretical or empirical evidence", body,
            r"(?:theorem|proof|empirical(?:ly)?|ablation|outperform|gain of|improves? over|demonstrates? that (?:our|the proposed))",
            "Back each contribution claim with specific theoretical or empirical evidence.",
            2, "results", pages=pages, allow_weak_signal=False, contradictions_out=contradictions,
            hypothesis="The study provides empirical or theoretical evidence supporting its contribution claims.", sections=sec,
        ),
    ]
    if related:
        nov.append(
            _make_check(
                "lit_coverage_novelty", "Positioned against retrieved related literature", True,
                [f"Evaluated against {len(related)} retrieved external works; novelty depends on explicit differentiation rather than lexical overlap."],
                "Compare your methodology and findings directly against the closest retrieved works.",
                1, "related", pages, confidence="medium", evidence_status="Supported", credit=1.0,
            )
        )
    else:
        nov.append(
            _make_check(
                "lit_coverage_novelty", "Positioned against retrieved related literature", None, [],
                "Run external literature retrieval to ground novelty positioning; confidence is limited without it.",
                1, "related", pages, confidence="low", evidence_status="Insufficient evidence", credit=None,
            )
        )
    cats["novelty"] = nov
    novelty_assessment = _assess_novelty(body, nov, related)

    # --- Methodology
    cats["methodology"] = [
        _make_check("method_sec", "Method section detected", "method" in sec, [], "Add a Method/Methodology section.", 2, "method", pages, confidence="high"),
        _ctx_check(
            "data", "Data, corpus, or study materials are described", body,
            r"data ?set|corpus|participants|samples?\b|collected|respondents|benchmark data|cohort|materials",
            "Describe the data: source, size, splits, and preprocessing.",
            2, "method", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript describes the dataset, corpus, or study materials used.", sections=sec,
        ),
        _ctx_check(
            "repro", "Reproducibility details are given", body,
            r"hyper-?parameter|learning rate|implementation details|code (is )?(publicly )?available|github\.com|open[- ]source|random seed|software version|protocol|reproducib",
            "Report hyperparameters, software versions, protocols, and share code/data if possible.",
            2, "method", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript provides reproducibility details such as hyperparameters, protocols, or code availability.", sections=sec,
        ),
        _ctx_check(
            "assumptions", "Assumptions or scope are stated", body,
            r"assum(e|ption)|we (do not|don't) consider|scope of|out of scope|boundary condition",
            "State assumptions and what is out of scope.",
            1, "method", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript states its assumptions or scope.", sections=sec,
        ),
    ]

    # --- Experiments and results (separated checks; non-experimental papers get Not applicable)
    is_emp = profile["is_empirical"]
    nfig = len(re.findall(r"\b(?:Table|Fig\.?|Figure)\s*\d+", body))

    def _exp_check(cid: str, label: str, pattern: str, advice: str, weight: int = 1, section: str = "results", allow_weak: bool = False, hypothesis: str | None = None, applicable: bool = True) -> CheckItem:
        if not is_emp or not applicable:
            return _make_check(
                cid, label, None, [],
                "Not applicable to this manuscript's research methodology.",
                weight, section, pages, confidence="medium", evidence_status="Not applicable", credit=None,
            )
        return _ctx_check(
            cid, label, body, pattern, advice,
            weight=weight, section=section, pages=pages, allow_weak_signal=allow_weak, contradictions_out=contradictions,
            hypothesis=hypothesis, sections=sec,
        )

    cats["experiments"] = [
        _make_check(
            "results_sec", "Results/Experiments section detected",
            None if not is_emp else ("results" in sec),
            [], "Add a Results section." if is_emp else "Not applicable to non-experimental research.",
            2, "results", pages, confidence="high",
            evidence_status="Not applicable" if not is_emp else ("Supported" if "results" in sec else "Insufficient evidence"),
        ),
        _exp_check(
            "baselines", "Baseline or comparator evaluation performed",
            r"baseline|compared (with|against|to)|state[- ]of[- ]the[- ]art|benchmark|control group",
            "Compare against at least one recognised baseline or control condition.",
            weight=2, section="results", allow_weak=True,
            hypothesis="The study performed baseline or comparator evaluations.",
            applicable=profile.get("needs_baselines", True),
        ),
        _exp_check(
            "metrics", "Evaluation metrics are defined and reported",
            r"accuracy|precision|recall|\bF1\b|\bAUC\b|AUROC|RMSE|\bMAE\b|BLEU|error rate|effect size|mean (squared|absolute)",
            "Define quantitative evaluation metrics and justify why they fit the task.",
            weight=2, section="results", allow_weak=True,
            hypothesis="The study defined and reported quantitative evaluation metrics.",
            applicable=profile.get("needs_metrics", True),
        ),
        _exp_check(
            "ablation", "Controlled ablation or sensitivity analysis performed",
            r"\bablation\b|sensitivity analysis|component removal|without (the )?(proposed|module|component)",
            "Conduct a controlled ablation or sensitivity study to isolate component contributions.",
            weight=2, section="results", allow_weak=False,
            hypothesis="The study performed a controlled ablation or sensitivity analysis.",
            applicable=profile.get("needs_ablation", profile["is_ml_or_ablation"]) or ("ablation" in body.lower()),
        ),
        _exp_check(
            "stats_sig", "Statistical significance testing performed",
            r"p\s*[<=>]\s*0?\.\d+|statistical(?:ly)?\s+(?:test(?:ing|s)?|significan(?:ce|t))|t-test|ANOVA|Wilcoxon|Mann[- ]Whitney|chi[- ]square|hypothesis test",
            "Perform and report statistical significance tests (e.g., p-values, paired tests) rather than point differences alone.",
            weight=2, section="results", allow_weak=False,
            hypothesis="The study performed statistical significance testing.",
            applicable=profile.get("needs_statistical_testing", True),
        ),
        _exp_check(
            "variance", "Variance or dispersion reported (e.g., SD, IQR)",
            r"standard deviation|±|\bstd\b|\bSD\b|variance|interquartile|IQR|standard error|\bSEM\b",
            "Report mean and standard deviation / dispersion across runs or folds.",
            weight=2, section="results", allow_weak=False,
            hypothesis="The study reported variance or dispersion such as standard deviation.",
            applicable=profile.get("needs_variance_or_ci", True),
        ),
        _exp_check(
            "repeated_runs", "Repeated independent experimental runs conducted",
            r"(?:three|five|ten|\d+)\s+(?:independent\s+)?(?:runs|trials|repetitions|random\s+seeds)|repeated\s+(?:experiments|runs|trials)|across\s+\d+\s+seeds",
            "Run multiple independent trials with distinct random seeds and report aggregate performance.",
            weight=1, section="results", allow_weak=False,
            hypothesis="The study performed repeated independent experimental runs or trials.",
            applicable=profile.get("needs_repeated_runs", True),
        ),
        _exp_check(
            "cross_val", "Cross-validation performed",
            r"(?:\d+-fold|k-fold|stratified|leave-one-out)\s+cross[- ]validation|\bcross[- ]validation\b",
            "Use k-fold or stratified cross-validation where sample size permits.",
            weight=1, section="results", allow_weak=False,
            hypothesis="The study performed cross-validation.",
            applicable=profile.get("needs_cross_val", True),
        ),
        _exp_check(
            "confidence_intervals", "Confidence intervals reported",
            r"(?:\d+%\s+)?confidence interval|\b95%\s*CI\b",
            "Report 95% confidence intervals for primary evaluation metrics.",
            weight=1, section="results", allow_weak=False,
            hypothesis="The study reported confidence intervals.",
            applicable=profile.get("needs_variance_or_ci", True),
        ),
        _exp_check(
            "external_val", "External or out-of-distribution validation performed",
            r"external validation|multi[- ]center|independent cohort|out[- ]of[- ]distribution|held[- ]out dataset",
            "Validate on an external or independent cohort/dataset to test generalization.",
            weight=1, section="results", allow_weak=False,
            hypothesis="The study performed external or out-of-distribution validation.",
            applicable=profile.get("needs_external_val", True),
        ),
        _ctx_check(
            "limits", "Limitations are explicitly discussed", body,
            r"\blimitations?\b|threats to validity|shortcomings?",
            "Add an explicit Limitations paragraph discussing constraints and threats to validity.",
            1, "limitations", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript explicitly discusses its limitations.", sections=sec,
        ),
        _make_check(
            "figs", "Tables/figures are referenced in the text",
            None if not is_emp else (nfig >= 2),
            [f"{nfig} table/figure references found."] if is_emp else [],
            "Reference every table and figure in the text.",
            1, "results", pages, confidence="medium",
            evidence_status="Not applicable" if not is_emp else ("Supported" if nfig >= 2 else "Insufficient evidence"),
        ),
    ]

    # Prevent double penalties between variance (SD/IQR) and confidence intervals
    exp_map = {c.id: c for c in cats["experiments"]}
    if exp_map["variance"].passed is True and exp_map["confidence_intervals"].passed is False and exp_map["confidence_intervals"].evidence_status != "Contradicted":
        cats["experiments"] = [
            _make_check(
                c.id, c.label, None, [],
                "Dispersion already reported via standard deviation/variance; confidence intervals optional.",
                c.weight, c.section, pages, confidence="medium", evidence_status="Not applicable", credit=None,
            ) if c.id == "confidence_intervals" else c
            for c in cats["experiments"]
        ]
    elif exp_map["confidence_intervals"].passed is True and exp_map["variance"].passed is False and exp_map["variance"].evidence_status != "Contradicted":
        cats["experiments"] = [
            _make_check(
                c.id, c.label, None, [],
                "Uncertainty already reported via confidence intervals; separate SD optional.",
                c.weight, c.section, pages, confidence="medium", evidence_status="Not applicable", credit=None,
            ) if c.id == "variance" else c
            for c in cats["experiments"]
        ]

    # --- Structure and writing (no arbitrary length penalty unless venue target provided)
    meta = ctx.get("meta") or {}
    t_min_w = meta.get("target_min_words")
    t_max_w = meta.get("target_max_words")
    has_len_target = (t_min_w is not None) or (t_max_w is not None)
    len_ok = None
    if has_len_target:
        lo = int(t_min_w or 0)
        hi = int(t_max_w or 100000)
        len_ok = lo <= nwords <= hi

    core = [k for k in ("abstract", "introduction", "method", "results", "conclusion") if k in sec or (k == "abstract" and abstract)]
    conc = sec.get("conclusion", "")
    ov = len(words(abstract) & words(conc)) / max(1, min(len(words(abstract)), len(words(conc)))) if abstract and conc else None
    numeric = len([1 for r in refs if re.match(r"\[?\d+[\].]", r["text"])])
    authoryear = len(refs) - numeric
    cats["structure"] = [
        _make_check(
            "core", "Core sections present (abstract, intro, method, results, conclusion)", len(core) >= (4 if not is_emp else 5),
            [f"Found: {', '.join(core) or 'none'}"],
            "Add the missing core sections or use standard academic headings.",
            2, None, pages, confidence="high",
        ),
        _make_check(
            "keywords", "Keywords listed", bool(ctx.get("keywords")),
            [", ".join(ctx["keywords"])] if ctx.get("keywords") else [],
            "Add 4–6 descriptive keywords.",
            1, "abstract", pages, confidence="high",
        ),
        _make_check(
            "align", "Abstract and conclusion share key terms", None if ov is None else ov >= 0.25,
            [] if ov is None else [f"Term overlap {ov:.0%}."],
            "Ensure the conclusion directly answers what the abstract promised.",
            1, "conclusion", pages, confidence="medium",
        ),
        _make_check(
            "refstyle", "Reference style is consistent", None if not refs else (min(numeric, authoryear) <= 0.2 * len(refs)),
            [f"{numeric} numeric, {authoryear} other."] if refs else [],
            "Use one reference style consistently throughout.",
            1, "references", pages, confidence="medium",
        ),
        _make_check(
            "length",
            "Manuscript length matches target venue limits" if has_len_target else "Manuscript word count (informational)",
            len_ok,
            [f"{nwords} words." if has_len_target else f"{nwords} words (no venue-specific word limit configured)."],
            "Check the target venue's length limits.",
            1, None, pages, confidence="high" if has_len_target else "medium",
            evidence_status=("Supported" if len_ok else "Insufficient evidence") if has_len_target else "Not applicable",
        ),
    ]

    # --- Literature review (no arbitrary 12/25 reference cutoff unless venue target provided)
    years = [r["year"] for r in refs if r.get("year")]
    recent = sum(1 for y in years if y >= year - 5)
    cites = len(re.findall(r"\[\d+(?:[,\u2013-]\s*\d+)*\]|\([A-Z][A-Za-z-]+(?: et al\.)?,? \d{4}[a-z]?\)", body))
    t_min_refs = meta.get("target_min_refs")
    min_refs = int(t_min_refs) if t_min_refs is not None else 3
    cats["literature"] = [
        _make_check("rel_sec", "Related work / literature review section detected", "related" in sec, [], "Add a Related Work / Literature Review section.", 2, "related", pages, confidence="high"),
        _make_check(
            "ref_count",
            f"Reference coverage meets target requirement ({min_refs}+ entries)" if t_min_refs is not None else "Scholarly references are present (3+ entries)",
            len(refs) >= min_refs,
            [f"{len(refs)} references parsed" + (f" (target >= {min_refs})." if t_min_refs is not None else " (no venue-specific minimum configured).")],
            "Ensure references are included and properly formatted.",
            2, "references", pages, confidence="high",
        ),
        _make_check(
            "recent", "At least 30% of references are from the last 5 years",
            None if len(years) < 5 else recent / len(years) >= 0.3,
            [f"{recent} of {len(years)} dated references are {year - 5} or later."] if years else [],
            "Cite recent developments in your area.",
            1, "references", pages, confidence="medium",
        ),
        _make_check("intext", "In-text citations are used (5+)", cites >= 5, [f"{cites} in-text citations detected."], "Support background claims with in-text citations.", 1, "related", pages, confidence="medium"),
        _ctx_check(
            "critical_cmp", "Critical comparison and positioning against prior work", sec.get("related", "") or body,
            r"(?:in contrast to|unlike|whereas|however|limitation of (?:prior|previous|existing)|remains? unresolved|gap in (?:existing|prior)|outperform|trade-?off)",
            "Critically compare prior studies (strengths, limitations, and positioning) rather than listing citations.",
            2, "related", pages=pages, contradictions_out=contradictions,
            hypothesis="The manuscript critically compares prior studies and positions this work.", sections=sec,
        ),
    ]

    # --- Deterministic Weighted Scoring (full precision, single source of truth)
    categories: list[CategoryReport] = []
    raw_scores_by_key: dict[str, float | None] = {}
    for key, checks in cats.items():
        w = float(weights.get(key, 0))
        scored_info = scoring_engine.score_checks(checks)
        raw_scores_by_key[key] = scored_info["raw_score"]
        score = scored_info["score"]
        counts = scored_info["counts"]
        scored = [c for c in checks if c.passed is not None]
        failed = [c for c in scored if not c.passed]
        passed_list = [c.label for c in scored if c.passed]
        unassessed = [c.label for c in checks if c.passed is None and c.evidence_status != "Not applicable"]
        rationale = (
            f"{counts['passing_count']} of {counts['passing_count'] + counts['needs_improvement_count']} "
            f"applicable criteria passing ({counts['supported_count']} supported, "
            f"{counts['partially_supported_count']} partial; {scored_info['got_points']}/{scored_info['possible_points']} weighted points)."
            if scored
            else "Nothing could be assessed."
        )
        cat_conf = "low" if (key == "novelty" and not related) else ("medium" if unassessed else "high")
        categories.append(
            CategoryReport(
                key=key,
                label=LABELS[key],
                weight=w,
                score=score,
                confidence=cat_conf,  # type: ignore[arg-type]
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

    agg = scoring_engine.compute_overall_readiness(categories, weights, raw_scores_by_key=raw_scores_by_key)
    overall = agg["overall"]
    coverage = agg["coverage"]
    band = agg["band"]
    quality_profile = _compute_quality_profile(
        categories, coverage, overall, contradictions, related,
        nwords=nwords, n_sections=len(sec),
    )
    quality_profile["check_summary"] = agg["check_summary"]
    quality_profile["raw_overall"] = agg["raw_overall"]
    quality_profile["scoring_formula"] = "Sum(weight * dimension_score) / Sum(applicable_assessed_weights)"
    nli_st = nli_engine.nli_status()
    sci_st = scientific_embeddings.scientific_status()
    nli_inf_count = sum(
        1 for c in (chk for cat in categories for chk in cat.checks)
        if c.id in {"problem", "objective", "rq", "contribution", "differentiation", "novelty_evidence", "data", "repro", "assumptions", "baselines", "metrics", "ablation", "stats_sig", "variance", "repeated_runs", "cross_val", "confidence_intervals", "external_val", "limits", "critical_cmp"}
        and c.evidence_status != "Not applicable"
    )
    quality_profile["nli_status"] = nli_st
    quality_profile["ml_diagnostics"] = {
        "active_nli_model": nli_st.get("active_model") or nli_st.get("configured_model"),
        "nli_active_engine": nli_st.get("active_engine"),
        "nli_inference_count": nli_inf_count if nli_st.get("nli_enabled") else 0,
        "active_scientific_model": (
            f"{sci_st['active_model']}+{sci_st['active_adapter']}"
            if sci_st.get("active_model")
            else sci_st.get("configured_model")
        ),
        "scientific_runtime": sci_st.get("inference_runtime"),
        "document_embedding_count": 0,
        "embedding_cache_hits": 0,
        "evaluation_engine": "hybrid-nli+rules-2.0" if nli_st.get("nli_enabled") else "rules-2.0",
        "fallback_reason": None,
        "processing_duration_ms": 0.0,
    }
    priority_fixes = _build_priority_fixes(categories, contradictions)

    return AnalysisReport(
        overall=overall,
        coverage=coverage,
        band=band,  # type: ignore[arg-type]
        categories=categories,
        evaluation_dimensions=_build_dimensions_from_categories(categories, sec),
        priority_fixes=priority_fixes,
        structured_understanding=_build_structured(ctx),
        quality_profile=quality_profile,
        novelty_assessment=novelty_assessment,
        contradictions=contradictions,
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
        verified_count = 0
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
            if ok:
                verified_count += 1
            ev_status = "Supported" if ok else "Insufficient evidence"
            verified_ev.append(
                EvidenceFinding(
                    description=desc or "Manuscript observation",
                    section=item.get("section") or None,
                    quote=quote if ok else "",
                    page_no=pg,
                    verified=ok,
                    confidence=conf if ok else "low",  # type: ignore[arg-type]
                    evidence_status=ev_status,  # type: ignore[arg-type]
                    recommendation=str(item.get("recommendation") or "").strip(),
                )
            )
        # If LLM supplied zero verified quotes, cap its standalone dimension score
        if score is not None and verified_count == 0:
            det_dim = next((x.score for x in base.evaluation_dimensions if x.key == key), None)
            if det_dim is not None:
                score = min(score, det_dim + 12)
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

    # Blend LLM dimension scores with deterministic evidence rubric (LLM cannot override missing/contradicted evidence)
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
        llm_score = round(sum(scores) / len(scores)) if scores else None
        det_score = cat.score

        has_contradiction = any(c.evidence_status == "Contradicted" for c in cat.checks)
        has_verified_llm_ev = any(ev.verified for d in linked for ev in d.evidence)

        if llm_score is not None and det_score is not None:
            # Gemini cannot arbitrarily override deterministic rubric scores:
            # bounded calibration of at most +/-5 points only when verified quotes exist.
            if has_verified_llm_ev and not has_contradiction:
                delta = max(-5, min(5, round(0.25 * (llm_score - det_score))))
                new_score = max(0, min(100, det_score + delta))
            else:
                new_score = det_score
        elif llm_score is not None:
            new_score = min(llm_score, 65) if not has_verified_llm_ev else llm_score
        else:
            new_score = det_score

        w = float(base.weights.get(cat.key, cat.weight))
        total_w += w
        if new_score is not None:
            num += w * new_score
            den += w
        expl = " ".join(d.explanation for d in linked if d.explanation) or cat.explanation
        strengths = [s for d in linked for s in d.strengths] or cat.strengths
        weaknesses = list(dict.fromkeys(
            [c.label for c in cat.checks if c.passed is False] + [w_ for d in linked for w_ in d.weaknesses]
        ))
        recs = list(dict.fromkeys(
            [c.advice for c in cat.checks if c.passed is False and c.advice] + [r_ for d in linked for r_ in d.recommendations]
        ))
        missing_i = [m for d in linked for m in d.missing_information] or cat.missing_info
        updated_cats.append(
            cat.model_copy(
                update={
                    "score": new_score,
                    "explanation": expl,
                    "rationale": expl[:280],
                    "strengths": strengths[:6],
                    "weaknesses": weaknesses[:8],
                    "missing_info": missing_i[:6],
                    "recommendations": recs[:8],
                    "confidence": "medium" if has_verified_llm_ev else "low",
                }
            )
        )

    agg_overlay = scoring_engine.compute_overall_readiness(updated_cats, dict(base.weights))
    overall = agg_overlay["overall"]
    coverage = agg_overlay["coverage"]
    band = agg_overlay["band"]
    quality_profile = _compute_quality_profile(updated_cats, coverage, overall, base.contradictions, related)
    quality_profile["check_summary"] = agg_overlay["check_summary"]
    quality_profile["raw_overall"] = agg_overlay["raw_overall"]
    quality_profile["scoring_formula"] = "Sum(weight * dimension_score) / Sum(applicable_assessed_weights)"
    if "nli_status" in base.quality_profile:
        quality_profile["nli_status"] = base.quality_profile["nli_status"]
    if "ml_diagnostics" in base.quality_profile:
        quality_profile["ml_diagnostics"] = dict(base.quality_profile["ml_diagnostics"])

    llm_texts = [d.explanation for d in new_dims] + [w_ for d in new_dims for w_ in d.weaknesses] + [r_ for d in new_dims for r_ in d.recommendations]
    unverified_dois = _find_unverified_dois(llm_texts, full_text, ctx.get("references") or [], related)
    note = f"Evaluated with {provider} ({model}); scores calibrated against verified manuscript evidence."
    if unverified_dois:
        note += f" Warning: unverified DOI citation(s) flagged ({', '.join(unverified_dois[:3])})."

    return base.model_copy(
        update={
            "overall": overall,
            "coverage": coverage,
            "band": band,
            "categories": updated_cats,
            "evaluation_dimensions": new_dims,
            "quality_profile": quality_profile,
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
    t0 = time.perf_counter()
    base = _run_rules(ctx, related=related, weights_override=weights_override)

    def _finalize(rep_obj: AnalysisReport, fallback_reason: str | None = None, eval_engine: str | None = None) -> dict:
        d = rep_obj.model_dump()
        qp = d.setdefault("quality_profile", {})
        diag = qp.setdefault("ml_diagnostics", {})
        diag["processing_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        if fallback_reason:
            diag["fallback_reason"] = fallback_reason
        if eval_engine:
            diag["evaluation_engine"] = eval_engine
        return AnalysisReport.model_validate(d).model_dump()

    if mode == "rules":
        report = base.model_copy(update={"llm_status": "disabled", "llm_note": "Rule-based + local NLI evaluation requested."})
        return _finalize(report, fallback_reason="rules_mode_requested")

    prov, model = llm.configured_provider()
    if not prov:
        note = "No LLM API key configured on the server; used local NLI + rule-based evaluation (rules-2.0)."
        report = base.model_copy(update={"llm_status": "not_configured", "llm_note": note})
        return _finalize(report, fallback_reason="no_llm_api_key")

    try:
        raw_json, used_prov, used_model = llm.complete_json(LLM_SYSTEM_PROMPT, _prepare_llm_prompt(ctx, related))
        report = _apply_llm_overlay(base, raw_json, ctx, used_prov, used_model, related=related)
        return _finalize(report, eval_engine=f"llm:{used_prov}:{used_model}+nli")
    except Exception as e:
        safe_msg = llm._sanitize_error(e)
        note = f"LLM evaluation unavailable ({e.__class__.__name__}: {safe_msg[:140]}). Fell back to local NLI + rules-2.0."
        report = base.model_copy(
            update={"llm_status": "fallback_error", "llm_provider": prov, "llm_model": model, "llm_note": note}
        )
        return _finalize(report, fallback_reason=f"{e.__class__.__name__}: {safe_msg[:120]}")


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
