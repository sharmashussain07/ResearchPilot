"""Centralized Deterministic Evidence-Based Weighted Scoring Engine.

Implements transparent, reproducible scoring from verified manuscript checks:
- Supported           -> 1.0 credit
- Partially supported -> 0.5 credit
- Insufficient / Contradicted -> 0.0 credit
- Not applicable      -> excluded from denominator and coverage penalty
- Unassessed          -> excluded from assessed score, reflected in reduced coverage

Overall Readiness Score = Sum(weight * dimension_score) / Sum(applicable_assessed_weights)
Full floating-point precision is preserved through aggregation and rounded only at
the final presentation stage.
"""
from __future__ import annotations

from typing import Any


def check_credit(check: Any) -> float | None:
    """Return deterministic rubric credit for a CheckItem or check dict."""
    status = check.get("evidence_status") if isinstance(check, dict) else getattr(check, "evidence_status", None)
    passed = check.get("passed") if isinstance(check, dict) else getattr(check, "passed", None)
    explicit = check.get("credit") if isinstance(check, dict) else getattr(check, "credit", None)

    if status == "Not applicable":
        return None
    if passed is None:
        return None
    if status == "Contradicted":
        return 0.0
    if status == "Insufficient evidence":
        return 0.0
    if status == "Supported":
        return 1.0
    if status == "Partially supported":
        return 0.5
    if explicit is not None:
        return float(max(0.0, min(1.0, explicit)))
    return 1.0 if passed else 0.0


def count_checks(checks: list[Any]) -> dict[str, int]:
    """Compute exact, mutually consistent check counts from underlying check objects."""
    supported = 0
    partial = 0
    contradicted = 0
    insufficient = 0
    unassessed = 0
    not_applicable = 0

    for c in checks:
        st = c.get("evidence_status") if isinstance(c, dict) else getattr(c, "evidence_status", None)
        passed = c.get("passed") if isinstance(c, dict) else getattr(c, "passed", None)
        if st == "Not applicable":
            not_applicable += 1
        elif passed is None:
            unassessed += 1
        elif st == "Supported":
            supported += 1
        elif st == "Partially supported":
            partial += 1
        elif st == "Contradicted":
            contradicted += 1
        elif st == "Insufficient evidence":
            insufficient += 1
        elif passed is True:
            supported += 1
        else:
            insufficient += 1

    passing = supported + partial
    needs_improvement = contradicted + insufficient
    return {
        "supported_count": supported,
        "partially_supported_count": partial,
        "passing_count": passing,
        "contradicted_count": contradicted,
        "insufficient_count": insufficient,
        "needs_improvement_count": needs_improvement,
        "unassessed_count": unassessed,
        "not_applicable_count": not_applicable,
        "total_applicable": passing + needs_improvement + unassessed,
    }


def score_checks(checks: list[Any]) -> dict[str, Any]:
    """Score a list of checks using weighted rubric credits without premature rounding."""
    got = 0.0
    possible = 0.0
    for c in checks:
        cr = check_credit(c)
        if cr is None:
            continue
        w = float(c.get("weight", 1) if isinstance(c, dict) else getattr(c, "weight", 1))
        got += w * cr
        possible += w

    raw_score = (100.0 * got / possible) if possible > 0 else None
    counts = count_checks(checks)
    return {
        "raw_score": raw_score,
        "score": round(raw_score) if raw_score is not None else None,
        "got_points": round(got, 3),
        "possible_points": round(possible, 3),
        "counts": counts,
    }


def compute_overall_readiness(
    categories: list[Any],
    weights: dict[str, float],
    raw_scores_by_key: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Compute Overall Readiness = Sum(w * dim_score) / Sum(assessed_w) in full precision."""
    num = 0.0
    den = 0.0
    total_w = 0.0
    all_checks: list[Any] = []

    for cat in categories:
        key = cat.get("key") if isinstance(cat, dict) else getattr(cat, "key", "")
        w = float(weights.get(key, cat.get("weight", 0) if isinstance(cat, dict) else getattr(cat, "weight", 0)))
        total_w += w
        chks = cat.get("checks", []) if isinstance(cat, dict) else getattr(cat, "checks", [])
        all_checks.extend(chks)

        raw_s = None
        if raw_scores_by_key and key in raw_scores_by_key:
            raw_s = raw_scores_by_key[key]
        if raw_s is None:
            raw_s = cat.get("score") if isinstance(cat, dict) else getattr(cat, "score", None)
        if raw_s is not None:
            num += w * float(raw_s)
            den += w

    raw_overall = (num / den) if den > 0 else None
    overall = round(raw_overall) if raw_overall is not None else None
    coverage = round(100.0 * den / total_w) if total_w > 0 else 0
    band = None if overall is None else ("Strong" if overall >= 75 else "Developing" if overall >= 50 else "Needs work")
    return {
        "raw_overall": round(raw_overall, 2) if raw_overall is not None else None,
        "overall": overall,
        "coverage": coverage,
        "band": band,
        "check_summary": count_checks(all_checks),
    }


def reconcile_report_with_novelty(
    rep: dict[str, Any],
    nov_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synchronize Novelty dimension and recompute overall readiness idempotently."""
    cats = rep.get("categories") or []
    weights = rep.get("weights") or {}

    if nov_data:
        cov = nov_data.get("coverage") or {}
        ext_score = nov_data.get("overall_score")
        internal_metrics = nov_data.get("internal_metrics") or {}
        contribs = nov_data.get("contributions") or []
        lit_count = cov.get("relevant_papers_selected", 0)

        rep["novelty_assessment"] = {
            "classification": nov_data.get("overall_assessment", "insufficient_evidence"),
            "overall_label": nov_data.get("overall_label", "Insufficient Literature Evidence"),
            "overall_score": ext_score,
            "confidence": nov_data.get("confidence", "low"),
            "literature_count": lit_count,
            "summary": nov_data.get("summary", ""),
            "contributions": contribs[:5],
            "closest_prior_work": (nov_data.get("closest_prior_work") or [])[:5],
            "recommendations": (nov_data.get("recommendations") or [])[:5],
            "suggested_contribution_paragraph": nov_data.get("suggested_contribution_paragraph", ""),
            "coverage": cov,
            "internal_metrics": internal_metrics,
        }
        for cat in cats:
            if cat.get("key") == "novelty":
                # Preserve base reporting score for idempotent reconciliation; recompute only if checks were updated
                chks = cat.get("checks") or []
                checks_updated = False
                for chk in chks:
                    cid = chk.get("id") if isinstance(chk, dict) else getattr(chk, "id", "")
                    if cid == "contribution" and contribs:
                        has_explicit = any(c.get("statement_status") == "Explicitly stated" for c in contribs if isinstance(c, dict))
                        ev_list = [c.get("quote", "") for c in contribs[:2] if isinstance(c, dict) and c.get("quote")]
                        if isinstance(chk, dict) and chk.get("passed") is not True:
                            chk["passed"] = True
                            chk["evidence_status"] = "Supported" if has_explicit else "Partially supported"
                            chk["credit"] = 1.0 if has_explicit else 0.5
                            if ev_list:
                                chk["evidence"] = ev_list
                            checks_updated = True
                    elif cid == "lit_coverage_novelty":
                        if isinstance(chk, dict):
                            if lit_count > 0 and chk.get("passed") is not True:
                                chk["passed"] = True
                                chk["evidence_status"] = "Supported"
                                chk["credit"] = 1.0
                                chk["evidence"] = [
                                    f"System retrieved {lit_count} relevant external works ({cov.get('papers_with_abstracts', 0)} with abstracts)."
                                ]
                                checks_updated = True

                if "_base_reporting_score" not in cat:
                    cat["_base_reporting_score"] = score_checks(chks)["score"] if checks_updated else cat.get("score")
                contrib_reporting = cat["_base_reporting_score"]
                cat["confidence"] = nov_data.get("confidence", cat.get("confidence", "low"))
                if ext_score is not None and contrib_reporting is not None:
                    unified = round(0.5 * float(contrib_reporting) + 0.5 * float(ext_score))
                    cat["score"] = unified
                    cat["rationale"] = (
                        f"Unified novelty score ({unified}%): combines internal contribution reporting "
                        f"({contrib_reporting}%) and external literature novelty ({ext_score}%). "
                        + (nov_data.get("summary") or "")
                    ).strip()
                    cat["explanation"] = cat["rationale"]
                else:
                    cat["score"] = contrib_reporting
                    if nov_data.get("summary"):
                        cat["rationale"] = nov_data["summary"]
                        cat["explanation"] = nov_data["summary"]

                # Reconcile category strengths/weaknesses with updated checks
                scored_chks = [c for c in chks if (c.get("passed") if isinstance(c, dict) else getattr(c, "passed", None)) is not None]
                cat["strengths"] = [c.get("label") if isinstance(c, dict) else getattr(c, "label", "") for c in scored_chks if (c.get("passed") if isinstance(c, dict) else getattr(c, "passed", None))]
                cat["weaknesses"] = [c.get("label") if isinstance(c, dict) else getattr(c, "label", "") for c in scored_chks if not (c.get("passed") if isinstance(c, dict) else getattr(c, "passed", None))]
                cat["missing"] = list(cat["weaknesses"])

    agg = compute_overall_readiness(cats, weights)
    rep["overall"] = agg["overall"]
    rep["coverage"] = agg["coverage"]
    rep["band"] = agg["band"]

    qp = rep.setdefault("quality_profile", {})
    qp["check_summary"] = agg["check_summary"]
    qp["raw_overall"] = agg["raw_overall"]
    qp["scoring_formula"] = "Sum(weight * dimension_score) / Sum(applicable_assessed_weights)"
    return rep
