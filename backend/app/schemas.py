"""Validated Pydantic schemas for manuscript analysis reports, findings, and comparisons."""
from typing import Literal
from pydantic import BaseModel, Field


EvidenceStatus = Literal[
    "Supported",
    "Partially supported",
    "Contradicted",
    "Insufficient evidence",
    "Not applicable",
]


class EvidenceFinding(BaseModel):
    description: str
    section: str | None = None
    quote: str = ""
    page_no: int | None = None
    verified: bool = False
    confidence: Literal["high", "medium", "low"] = "medium"
    evidence_status: EvidenceStatus = "Insufficient evidence"
    recommendation: str = ""


class CheckItem(BaseModel):
    id: str
    label: str
    passed: bool | None = None
    evidence: list[str] = Field(default_factory=list)
    advice: str = ""
    weight: int = 1
    section: str | None = None
    # Enriched evidence fields
    page_numbers: list[int] = Field(default_factory=list)
    verified: bool | None = None
    confidence: Literal["high", "medium", "low"] = "medium"
    evidence_status: EvidenceStatus = "Insufficient evidence"
    credit: float | None = None
    findings: list[EvidenceFinding] = Field(default_factory=list)


class DimensionEvaluation(BaseModel):
    key: str
    label: str
    score: int | None = Field(default=None, ge=0, le=100)
    explanation: str = ""
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    evidence: list[EvidenceFinding] = Field(default_factory=list)


class CategoryReport(BaseModel):
    key: str
    label: str
    weight: float
    score: int | None = Field(default=None, ge=0, le=100)
    confidence: Literal["high", "medium", "low"] = "medium"
    rationale: str = ""
    explanation: str = ""
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    unassessed: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    checks: list[CheckItem] = Field(default_factory=list)


class PriorityFix(BaseModel):
    category: str
    check: str
    advice: str
    section: str | None = None
    page_no: int | None = None
    weakness: str = ""
    evidence: str = ""
    why_it_matters: str = ""
    priority: Literal["critical", "high", "medium", "low"] = "medium"
    recommendation_type: Literal["writing", "experimental", "methodological", "literature"] = "writing"
    requires_additional_research: bool = False
    suggested_wording: str = ""


class StructuredUnderstanding(BaseModel):
    title: str = ""
    abstract: str = ""
    keywords: list[str] = Field(default_factory=list)
    research_problem: str = ""
    research_objectives: str = ""
    research_questions: list[str] = Field(default_factory=list)
    dataset_info: str = ""
    experimental_setup: str = ""
    evaluation_metrics: list[str] = Field(default_factory=list)
    results_summary: str = ""
    limitations_summary: str = ""
    future_work: str = ""
    domain_profile: dict = Field(default_factory=dict)
    detected_sections: list[str] = Field(default_factory=list)
    missing_sections: list[str] = Field(default_factory=list)
    section_pages: dict[str, int] = Field(default_factory=dict)


class AnalysisReport(BaseModel):
    overall: int | None = Field(default=None, ge=0, le=100)
    coverage: int = Field(default=0, ge=0, le=100)
    band: Literal["Strong", "Developing", "Needs work"] | None = None
    categories: list[CategoryReport] = Field(default_factory=list)
    evaluation_dimensions: list[DimensionEvaluation] = Field(default_factory=list)
    priority_fixes: list[PriorityFix] = Field(default_factory=list)
    structured_understanding: StructuredUnderstanding = Field(default_factory=StructuredUnderstanding)
    quality_profile: dict = Field(default_factory=dict)
    novelty_assessment: dict = Field(default_factory=dict)
    contradictions: list[dict] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    analysis_version: str = "ai-2.0"
    engine: str = "rules-2.0"
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_status: str = "not_configured"  # used | not_configured | fallback_error | disabled
    llm_note: str = ""
    generated_at: str = ""
    disclaimer: str = (
        "Internal readiness indicator based on manuscript text evidence. It is not a validated "
        "predictor of publication acceptance and not a substitute for expert peer review."
    )


class AnalyzeRequest(BaseModel):
    version: int | None = None
    mode: Literal["auto", "llm", "rules"] = "auto"
    weights: dict[str, float] | None = None


class DimensionDelta(BaseModel):
    key: str
    label: str
    before: int | None = None
    after: int | None = None
    delta: int | None = None


class ReportCompareOut(BaseModel):
    from_report_id: int | None = None
    to_report_id: int | None = None
    from_version: int
    to_version: int
    from_engine: str
    to_engine: str
    overall_before: int | None = None
    overall_after: int | None = None
    overall_delta: int | None = None
    coverage_before: int = 0
    coverage_after: int = 0
    category_deltas: list[DimensionDelta] = Field(default_factory=list)
    newly_passed: list[str] = Field(default_factory=list)
    newly_failed: list[str] = Field(default_factory=list)
    unchanged_failed: list[str] = Field(default_factory=list)
    summary: str = ""


ContributionClass = Literal[
    "Previously established",
    "Replication or validation",
    "Incremental improvement",
    "New application of an existing method",
    "New combination of existing methods",
    "Potential methodological innovation",
    "Potential theoretical innovation",
    "Insufficient evidence",
]


class ResearchUnderstanding(BaseModel):
    research_domain: str = ""
    research_subdomain: str = ""
    research_type: str = "empirical"
    research_problem: str = ""
    research_objectives: str = ""
    research_questions: list[str] = Field(default_factory=list)
    research_hypotheses: list[str] = Field(default_factory=list)
    existing_limitations: list[str] = Field(default_factory=list)
    proposed_methodology: str = ""
    proposed_framework: str = ""
    datasets_or_materials: str = ""
    experimental_design: str = ""
    main_findings: str = ""
    theoretical_contributions: list[str] = Field(default_factory=list)
    practical_contributions: list[str] = Field(default_factory=list)
    author_claimed_novelty: list[str] = Field(default_factory=list)
    supporting_evidence: list[dict] = Field(default_factory=list)
    research_design: str = ""
    author_limitations: list[str] = Field(default_factory=list)
    future_directions: list[str] = Field(default_factory=list)
    applicable_criteria_profile: dict = Field(default_factory=dict)


class ExtractedContribution(BaseModel):
    id: str
    title: str
    description: str
    category: str = "methodological"
    quote: str = ""
    section: str | None = None
    page_no: int | None = None
    verified: bool = False
    claim_origin: Literal["explicit", "inferred"] = "explicit"
    statement_status: Literal["Explicitly stated", "Implicitly described", "Inferred", "Unsupported"] = "Explicitly stated"
    evidence_status: str = "Insufficient evidence"
    supporting_evidence: list[str] = Field(default_factory=list)
    prior_work_relationship: str = "Insufficient evidence"
    confidence: Literal["high", "medium", "low"] = "medium"
    classification: ContributionClass = "Insufficient evidence"
    already_in_literature: list[str] = Field(default_factory=list)
    what_is_new: str = ""
    what_was_modified_or_extended: str = ""
    evidence_gaps: list[str] = Field(default_factory=list)
    closest_papers: list[dict] = Field(default_factory=list)


class NoveltyDimensionEval(BaseModel):
    key: str
    label: str
    applicable: bool = True
    assessment: str = ""
    score: int | None = Field(default=None, ge=0, le=100)
    confidence: Literal["high", "medium", "low"] = "low"
    supporting_evidence: list[str] = Field(default_factory=list)
    closest_publications: list[str] = Field(default_factory=list)
    differences_explanation: str = ""
    suggested_improvements: list[str] = Field(default_factory=list)


class PriorWorkComparison(BaseModel):
    paper_id: str = ""
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    url: str = ""
    objective: str = "Unavailable from retrieved metadata"
    methodology: str = "Unavailable from retrieved metadata"
    main_contribution: str = "Unavailable from retrieved metadata"
    similarities: str = ""
    differences: str = ""
    evidence_source: str = "OpenAlex"
    abstract_available: bool = False
    full_text_available: bool = False
    overall_similarity: float = 0.0
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    confidence: Literal["high", "medium", "low"] = "low"


class NoveltyCoverageMetrics(BaseModel):
    queries_executed: list[str] = Field(default_factory=list)
    n_queries: int = 0
    sources_searched: list[str] = Field(default_factory=list)
    source_status: dict = Field(default_factory=dict)
    candidate_papers_retrieved: int = 0
    duplicates_removed: int = 0
    relevant_papers_selected: int = 0
    papers_with_abstracts: int = 0
    papers_with_full_text: int = 0
    search_date: str = ""
    evidence_coverage: str = "limited"
    confidence: Literal["high", "medium", "low"] = "low"
    disclosure: str = ""


class NoveltyReport(BaseModel):
    paper_id: int
    version_id: int
    version_no: int
    engine: str = "rules-novelty-1.0"
    embedding_engine: str = ""
    overall_assessment: str = "insufficient_evidence"
    overall_label: str = "Insufficient Literature Evidence"
    overall_score: int | None = Field(default=None, ge=0, le=100)
    confidence: Literal["high", "medium", "low"] = "low"
    summary: str = ""
    research_understanding: ResearchUnderstanding = Field(default_factory=ResearchUnderstanding)
    contributions: list[ExtractedContribution] = Field(default_factory=list)
    dimensions: list[NoveltyDimensionEval] = Field(default_factory=list)
    closest_prior_work: list[PriorWorkComparison] = Field(default_factory=list)
    recommendations: list[dict] = Field(default_factory=list)
    suggested_contribution_paragraph: str = ""
    coverage: NoveltyCoverageMetrics = Field(default_factory=NoveltyCoverageMetrics)
    internal_metrics: dict = Field(default_factory=dict)
    analyzed_at: str = ""
    disclaimer: str = (
        "Evidence-based novelty analysis compares verified manuscript excerpts against retrieved scholarly abstracts/metadata. "
        "It does not assert global uniqueness, plagiarism status, or publication acceptance."
    )


class NoveltyAnalyzeRequest(BaseModel):
    version: int | None = None
    refresh: bool = False
