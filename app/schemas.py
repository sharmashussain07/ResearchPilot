"""Validated Pydantic schemas for manuscript analysis reports, findings, and comparisons."""
from typing import Literal
from pydantic import BaseModel, Field


class EvidenceFinding(BaseModel):
    description: str
    section: str | None = None
    quote: str = ""
    page_no: int | None = None
    verified: bool = False
    confidence: Literal["high", "medium", "low"] = "medium"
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
