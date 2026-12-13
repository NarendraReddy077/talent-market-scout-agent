"""Pydantic schemas and LangGraph state definitions for Talent Market Scout."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional
from typing_extensions import TypedDict

from pydantic import BaseModel, Field


ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]
WorkMode = Literal["remote", "hybrid", "on-site", "any"]


class HiringRequest(BaseModel):
    """Normalized hiring request supplied by the user/CSM."""

    role: str = Field(..., min_length=1, description="Requested job role or title.")
    location: str = Field(..., min_length=1, description="Target city, state, country, or remote.")
    seniority: Optional[str] = Field(
        default=None, description="Optional seniority level (e.g., Junior, Mid, Senior, Lead)."
    )
    work_mode: Optional[WorkMode] = Field(
        default=None, description="Optional work arrangement: remote, hybrid, on-site, or any."
    )
    currency: Optional[str] = Field(
        default=None, description="Preferred 3-letter ISO currency code for reporting pay."
    )
    user_id: str = Field(
        default="default-csm",
        description="Identifier for loading/saving user preferences in LangGraph Store.",
    )


class ClarityAssessment(BaseModel):
    """LLM structured assessment of whether a hiring request is clear enough to search."""

    is_clear: bool = Field(
        description=(
            "True if role and location are specific enough to run a focused job search; "
            "False if role or location is genuinely ambiguous (e.g., 'Engineer', 'Texas')."
        )
    )
    ambiguity_reasons: list[str] = Field(
        default_factory=list,
        description="Short reasons explaining any ambiguity found.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )
    inferred_country_code: str = Field(
        default="us",
        description="Best-guess 2-letter Adzuna country code (e.g., 'us', 'in', 'gb', 'ca', 'au').",
    )
    inferred_currency: str = Field(
        default="USD",
        description="Best-guess 3-letter currency code matching the location if not explicitly set.",
    )


class ClarificationNormalization(BaseModel):
    """LLM structured normalization after receiving the user's clarifying answers."""

    refined_role: str = Field(description="Refined job role incorporating user answers.")
    refined_location: str = Field(description="Refined location incorporating user answers.")
    seniority: Optional[str] = Field(default=None)
    work_mode: Optional[WorkMode] = Field(default=None)
    country_code: str = Field(default="us", description="2-letter Adzuna country code.")
    currency: str = Field(default="USD", description="3-letter currency code.")
    answers_were_vague: bool = Field(
        default=False,
        description="True if user gave vague/non-committal answers such as 'any' or 'not sure'.",
    )
    assumptions_made: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made when interpreting vague or partial answers.",
    )


class SearchPlan(BaseModel):
    """Editable search plan approved by the user before fetching postings."""

    primary_role: str = Field(description="Primary job title query.")
    title_variants: list[str] = Field(
        default_factory=list,
        min_length=1,
        max_length=5,
        description="2 to 5 job title variants to cover common employer naming.",
    )
    location: str = Field(description="Location filter string passed to the jobs API.")
    country_code: str = Field(default="us", description="2-letter Adzuna country code.")
    max_days_old: int = Field(default=30, ge=1, le=90, description="Posting recency window in days.")
    target_postings: int = Field(
        default=50, ge=10, le=250, description="Target number of deduplicated postings to gather."
    )
    currency: str = Field(default="USD", description="Target currency for salary normalization.")
    seniority: Optional[str] = Field(default=None)
    work_mode: Optional[WorkMode] = Field(default=None)
    rationale: str = Field(default="", description="Brief explanation of query choices.")


class JobPosting(BaseModel):
    """Canonical job posting representation normalized from the jobs API."""

    posting_id: str
    title: str
    company: str = "Undisclosed"
    location: str = ""
    description: str = ""
    created_at: Optional[str] = None
    days_old: Optional[int] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    salary_currency: Optional[str] = None
    salary_period: Literal["annual", "monthly", "hourly", "unknown"] = "unknown"
    contract_type: Optional[str] = None
    contract_time: Optional[str] = None
    category: Optional[str] = None
    redirect_url: Optional[str] = None
    source_query: str = ""


class ExtractedPostingSignal(BaseModel):
    """Per-posting LLM extraction produced inside a parallel batch worker."""

    posting_id: str
    is_relevant: bool = Field(
        description="Whether this posting genuinely matches the target role and seniority intent."
    )
    relevance_reason: str = Field(default="", description="Short reason if excluded or edge case.")
    canonical_skills: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct technical and domain skills requested in this posting, canonicalized "
            "(e.g., 'PostgreSQL' not 'Postgres', 'JavaScript' not 'JS'). Count each skill at most once."
        ),
    )
    detected_salary_period: Literal["annual", "monthly", "hourly", "none"] = Field(
        default="none",
        description="Detected pay period from structured salary fields or description text.",
    )
    detected_salary_min: Optional[float] = Field(
        default=None, description="Numeric minimum salary in original unit/period if disclosed."
    )
    detected_salary_max: Optional[float] = Field(
        default=None, description="Numeric maximum salary in original unit/period if disclosed."
    )
    detected_currency: Optional[str] = Field(
        default=None, description="3-letter ISO currency code if known/inferred."
    )


class BatchExtractionOutput(BaseModel):
    """Structured LLM output for a single batch of job postings."""

    signals: list[ExtractedPostingSignal] = Field(default_factory=list)
    batch_notes: list[str] = Field(default_factory=list)


class BatchAnalysisResult(BaseModel):
    """State-accumulated result from one parallel `analyse_batch` node."""

    batch_index: int
    total_in_batch: int
    signals: list[ExtractedPostingSignal] = Field(default_factory=list)
    batch_notes: list[str] = Field(default_factory=list)


class EmployerCount(BaseModel):
    employer: str
    posting_count: int


class SkillCount(BaseModel):
    skill: str
    posting_count: int
    share_pct: float


class MergedAnalysis(BaseModel):
    """Deterministic aggregation of all parallel batch analyses."""

    total_fetched: int
    relevant_count: int
    filtered_out_count: int
    recent_7d_count: int
    recent_30d_count: int
    top_employers: list[EmployerCount] = Field(default_factory=list)
    target_currency: str
    pay_disclosed_count: int
    pay_disclosure_share: float = Field(ge=0.0, le=1.0)
    salary_median_annual: Optional[float] = None
    salary_p25_annual: Optional[float] = None
    salary_p75_annual: Optional[float] = None
    salary_min_observed: Optional[float] = None
    salary_max_observed: Optional[float] = None
    salary_notes: list[str] = Field(default_factory=list)
    top_skills: list[SkillCount] = Field(default_factory=list)


class BriefInsight(BaseModel):
    """Single evidence-backed finding in the market brief."""

    dimension: Literal["Demand & Volume", "Compensation", "Skills"]
    finding: str = Field(description="Specific insight grounded in the observed numbers.")
    confidence: ConfidenceLevel
    supporting_postings: int = Field(ge=0)
    confidence_rationale: str = Field(
        default="", description="Brief justification referencing the confidence threshold."
    )


class BriefRecommendations(BaseModel):
    """Actionable hiring recommendations for the CSM's client."""

    suggested_job_title: str
    salary_band: str = Field(
        description="Recommended target pay range in the brief's currency and annual period."
    )
    top_skills: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Top skills the job description should lead with.",
    )
    rationale: str


class HiringOutlook(BaseModel):
    """Single overall hiring difficulty assessment for the brief."""

    rating: HiringOutlookRating
    reason: str = Field(description="One-line justification grounded in demand, pay, and volume.")


class BriefRunNotes(BaseModel):
    """Audit trail and assumptions for transparency."""

    questions_and_answers: list[str] = Field(default_factory=list)
    postings_fetched: int
    postings_analysed: int
    relevant_postings: int
    search_retries_used: int
    assumptions_made: list[str] = Field(default_factory=list)
    confidence_thresholds: str


class BriefDraftOutput(BaseModel):
    """Structured LLM output for the narrative portions of the market brief."""

    summary: str = Field(description="2 to 3 concise sentences summarizing the market.")
    insights: list[BriefInsight] = Field(min_length=3, max_length=6)
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook


class MarketBrief(BaseModel):
    """Complete structured Market Brief deliverable (JSON + Markdown)."""

    role: str
    location: str
    currency: str
    summary: str
    insights: list[BriefInsight]
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook
    run_notes: BriefRunNotes
    metrics: MergedAnalysis

    def to_markdown(self) -> str:
        """Render the structured market brief as clean, client-ready Markdown."""
        lines: list[str] = [
            f"# Talent Market Brief: {self.role} — {self.location}",
            "",
            "## Summary",
            self.summary.strip(),
            "",
            f"## Hiring Outlook: **{self.hiring_outlook.rating}**",
            f"- {self.hiring_outlook.reason.strip()}",
            "",
            "## Key Insights",
        ]
        for ins in self.insights:
            lines.append(
                f"- **[{ins.confidence} Confidence | {ins.supporting_postings} postings] "
                f"{ins.dimension}:** {ins.finding}"
            )
            if ins.confidence_rationale:
                lines.append(f"  - *Basis:* {ins.confidence_rationale}")

        lines.extend(
            [
                "",
                "## Recommendations",
                f"- **Suggested Job Title:** {self.recommendations.suggested_job_title}",
                f"- **Recommended Salary Band:** {self.recommendations.salary_band}",
                f"- **Top Skills to Lead JD With:** {', '.join(self.recommendations.top_skills)}",
                f"- **Rationale:** {self.recommendations.rationale}",
                "",
                "## Market Snapshot (Verified Numbers)",
                f"- **Relevant Postings Analysed:** {self.metrics.relevant_count} "
                f"(out of {self.metrics.total_fetched} deduplicated fetched)",
                f"- **Recency:** {self.metrics.recent_7d_count} posted in last 7 days; "
                f"{self.metrics.recent_30d_count} in last 30 days",
                f"- **Pay Disclosure Rate:** {self.metrics.pay_disclosure_share * 100:.1f}% "
                f"({self.metrics.pay_disclosed_count} postings)",
            ]
        )

        if self.metrics.salary_median_annual is not None:
            lines.append(
                f"- **Annual Salary ({self.currency}):** "
                f"Median {self.metrics.salary_median_annual:,.0f} | "
                f"Middle 50% (IQR): {self.metrics.salary_p25_annual:,.0f} – "
                f"{self.metrics.salary_p75_annual:,.0f}"
            )
        else:
            lines.append(
                f"- **Annual Salary ({self.currency}):** Insufficient disclosed salary data"
            )

        if self.metrics.top_employers:
            top_emp_str = ", ".join(
                f"{e.employer} ({e.posting_count})" for e in self.metrics.top_employers[:5]
            )
            lines.append(f"- **Top Hiring Employers:** {top_emp_str}")

        if self.metrics.top_skills:
            top_sk_str = ", ".join(
                f"{s.skill} ({s.posting_count}/{self.metrics.relevant_count}, {s.share_pct:.0f}%)"
                for s in self.metrics.top_skills[:10]
            )
            lines.append(f"- **Most-Requested Skills:** {top_sk_str}")

        lines.extend(
            [
                "",
                "## Run Notes",
                f"- **Postings Fetched / Analysed / Relevant:** "
                f"{self.run_notes.postings_fetched} / {self.run_notes.postings_analysed} / "
                f"{self.run_notes.relevant_postings}",
                f"- **Broadening Retries Used:** {self.run_notes.search_retries_used}",
                f"- **Confidence Thresholds:** {self.run_notes.confidence_thresholds}",
            ]
        )

        if self.run_notes.questions_and_answers:
            lines.append("- **Clarifications & User Input:**")
            for qa in self.run_notes.questions_and_answers:
                lines.append(f"  - {qa}")
        else:
            lines.append("- **Clarifications:** None needed (request was clear).")

        if self.run_notes.assumptions_made:
            lines.append("- **Assumptions & Limitations:**")
            for a in self.run_notes.assumptions_made:
                lines.append(f"  - {a}")

        return "\n".join(lines) + "\n"


class ScoutGraphState(TypedDict, total=False):
    """Typed LangGraph state schema for the Talent Market Scout Agent.

    Every field is explicitly typed and documented for clear graph inspection and
    deterministic checkpointing across human-in-the-loop interrupts.
    """

    # Intake & user identity
    raw_request: HiringRequest
    user_preferences: dict[str, Any]

    # Step 2: Ambiguity detection & HITL clarification
    clarity: ClarityAssessment
    clarification_questions: list[str]
    clarification_answers: list[str]
    needs_clarification: bool

    # Step 3: Search plan & HITL plan approval + retry loop
    search_plan: SearchPlan
    search_retries: int
    postings: list[JobPosting]
    fetch_errors: list[str]
    enough_postings: bool

    # Step 4: Parallel batch analysis via LangGraph Send + merge reducer
    batch_results: Annotated[list[BatchAnalysisResult], operator.add]
    merged_analysis: MergedAnalysis

    # Step 5: Structured market brief & audit trail
    assumptions: Annotated[list[str], operator.add]
    market_brief: MarketBrief
    brief_markdown: str
