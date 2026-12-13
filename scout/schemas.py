"""Pydantic models (LLM structured output + brief) and the typed LangGraph state."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# --------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------


class HiringRequest(BaseModel):
    """What the user asked for. Only role and location are required."""

    role: str = Field(description="Job role as the user typed it, e.g. 'Data Analyst'")
    location: str = Field(description="Location as the user typed it, e.g. 'Bangalore'")
    seniority: Optional[str] = Field(default=None, description="e.g. junior, mid, senior, lead")
    work_mode: Optional[Literal["remote", "hybrid", "onsite", "any"]] = None
    currency: Optional[str] = Field(default=None, description="ISO code the brief should use, e.g. INR")
    notes: Optional[str] = Field(default=None, description="Any other free-text detail")


# --------------------------------------------------------------------------------------
# LLM structured outputs
# --------------------------------------------------------------------------------------


class ClarityAssessment(BaseModel):
    """Is the request specific enough to search for? If not, what should we ask?"""

    is_clear: bool = Field(description="True only if role family AND search area are unambiguous")
    reasoning: str = Field(description="One sentence on why the request is or is not clear")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 short, targeted questions. Empty when is_clear is true.",
    )
    options: list[list[str]] = Field(
        default_factory=list,
        description="For EACH question, in the same order, 2-5 short suggested answers the user can "
                    "click (realistic job titles or places). Empty when is_clear is true.",
    )
    best_guess_role: str = Field(description="Most likely precise role title, e.g. 'Software Engineer'")
    best_guess_location: str = Field(description="Most likely precise search area, e.g. 'Austin, Texas'")


class SearchPlan(BaseModel):
    """How we will query the jobs API."""

    title_variants: list[str] = Field(
        min_length=1, max_length=5,
        description="1-5 job-title search strings, most specific first",
    )
    location: str = Field(description="Location string for the API 'where' param; '' = whole country")
    country_code: str = Field(description="Adzuna country code: gb, us, in, de, au, ca, sg, ...")
    max_days_old: int = Field(ge=1, le=180, description="Only postings newer than this many days")
    target_postings: int = Field(ge=10, le=1000, description="How many unique postings we aim for")
    seniority_filter: Optional[str] = Field(default=None, description="Seniority to keep in mind, if any")
    rationale: str = Field(description="One sentence explaining the plan")


class PostingExtraction(BaseModel):
    posting_id: str
    relevant: bool = Field(description="Is this posting really for the requested role?")
    skills: list[str] = Field(
        default_factory=list,
        description="Canonical skill names explicitly asked for in the posting (max 15)",
    )
    seniority: Optional[Literal["intern", "junior", "mid", "senior", "lead", "unknown"]] = Field(
        default="unknown", description="Level from the title or years of experience; 'Senior ...' titles are senior")
    text_pay_min: Optional[float] = Field(default=None, description="Pay stated in the text, lower bound")
    text_pay_max: Optional[float] = Field(default=None, description="Pay stated in the text, upper bound")
    text_pay_period: Optional[Literal["hour", "day", "week", "month", "year"]] = None


class BatchExtraction(BaseModel):
    postings: list[PostingExtraction]


class InsightDraft(BaseModel):
    dimension: Literal["demand", "compensation", "skills", "other"]
    finding: str = Field(description="One specific sentence. Use only numbers present in FACTS.")
    evidence_key: str = Field(description="Exactly one key from EVIDENCE_KEYS that backs this finding")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers like counts and salary bands are filled in by code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(min_length=3, max_length=8)
    suggested_job_title: str
    lead_skills: list[str] = Field(min_length=3, max_length=8, description="Skills to lead the JD with")
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line, citing at least one fact")
    assumptions: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------
# Final brief (what we save as JSON and render as Markdown)
# --------------------------------------------------------------------------------------

Confidence = Literal["High", "Medium", "Low"]


class Insight(BaseModel):
    dimension: str
    finding: str
    confidence: Confidence
    supporting_postings: int
    evidence_key: str


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    p25: Optional[float] = None
    median: Optional[float] = None
    p75: Optional[float] = None
    based_on_postings: int = 0
    note: str = ""


class SalaryEstimate(BaseModel):
    """External estimate (JSearch /estimated-salary: Glassdoor-style data), NOT from the postings.
    Only fetched when too few postings disclose pay for a reliable band, and always labelled as such."""
    currency: str
    period: Literal["year"] = "year"
    low: Optional[float] = None
    median: Optional[float] = None
    high: Optional[float] = None
    sources: list[str] = Field(default_factory=list)
    sample_size: Optional[int] = None
    note: str = ""


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: SalaryBand
    lead_skills: list[str]
    skills_note: Optional[str] = None  # set by code when too few postings list skills
    salary_estimate: Optional[SalaryEstimate] = None


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    search_plan: Optional[dict[str, Any]] = None
    fetch_attempts: int = 0
    postings_fetched: int = 0
    postings_after_dedupe: int = 0
    postings_analysed: int = 0
    postings_relevant: int = 0
    analysis_batches: int = 0
    below_target: bool = False
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    security_events: list[str] = Field(default_factory=list)
    jobs_provider: str = ""
    api_requests_used: int = 0
    api_cache_hits: int = 0
    api_requests_this_month: int = 0
    llm_calls: int = 0


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    market_stats: dict[str, Any]
    sample_postings: list[dict[str, Any]]
    run_notes: RunNotes


# --------------------------------------------------------------------------------------
# Graph state
# --------------------------------------------------------------------------------------


class ScoutState(TypedDict, total=False):
    # --- intake ---
    request: HiringRequest                 # the user's request, enriched by clarification
    user_id: str                           # key for long-term preferences in the Store
    review_plan: bool                      # whether to pause for plan approval (2nd HITL)
    # --- clarification (HITL #1) ---
    clarity: ClarityAssessment             # latest LLM judgement of the request
    clarify_rounds: int                    # how many times we have paused to ask
    clarifications: list[QA]               # every question asked + the answer given
    # --- planning (optional HITL #2) ---
    plan: SearchPlan
    # --- fetching (tool-calling loop) ---
    search_messages: list[Any]             # model <-> tool conversation for the current attempt
    tool_rounds: int                       # model->tool round trips in the current attempt
    tool_calls_made: int                   # search_jobs calls executed this run (hard budget)
    api_credits_used: int                  # jobs-API requests spent this run (JOBS_CREDITS_PER_RUN)
    api_cache_hits: int                    # searches answered from the disk cache (free)
    raw_postings: list[dict]               # everything the tool returned, across attempts
    postings: list[dict]                   # deduplicated, title-relevant postings
    fetch_attempts: int                    # 1 + number of broadenings done
    fetch_errors: list[str]                # API errors/rate limits seen (never fatal)
    # --- analysis (fan-out with Send) ---
    batch_results: Annotated[list[dict], operator.add]  # reducer merges parallel batches
    stats: dict                            # deterministic numbers computed from postings
    # --- output ---
    brief: MarketBrief
    brief_markdown: str
    notes: Annotated[list[str], operator.add]  # assumptions/warnings appended by any node
    security_events: Annotated[list[str], operator.add]  # refused tool calls, injection flags, rejected claims


class BatchInput(TypedDict):
    """Payload each parallel analyse_batch worker receives through Send."""

    batch_id: int
    role: str
    postings: list[dict]
