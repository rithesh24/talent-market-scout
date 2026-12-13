"""The ONE tool the model can call: a read-only job search.

Least privilege: the model only *requests* a search (what / where / country / recency / how many).
The application decides the provider, endpoint, credentials, page size, budget and caching
(see providers.py). Arguments are validated by SearchJobsArgs before anything runs.

The tool returns (content, artifact):
  * content  - a short text summary the model reads (counts, a few titles, errors)
  * artifact - postings + credits used, which go into graph state, never into the prompt
"""
from __future__ import annotations

import re
from collections import Counter

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import providers
from .config import get_settings, supported_countries
from .providers import SearchQuery, SearchResult, normalise_adzuna
from .security import fence_untrusted

normalise_posting = normalise_adzuna  # used by the red-team fixtures (Adzuna-format raw postings)

_SAFE_TEXT = re.compile(r"^[\w\s\-+#./&(),']*$")  # letters/digits in any script + title punctuation


class SearchJobsArgs(BaseModel):
    """Validated tool arguments. Anything outside these bounds is refused, not silently clamped."""

    model_config = ConfigDict(extra="forbid")  # unknown args (e.g. 'url', 'api_key') are refused

    what: str = Field(min_length=2, max_length=80,
                      description='Job title or keywords, e.g. "data analyst". One title variant per call.')
    where: str = Field(default="", max_length=80,
                       description='City/region, e.g. "Bangalore" or "Texas". Empty = whole country.')
    country: str = Field(default="in", description="ISO 3166 two-letter country code, lowercase, e.g. in, us, gb.")
    max_days_old: int = Field(default=30, ge=1, le=180, description="Only postings newer than this many days.")
    max_results: int = Field(default=50, ge=10, le=100,
                             description="How many postings to fetch for this query (10-100). Costs API quota.")
    title_only: bool = Field(default=True, description="Match job titles only (precise) vs. full text (broad).")

    @field_validator("what", "where")
    @classmethod
    def _safe_text(cls, v: str) -> str:
        v = " ".join(v.split())
        if not _SAFE_TEXT.match(v):
            raise ValueError("only letters, digits, spaces and - + # . / & ( ) , ' are allowed")
        return v

    @field_validator("country")
    @classmethod
    def _country(cls, v: str) -> str:
        v = v.lower().strip()
        allowed = supported_countries()
        if v not in allowed:
            raise ValueError(f"country must be one of {sorted(allowed)}")
        return v


def estimated_cost(args: SearchJobsArgs) -> int:
    """API requests (quota credits) this call would spend if not cached."""
    q = SearchQuery(**args.model_dump())
    if providers._cache_get(get_settings().jobs_provider, q):
        return 0
    return providers.get_provider().cost(q)


def fetch_jobs(what: str, where: str, country: str, max_days_old: int, max_results: int,
               title_only: bool) -> SearchResult:
    """Single entry point to the configured provider (tests replace this with a fake)."""
    return providers.search(SearchQuery(what, where, country, max_days_old, max_results, title_only))


@tool(args_schema=SearchJobsArgs, response_format="content_and_artifact")
def search_jobs(what: str, where: str = "", country: str = "in", max_days_old: int = 30,
                max_results: int = 50, title_only: bool = True) -> tuple[str, dict]:
    """Search live job postings (read-only). Returns a summary; the postings are kept by the app."""
    res = fetch_jobs(what, where, country, max_days_old, max_results, title_only)
    top_titles = Counter(p["title"] for p in res.postings).most_common(5)
    lines = [
        f"query what='{what}' where='{where or '(whole country)'}' country={country} "
        f"max_days_old={max_days_old} max_results={max_results}",
        f"returned {len(res.postings)} postings" + (" (from cache, no quota used)" if res.from_cache
                                                     else f" (used {res.credits_used} API request(s))"),
    ]
    if top_titles:
        # titles are external text: sanitised and short, so they can't smuggle instructions
        lines.append("most common titles: " + "; ".join(f"{fence_untrusted(t, 60)!r} x{n}" for t, n in top_titles))
    if res.errors:
        lines.append("ERRORS: " + " | ".join(res.errors))
    return "\n".join(lines), {"postings": res.postings, "credits": res.credits_used,
                              "from_cache": res.from_cache, "errors": res.errors}
