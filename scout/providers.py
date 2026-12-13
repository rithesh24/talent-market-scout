"""Job-data providers behind one interface, plus the shared HTTP safety machinery.

    search(query: SearchQuery) -> SearchResult      (never raises)

Providers:
  * JSearchProvider (default, free Basic plan on RapidAPI: 200 requests/month, Google for Jobs data,
    full descriptions, structured salary fields when the employer gives them)
  * AdzunaProvider  (recommended by the assessment; free access is now a 25-call trial)

Shared machinery (all provider-independent):
  * fixed endpoints + host allowlist           -> the model can never choose where we connect
  * client-side rate limiter                   -> we slow down before the provider says 429
  * backoff with jitter, max 4 tries/request   -> transient failures; quota errors are NOT retried
  * response validation with Pydantic          -> malformed data is skipped, never trusted
  * disk cache (CACHE_TTL_HOURS)               -> the same search never costs quota twice
  * monthly usage meter (JOBS_MONTHLY_LIMIT)   -> we refuse to exceed the free quota
  * PII redaction at ingestion                 -> emails/phones never reach LLM, state or disk
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import currency_for, get_settings, supported_countries
from .security import redact_pii, redact_secrets

log = logging.getLogger(__name__)

MAX_NETWORK_TRIES = 4  # per HTTP request. Unrelated to the 2 search-broadening retries.
ALLOWED_HOSTS = {"api.adzuna.com", "jsearch.p.rapidapi.com"}


class JobsAPIError(RuntimeError):
    def __init__(self, msg: str, fatal: bool = False):
        super().__init__(msg)
        self.fatal = fatal  # retrying / broadening cannot fix it (bad key, quota used up)


@dataclass(frozen=True)
class SearchQuery:
    what: str
    where: str
    country: str
    max_days_old: int
    max_results: int
    title_only: bool


@dataclass
class SearchResult:
    postings: list[dict] = field(default_factory=list)
    total: int = 0
    errors: list[str] = field(default_factory=list)
    credits_used: int = 0
    from_cache: bool = False
    server_used_this_month: Optional[int] = None  # from the provider's own quota headers, if sent


# =============================================================================== rate limiting
class RateLimiter:
    """Sliding window: at most `max_calls` requests per `period` seconds."""

    def __init__(self, max_calls: int, period: float = 60.0):
        self.max_calls, self.period = max_calls, period
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                while self._calls and now - self._calls[0] >= self.period:
                    self._calls.popleft()
                if len(self._calls) < self.max_calls:
                    self._calls.append(now)
                    return waited
                wait = self.period - (now - self._calls[0]) + 0.05
            log.info("Rate limiter: waiting %.1fs before the next jobs-API request", wait)
            time.sleep(wait)
            waited += wait


_LIMITER: RateLimiter | None = None


def limiter() -> RateLimiter:
    global _LIMITER
    if _LIMITER is None:
        _LIMITER = RateLimiter(get_settings().jobs_max_rpm)
    return _LIMITER


# =============================================================================== usage meter + cache
_usage_lock = threading.Lock()


def _usage_file() -> Path:
    return Path(get_settings().cache_dir) / "usage.json"


def monthly_usage(provider: str) -> int:
    try:
        data = json.loads(_usage_file().read_text())
    except (OSError, ValueError):
        return 0
    return int(data.get(datetime.now(timezone.utc).strftime("%Y-%m"), {}).get(provider, 0))


def _record_usage(provider: str, credits: int, absolute: Optional[int] = None) -> None:
    """Add `credits`, or, when the provider told us its own count (`absolute`), trust that instead."""
    with _usage_lock:
        f = _usage_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            data = {}
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        data.setdefault(month, {})
        data[month][provider] = absolute if absolute is not None else data[month].get(provider, 0) + credits
        f.write_text(json.dumps(data, indent=1))


def _cache_path(provider: str, q: SearchQuery) -> Path:
    key = json.dumps([provider, q.what.lower(), q.where.lower(), q.country, q.max_days_old,
                      q.max_results, q.title_only])
    return Path(get_settings().cache_dir) / f"{provider}-{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


def _cache_get(provider: str, q: SearchQuery) -> Optional[SearchResult]:
    ttl = get_settings().cache_ttl_hours
    p = _cache_path(provider, q)
    if ttl <= 0 or not p.exists():
        return None
    try:
        blob = json.loads(p.read_text())
        if time.time() - blob["ts"] > ttl * 3600:
            return None
        return SearchResult(postings=blob["postings"], total=blob["total"], from_cache=True)
    except (OSError, ValueError, KeyError):
        return None


def _cache_put(provider: str, q: SearchQuery, r: SearchResult) -> None:
    if get_settings().cache_ttl_hours <= 0 or r.errors:
        return  # never cache partial/failed results
    p = _cache_path(provider, q)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"ts": time.time(), "postings": r.postings, "total": r.total}))


# =============================================================================== HTTP
LAST_QUOTA: dict = {}  # RapidAPI's own counters from the last successful call (verifies real billing)


def _note_quota_headers(h) -> None:
    for k in ("x-ratelimit-requests-remaining", "x-ratelimit-requests-limit"):
        v = h.get(k) if h is not None else None
        if v is not None and str(v).isdigit():
            LAST_QUOTA[k] = int(v)
    if LAST_QUOTA:
        log.info("RapidAPI quota: %s of %s requests left this month",
                 LAST_QUOTA.get("x-ratelimit-requests-remaining", "?"),
                 LAST_QUOTA.get("x-ratelimit-requests-limit", "?"))


def http_get_json(url: str, params: dict, headers: Optional[dict] = None,
                  tries: int = MAX_NETWORK_TRIES, timeout: float = 20.0) -> Any:
    """GET with rate limiting, timeout, exponential backoff + jitter. Raises JobsAPIError.

    Error messages never contain the URL, params or headers (they carry credentials)."""
    if urlparse(url).hostname not in ALLOWED_HOSTS:  # endpoint allowlist: defence in depth
        raise JobsAPIError("refusing to call a host that is not an approved jobs API", fatal=True)
    delay = 1.5
    last = ""
    for attempt in range(1, tries + 1):
        limiter().acquire()
        try:
            r = requests.get(url, params=params, headers=headers or {}, timeout=timeout)
            if r.status_code == 200:
                _note_quota_headers(r.headers)
                return r.json()
            body = redact_secrets(r.text[:200])
            if r.status_code in (401, 403):
                raise JobsAPIError(f"the jobs API rejected the credentials (HTTP {r.status_code}). "
                                   f"Check the key, and that you are subscribed to the free plan", fatal=True)
            if r.status_code == 429 and "quota" in body.lower():
                raise JobsAPIError("monthly quota of the jobs API is used up (HTTP 429)", fatal=True)
            if r.status_code == 404:
                # The endpoint itself is missing (e.g. JSearch retired /search for /search-v2).
                # No query change can fix that, so it is fatal: don't waste broadening retries.
                raise JobsAPIError(f"the jobs API endpoint was not found (HTTP 404): {body}. "
                                   f"The provider may have changed its API; check JSEARCH_URL", fatal=True)
            if r.status_code in (400, 422):
                raise JobsAPIError(f"the jobs API rejected the query (HTTP {r.status_code}): {body}")
            last = f"HTTP {r.status_code}"
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                if ra and ra.isdigit():
                    delay = max(delay, min(float(ra), 60.0))
        except requests.Timeout:
            last = "timeout"
        except requests.RequestException as e:
            last = f"network error: {e.__class__.__name__}"  # class name only: str(e) may contain the URL
        except ValueError:
            last = "invalid JSON from API"
        if attempt < tries:
            sleep_for = delay * random.uniform(0.5, 1.5)  # jitter: avoid synchronised retries
            log.warning("Jobs API %s (try %d/%d), retrying in %.1fs", last, attempt, tries, sleep_for)
            time.sleep(sleep_for)
            delay *= 2
    raise JobsAPIError(f"jobs API request failed after {tries} tries ({last})")


def _safe_url(u: str) -> str:
    return u if urlparse(u or "").scheme in ("http", "https") else ""


def _age_ok(created: str, max_days_old: int) -> bool:
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return True  # unknown date: keep, recency stats will show it as undated
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt).days <= max_days_old


# =============================================================================== Adzuna
class _AdzCompany(BaseModel):
    display_name: Optional[str] = None


class _AdzLocation(BaseModel):
    display_name: Optional[str] = None
    area: list[str] = Field(default_factory=list)


class _AdzCategory(BaseModel):
    label: Optional[str] = None


class AdzunaJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str | int
    title: str = ""
    company: _AdzCompany = Field(default_factory=_AdzCompany)
    location: _AdzLocation = Field(default_factory=_AdzLocation)
    created: str = ""
    description: str = ""
    redirect_url: str = ""
    salary_min: Optional[float] = Field(default=None, ge=0)
    salary_max: Optional[float] = Field(default=None, ge=0)
    salary_is_predicted: str | int | None = "0"
    contract_time: Optional[str] = None
    contract_type: Optional[str] = None
    category: _AdzCategory = Field(default_factory=_AdzCategory)


class AdzunaPage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    count: int = Field(default=0, ge=0)
    results: list[dict[str, Any]] = Field(default_factory=list)


def normalise_adzuna(raw: dict, country: str, query: str) -> Optional[dict]:
    try:
        j = AdzunaJob.model_validate(raw)
    except ValidationError:
        return None
    if not j.title.strip():
        return None
    return {
        "id": f"{country}-{j.id}",
        "title": redact_pii(j.title.strip())[:200],
        "company": (j.company.display_name or "Unknown").strip()[:120],
        "location": (j.location.display_name or "")[:120],
        "created": j.created,
        "description": redact_pii(j.description.strip())[:6000],
        "url": _safe_url(j.redirect_url),  # evidence only; never fetched
        "salary_min": j.salary_min,
        "salary_max": j.salary_max,
        "salary_period": None,  # Adzuna gives none; inferred later
        "salary_is_predicted": str(j.salary_is_predicted) == "1",  # Adzuna estimate, NOT disclosed
        "currency": currency_for(country),
        "contract_time": j.contract_time,
        "category": j.category.label,
        "publisher": "Adzuna",
        "country": country,
        "query": query,
    }


class AdzunaProvider:
    name = "adzuna"
    url = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    per_page = 50

    def cost(self, q: SearchQuery) -> int:
        return max(1, math.ceil(q.max_results / self.per_page))

    def search(self, q: SearchQuery) -> SearchResult:
        s = get_settings()
        if not (s.adzuna_app_id and s.adzuna_app_key):
            return SearchResult(errors=["ADZUNA_APP_ID / ADZUNA_APP_KEY are not set"])
        out = SearchResult()
        malformed = 0
        for page in range(1, self.cost(q) + 1):
            params: dict[str, Any] = {"app_id": s.adzuna_app_id, "app_key": s.adzuna_app_key,
                                      "results_per_page": self.per_page, "max_days_old": q.max_days_old,
                                      "sort_by": "date", "content-type": "application/json",
                                      ("title_only" if q.title_only else "what"): q.what}
            if q.where:
                params["where"] = q.where
            try:
                raw = http_get_json(self.url.format(country=q.country, page=page), params)
                out.credits_used += 1
                data = AdzunaPage.model_validate(raw)
            except JobsAPIError as e:
                out.errors.append(f"'{q.what}' page {page}: {e}" + (" [fatal]" if e.fatal else ""))
                break
            except ValidationError:
                out.errors.append(f"'{q.what}' page {page}: response did not match the expected format")
                break
            out.total = data.count or out.total
            for r in data.results:
                p = normalise_adzuna(r, q.country, q.what)
                if p is None:
                    malformed += 1
                else:
                    out.postings.append(p)
            if len(data.results) < self.per_page or len(out.postings) >= out.total:
                break
        if malformed:
            out.errors.append(f"'{q.what}': skipped {malformed} malformed posting(s)")
        return out


# =============================================================================== JSearch
_PERIOD = {"HOUR": "hour", "DAY": "day", "WEEK": "week", "MONTH": "month", "YEAR": "year"}


class JSearchJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    job_id: str
    job_title: str = ""
    employer_name: Optional[str] = None
    job_publisher: Optional[str] = None
    job_employment_type: Optional[str] = None
    job_apply_link: Optional[str] = None
    job_description: Optional[str] = ""
    job_is_remote: Optional[bool] = None
    job_posted_at_datetime_utc: Optional[str] = None
    job_location: Optional[str] = None
    job_city: Optional[str] = None
    job_state: Optional[str] = None
    job_country: Optional[str] = None
    job_min_salary: Optional[float] = Field(default=None, ge=0)
    job_max_salary: Optional[float] = Field(default=None, ge=0)
    job_salary_period: Optional[str] = None
    job_salary_currency: Optional[str] = None
    job_highlights: Optional[dict[str, list[str]]] = None


class _JSearchV2Data(BaseModel):
    model_config = ConfigDict(extra="ignore")
    jobs: list[dict[str, Any]] = Field(default_factory=list)
    cursor: Optional[str] = None


class JSearchPage(BaseModel):
    """/search-v2 returns {"data": {"jobs": [...], "cursor": "..."}}; the retired /search returned
    {"data": [...]}. Both are accepted so a provider change in either direction doesn't break us."""
    model_config = ConfigDict(extra="ignore")
    status: Optional[str] = None
    data: Union[list[dict[str, Any]], _JSearchV2Data] = Field(default_factory=list)

    @property
    def jobs(self) -> list[dict[str, Any]]:
        return self.data if isinstance(self.data, list) else self.data.jobs


def normalise_jsearch(raw: dict, country: str, query: str) -> Optional[dict]:
    try:
        j = JSearchJob.model_validate(raw)
    except ValidationError:
        return None
    if not j.job_title.strip():
        return None
    hl = j.job_highlights or {}
    # Put requirements first: skills live there, and the LLM only sees the first N characters.
    parts = []
    for key in ("Qualifications", "Responsibilities"):
        items = [str(x) for x in (hl.get(key) or [])][:15]
        if items:
            parts.append(f"{key}: " + "; ".join(items))
    parts.append(j.job_description or "")
    loc = j.job_location or ", ".join(x for x in (j.job_city, j.job_state, j.job_country) if x)
    if j.job_is_remote:
        loc = f"{loc} (remote)" if loc else "Remote"
    ccy = (j.job_salary_currency or currency_for(country)).upper()
    return {
        "id": f"{country}-js-{hashlib.sha1(j.job_id.encode()).hexdigest()[:16]}",
        "title": redact_pii(j.job_title.strip())[:200],
        "company": (j.employer_name or "Unknown").strip()[:120],
        "location": loc[:120],
        "created": j.job_posted_at_datetime_utc or "",
        "description": redact_pii("\n".join(parts).strip())[:6000],
        "url": _safe_url(j.job_apply_link or ""),  # evidence only; never fetched
        "salary_min": j.job_min_salary,
        "salary_max": j.job_max_salary,
        "salary_period": _PERIOD.get((j.job_salary_period or "").upper()),
        "salary_is_predicted": False,  # JSearch salaries come from the listing itself
        "currency": ccy if len(ccy) == 3 else currency_for(country),
        "contract_time": j.job_employment_type,
        "category": None,
        "publisher": (j.job_publisher or "")[:60],
        "country": country,
        "query": query,
    }


def _date_bucket(days: int) -> str:
    return "today" if days <= 1 else "3days" if days <= 3 else "week" if days <= 7 else \
           "month" if days <= 31 else "all"


class JSearchProvider:
    name = "jsearch"
    default_url = "https://jsearch.p.rapidapi.com/search-v2"  # /search was retired (404) in late 2026
    per_page = 10  # JSearch returns ~10 results per page

    def pages(self, q: SearchQuery) -> int:
        cap = max(1, min(10, int(os.getenv("JSEARCH_MAX_PAGES", "3") or 3)))  # quota saver
        return max(1, min(cap, math.ceil(q.max_results / self.per_page)))

    def cost(self, q: SearchQuery) -> int:
        """Pre-call ESTIMATE, used only for budgeting. The real cost is measured afterwards from
        RapidAPI's x-ratelimit-requests-remaining header. First live run: calls cost 2-4 requests,
        so we assume 1 request per page (a slight over-estimate is the safe side)."""
        override = os.getenv("JSEARCH_MULTIPAGE_COST", "").strip()
        if override.isdigit() and self.pages(q) > 1:
            return max(1, int(override))
        return self.pages(q)

    def search(self, q: SearchQuery) -> SearchResult:
        s = get_settings()
        if not s.rapidapi_key:
            return SearchResult(errors=["RAPIDAPI_KEY is not set [fatal]"])
        query = f"{q.what} in {q.where}" if q.where else q.what
        url = os.getenv("JSEARCH_URL", "").strip() or self.default_url
        params = {"query": query, "num_pages": self.pages(q), "country": q.country,
                  "date_posted": _date_bucket(q.max_days_old)}
        headers = {"X-RapidAPI-Key": s.rapidapi_key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"}
        out = SearchResult()
        before = LAST_QUOTA.get("x-ratelimit-requests-remaining")
        try:
            raw = http_get_json(url, params, headers=headers, timeout=45.0)  # multi-page calls are slow
            out.credits_used = self.cost(q)
            after = LAST_QUOTA.get("x-ratelimit-requests-remaining")
            limit = LAST_QUOTA.get("x-ratelimit-requests-limit")
            if before is not None and after is not None and 0 <= before - after <= 20:
                out.credits_used = before - after  # measured, not estimated
            if after is not None and limit is not None:
                out.server_used_this_month = max(0, limit - after)
            page = JSearchPage.model_validate(raw)
        except JobsAPIError as e:
            out.errors.append(f"'{q.what}': {e}" + (" [fatal]" if e.fatal else ""))
            return out
        except ValidationError:
            out.errors.append(f"'{q.what}': response did not match the expected format")
            return out
        malformed = too_old = 0
        for r in page.jobs:
            p = normalise_jsearch(r, q.country, q.what)
            if p is None:
                malformed += 1
            elif not _age_ok(p["created"], q.max_days_old):
                too_old += 1
            else:
                out.postings.append(p)
        out.total = len(out.postings)
        if malformed:
            out.errors.append(f"'{q.what}': skipped {malformed} malformed posting(s)")
        if too_old:
            log.info("dropped %d postings older than %d days", too_old, q.max_days_old)
        return out


# =============================================================================== salary estimate
# JSearch GET /estimated-salary (Glassdoor-style estimates for a title + location). Used ONLY when too
# few postings disclose pay, called by code (never a tool the LLM can call), cached, 1 request.
# The exact response field names could not be verified from docs, so parsing is deliberately tolerant
# (base-salary and total-pay names, list or nested data). `scripts/probe_salary.py` shows the raw shape.
_EST_PERIOD = {"HOUR": "hour", "HOURLY": "hour", "DAY": "day", "DAILY": "day", "WEEK": "week",
               "WEEKLY": "week", "MONTH": "month", "MONTHLY": "month", "YEAR": "year", "YEARLY": "year",
               "ANNUAL": "year", "ANNUALLY": "year"}


def _num(d: dict, *names: str) -> Optional[float]:
    for n in names:
        v = d.get(n)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
    return None


def normalise_salary_estimate(raw: dict, default_ccy: str) -> Optional[dict]:
    """One estimate row -> {low, median, high, period, currency, source, sample_size, basis} or None."""
    if not isinstance(raw, dict):
        return None
    base = (_num(raw, "min_base_salary"), _num(raw, "median_base_salary"), _num(raw, "max_base_salary"))
    total = (_num(raw, "min_salary", "minimum_salary"), _num(raw, "median_salary", "average_salary"),
             _num(raw, "max_salary", "maximum_salary"))
    # Prefer BASE pay: posting pay is usually base, so it is the like-for-like comparison.
    use_base = base[1] is not None or (base[0] is not None and base[2] is not None)
    low, med, high = base if use_base else total
    basis = "base pay" if use_base else "total pay"
    if med is None and low and high:
        med = (low + high) / 2
    if med is None:
        return None
    if low and high and low > high:
        low, high = high, low
    period = _EST_PERIOD.get(str(raw.get("salary_period") or raw.get("period") or "YEAR").upper(), "year")
    ccy = str(raw.get("salary_currency") or raw.get("currency") or default_ccy).upper()[:3]
    count = raw.get("salary_count") or raw.get("salaries_count") or raw.get("sample_size")
    return {"low": low, "median": med, "high": high, "period": period,
            "currency": ccy if len(ccy) == 3 else default_ccy,
            "source": str(raw.get("publisher_name") or raw.get("source") or "unknown")[:40],
            "sample_size": int(count) if isinstance(count, (int, float)) and count > 0 else None,
            "basis": basis,
            # confirmed live (Dec 2026): Glassdoor rows carry these two
            "confidence": str(raw.get("confidence") or "")[:20].replace("_", " ").lower() or None,
            "updated": str(raw.get("salaries_updated_at") or "")[:10] or None}


def _estimate_rows(raw: Any) -> list[dict]:
    data = raw.get("data") if isinstance(raw, dict) else raw
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for v in data.values():  # e.g. {"data": {"estimates": [...]}}
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
        return [data]
    return []


def estimate_salary(job_title: str, location: str, country: str) -> SearchResult:
    """External salary estimate. Returns SearchResult with the estimates in .postings. Never raises."""
    s = get_settings()
    if s.jobs_provider != "jsearch":
        return SearchResult(errors=[f"salary estimates are not available for {s.jobs_provider}"])
    if not s.rapidapi_key:
        return SearchResult(errors=["RAPIDAPI_KEY is not set [fatal]"])
    q = SearchQuery(f"salary-estimate:{job_title}", location, country, 0, 1, False)
    cached = _cache_get("jsearch", q)
    if cached:
        return cached
    used = monthly_usage("jsearch")
    if used + 1 > s.jobs_monthly_limit:
        return SearchResult(errors=[f"monthly jsearch quota guard: {used}/{s.jobs_monthly_limit} requests used"])
    url = os.getenv("JSEARCH_SALARY_URL", "").strip() or "https://jsearch.p.rapidapi.com/estimated-salary"
    headers = {"X-RapidAPI-Key": s.rapidapi_key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"}
    out = SearchResult()
    before = LAST_QUOTA.get("x-ratelimit-requests-remaining")
    try:
        raw = http_get_json(url, {"job_title": job_title[:80], "location": location[:80]},
                            headers=headers, tries=2, timeout=30.0)
    except JobsAPIError as e:
        out.errors.append(f"salary estimate: {e}")
        return out
    out.credits_used = 1
    after, limit = LAST_QUOTA.get("x-ratelimit-requests-remaining"), LAST_QUOTA.get("x-ratelimit-requests-limit")
    if before is not None and after is not None and 0 <= before - after <= 20:
        out.credits_used = before - after
    if after is not None and limit is not None:
        out.server_used_this_month = max(0, limit - after)
    rows = [normalise_salary_estimate(r, currency_for(country)) for r in _estimate_rows(raw)]
    out.postings = [r for r in rows if r][:5]
    out.total = len(out.postings)
    if not out.postings:
        out.errors.append("salary estimate: no usable estimate returned for this title and location")
    _record_usage("jsearch", out.credits_used, absolute=out.server_used_this_month)
    _cache_put("jsearch", q, out)
    return out


PROVIDERS = {"jsearch": JSearchProvider(), "adzuna": AdzunaProvider()}


def get_provider(name: Optional[str] = None):
    return PROVIDERS[name or get_settings().jobs_provider]


def search(q: SearchQuery, provider: Optional[str] = None) -> SearchResult:
    """Cache -> monthly-quota check -> provider. Never raises."""
    prov = get_provider(provider)
    if q.country not in supported_countries(prov.name):
        return SearchResult(errors=[f"country '{q.country}' is not supported by {prov.name} [fatal]"])
    cached = _cache_get(prov.name, q)
    if cached:
        return cached
    s = get_settings()
    used = monthly_usage(prov.name)
    if used + prov.cost(q) > s.jobs_monthly_limit:
        return SearchResult(errors=[f"monthly {prov.name} quota guard: {used}/{s.jobs_monthly_limit} "
                                    f"requests used this month [fatal]"])
    res = prov.search(q)
    if res.credits_used or res.server_used_this_month is not None:
        _record_usage(prov.name, res.credits_used, absolute=res.server_used_this_month)
    _cache_put(prov.name, q, res)
    return res
