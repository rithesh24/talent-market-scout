"""Runtime settings, read from the environment (.env is loaded by the entry points).

Defaults are tuned for FREE tiers: Gemini Flash-Lite (LLM) and JSearch Basic on RapidAPI
(jobs, 200 requests/month).
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- LLM
    llm_model: str
    llm_fallback_model: str
    llm_rpm: float                 # client-side LLM rate limit (requests per minute)
    llm_concurrency: int           # parallel analysis batches
    # --- jobs API
    jobs_provider: str             # "jsearch" (default, free) or "adzuna"
    rapidapi_key: str
    adzuna_app_id: str
    adzuna_app_key: str
    jobs_max_rpm: int              # client-side jobs-API rate limit
    jobs_credits_per_run: int      # API requests (credits) one run may spend
    broaden_reserve: int           # requests held back per possible broadening
    jobs_monthly_limit: int        # provider quota; we refuse to go over it
    cache_ttl_hours: int           # identical searches within this window cost nothing
    cache_dir: str
    # --- agent behaviour
    min_postings: int
    max_broaden_retries: int
    batch_size: int
    max_postings_analysed: int
    chars_per_posting: int         # posting text sent to the LLM per posting
    max_tool_rounds: int
    max_clarify_rounds: int
    max_tool_calls_per_run: int
    max_calls_per_turn: int
    store_path: str
    salary_estimates: bool         # fetch an external salary estimate when disclosed pay is thin


def get_settings() -> Settings:
    provider = os.getenv("JOBS_PROVIDER", "jsearch").strip().lower()
    return Settings(
        llm_model=os.getenv("LLM_MODEL", "google_genai:gemini-flash-lite-latest"),
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", ""),
        llm_rpm=max(1.0, _float("LLM_RPM", 10)),
        llm_concurrency=max(1, min(_int("LLM_CONCURRENCY", 2), 8)),
        jobs_provider=provider if provider in ("jsearch", "adzuna") else "jsearch",
        rapidapi_key=os.getenv("RAPIDAPI_KEY", ""),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
        jobs_max_rpm=max(1, _int("JOBS_MAX_RPM", 20)),
        jobs_credits_per_run=max(1, _int("JOBS_CREDITS_PER_RUN", 16)),
        broaden_reserve=max(0, _int("BROADEN_RESERVE", 3)),
        jobs_monthly_limit=max(1, _int("JOBS_MONTHLY_LIMIT", 200 if provider != "adzuna" else 25)),
        cache_ttl_hours=max(0, _int("CACHE_TTL_HOURS", 72)),
        cache_dir=os.getenv("CACHE_DIR", "data/cache"),
        min_postings=_int("MIN_POSTINGS", 30),
        max_broaden_retries=min(_int("MAX_BROADEN_RETRIES", 2), 2),  # spec caps this at 2
        batch_size=max(5, min(_int("BATCH_SIZE", 15), 60)),
        max_postings_analysed=max(10, _int("MAX_POSTINGS_ANALYSED", 150)),
        chars_per_posting=max(300, min(_int("CHARS_PER_POSTING", 2500), 4000)),
        max_tool_rounds=2,       # model->tools round trips per fetch attempt
        max_clarify_rounds=2,    # ask at most twice, then proceed with stated assumptions
        max_tool_calls_per_run=max(1, _int("MAX_TOOL_CALLS_PER_RUN", 12)),
        max_calls_per_turn=6,    # tool calls honoured from one model turn; extras are refused
        store_path=os.getenv("STORE_PATH", "data/memory.sqlite"),
        salary_estimates=os.getenv("SALARY_ESTIMATES", "on").strip().lower() in ("1", "on", "true", "yes"),
    )


# Country code (ISO 3166 alpha-2, lowercase) -> local currency.
COUNTRY_CURRENCY: dict[str, str] = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "nz": "NZD", "sg": "SGD",
    "ae": "AED", "sa": "SAR", "de": "EUR", "fr": "EUR", "nl": "EUR", "es": "EUR", "it": "EUR",
    "ie": "EUR", "at": "EUR", "be": "EUR", "pt": "EUR", "fi": "EUR", "ch": "CHF", "se": "SEK",
    "no": "NOK", "dk": "DKK", "pl": "PLN", "br": "BRL", "mx": "MXN", "za": "ZAR", "jp": "JPY",
    "my": "MYR", "ph": "PHP", "id": "IDR", "hk": "HKD", "il": "ILS", "ng": "NGN", "ke": "KES",
}

COUNTRY_NAMES: dict[str, str] = {
    "in": "India", "us": "the United States", "gb": "the United Kingdom", "ca": "Canada", "au": "Australia",
    "nz": "New Zealand", "sg": "Singapore", "ae": "the UAE", "sa": "Saudi Arabia", "de": "Germany",
    "fr": "France", "nl": "the Netherlands", "es": "Spain", "it": "Italy", "ie": "Ireland", "at": "Austria",
    "be": "Belgium", "pt": "Portugal", "fi": "Finland", "ch": "Switzerland", "se": "Sweden", "no": "Norway",
    "dk": "Denmark", "pl": "Poland", "br": "Brazil", "mx": "Mexico", "za": "South Africa", "jp": "Japan",
    "my": "Malaysia", "ph": "the Philippines", "id": "Indonesia", "hk": "Hong Kong", "il": "Israel",
    "ng": "Nigeria", "ke": "Kenya",
}

# Countries each provider can search.
PROVIDER_COUNTRIES: dict[str, set[str]] = {
    "adzuna": {"gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "in", "it",
               "mx", "nl", "nz", "pl", "sg", "za"},
    "jsearch": set(COUNTRY_CURRENCY),  # Google for Jobs covers far more; we allow those we can price
}


def supported_countries(provider: str | None = None) -> set[str]:
    return PROVIDER_COUNTRIES[provider or get_settings().jobs_provider]


def currency_for(country: str) -> str:
    return COUNTRY_CURRENCY.get((country or "").lower(), "USD")


# Approximate units of currency per 1 USD. Used ONLY when the user asks for a currency
# different from the one the postings are in; every conversion is written to run notes.
FX_PER_USD: dict[str, float] = {
    "USD": 1.0, "INR": 88.0, "GBP": 0.76, "EUR": 0.87, "AUD": 1.53, "CAD": 1.39,
    "SGD": 1.30, "CHF": 0.80, "NZD": 1.70, "ZAR": 17.5, "BRL": 5.4, "MXN": 18.5,
    "PLN": 3.7, "AED": 3.67, "SAR": 3.75, "SEK": 10.6, "NOK": 10.9, "DKK": 6.5, "JPY": 150.0,
    "MYR": 4.5, "PHP": 57.0, "IDR": 16000.0, "HKD": 7.8, "ILS": 3.7, "NGN": 1500.0, "KES": 129.0,
}
FX_AS_OF = "late 2025 (static table in scout/config.py)"
