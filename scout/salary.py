"""Salary normalisation: everything ends up as an ANNUAL amount in ONE currency.

Sources, in order of preference, per posting:
  1. Adzuna salary_min/salary_max when salary_is_predicted is False (employer-disclosed)
  2. Pay the LLM found written in the description, with the period it stated
Adzuna's *predicted* salaries are never counted as disclosed pay.
"""
from __future__ import annotations

import re
import statistics
from typing import Optional

from .config import FX_PER_USD

PERIOD_MULTIPLIER = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}

_PERIOD_PATTERNS = [
    ("hour", re.compile(r"per\s*hour|/\s*h(ou)?r\b|hourly|an hour|p/h", re.I)),
    ("day", re.compile(r"per\s*day|/\s*day|daily rate|a day\b", re.I)),
    ("week", re.compile(r"per\s*week|/\s*week|weekly", re.I)),
    ("month", re.compile(r"per\s*month|/\s*month|monthly|p\.?\s?m\.?\b|a month", re.I)),
    ("year", re.compile(r"per\s*annum|per\s*year|/\s*year|annual|p\.?\s?a\.?\b|\bLPA\b|a year", re.I)),
]


def period_from_text(text: str) -> Optional[str]:
    for period, pat in _PERIOD_PATTERNS:
        if pat.search(text or ""):
            return period
    return None


def infer_period(amount: float, currency: str) -> str:
    """Guess the pay period from magnitude when nothing says it explicitly."""
    if currency == "INR":
        if amount < 1_000:
            return "hour"
        if amount < 100_000:
            return "month"
        return "year"
    usd = amount / FX_PER_USD.get(currency, 1.0)
    if usd < 150:
        return "hour"
    if usd < 1_000:
        return "day"
    if usd < 12_000:
        return "month"
    return "year"


def convert(amount: float, from_ccy: str, to_ccy: str) -> float:
    if from_ccy == to_ccy:
        return amount
    return amount / FX_PER_USD[from_ccy] * FX_PER_USD[to_ccy]


def posting_annual_pay(p: dict, extraction: Optional[dict], target_ccy: str) -> Optional[dict]:
    """Return {'annual', 'source', 'period'} in target currency, or None if pay not disclosed."""
    ccy = p.get("currency") or target_ccy
    lo, hi, period, source = None, None, None, None

    if not p.get("salary_is_predicted") and (p.get("salary_min") or p.get("salary_max")):
        lo = p.get("salary_min") or p.get("salary_max")
        hi = p.get("salary_max") or p.get("salary_min")
        period = p.get("salary_period") or period_from_text(p.get("description", ""))
        source = "api"
    elif extraction and (extraction.get("text_pay_min") or extraction.get("text_pay_max")):
        lo = extraction.get("text_pay_min") or extraction.get("text_pay_max")
        hi = extraction.get("text_pay_max") or extraction.get("text_pay_min")
        period = extraction.get("text_pay_period")
        source = "text"
    if lo is None:
        return None
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if lo <= 0 or hi <= 0:
        return None
    if hi < lo:
        lo, hi = hi, lo
    mid = (lo + hi) / 2
    period = period or infer_period(mid, ccy)
    annual = mid * PERIOD_MULTIPLIER[period]
    if ccy != target_ccy and ccy in FX_PER_USD and target_ccy in FX_PER_USD:
        annual = convert(annual, ccy, target_ccy)
    return {"annual": annual, "source": source, "period": period, "from_currency": ccy}


def salary_stats(values: list[float], min_n: int = 5) -> dict:
    """Median and middle-50% with a light outlier trim (outside 0.25x-4x the raw median)."""
    if not values:
        return {"n": 0, "dropped_outliers": 0}
    med0 = statistics.median(values)
    kept = [v for v in values if 0.25 * med0 <= v <= 4 * med0]
    out = {"n": len(kept), "dropped_outliers": len(values) - len(kept)}
    if len(kept) >= min_n:
        q1, q2, q3 = statistics.quantiles(kept, n=4, method="inclusive")
        out.update(p25=round(q1, -2), median=round(q2, -2), p75=round(q3, -2),
                   min=round(min(kept), -2), max=round(max(kept), -2))
    elif kept:
        out.update(median=round(statistics.median(kept), -2))
    return out
