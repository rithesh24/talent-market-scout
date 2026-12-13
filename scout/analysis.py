"""Deterministic analysis: dedupe, relevance, and every number that appears in the brief.

The LLM's job is extraction (skills, relevance, pay written in text) and writing. Counting,
medians and percentages are done here in Python so each number traces back to postings.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable, Optional

from .salary import posting_annual_pay, salary_stats
from .skills import canonical_skill, merge_key

# ---------------------------------------------------------------------------- confidence
# Thresholds (justified in the README): a finding needs >=30 postings behind it to be
# "High" (enough that one or two odd postings can't flip it), 10-29 is "Medium", <10 "Low".
HIGH_MIN = 30
MEDIUM_MIN = 10


def confidence_for(n: int, below_target: bool) -> str:
    level = "High" if n >= HIGH_MIN else "Medium" if n >= MEDIUM_MIN else "Low"
    if below_target and level == "High":
        level = "Medium"  # small overall sample: never call anything "safe to share"
    return level


# ---------------------------------------------------------------------------- dedupe
_WS = re.compile(r"\s+")
_STOP = {"and", "or", "the", "of", "a", "an", "in", "for", "to", "with", "-", "/", "&"}


def _norm(s: str) -> str:
    return _WS.sub(" ", re.sub(r"[^a-z0-9+#]", " ", (s or "").lower())).strip()


def dedupe(postings: Iterable[dict]) -> list[dict]:
    """Drop exact id repeats, then same title+company+location, then same description text."""
    seen_ids, seen_keys, seen_desc = set(), set(), set()
    out = []
    for p in postings:
        if p["id"] in seen_ids:
            continue
        key = (_norm(p["title"]), _norm(p["company"]), _norm(p["location"]))
        desc = hashlib.md5(_norm(p["description"])[:300].encode()).hexdigest() if p.get("description") else None
        if key in seen_keys or (desc and desc in seen_desc):
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        if desc:
            seen_desc.add(desc)
        out.append(p)
    return out


def title_tokens(s: str) -> set[str]:
    return {t for t in _norm(s).split() if t not in _STOP and len(t) > 1}


def title_relevant(title: str, variants: list[str]) -> bool:
    """Cheap pre-filter: the posting title shares the core words of at least one variant."""
    tt = title_tokens(title)
    for v in variants:
        vt = title_tokens(v)
        if vt and len(tt & vt) >= max(1, round(len(vt) * 0.6)):
            return True
    return False


# ---------------------------------------------------------------------------- stats
def _age_days(created: str, now: datetime) -> Optional[float]:
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:  # a date without a timezone: treat as UTC instead of crashing
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now - dt).total_seconds() / 86400)
    except (ValueError, AttributeError):
        return None


def compute_stats(postings: list[dict], extractions: dict[str, dict], target_ccy: str,
                  now: Optional[datetime] = None) -> dict:
    """Merge per-posting LLM extractions with posting fields into the brief's numbers."""
    now = now or datetime.now(timezone.utc)
    analysed = len(postings)
    relevant = [p for p in postings if extractions.get(p["id"], {}).get("relevant", True)]
    n = len(relevant)

    # --- demand & volume
    ages = [a for a in (_age_days(p.get("created", ""), now) for p in relevant) if a is not None]
    employers = Counter(p["company"] for p in relevant if p["company"] and p["company"] != "Unknown")
    top_emp = employers.most_common(8)
    seniority = Counter((extractions.get(p["id"], {}).get("seniority") or "unknown") for p in relevant)
    work_modes = Counter(p.get("contract_time") or "unspecified" for p in relevant)

    # --- skills: once per posting, merged by normalised key
    skill_counts: Counter = Counter()
    display: dict[str, Counter] = {}
    for p in relevant:
        keys_in_posting = {}
        for raw in extractions.get(p["id"], {}).get("skills", []) or []:
            name = canonical_skill(raw)
            if not name:
                continue
            keys_in_posting.setdefault(merge_key(name), name)
        for k, name in keys_in_posting.items():
            skill_counts[k] += 1
            display.setdefault(k, Counter())[name] += 1
    top_skills = [
        {"skill": display[k].most_common(1)[0][0], "postings": c, "share": round(c / n, 3) if n else 0}
        for k, c in skill_counts.most_common(15)
    ]
    with_skills = sum(1 for p in relevant if extractions.get(p["id"], {}).get("skills"))

    # --- compensation
    pays = []
    sources = Counter()
    periods = Counter()
    predicted_only = 0
    for p in relevant:
        pay = posting_annual_pay(p, extractions.get(p["id"]), target_ccy)
        if pay:
            pays.append(pay["annual"])
            sources[pay["source"]] += 1
            periods[pay["period"]] += 1
        elif p.get("salary_is_predicted") and p.get("salary_min"):
            predicted_only += 1
    sal = salary_stats(pays)
    titles = Counter(p["title"] for p in relevant).most_common(6)

    return {
        "postings_analysed": analysed,
        "relevant_postings": n,
        "irrelevant_dropped": analysed - n,
        "recency": {
            "with_date": len(ages),
            "posted_last_7_days": sum(1 for a in ages if a <= 7),
            "posted_last_30_days": sum(1 for a in ages if a <= 30),
            "median_age_days": round(sorted(ages)[len(ages) // 2], 1) if ages else None,
        },
        "unique_employers": len(employers),
        "top_employers": [{"employer": e, "postings": c} for e, c in top_emp],
        "top5_employer_share": round(sum(c for _, c in top_emp[:5]) / n, 3) if n else 0,
        "common_titles": [{"title": t, "postings": c} for t, c in titles],
        "seniority_mix": dict(seniority.most_common()),
        "contract_time": dict(work_modes.most_common()),
        "skills": {"postings_with_skills": with_skills, "top": top_skills},
        "salary": {
            "currency": target_ccy,
            "period": "year",
            "disclosed_postings": len(pays),
            "disclosure_share": round(len(pays) / n, 3) if n else 0,
            "source_counts": dict(sources),
            "period_detected": dict(periods),
            "adzuna_predicted_only_excluded": predicted_only,
            **{k: v for k, v in sal.items() if k != "n"},
            "used_in_band": sal.get("n", 0),
        },
    }


def evidence_table(stats: dict) -> dict[str, int]:
    """Map each allowed evidence_key to the number of postings behind it."""
    n = stats["relevant_postings"]
    table = {
        "volume": n,
        "recency": stats["recency"]["with_date"],
        "employers": n,
        "titles": n,
        "seniority": n,
        "salary": stats["salary"]["used_in_band"],
        "pay_disclosure": n,
        "skills_overall": stats["skills"]["postings_with_skills"],
    }
    for e in stats["top_employers"]:
        table[f"employer:{e['employer']}"] = e["postings"]
    for s in stats["skills"]["top"]:
        table[f"skill:{s['skill']}"] = s["postings"]
    return table


_PCTL_NAME = re.compile(r"\b(?:\d{1,2}(?:st|nd|rd|th)\s+percentile|p(?:10|25|50|75|90)\b|middle\s+50\s*%)",
                        re.IGNORECASE)
_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)")


def unverified_numbers(text: str, stats: dict) -> list[str]:
    """Numbers in an LLM sentence that do not appear anywhere in the stats (hallucination check)."""
    allowed: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            allowed.add(str(int(x)) if float(x).is_integer() else str(x))
            if isinstance(x, float) and 0 < x <= 1:  # shares -> percentages
                allowed.add(str(round(x * 100)))
                allowed.add(str(round(x * 100, 1)))
            if abs(x) >= 1000:  # salaries written as 12k / 12 lakh / 1.2M
                allowed.update({str(round(x / 1000)), str(round(x / 1000, 1)), str(round(x / 100000, 1)),
                                str(round(x / 100000)), str(round(x / 1e6, 1)), str(round(x / 1e6, 2))})
    walk(stats)
    # Percentile NAMES ("25th percentile", "p75", "middle 50%") are labels, not data values. Live: a
    # correct salary insight was rejected for writing "25th percentile".
    text = _PCTL_NAME.sub(" ", text)
    bad = []
    for m in _NUM.findall(text):
        v = m.replace(",", "")
        v = v.rstrip("0").rstrip(".") if "." in v else v
        if v not in allowed and not (v.isdigit() and int(v) in range(0, 11)) and not re.fullmatch(r"20\d\d", v):
            bad.append(m)
    return bad


def number_supported(value: float, text: str) -> bool:
    """Is `value` actually written in `text`? Accepts the common ways pay is written:
    85000 / 85,000 / 85k / 8.5 lakh / 8.5 LPA / 1.2M. Used to reject LLM-invented pay."""
    if value is None or value <= 0:
        return False
    nums = set()
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            nums.add(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    candidates = {value, value / 1_000, value / 100_000, value / 1_000_000, value / 10_000_000}
    return any(abs(n - c) <= max(0.01, c * 0.005) for n in nums for c in candidates)


def _group(n: int, indian: bool) -> str:
    if not indian or n < 100000:
        return f"{n:,}"
    head, tail = str(n)[:-3], str(n)[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head] + parts) + "," + tail


def pretty_numbers(text: str, currency: str = "") -> str:
    """Display-only formatting of numbers the LLM copied from FACTS: 5491200.0 -> 54,91,200 (INR)
    or 5,491,200. Runs AFTER validation, so the hallucination check still sees the raw values."""
    def fmt(m: re.Match) -> str:
        raw = m.group(1)
        trail = raw[len(raw.rstrip(",")):]  # "2026," in a sentence: the comma is punctuation
        raw = raw.rstrip(",")
        return _fmt(raw) + trail

    def _fmt(raw: str) -> str:
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            return raw
        if v < 1000 or not v.is_integer() or re.fullmatch(r"20\d\d", raw):
            return raw if not raw.endswith(".0") else raw[:-2]
        return _group(int(v), currency.upper() == "INR")
    return _NUM.sub(fmt, text)
