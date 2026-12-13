"""Check the JSearch salary-estimate endpoint with ONE real request and show what our parser makes of it.

    python scripts/probe_salary.py "Data Analyst" "Bangalore"

Why: the endpoint's exact field names could not be confirmed from documentation, so the parser in
scout/providers.py is deliberately tolerant. This prints the raw field names (no secrets: the key is
only in a request header, never in the response) so any mismatch is visible. Costs 1 JSearch request.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from scout.config import get_settings  # noqa: E402
from scout.providers import JobsAPIError, _estimate_rows, http_get_json, normalise_salary_estimate  # noqa: E402
from scout.security import install_log_redaction  # noqa: E402

install_log_redaction()


def main() -> int:
    title = sys.argv[1] if len(sys.argv) > 1 else "Data Analyst"
    location = sys.argv[2] if len(sys.argv) > 2 else "Bangalore"
    s = get_settings()
    if not s.rapidapi_key:
        print("RAPIDAPI_KEY is not set in .env")
        return 2
    url = os.getenv("JSEARCH_SALARY_URL", "").strip() or "https://jsearch.p.rapidapi.com/estimated-salary"
    print(f"GET {url}  job_title={title!r} location={location!r}  (1 request)")
    try:
        raw = http_get_json(url, {"job_title": title, "location": location}, tries=1, timeout=30.0,
                            headers={"X-RapidAPI-Key": s.rapidapi_key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"})
    except JobsAPIError as e:
        print(f"Request failed: {e}")
        return 1
    print("\nTop-level keys:", list(raw) if isinstance(raw, dict) else type(raw).__name__)
    rows = _estimate_rows(raw)
    print(f"Rows found: {len(rows)}")
    for r in rows[:3]:
        print("\nRaw row:\n" + json.dumps(r, indent=1, ensure_ascii=False)[:1500])
        print("Parsed  :", normalise_salary_estimate(r, "INR"))
    if not rows:
        print("\nRaw response (first 1500 chars):\n" + json.dumps(raw, indent=1, ensure_ascii=False)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
