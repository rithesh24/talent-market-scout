import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ADZUNA_APP_ID", "test")
os.environ.setdefault("ADZUNA_APP_KEY", "test")
os.environ.setdefault("RAPIDAPI_KEY", "test-rapidapi")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No real sleeping, a private cache dir per test, and a roomy API budget unless a test sets one."""
    import scout.llm
    import scout.providers
    monkeypatch.setattr(scout.providers.time, "sleep", lambda s: None)
    monkeypatch.setattr(scout.llm, "_SLEEP", lambda s: None)
    monkeypatch.setattr(scout.providers, "_LIMITER", None)
    scout.providers.LAST_QUOTA.clear()  # quota headers seen by one test must not leak into the next
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("JOBS_CREDITS_PER_RUN", os.environ.get("TEST_CREDITS", "50"))
    monkeypatch.setenv("JOBS_PROVIDER", "jsearch")
    monkeypatch.setenv("SALARY_ESTIMATES", "off")  # tests that need it switch it on and fake the API
