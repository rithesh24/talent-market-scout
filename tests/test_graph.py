import os
"""End-to-end graph tests with a fake LLM and a fake jobs API (no network)."""
import pytest
from langgraph.store.memory import InMemoryStore

import scout.tools
from scout import llm
from scout.graph import build_graph
from scout.runner import new_thread_config, resume, start
from scout.schemas import HiringRequest
from tests.fakes import FakeLLM, fake_adzuna_factory


@pytest.fixture
def setup(monkeypatch):
    def _make(per_query=120, fail=None, **llm_kwargs):
        fake = FakeLLM(**llm_kwargs)
        llm.set_model_override(fake)
        fetch = fake_adzuna_factory(per_query, fail)
        monkeypatch.setattr(scout.tools, "fetch_jobs", fetch)
        store = InMemoryStore()
        return build_graph(store=store), fake, fetch, store
    yield _make
    llm.set_model_override(None)


def test_clear_request_goes_straight_through(setup):
    graph, fake, fetch, _ = setup()
    cfg = new_thread_config()
    pending = start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    assert pending is None, "clear request must not pause"
    st = graph.get_state(cfg).values
    b = st["brief"]
    assert b.run_notes.questions_and_answers == []
    assert b.run_notes.fetch_attempts == 1
    assert b.recommendations.salary_band.currency == "INR"
    assert b.recommendations.salary_band.p25 is not None
    # every insight has a confidence + count that came from code, not the LLM
    keys = {i.evidence_key for i in b.insights}
    assert "nonexistent" not in keys
    assert all(i.confidence in ("High", "Medium", "Low") for i in b.insights)
    assert not [i for i in b.insights if "999999" in i.finding], "invented numbers must be rejected"
    assert any("999999" in e for e in b.run_notes.security_events)
    assert "Underwater Basket Weaving" not in b.recommendations.lead_skills
    assert "# Talent Market Brief" in st["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes(setup):
    graph, fake, fetch, _ = setup()
    cfg = new_thread_config()
    pending = start(graph, cfg, HiringRequest(role="Engineer", location="Texas"))
    assert pending["type"] == "clarify"
    assert 1 <= len(pending["questions"]) <= 3
    # every question carries suggested answers aligned by index (model-given or parsed from the text)
    assert len(pending["options"]) == len(pending["questions"])
    assert pending["options"][0] == ["Software Engineer", "Civil Engineer", "Mechanical Engineer"]
    calls_before = list(fake.calls)
    pending = resume(graph, cfg, ["Software engineer", "Austin"])
    assert pending is None
    # resuming must not re-run the LLM calls made before the pause
    assert fake.calls[:len(calls_before)] == calls_before
    assert fake.calls.count("ClarityAssessment") == 2
    b = graph.get_state(cfg).values["brief"]
    assert [qa.answer for qa in b.run_notes.questions_and_answers] == ["Software engineer", "Austin"]
    assert b.location == "Austin, Texas"
    assert fetch.calls[0][2] == "us"


def test_vague_answer_stops_after_two_rounds(setup):
    graph, fake, fetch, _ = setup()
    cfg = new_thread_config()
    pending = start(graph, cfg, HiringRequest(role="Engineer", location="Texas"))
    pending = resume(graph, cfg, "")      # vague / empty
    assert pending and pending["type"] == "clarify"
    pending = resume(graph, cfg, "")      # still vague -> proceed with assumptions
    assert pending is None
    b = graph.get_state(cfg).values["brief"]
    assert any("still ambiguous" in a for a in b.run_notes.assumptions)


def test_too_few_postings_broadens_twice_then_continues(setup):
    graph, fake, fetch, _ = setup(per_query=4)
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Underwater Welder", location="Pune"))
    b = graph.get_state(cfg).values["brief"]
    assert b.run_notes.fetch_attempts == 3            # 1 + 2 retries, never more
    assert b.run_notes.below_target
    assert all(i.confidence != "High" for i in b.insights)
    assert sum("broadened" in a for a in b.run_notes.assumptions) == 2
    if "whole country" in " ".join(b.run_notes.assumptions):   # 2nd broadening dropped the city
        assert b.location.startswith("India (widened from") and "not Pune-only" in b.summary


def test_large_result_set_is_batched_in_parallel(setup, monkeypatch):
    monkeypatch.setenv("MAX_POSTINGS_ANALYSED", "600")
    graph, fake, fetch, _ = setup(per_query=250, target=300, n_variants=3)
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    st = graph.get_state(cfg).values
    assert len(st["postings"]) > 200
    assert st["brief"].run_notes.analysis_batches == -(-len(st["postings"]) // 15)  # BATCH_SIZE default


def test_api_budget_caps_spending_and_broadening(setup, monkeypatch):
    monkeypatch.setenv("JOBS_CREDITS_PER_RUN", "3")
    monkeypatch.setenv("BROADEN_RESERVE", "0")    # whole budget usable by attempt 1
    graph, fake, fetch, _ = setup(per_query=4)
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Underwater Welder", location="Pune"))
    b = graph.get_state(cfg).values["brief"]
    assert b.run_notes.api_requests_used <= 3
    assert b.run_notes.fetch_attempts == 1        # no point broadening with no budget left
    assert b.run_notes.llm_calls > 0


def test_api_auth_error_does_not_crash_or_retry(setup):
    graph, fake, fetch, _ = setup(fail="auth")
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    b = graph.get_state(cfg).values["brief"]
    assert b.run_notes.fetch_attempts == 1            # auth errors are not worth broadening
    assert "No usable postings" in b.summary
    assert "jobs API failed" in b.hiring_outlook.reason    # not misread as a scarce market
    assert b.run_notes.warnings


def test_rate_limit_errors_still_produce_brief(setup):
    graph, fake, fetch, _ = setup(fail="ratelimit")
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    b = graph.get_state(cfg).values["brief"]
    assert b.run_notes.fetch_attempts == 3 and "No usable postings" in b.summary


def test_malformed_llm_output_falls_back(setup):
    graph, fake, fetch, _ = setup(fail_schemas={"BriefDraft", "BatchExtraction"})
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    b = graph.get_state(cfg).values["brief"]
    assert "template" in b.summary
    assert any("failed after retries" in a for a in b.run_notes.assumptions)


def test_model_without_tool_calls_uses_plan(setup):
    graph, fake, fetch, _ = setup(no_tool_calls=True)
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    assert fetch.calls and graph.get_state(cfg).values["brief"].run_notes.postings_relevant > 0


def test_plan_review_edit(setup):
    graph, fake, fetch, _ = setup()
    cfg = new_thread_config()
    pending = start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"), review_plan=True)
    assert pending["type"] == "plan_review"
    pending = resume(graph, cfg, {"action": "edit", "plan": {"location": "Mumbai"}})
    assert pending is None
    assert all(c[1] == "Mumbai" for c in fetch.calls)


def test_currency_preference_is_remembered(setup):
    graph, fake, fetch, store = setup()
    start(graph, new_thread_config(), HiringRequest(role="Data Analyst", location="Bangalore", currency="USD"),
          user_id="rithesh")
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"), user_id="rithesh")
    st = graph.get_state(cfg).values
    assert st["request"].currency == "USD"
    assert st["brief"].recommendations.salary_band.currency == "USD"


def test_currency_preference_is_per_country_and_inferred_currency_is_not_saved(setup):
    """Live-run bug: a Bangalore run (INR inferred) made the next Texas brief come out in INR."""
    graph, fake, fetch, store = setup()
    start(graph, new_thread_config(), HiringRequest(role="Data Analyst", location="Bangalore"), user_id="r")
    item = store.get(("prefs", "r"), "defaults")
    assert "currency_by_country" not in (item.value if item else {}), "inferred INR must not be saved"
    # an explicit INR preference for India must not leak into a US search
    start(graph, new_thread_config(), HiringRequest(role="Data Analyst", location="Bangalore", currency="INR"),
          user_id="r")
    cfg = new_thread_config()
    pending = start(graph, cfg, HiringRequest(role="Engineer", location="Texas"), user_id="r")
    while pending:
        pending = resume(graph, cfg, ["Software engineer", "Texas"] if pending["type"] == "clarify" else "approve")
    assert graph.get_state(cfg).values["brief"].recommendations.salary_band.currency == "USD"


def test_missing_endpoint_stops_the_run_early(monkeypatch):
    """Real incident: JSearch retired /search (HTTP 404). The agent must make ONE request, skip the
    remaining searches and not broaden, instead of 11 identical failing calls."""
    import scout.providers as pv

    class R:
        status_code, headers, text = 404, {}, '{"message":"Endpoint does not exist"}'
    calls = []
    monkeypatch.setattr(pv.requests, "get", lambda *a, **k: calls.append(1) or R())
    monkeypatch.setenv("RAPIDAPI_KEY", "dummy-for-test")  # secret-scan: allow
    llm.set_model_override(FakeLLM())
    try:
        graph = build_graph(store=InMemoryStore())
        cfg = new_thread_config()
        assert start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore")) is None
        st = graph.get_state(cfg).values
    finally:
        llm.set_model_override(None)
    assert len(calls) == 1
    assert st["fetch_attempts"] == 1, "a fatal API error must not trigger broadening"
    assert "HTTP 404" in st["brief_markdown"]


def test_thin_pay_brief_shows_labelled_external_estimate(setup, monkeypatch):
    """End to end: when postings can't support a band, the brief adds a clearly labelled external
    estimate, and the estimate is never shown to the LLM (it can't become 'posting evidence')."""
    import functools
    import scout.analysis
    import scout.providers as pv
    from scout.salary import salary_stats
    from tests.test_units import EST_ROW
    monkeypatch.setenv("SALARY_ESTIMATES", "on")
    monkeypatch.setattr(scout.analysis, "salary_stats", functools.partial(salary_stats, min_n=10**6))
    monkeypatch.setattr(pv, "estimate_salary", lambda *a: pv.SearchResult(
        postings=[pv.normalise_salary_estimate(EST_ROW, "INR")], total=1, credits_used=1))
    graph, fake, fetch, _ = setup()
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    st = graph.get_state(cfg).values
    b = st["brief"]
    assert b.recommendations.salary_band.p25 is None
    assert b.recommendations.salary_estimate.median == 700000
    assert "External salary estimate" in st["brief_markdown"] and "NOT from these postings" in st["brief_markdown"]
    assert "See the external estimate below" in st["brief_markdown"] and "benchmark" in b.summary
    assert not any("700000" in str(m) or "Glassdoor" in str(m) for m in fake.seen_prompts), "estimate leaked to LLM"



def test_budget_is_reserved_so_broadening_can_actually_fetch(setup, monkeypatch):
    """Live finding: attempt 1 spent the entire run budget (10/10), so a broadening could never
    fetch. With a reserve, attempt 1 stops early and both broadenings still make real requests."""
    monkeypatch.setenv("JOBS_CREDITS_PER_RUN", "12")
    monkeypatch.setenv("BROADEN_RESERVE", os.environ.get("TEST_RESERVE", "3"))
    graph, fake, fetch, _ = setup(per_query=4, n_variants=4)   # attempt 1 would happily spend everything
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Underwater Welder", location="Pune"))
    b = graph.get_state(cfg).values["brief"]
    assert b.run_notes.fetch_attempts == 3
    assert b.run_notes.api_requests_used <= 12
    broadened_calls = [c for c in fetch.calls if c[3] == 90]   # the fake's broadened plan uses 90 days
    assert broadened_calls, "broadening must still have budget to fetch"


def test_broadens_when_model_judges_most_postings_off_target(setup):
    """Live bug (Junior Civil Engineer, Pune): 59 postings passed the title filter, the model judged 35
    off-target, the brief used 24 < 30 and never broadened or said so. Decision 2 must use the
    RELEVANT count, and a broadening must analyse only the new postings."""
    graph, fake, fetch, _ = setup(per_query=40, offtarget_rate=0.7)
    cfg = new_thread_config()
    start(graph, cfg, HiringRequest(role="Data Analyst", location="Bangalore"))
    st = graph.get_state(cfg).values
    b = st["brief"]
    assert b.run_notes.fetch_attempts >= 2, "too few RELEVANT postings must trigger a broadening"
    assert b.run_notes.fetch_attempts <= 3, "never more than 2 broadenings"
    ids = [pid for r in st["batch_results"] for pid in r["ids"]]
    assert len(ids) == len(set(ids)), "no posting may be analysed twice"
    if b.run_notes.below_target:
        assert any("Below target" in a for a in b.run_notes.assumptions)
        assert all(i.confidence != "High" for i in b.insights)
