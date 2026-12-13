from scout.analysis import compute_stats, confidence_for, dedupe, title_relevant, unverified_numbers
from scout.salary import infer_period, posting_annual_pay, salary_stats
from scout.skills import canonical_skill, merge_key


def test_skill_variants_merge():
    names = ["Postgres", "postgresql", "PostgreSQL database", "Power-BI", "powerbi", "MS Excel", "k8s"]
    keys = {merge_key(canonical_skill(n)) for n in names}
    assert keys == {merge_key("PostgreSQL"), merge_key("Power BI"), merge_key("Excel"), merge_key("Kubernetes")}


def test_skills_counted_once_per_posting():
    p = [{"id": "1", "title": "Data Analyst", "company": "A", "location": "X", "created": "", "description": ""}]
    st = compute_stats(p, {"1": {"relevant": True, "skills": ["Postgres", "PostgreSQL", "SQL"]}}, "INR")
    counts = {s["skill"]: s["postings"] for s in st["skills"]["top"]}
    assert counts["PostgreSQL"] == 1 and counts["SQL"] == 1


def test_salary_periods():
    assert infer_period(25, "USD") == "hour"
    assert infer_period(85_000, "USD") == "year"
    assert infer_period(40_000, "INR") == "month"
    assert infer_period(900_000, "INR") == "year"
    hourly = posting_annual_pay({"salary_min": 40, "salary_max": 50, "salary_is_predicted": False,
                                 "currency": "USD", "description": "$40-50 per hour"}, None, "USD")
    assert hourly["annual"] == 45 * 2080 and hourly["period"] == "hour"
    predicted = posting_annual_pay({"salary_min": 1, "salary_max": 2, "salary_is_predicted": True,
                                    "currency": "USD", "description": ""}, None, "USD")
    assert predicted is None
    from_text = posting_annual_pay({"salary_is_predicted": False, "currency": "INR", "description": ""},
                                   {"text_pay_min": 600000, "text_pay_max": 800000, "text_pay_period": "year"}, "INR")
    assert from_text["annual"] == 700000 and from_text["source"] == "text"


def test_salary_stats_needs_enough_data():
    assert "p25" not in salary_stats([100, 200])
    s = salary_stats([100, 110, 120, 130, 140, 10_000])
    assert s["dropped_outliers"] == 1 and s["n"] == 5 and "p25" in s


def test_confidence_thresholds():
    assert confidence_for(30, False) == "High"
    assert confidence_for(30, True) == "Medium"
    assert confidence_for(12, False) == "Medium"
    assert confidence_for(3, False) == "Low"


def test_dedupe_and_relevance():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Pune", "description": "x"}
    b = {**a, "id": "2"}  # same job reposted under a new id
    assert len(dedupe([a, b])) == 1
    assert title_relevant("Senior Data Analyst - SQL", ["Data Analyst"])
    assert not title_relevant("Delivery Driver", ["Data Analyst"])


def test_unverified_numbers():
    stats = {"relevant_postings": 120, "salary": {"median": 850000.0, "disclosure_share": 0.42}}
    assert unverified_numbers("120 postings, 42% disclose pay, median ₹8.5 L", stats) == []
    assert unverified_numbers("Median pay is 999999", stats) == ["999999"]


def _resp(code, body=None, text=""):
    class R:
        status_code, headers = code, {}
        def json(self):
            return body
    r = R()
    r.text = text
    return r


JSEARCH_JOB = {
    "job_id": "abc123==", "job_title": "Data Analyst", "employer_name": "Acme",
    "job_publisher": "LinkedIn", "job_employment_type": "FULLTIME",
    "job_apply_link": "https://example.org/apply", "job_description": "Contact hr@acme.example. Long text...",
    "job_is_remote": False, "job_posted_at_datetime_utc": "2026-12-10T00:00:00.000Z",
    "job_city": "Bengaluru", "job_state": "Karnataka", "job_country": "IN",
    "job_min_salary": 50000, "job_max_salary": 70000, "job_salary_period": "MONTH",
    "job_highlights": {"Qualifications": ["SQL", "Power BI"], "Responsibilities": ["Build dashboards"]},
}


def test_jsearch_normalisation_and_salary_period():
    from scout.providers import normalise_jsearch
    from scout.salary import posting_annual_pay
    p = normalise_jsearch(JSEARCH_JOB, "in", "data analyst")
    assert p["company"] == "Acme" and p["currency"] == "INR" and p["salary_period"] == "month"
    assert p["description"].startswith("Qualifications: SQL; Power BI")   # skills first
    assert "[email]" in p["description"] and "hr@acme" not in p["description"]
    assert posting_annual_pay(p, None, "INR")["annual"] == 60000 * 12
    assert normalise_jsearch({"job_title": "no id"}, "in", "x") is None


def test_jsearch_request_cache_and_monthly_guard(monkeypatch):
    import scout.providers as pv
    calls = []
    monkeypatch.setattr(pv.requests, "get", lambda url, params, headers, timeout:
                        calls.append((url, params, headers)) or _resp(200, {"status": "OK", "data": [JSEARCH_JOB]}))
    q = pv.SearchQuery("data analyst", "Bangalore", "in", 7, 50, True)
    r1 = pv.search(q)
    assert len(r1.postings) <= 1 and r1.credits_used == 3 and not r1.from_cache   # 1 per page, capped at 3
    url, params, headers = calls[0]
    assert params["query"] == "data analyst in Bangalore" and params["num_pages"] == 3
    assert params["date_posted"] == "week" and params["country"] == "in"
    assert "X-RapidAPI-Key" in headers and "test-rapidapi" not in str(params)  # key in header, not URL
    r2 = pv.search(q)                                   # identical search -> cache, no HTTP, no quota
    assert r2.from_cache and len(calls) == 1
    assert pv.monthly_usage("jsearch") == 3
    monkeypatch.setenv("JOBS_MONTHLY_LIMIT", "4")
    r3 = pv.search(pv.SearchQuery("data engineer", "Pune", "in", 30, 50, True))
    assert "quota guard" in r3.errors[0] and len(calls) == 1


def test_jsearch_v2_endpoint_and_response_shape(monkeypatch):
    """JSearch retired /search (404) for /search-v2, which nests jobs under data.jobs and has no `page`."""
    import scout.providers as pv
    calls = []

    def fake_get(url, params, headers, timeout):
        calls.append((url, params))
        r = _resp(200, {"status": "OK", "data": {"jobs": [JSEARCH_JOB], "cursor": "abc"}})
        r.headers = {"x-ratelimit-requests-remaining": "187", "x-ratelimit-requests-limit": "200"}
        return r
    monkeypatch.setattr(pv.requests, "get", fake_get)
    r = pv.search(pv.SearchQuery("data analyst", "Bangalore", "in", 30, 10, True))
    url, params = calls[0]
    assert url.endswith("/search-v2") and "page" not in params and params["num_pages"] == 1
    assert len(r.postings) <= 1 and not r.errors          # data.jobs parsed
    assert pv.LAST_QUOTA["x-ratelimit-requests-remaining"] == 187
    assert pv.monthly_usage("jsearch") == 13            # synced to RapidAPI's own count (200 - 187)


def test_real_cost_is_measured_from_quota_headers(monkeypatch):
    """First live run: our estimate said 6 requests, RapidAPI's counter showed 10. Measure, don't guess."""
    import scout.providers as pv
    remaining = iter([196, 194, 190])

    def fake_get(url, params, headers, timeout):
        r = _resp(200, {"status": "OK", "data": {"jobs": [JSEARCH_JOB]}})
        r.headers = {"x-ratelimit-requests-remaining": str(next(remaining)), "x-ratelimit-requests-limit": "200"}
        return r
    monkeypatch.setattr(pv.requests, "get", fake_get)
    pv.LAST_QUOTA["x-ratelimit-requests-remaining"] = 200
    costs = [pv.search(pv.SearchQuery(w, "Bangalore", "in", 30, 30, True)).credits_used
             for w in ("data analyst", "mis analyst", "bi analyst")]
    assert costs == [4, 2, 4]
    assert pv.monthly_usage("jsearch") == 10


def test_missing_endpoint_is_fatal_so_agent_does_not_broaden(monkeypatch):
    import scout.providers as pv
    calls = []
    monkeypatch.setattr(pv.requests, "get", lambda *a, **k: calls.append(1) or
                        _resp(404, text='{"message":"Endpoint \'/search\' does not exist"}'))
    r = pv.search(pv.SearchQuery("data analyst", "Bangalore", "in", 30, 10, True))
    assert len(calls) == 1 and "[fatal]" in r.errors[0] and "HTTP 404" in r.errors[0]


def test_quota_exhausted_is_fatal_not_retried(monkeypatch):
    import scout.providers as pv
    calls = []
    monkeypatch.setattr(pv.requests, "get", lambda *a, **k: calls.append(1) or
                        _resp(429, text='{"message":"You have exceeded the MONTHLY quota for Requests"}'))
    r = pv.search(pv.SearchQuery("data analyst", "", "in", 30, 10, True))
    assert len(calls) == 1 and "[fatal]" in r.errors[0]


def test_adzuna_provider_backoff(monkeypatch):
    import scout.providers as pv
    monkeypatch.setenv("JOBS_PROVIDER", "adzuna")
    seq = [_resp(429), _resp(503), _resp(200, {"count": 1, "results": [{"id": 7, "title": "Data Analyst",
           "company": {"display_name": "Acme"}, "salary_min": 500000, "salary_max": 700000,
           "salary_is_predicted": "0", "created": "2026-12-01T00:00:00Z"}]})]
    monkeypatch.setattr(pv.requests, "get", lambda *a, **k: seq.pop(0))
    r = pv.search(pv.SearchQuery("data analyst", "Pune", "in", 30, 50, True))
    assert len(r.postings) == 1 and r.postings[0]["currency"] == "INR" and r.credits_used == 1


def test_provider_gives_up_gracefully(monkeypatch):
    import requests
    import scout.providers as pv
    def boom(*a, **k):
        raise requests.Timeout()
    monkeypatch.setattr(pv.requests, "get", boom)
    r = pv.search(pv.SearchQuery("x analyst", "", "in", 30, 10, True))
    assert r.postings == [] and "timeout" in r.errors[0]
    r = pv.search(pv.SearchQuery("x analyst", "", "zz", 30, 10, True))
    assert "not supported" in r.errors[0]


def test_llm_waits_on_rate_limit_then_succeeds(monkeypatch):
    from scout import llm
    from scout.schemas import SearchPlan
    sleeps = []
    monkeypatch.setattr(llm, "_SLEEP", sleeps.append)
    plan = SearchPlan(title_variants=["x"], location="", country_code="in", max_days_old=30,
                      target_postings=30, rationale="r")

    class Flaky:
        n = 0
        def with_structured_output(self, schema):
            return self
        def invoke(self, msgs):
            Flaky.n += 1
            if Flaky.n < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota per minute")
            return plan
    llm.set_model_override(Flaky())
    try:
        assert llm.call_structured(SearchPlan, []) == plan
        assert len(sleeps) == 2 and 7.5 <= sleeps[0] <= 12.5 and 15 <= sleeps[1] <= 25  # real waits, jittered
    finally:
        llm.set_model_override(None)


def test_llm_waits_out_gemini_503_overload(monkeypatch):
    """Live run: Gemini 503 'high demand' was retried after 1 s x3 and the batch was lost.
    Now: treated as transient, backoff ~10/20/40 s, up to 4 attempts."""
    from scout import llm
    from scout.schemas import SearchPlan
    sleeps = []
    monkeypatch.setattr(llm, "_SLEEP", sleeps.append)
    plan = SearchPlan(title_variants=["x"], location="", country_code="in", max_days_old=30,
                      target_postings=30, rationale="r")

    class Busy:
        n = 0
        def with_structured_output(self, schema):
            return self
        def invoke(self, msgs):
            Busy.n += 1
            if Busy.n < 4:
                raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
            return plan
    llm.set_model_override(Busy())
    try:
        assert llm.call_structured(SearchPlan, []) == plan      # succeeded on the 4th attempt
        assert len(sleeps) == 3 and all(s >= 7.5 for s in sleeps)
    finally:
        llm.set_model_override(None)


def test_missing_keys_names_only(monkeypatch):
    from scout.runner import missing_keys
    monkeypatch.setenv("LLM_MODEL", "google_genai:gemini-flash-lite-latest")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("RAPIDAPI_KEY", raising=False)
    assert missing_keys() == ["GOOGLE_API_KEY or GEMINI_API_KEY", "RAPIDAPI_KEY"]
    monkeypatch.setenv("GOOGLE_API_KEY", "x")  # secret-scan: allow
    monkeypatch.setenv("RAPIDAPI_KEY", "y")    # secret-scan: allow
    assert missing_keys() == []


def test_pretty_numbers_display_only():
    from scout.analysis import pretty_numbers
    assert pretty_numbers("min 5491200.0 INR, median 10762400.0", "INR") == "min 54,91,200 INR, median 1,07,62,400"
    assert pretty_numbers("median 123456.0 USD in 2026, 15 postings, 29%", "USD") == \
        "median 123,456 USD in 2026, 15 postings, 29%"


def test_pay_in_title_counts_as_evidence():
    """Live run: 'Remote Software Engineer ($300/hr)' had its pay only in the title and was wrongly rejected."""
    from scout.analysis import number_supported
    title, desc = "Remote Software Engineer ($300/hr)", "Join our team of engineers."
    assert not number_supported(300, desc)
    assert number_supported(300, f"{title}\n{desc}")


# ------------------------------------------------------------ external salary estimate
EST_ROW = {"location": "Bangalore", "job_title": "Data Analyst", "publisher_name": "Glassdoor",
           "min_salary": 500000, "max_salary": 1400000, "median_salary": 800000,
           "min_base_salary": 450000, "max_base_salary": 1100000, "median_base_salary": 700000,
           "salary_period": "YEAR", "salary_currency": "INR", "salary_count": 812,
           "confidence": "VERY_HIGH", "salaries_updated_at": "2026-11-26T03:12:33.000Z"}  # shape confirmed live


def test_salary_estimate_parsing_is_tolerant():
    from scout.providers import _estimate_rows, normalise_salary_estimate
    e = normalise_salary_estimate(EST_ROW, "INR")
    assert (e["low"], e["median"], e["high"], e["basis"]) == (450000, 700000, 1100000, "base pay")  # base preferred
    total_only = {k: v for k, v in EST_ROW.items() if "base" not in k}
    assert normalise_salary_estimate(total_only, "INR")["median"] == 800000
    monthly = {"median_salary": 60000, "salary_period": "MONTH", "publisher_name": "X"}
    assert normalise_salary_estimate(monthly, "INR")["period"] == "month"
    assert normalise_salary_estimate({"publisher_name": "no numbers"}, "INR") is None
    assert _estimate_rows({"data": [EST_ROW]}) == [EST_ROW]                      # list shape
    assert _estimate_rows({"data": {"estimates": [EST_ROW]}}) == [EST_ROW]       # nested shape
    assert _estimate_rows({"data": EST_ROW}) == [EST_ROW]                        # single object


def test_salary_estimate_request_cache_and_quota(monkeypatch):
    import scout.providers as pv
    monkeypatch.setenv("SALARY_ESTIMATES", "on")
    calls = []

    def fake_get(url, params, headers, timeout):
        calls.append((url, params))
        r = _resp(200, {"status": "OK", "data": [EST_ROW]})
        r.headers = {"x-ratelimit-requests-remaining": "150", "x-ratelimit-requests-limit": "200"}
        return r
    monkeypatch.setattr(pv.requests, "get", fake_get)
    r1 = pv.estimate_salary("Data Analyst", "Bangalore", "in")
    assert calls[0][0].endswith("/estimated-salary")
    assert calls[0][1] == {"job_title": "Data Analyst", "location": "Bangalore"}
    assert r1.postings[0]["source"] == "Glassdoor" and pv.monthly_usage("jsearch") == 50
    r2 = pv.estimate_salary("Data Analyst", "Bangalore", "in")
    assert r2.from_cache and len(calls) == 1                                    # cached: no second request


def test_salary_estimate_used_only_when_postings_lack_pay(monkeypatch):
    import scout.providers as pv
    from scout.nodes import _salary_estimate
    from scout.schemas import ClarityAssessment, SearchPlan
    monkeypatch.setenv("SALARY_ESTIMATES", "on")
    calls = []
    monkeypatch.setattr(pv, "estimate_salary", lambda *a: calls.append(a) or
                        pv.SearchResult(postings=[pv.normalise_salary_estimate(EST_ROW, "INR")], total=1, credits_used=1))
    state = {"plan": SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in",
                                max_days_old=30, target_postings=30, rationale="r"),
             "clarity": ClarityAssessment(is_clear=True, questions=[], reasoning="", best_guess_role="Data Analyst",
                                          best_guess_location="Bangalore")}
    # posting-based band exists -> no external call at all
    est, notes, credits = _salary_estimate(state, {"salary": {"p25": 1, "median": 2, "p75": 3}}, "INR")
    assert est is None and not calls and credits == 0
    # too few postings disclose pay -> estimate, clearly labelled, USD conversion works too
    est, notes, credits = _salary_estimate(state, {"salary": {"disclosed_postings": 3}}, "INR")
    assert est.median == 700000 and est.sources == ["Glassdoor"] and credits == 1
    assert "NOT derived from the postings" in est.note
    assert "812 salaries" in est.note and "very high" in est.note and "2026-11-26" in est.note
    est_usd, _, _ = _salary_estimate(state, {"salary": {}}, "USD")
    assert 7000 < est_usd.median < 9000 and "converted to USD" in est_usd.note



def test_clarify_options_fallback_parsed_from_question():
    from scout.nodes import options_from_text
    assert options_from_text("Which kind of engineer: software, civil, mechanical, or electrical?") == \
        ["software", "civil", "mechanical", "electrical"]
    assert options_from_text("Which city or metro area in Texas?") == []        # no list -> free text


def test_seniority_is_filtered_in_code_not_by_prompt_wording():
    """Live: 'Junior Civil Engineer, Pune' gave 24 relevant postings in one run and 54 in the next,
    depending on whether the model kept 'Junior' in the role name. Now code filters by level."""
    from scout.nodes import _seniority_mismatch, merge_analysis
    from scout.schemas import HiringRequest, SearchPlan
    levels = ["junior", "junior", "mid", "senior", "senior", "lead", "unknown", "intern"]
    postings = [{"id": f"p{i}", "title": "Civil Engineer", "company": f"C{i}", "location": "Pune",
                 "created": "2026-12-01", "description": "AutoCAD", "currency": "INR"} for i in range(len(levels))]
    batch = {"batch_id": 0, "ids": [p["id"] for p in postings], "error": None,
             "extractions": {f"p{i}": {"posting_id": f"p{i}", "relevant": True, "skills": ["AutoCAD"],
                                       "seniority": lv} for i, lv in enumerate(levels)}}
    plan = SearchPlan(title_variants=["Civil Engineer"], location="Pune", country_code="in", max_days_old=30,
                      target_postings=30, rationale="r", seniority_filter="junior")
    for req in (HiringRequest(role="Junior Civil Engineer", location="Pune"),   # level only in the plan
                HiringRequest(role="Civil Engineer", location="Pune", seniority="junior")):  # level from the form
        out = merge_analysis({"postings": postings, "batch_results": [batch], "request": req, "plan": plan})
        assert out["stats"]["relevant_postings"] == 5        # junior x2, mid, unknown, intern; not senior/lead
        assert any("Seniority filter (code): requested junior; excluded 3" in n for n in out["stats"]["_notes"])
    assert not _seniority_mismatch(None, "lead")              # no level requested -> keep everything
    assert _seniority_mismatch("senior", "intern") and not _seniority_mismatch("senior", "lead")


def test_unknown_level_falls_back_to_the_job_title():
    """Model said 'unknown' for 'Senior Civil Engineer': code reads the title, so it is still excluded."""
    from scout.nodes import _posting_level, merge_analysis
    from scout.schemas import HiringRequest, SearchPlan
    assert _posting_level("unknown", "Senior Civil Engineer (Pune)") == "senior"
    assert _posting_level("unknown", "Sr. Site Engineer") == "senior"
    assert _posting_level("unknown", "Fresher Civil Engineer") == "junior"
    assert _posting_level("unknown", "Project Manager - Civil") == "lead"
    assert _posting_level("unknown", "Civil Engineer") is None          # truly unknown -> kept
    assert _posting_level("mid", "Senior Civil Engineer") == "mid"      # the model's label wins
    titles = ["Senior Civil Engineer", "Junior Civil Engineer", "Civil Engineer"]
    postings = [{"id": f"p{i}", "title": t, "company": f"C{i}", "location": "Pune", "created": "2026-12-01",
                 "description": "AutoCAD", "currency": "INR"} for i, t in enumerate(titles)]
    batch = {"batch_id": 0, "ids": [p["id"] for p in postings], "error": None,
             "extractions": {p["id"]: {"posting_id": p["id"], "relevant": True, "skills": [],
                                       "seniority": "unknown"} for p in postings}}
    plan = SearchPlan(title_variants=["Civil Engineer"], location="Pune", country_code="in", max_days_old=30,
                      target_postings=30, rationale="r")
    out = merge_analysis({"postings": postings, "batch_results": [batch], "plan": plan,
                          "request": HiringRequest(role="Civil Engineer", location="Pune", seniority="junior")})
    assert out["stats"]["relevant_postings"] == 2


def test_sample_postings_and_lead_skills_only_use_counted_postings():
    """Live: 'Senior Civil Engineer' postings were excluded from the numbers but still shown as sample
    evidence, and 'Construction' (1 of 66 postings) was recommended as a lead skill."""
    from scout.nodes import posting_verdict, _relevant_postings
    state = {"postings": [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}],
             "batch_results": [{"batch_id": 0, "ids": ["a", "b", "c"], "extractions": {}, "error": None}],
             "stats": {"_extractions": {"a": {"relevant": True},
                                        "b": {"relevant": False, "excluded": "seniority senior vs requested junior"},
                                        "c": {"relevant": False}}}}
    assert posting_verdict(state, "a") == "counted"
    assert posting_verdict(state, "b").startswith("excluded: seniority senior")
    assert posting_verdict(state, "c") == "off-target (model)"
    assert posting_verdict(state, "d") == "not analysed"
    assert [p["id"] for p in _relevant_postings(state)] == ["a"]


def test_percentile_names_are_not_treated_as_data():
    """Live: a correct insight was rejected for '25th percentile ... 75th percentile'."""
    stats = {"salary": {"median": 228000, "p25": 162000, "p75": 258000}, "n": 21}
    ok = "Median pay is 228000 INR, with the 25th percentile at 162000 and the 75th percentile at 258000."
    assert unverified_numbers(ok, stats) == []
    assert unverified_numbers("The p25 is 162000 and the middle 50% sits below 258000.", stats) == []
    # the label is ignored, but a wrong VALUE next to it is still caught
    assert unverified_numbers("The 25th percentile is 170000.", stats) == ["170000"]
    assert unverified_numbers("Pay rose 37% this year.", stats) == ["37"]


def test_brief_says_when_location_was_widened_to_whole_country():
    """Live: 'Junior Electrician, Nagpur' broadened to all of India but the heading still said Nagpur."""
    from scout.nodes import _location_scope
    from scout.schemas import ClarityAssessment, SearchPlan
    clarity = ClarityAssessment(is_clear=True, reasoning="r", questions=[], best_guess_role="Electrician",
                                best_guess_location="Nagpur, India")
    postings = [{"id": "a", "location": "Nagpur, Maharashtra"}, {"id": "b", "location": "Pune, Maharashtra"}]
    base = {"clarity": clarity, "postings": postings,
            "batch_results": [{"batch_id": 0, "ids": ["a", "b"], "extractions": {}, "error": None}],
            "stats": {"_extractions": {}}}
    wide = SearchPlan(title_variants=["Electrician"], location="", country_code="in", max_days_old=120,
                      target_postings=30, rationale="r")
    label, note = _location_scope({**base, "plan": wide})
    assert label == "India (widened from Nagpur, India)"
    assert "not Nagpur-only" in note and "1 of 2 counted postings are in Nagpur" in note
    local = wide.model_copy(update={"location": "Nagpur"})
    assert _location_scope({**base, "plan": local}) == ("Nagpur, India", None)   # not widened: unchanged
    asked_country = clarity.model_copy(update={"best_guess_location": "India"})
    assert _location_scope({**base, "plan": wide, "clarity": asked_country}) == ("India", None)


def test_thin_skills_data_is_flagged():
    """Live: 4 of 30 electrician postings listed skills; 'Communication' (3 postings) was recommended."""
    from scout.nodes import _skills_note
    thin = {"relevant_postings": 30, "skills": {"postings_with_skills": 4, "top": [{"skill": "Communication",
                                                                                     "postings": 3}]}}
    assert "only 4 of 30 postings list any skills" in _skills_note(thin)
    rich = {"relevant_postings": 60, "skills": {"postings_with_skills": 50, "top": [{"skill": "SQL",
                                                                                      "postings": 40}]}}
    assert _skills_note(rich) is None
