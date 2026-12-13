"""Markdown rendering of a MarketBrief."""
from __future__ import annotations

from .schemas import MarketBrief


def _money(v, ccy: str) -> str:
    if v is None:
        return "n/a"
    if ccy == "INR":
        return f"₹{v / 100000:.1f} L" if v >= 100000 else f"₹{v:,.0f}"
    sym = {"USD": "$", "GBP": "£", "EUR": "€"}.get(ccy, ccy + " ")
    return f"{sym}{v:,.0f}"


def render_markdown(b: MarketBrief) -> str:
    rec, band, rn = b.recommendations, b.recommendations.salary_band, b.run_notes
    st = b.market_stats or {}
    out = [f"# Talent Market Brief: {b.role}, {b.location}", "",
           f"_Generated {b.generated_at} from {rn.postings_relevant} relevant job postings "
           f"({ {'jsearch': 'JSearch / Google for Jobs', 'adzuna': 'Adzuna'}.get(rn.jobs_provider, rn.jobs_provider or 'jobs API') })._", "",
           "## Summary", "", b.summary, "",
           f"## Hiring outlook: **{b.hiring_outlook.rating}**", "", b.hiring_outlook.reason, "",
           "## Insights", "", "| # | Area | Finding | Confidence | Postings |", "|---|---|---|---|---|"]
    for i, ins in enumerate(b.insights, 1):
        out.append(f"| {i} | {ins.dimension} | {ins.finding} | {ins.confidence} | {ins.supporting_postings} |")
    out += ["", "## Recommendations", "",
            f"- **Suggested job title:** {rec.suggested_job_title}",
            f"- **Salary band ({band.currency}, annual):** "
            + (f"{_money(band.p25, band.currency)} – {_money(band.p75, band.currency)} "
               f"(median {_money(band.median, band.currency)})" if band.p25 is not None
               else f"not enough disclosed pay ({band.based_on_postings} postings)"),
            f"  - {band.note}" if band.note else "",
            *([f"- **External salary estimate ({rec.salary_estimate.currency}, annual; NOT from these postings):** "
               + (f"{_money(rec.salary_estimate.low, rec.salary_estimate.currency)} – "
                  f"{_money(rec.salary_estimate.high, rec.salary_estimate.currency)} "
                  if rec.salary_estimate.low is not None and rec.salary_estimate.high is not None else "")
               + f"(median {_money(rec.salary_estimate.median, rec.salary_estimate.currency)})",
               f"  - {rec.salary_estimate.note}"] if rec.salary_estimate else []),
            f"- **Lead the JD with:** {', '.join(rec.lead_skills) or 'n/a'}"]
    if rec.skills_note:
        out.append(f"  - ⚠ {rec.skills_note}")
    out.append("")
    if st:
        sal = st.get("salary", {})
        out += ["## Market numbers", "",
                f"- Relevant postings: **{st.get('relevant_postings')}** "
                f"(of {st.get('postings_analysed')} analysed; {st.get('irrelevant_dropped')} judged off-target)",
                f"- Posted in last 7 / 30 days: {st['recency']['posted_last_7_days']} / "
                f"{st['recency']['posted_last_30_days']} (median age {st['recency']['median_age_days']} days)",
                f"- Distinct employers: {st.get('unique_employers')}; top-5 share "
                f"{round(st.get('top5_employer_share', 0) * 100)}%",
                f"- Pay disclosed in {sal.get('disclosed_postings')} postings "
                f"({round(sal.get('disclosure_share', 0) * 100)}%)"
                + (f"; {sal['adzuna_predicted_only_excluded']} had only an Adzuna-estimated salary (excluded)"
                   if sal.get("adzuna_predicted_only_excluded") else ""),
                "", "**Top employers**", "", "| Employer | Postings |", "|---|---|"]
        out += [f"| {e['employer']} | {e['postings']} |" for e in st.get("top_employers", [])]
        out += ["", "**Most-requested skills** (counted once per posting)", "",
                "| Skill | Postings | Share |", "|---|---|---|"]
        out += [f"| {s['skill']} | {s['postings']} | {round(s['share'] * 100)}% |"
                for s in st.get("skills", {}).get("top", [])[:12]]
        out.append("")
    if b.sample_postings:
        out += ["## Sample postings (evidence)", ""]
        out += [f"- [{p['title']} – {p['company']}]({p['url']}) · {p['location']} · {str(p['created'])[:10]}"
                for p in b.sample_postings]
        out.append("")
    out += ["## Run notes", ""]
    if rn.questions_and_answers:
        out += ["**Questions asked**", ""]
        out += [f"- Q: {qa.question}\n  A: {qa.answer}" for qa in rn.questions_and_answers]
        out.append("")
    else:
        out += ["- No clarifying questions were needed.", ""]
    if rn.search_plan:
        p = rn.search_plan
        out.append(f"- Final search plan: titles {p['title_variants']}, location "
                   f"'{p['location'] or 'whole country'}' ({p['country_code']}), last {p['max_days_old']} days")
    out += [f"- Fetch attempts: {rn.fetch_attempts}; postings fetched {rn.postings_fetched}, "
            f"after dedupe/title filter {rn.postings_after_dedupe}, analysed {rn.postings_analysed} "
            f"in {rn.analysis_batches} batch(es)"]
    if rn.jobs_provider:
        out.append(f"- Usage: {rn.api_requests_used} {rn.jobs_provider} API request(s) this run "
                   f"({rn.api_cache_hits} search(es) served from cache, free); "
                   f"{rn.api_requests_this_month} this month; {rn.llm_calls} LLM call(s)")
    out += [f"- {a}" for a in rn.assumptions]
    out += [f"- ⚠ API: {w}" for w in rn.warnings]
    if rn.security_events:
        out += ["", "**Security & validation events**", ""]
        out += [f"- 🛡 {e}" for e in rn.security_events[:20]]
        if len(rn.security_events) > 20:
            out.append(f"- … and {len(rn.security_events) - 20} more (see brief.json)")
    out += ["", "_Confidence: High = ≥30 postings behind the finding, Medium = 10–29, Low = <10 "
                "(High is capped at Medium when the whole run is below target)._", ""]
    return "\n".join(x for x in out if x is not None)
