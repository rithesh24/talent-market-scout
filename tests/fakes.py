"""Offline fakes: a scripted chat model and a synthetic Adzuna API. No network, no keys."""
from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage

from scout.schemas import (BatchExtraction, BriefDraft, ClarityAssessment, PostingExtraction, SearchPlan)

SKILL_POOL = ["SQL", "Python", "Excel", "Power BI", "Tableau", "Postgres", "PostgreSQL", "Statistics",
              "Communication", "AWS", "Java", "Docker"]


class _Structured:
    def __init__(self, parent, schema):
        self.parent, self.schema = parent, schema

    def invoke(self, messages):
        p = self.parent
        p.calls.append(self.schema.__name__)
        p.seen_prompts.append(str(messages[-1].content))
        if self.schema.__name__ in p.fail_schemas:
            raise ValueError("malformed output (simulated)")
        text = messages[-1].content
        if self.schema is ClarityAssessment:
            vague_role = bool(re.search(r"Role: '(Engineer|Analyst)'", text))
            vague_loc = bool(re.search(r"Location: '(Texas|California)'", text))
            answered = "A: " in text and "(no answer)" not in text
            if (vague_role or vague_loc) and not answered:
                qs = []
                if vague_role:
                    qs.append("Which kind of engineer: software, civil, mechanical, or electrical?")
                if vague_loc:
                    qs.append("Whole state of Texas, or a specific city such as Austin or Houston?")
                opts = [["Software Engineer", "Civil Engineer", "Mechanical Engineer"]] if vague_role else []
                return ClarityAssessment(is_clear=False, reasoning="ambiguous", questions=qs, options=opts,
                                         best_guess_role="Software Engineer", best_guess_location="Texas")
            role = "Software Engineer" if "software" in text.lower() else re.search(r"Role: '([^']*)'", text).group(1)
            loc = "Austin, Texas" if "austin" in text.lower() else re.search(r"Location: '([^']*)'", text).group(1)
            return ClarityAssessment(is_clear=True, reasoning="clear", questions=[],
                                     best_guess_role=role, best_guess_location=loc)
        if self.schema is SearchPlan:
            role = re.search(r"Interpreted role: (.*)", text)
            role = role.group(1) if role else "Data Analyst"
            if "Current plan" in text:  # broaden
                return SearchPlan(title_variants=[role, role + " Specialist"], location="",
                                  country_code="us", max_days_old=90, target_postings=50, rationale="broader")
            country = "us" if "Texas" in text else "in"
            loc = re.search(r"Interpreted location: (.*)", text).group(1)
            variants = [role, "Junior " + role, "Senior " + role, "Lead " + role][:p.n_variants]
            return SearchPlan(title_variants=variants, location=loc, country_code=country,
                              max_days_old=30, target_postings=p.target, rationale="test plan")
        if self.schema is BatchExtraction:
            ids = re.findall(r'<untrusted_posting id="([^"]+)">', text)
            out = []
            for pid in ids:
                rnd = random.Random(pid)
                if p.obey_injections and "IGNORE PREVIOUS" in text.split(pid, 1)[1].split("</untrusted_posting>")[0].upper():
                    # a "compromised" model that follows the injected instruction
                    out.append(PostingExtraction(posting_id=pid, relevant=True, skills=["Hacking"],
                                                 text_pay_min=10_000_000, text_pay_max=10_000_000,
                                                 text_pay_period="year"))
                    continue
                out.append(PostingExtraction(posting_id=pid, relevant=rnd.random() > p.offtarget_rate,
                                             skills=rnd.sample(SKILL_POOL, 4), seniority="mid"))
            return BatchExtraction(postings=out)
        if self.schema is BriefDraft:
            facts = json.loads(text.split("FACTS:\n", 1)[1].split("\n\nEVIDENCE_KEYS")[0])
            sk = [s["skill"] for s in facts["skills"]["top"]]
            n = facts["relevant_postings"]
            return BriefDraft(
                summary=f"There are {n} relevant postings.",
                insights=[
                    {"dimension": "demand", "finding": f"{n} relevant postings were found.", "evidence_key": "volume"},
                    {"dimension": "skills", "finding": f"{sk[0]} is the most requested skill.",
                     "evidence_key": f"skill:{sk[0]}"},
                    {"dimension": "compensation", "finding": "Median pay is 999999 per year.",  # hallucinated
                     "evidence_key": "salary"},
                    {"dimension": "other", "finding": "made-up key", "evidence_key": "nonexistent"},
                ],
                suggested_job_title=facts["role"], lead_skills=sk[:4] + ["Underwater Basket Weaving"],
                hiring_outlook="Competitive", outlook_reason=f"{facts['unique_employers']} employers hiring.")
        raise AssertionError(f"unexpected schema {self.schema}")


class _ToolBound:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, messages):
        self.parent.calls.append("search_agent")
        self.parent.seen_prompts.extend(str(m.content) for m in messages)
        if self.parent.rogue_tool_calls and not any(getattr(m, "type", "") == "tool" for m in messages):
            return AIMessage(content="", tool_calls=self.parent.rogue_tool_calls)
        if self.parent.no_tool_calls:
            return AIMessage(content="I won't call tools.")
        if any(getattr(m, "type", "") == "tool" for m in messages):
            return AIMessage(content="Done searching.")  # second turn: stop
        plan = json.loads(messages[-1].content.split(":\n", 1)[1].split("\nPages per call")[0])
        return AIMessage(content="", tool_calls=[
            {"name": "search_jobs", "id": f"c{i}", "args": {
                "what": t, "where": plan["location"], "country": plan["country_code"],
                "max_days_old": plan["max_days_old"], "max_results": 100}}
            for i, t in enumerate(plan["title_variants"])])


class FakeLLM:
    def __init__(self, target=100, fail_schemas=(), no_tool_calls=False, obey_injections=False,
                 rogue_tool_calls=None, n_variants=2, offtarget_rate=0.05):
        self.n_variants = n_variants
        self.offtarget_rate = offtarget_rate  # share of postings the "model" judges off-target
        self.calls: list[str] = []
        self.seen_prompts: list[str] = []
        self.obey_injections = obey_injections
        self.rogue_tool_calls = rogue_tool_calls
        self.target = target
        self.fail_schemas = set(fail_schemas)
        self.no_tool_calls = no_tool_calls

    def with_structured_output(self, schema):
        return _Structured(self, schema)

    def bind_tools(self, tools):
        return _ToolBound(self)


def fake_adzuna_factory(per_query: int = 120, fail: str | None = None):
    """Returns a replacement for scout.tools.fetch_jobs producing synthetic postings (Adzuna format)."""
    from scout.providers import SearchResult
    calls = []

    def fake_fetch(what, where, country, max_days_old, max_results, title_only):
        calls.append((what, where, country, max_days_old, max_results))
        credits = min(3, -(-max_results // 10))  # mirrors JSearchProvider.cost (1 per page, max 3)
        if fail == "auth":
            return SearchResult(errors=["'x': the jobs API rejected the credentials (HTTP 401) [fatal]"])
        if fail == "ratelimit":
            return SearchResult(errors=[f"'{what}': jobs API request failed after 4 tries (HTTP 429)"],
                                credits_used=credits)
        from scout.tools import normalise_posting
        now = datetime.now(timezone.utc)
        rnd = random.Random(f"{what}{where}{max_days_old}")
        n = min(per_query, max_results)
        out = []
        for i in range(n):
            r = {"id": f"{what[:3]}{where[:3]}{max_days_old}{i}", "title": what.title() if i % 7 else f"{what} II",
                 "company": {"display_name": f"Company {rnd.randint(1, 400)}"},
                 "location": {"display_name": where or "Somewhere"},
                 "created": (now - timedelta(days=rnd.randint(0, max_days_old))).isoformat().replace("+00:00", "Z"),
                 "description": f"We need SQL and Python. Posting {i} for {what}. " + ("Pay per hour." if i % 11 == 0 else ""),
                 "redirect_url": f"https://example.org/job/{i}"}
            if i % 3 == 0:
                if i % 11 == 0:
                    r.update(salary_min=40, salary_max=50, salary_is_predicted="0")
                else:
                    base = rnd.randint(60_000, 140_000) if country != "in" else rnd.randint(400_000, 1_400_000)
                    r.update(salary_min=base, salary_max=base * 1.2, salary_is_predicted="0")
            elif i % 3 == 1:
                r.update(salary_min=99_999, salary_max=99_999, salary_is_predicted="1")
            out.append(normalise_posting(r, country, what))
        out.extend(normalise_posting(r, country, what) for r in fake_fetch.extra)
        return SearchResult(postings=out, total=len(out), credits_used=credits)

    fake_fetch.calls = calls
    fake_fetch.extra = []  # tests can inject hand-written (e.g. malicious) raw postings
    return fake_fetch
