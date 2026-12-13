"""Graph nodes. Each node takes the state and returns a partial update.

Interrupts live in their own small nodes (clarify, review_plan) because LangGraph re-runs
a node from the top when it resumes: keeping LLM calls out of those nodes means resuming
never repeats a paid call.
"""
from __future__ import annotations

import json
import logging
import re
import statistics
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt

from . import prompts, providers
from .analysis import (pretty_numbers, compute_stats, confidence_for, dedupe, evidence_table, number_supported,
                       title_relevant, unverified_numbers)
from .config import COUNTRY_NAMES, FX_AS_OF, FX_PER_USD, currency_for, get_settings, supported_countries
from .llm import StructuredOutputError, call_structured, count_llm_call, get_model, llm_calls_for_current_thread
from .providers import monthly_usage
from .memory import load_prefs, save_prefs
from .render import render_markdown
from .salary import PERIOD_MULTIPLIER, convert
from .schemas import (QA, SalaryEstimate, BatchExtraction, BatchInput, BriefDraft, ClarityAssessment, HiringOutlook,
                      HiringRequest, Insight, MarketBrief, Recommendations, RunNotes, SalaryBand,
                      ScoutState, SearchPlan)
from .security import fence_untrusted, injection_signals
from .tools import SearchJobsArgs, estimated_cost, search_jobs
from pydantic import ValidationError

log = logging.getLogger(__name__)


# =============================================================================== intake
def intake(state: ScoutState) -> dict:
    req: HiringRequest = state["request"]
    notes = []
    # The currency preference is applied in plan_search, once we know which country the search is in.
    return {
        "request": req,
        "clarify_rounds": 0,
        "clarifications": [],
        "fetch_attempts": 0,
        "fetch_errors": [],
        "raw_postings": [],
        "tool_calls_made": 0,
        "api_credits_used": 0,
        "api_cache_hits": 0,
        "notes": notes,
    }


# =============================================================================== clarify
def _request_text(state: ScoutState) -> str:
    r: HiringRequest = state["request"]
    parts = [f"Role: {r.role!r}", f"Location: {r.location!r}"]
    for k in ("seniority", "work_mode", "currency", "notes"):
        if getattr(r, k):
            parts.append(f"{k}: {getattr(r, k)}")
    hist = state.get("clarifications") or []
    if hist:
        parts.append("Clarification history:")
        parts += [f"  Q: {qa.question}\n  A: {qa.answer}" for qa in hist]
    return "\n".join(parts)


def assess_request(state: ScoutState) -> dict:
    r: HiringRequest = state["request"]
    # Deterministic guard: nothing to search for -> always ask.
    if not r.role.strip() or not r.location.strip():
        missing = [n for n, v in (("role", r.role), ("location", r.location)) if not v.strip()]
        qs = []
        if "role" in missing:
            qs.append("Which role are you hiring for (job title)?")
        if "location" in missing:
            qs.append("Which city or region should I search (and which country)?")
        return {"clarity": ClarityAssessment(
            is_clear=False, reasoning=f"Missing {', '.join(missing)}.", questions=qs,
            best_guess_role=r.role or "unknown", best_guess_location=r.location or "")}
    try:
        clarity = call_structured(ClarityAssessment, [
            SystemMessage(prompts.CLARITY_SYSTEM), HumanMessage(_request_text(state))])
    except StructuredOutputError as e:
        return {"clarity": ClarityAssessment(
            is_clear=True, reasoning="clarity check failed", questions=[],
            best_guess_role=r.role, best_guess_location=r.location),
            "notes": [f"Could not run the clarity check ({e}); proceeded with the request as typed."]}
    if not clarity.is_clear and not clarity.questions:
        clarity.questions = ["Could you say a bit more about the role and the exact location?"]
    return {"clarity": clarity}


def route_after_assess(state: ScoutState) -> str:
    if state["clarity"].is_clear:
        return "plan_search"
    if state.get("clarify_rounds", 0) >= get_settings().max_clarify_rounds:
        return "plan_search"  # stop asking; plan_search records the assumption
    return "clarify"


def _parse_answers(questions: list[str], resume: Any) -> list[QA]:
    """Accept {question: answer}, [answers], or one string (applied to all questions)."""
    if isinstance(resume, dict):
        answers = [str(resume.get(q, resume.get(str(i), ""))) for i, q in enumerate(questions)]
    elif isinstance(resume, (list, tuple)):
        answers = [str(a) for a in resume] + [""] * (len(questions) - len(resume))
    else:
        answers = [str(resume or "")] * len(questions) if len(questions) == 1 else \
                  [str(resume or "")] + ["(see previous answer)"] * (len(questions) - 1)
    return [QA(question=q, answer=(a.strip() or "(no answer)")) for q, a in zip(questions, answers)]


def options_from_text(question: str) -> list[str]:
    """Fallback when the model gave no options: 'Which kind: a, b, or c?' -> ['a', 'b', 'c']."""
    m = re.search(r":\s*(.+?)\??\s*$", question)
    if not m:
        return []
    parts = [x.strip(" .?").strip() for x in re.split(r",\s*(?:or\s+)?|\s+or\s+", m.group(1))]
    parts = [x for x in parts if 0 < len(x) <= 40]
    return parts[:5] if len(parts) >= 2 else []


def clarify(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP #1. Pauses the graph; resumes with Command(resume=answers).
    Each question carries suggested answers (clickable in the UI); the user can still type their own."""
    c = state["clarity"]
    questions = c.questions[:3]
    options = []
    for i, q in enumerate(questions):
        given = [o.strip()[:60] for o in (c.options[i] if i < len(c.options) else []) if o and o.strip()]
        options.append(list(dict.fromkeys(given))[:5] or options_from_text(q))
    resume = interrupt({
        "type": "clarify",
        "questions": questions,
        "options": options,
        "reason": c.reasoning,
    })
    qas = _parse_answers(questions, resume)
    return {
        "clarifications": (state.get("clarifications") or []) + qas,
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }


# =============================================================================== plan
def _fallback_plan(role: str, location: str, country: str) -> SearchPlan:
    return SearchPlan(title_variants=[role], location=location, country_code=country,
                      max_days_old=30, target_postings=100, rationale="Fallback plan (LLM unavailable).")


def plan_search(state: ScoutState) -> dict:
    s = get_settings()
    r: HiringRequest = state["request"]
    c: ClarityAssessment = state["clarity"]
    notes = []
    if not c.is_clear:
        notes.append(f"Request still ambiguous after {state.get('clarify_rounds', 0)} round(s) of questions; "
                     f"assumed role '{c.best_guess_role}' in '{c.best_guess_location}'.")
    elif state.get("clarifications"):
        notes.append(f"Interpreted request as '{c.best_guess_role}' in '{c.best_guess_location}' "
                     f"after clarification.")
    prefs = load_prefs(state.get("user_id", "default"))
    msg = (f"{_request_text(state)}\n\nInterpreted role: {c.best_guess_role}\n"
           f"Interpreted location: {c.best_guess_location}\n"
           f"User's usual country (may be irrelevant): {prefs.get('country', 'unknown')}")
    try:
        plan = call_structured(SearchPlan, [SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(msg)])
    except StructuredOutputError as e:
        plan = _fallback_plan(c.best_guess_role, c.best_guess_location, prefs.get("country", "us"))
        notes.append(f"Search planning failed ({e}); used the role and location as typed.")
    plan.country_code = plan.country_code.lower().strip()
    if plan.country_code not in supported_countries():
        notes.append(f"Country '{plan.country_code}' is not supported by the {s.jobs_provider} jobs API; "
                     f"results will be empty.")
    plan.target_postings = max(plan.target_postings, s.min_postings)

    # Currency for the brief: request > saved preference FOR THIS COUNTRY > currency of the postings' country.
    # Preferences are per country (live-run bug: an INR preference from a Bangalore run turned a Texas
    # brief into INR). Only a currency the user explicitly asked for is remembered, never an inferred one.
    saved = (prefs.get("currency_by_country") or {}).get(plan.country_code)
    if r.currency:
        save_prefs(state.get("user_id", "default"),
                   {"currency_by_country": {**(prefs.get("currency_by_country") or {}),
                                            plan.country_code: r.currency}})
    elif saved:
        r = r.model_copy(update={"currency": saved})
        notes.append(f"Currency {saved} taken from your saved preference for {plan.country_code.upper()} searches.")
    else:
        ccy = currency_for(plan.country_code)
        r = r.model_copy(update={"currency": ccy})
        notes.append(f"No currency given; using {ccy}, the currency of the job postings.")
    return {"plan": plan, "request": r, "fetch_attempts": 1, "search_messages": [], "tool_rounds": 0,
            "notes": notes}


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("review_plan") else "search_agent"


def review_plan(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP #2 (optional). Resume with "approve" or {"action": "edit", "plan": {...}}."""
    plan: SearchPlan = state["plan"]
    resume = interrupt({"type": "plan_review", "plan": plan.model_dump()})
    if isinstance(resume, dict) and resume.get("action") == "edit" and isinstance(resume.get("plan"), dict):
        try:
            edited = SearchPlan.model_validate({**plan.model_dump(), **resume["plan"]})
            edited.country_code = edited.country_code.lower().strip()
            return {"plan": edited, "notes": ["Search plan edited by the user before fetching."]}
        except Exception as e:  # noqa: BLE001
            return {"notes": [f"Plan edit was invalid ({e.__class__.__name__}); kept the original plan."]}
    return {"notes": ["Search plan approved by the user."]}


# =============================================================================== fetch
def attempt_budget(state: ScoutState) -> int:
    """Requests the CURRENT fetch attempt may use, counted from the start of the run.

    Live runs showed the first attempt spending the whole run budget, so a broadening could never
    fetch anything. Now BROADEN_RESERVE requests are held back for each broadening still possible
    (at most half the run budget). Defaults (16, 3): attempt 1 may use 10, attempt 2 up to 13, attempt 3 up to 16."""
    s = get_settings()
    retries_left = max(0, s.max_broaden_retries - (state.get("fetch_attempts", 1) - 1))
    reserve = min(s.broaden_reserve * retries_left, s.jobs_credits_per_run // 2)
    return s.jobs_credits_per_run - reserve


def _plan_message(state: ScoutState) -> str:
    p: SearchPlan = state["plan"]
    left = max(0, attempt_budget(state) - state.get("api_credits_used", 0))
    return (f"SEARCH PLAN (attempt {state.get('fetch_attempts', 1)}):\n"
            f"{json.dumps(p.model_dump(), indent=2)}\n"
            f"API budget left for this attempt: {left} request(s). Each 10 results (one page) costs about "
            f"1 request, at most 3 pages per search; repeated identical searches are cached and free.\n"
            f"Postings already collected in earlier attempts: {len(state.get('raw_postings') or [])}.")


def _deterministic_calls(plan: SearchPlan) -> AIMessage:
    variants = plan.title_variants[:3]  # fallback stays cheap
    per_call = max(10, min(100, -(-plan.target_postings // len(variants) // 10) * 10))
    calls = [{"name": "search_jobs", "id": f"call_{uuid.uuid4().hex[:8]}",
              "args": {"what": t, "where": plan.location, "country": plan.country_code,
                       "max_days_old": plan.max_days_old, "max_results": per_call, "title_only": True}}
             for t in variants]
    return AIMessage(content="(fallback: searching every title variant from the plan)", tool_calls=calls)


def search_agent(state: ScoutState) -> dict:
    """The model decides which search_jobs calls to make (queries, result counts, title_only)."""
    msgs = list(state.get("search_messages") or [])
    if not msgs:
        msgs = [SystemMessage(prompts.SEARCH_AGENT_SYSTEM), HumanMessage(_plan_message(state))]
    notes = []
    try:
        count_llm_call()
        ai = get_model().bind_tools([search_jobs]).invoke(msgs)
    except Exception as e:  # noqa: BLE001
        ai = None
        notes.append(f"Search agent LLM call failed ({e.__class__.__name__}); ran the plan's queries directly.")
    first_turn = state.get("tool_rounds", 0) == 0
    if first_turn and (ai is None or not getattr(ai, "tool_calls", None)):
        if ai is not None:
            notes.append("Model made no tool calls on the first turn; ran the plan's queries directly.")
        ai = _deterministic_calls(state["plan"])
    elif ai is None:
        ai = AIMessage(content="(stopping after LLM error)")
    return {"search_messages": msgs + [ai], "notes": notes}


def route_after_agent(state: ScoutState) -> str:
    last = state["search_messages"][-1]
    return "run_tools" if getattr(last, "tool_calls", None) else "collect"


_FATAL_FETCH = ("[fatal]", "credentials", "not set", "not supported", "quota")


def _has_fatal(errors) -> bool:
    """True if any fetch error is one that retrying or broadening cannot fix."""
    return any(any(f in e for f in _FATAL_FETCH) for e in errors or [])


def run_tools(state: ScoutState) -> dict:
    """Executes the model's tool calls under application control (least privilege).

    * only the `search_jobs` tool exists; any other name is refused
    * arguments are validated by SearchJobsArgs BEFORE anything runs; invalid calls are refused
      and the reason is returned to the model so it can correct itself
    * at most `max_calls_per_turn` calls per model turn and `max_tool_calls_per_run` per run
    * a call is refused if it would push API spending over JOBS_CREDITS_PER_RUN (cache hits are free)
    """
    s = get_settings()
    last: AIMessage = state["search_messages"][-1]
    new_msgs, new_postings, errors, sec = [], [], [], []
    made = state.get("tool_calls_made", 0)
    credits = state.get("api_credits_used", 0)
    cache_hits = state.get("api_cache_hits", 0)
    for i, call in enumerate(last.tool_calls):
        if _has_fatal(errors):  # e.g. bad key or missing endpoint: the other calls would fail the same way
            new_msgs.append(ToolMessage("SKIPPED: the jobs API reported an unrecoverable error",
                                        tool_call_id=call["id"]))
            continue

        def refuse(reason: str):
            sec.append(f"Refused tool call {call['name']}({json.dumps(call.get('args'), default=str)[:150]}): {reason}")
            new_msgs.append(ToolMessage(f"REFUSED: {reason}", tool_call_id=call["id"]))

        if call["name"] != "search_jobs":
            refuse("unknown tool; the only permitted tool is search_jobs")
            continue
        if i >= s.max_calls_per_turn:
            refuse(f"more than {s.max_calls_per_turn} calls in one turn")
            continue
        if made >= s.max_tool_calls_per_run:
            refuse(f"search budget of {s.max_tool_calls_per_run} calls for this run is used up")
            continue
        try:
            args = SearchJobsArgs.model_validate(call.get("args") or {})
        except ValidationError as e:
            refuse("invalid arguments: " + "; ".join(f"{'.'.join(map(str, er['loc']))}: {er['msg']}"
                                                     for er in e.errors()[:3]))
            continue
        cost = estimated_cost(args)
        limit = attempt_budget(state)
        if credits + cost > limit:
            scope = (f"this attempt ({limit} of {s.jobs_credits_per_run} requests; the rest is reserved for "
                     f"broadening)" if limit < s.jobs_credits_per_run else f"this run ({limit} requests)")
            refuse(f"API budget for {scope} would be exceeded; {max(0, limit - credits)} left, this call "
                   f"needs {cost}. Use fewer max_results.")
            continue
        made += 1
        try:
            tm: ToolMessage = search_jobs.invoke({"name": "search_jobs", "id": call["id"], "type": "tool_call",
                                                  "args": args.model_dump()})
            art = tm.artifact or {}
            new_postings.extend(art.get("postings", []))
            credits += art.get("credits", 0)
            cache_hits += 1 if art.get("from_cache") else 0
            errors.extend(art.get("errors", []))
        except Exception as e:  # noqa: BLE001 - never let one call crash the run
            tm = ToolMessage(f"Tool error: {e.__class__.__name__}", tool_call_id=call["id"])
            errors.append(f"tool call failed: {e.__class__.__name__}")
        new_msgs.append(tm)
    return {
        "search_messages": list(state["search_messages"]) + new_msgs,
        "raw_postings": list(state.get("raw_postings") or []) + new_postings,
        "fetch_errors": list(state.get("fetch_errors") or []) + errors,
        "tool_rounds": state.get("tool_rounds", 0) + 1,
        "tool_calls_made": made,
        "api_credits_used": credits,
        "api_cache_hits": cache_hits,
        "security_events": sec,
    }


def route_after_tools(state: ScoutState) -> str:
    s = get_settings()
    if _has_fatal(state.get("fetch_errors")):
        return "collect"
    if state.get("tool_calls_made", 0) >= s.max_tool_calls_per_run or \
            state.get("api_credits_used", 0) >= attempt_budget(state):
        return "collect"
    return "search_agent" if state["tool_rounds"] < s.max_tool_rounds else "collect"


def collect(state: ScoutState) -> dict:
    plan: SearchPlan = state["plan"]
    variants = plan.title_variants + [state["clarity"].best_guess_role, state["request"].role]
    unique = dedupe(state.get("raw_postings") or [])
    relevant = [p for p in unique if title_relevant(p["title"], variants)]
    # Scan every fetched posting (kept or not) for prompt-injection attempts. This is a signal
    # for the run notes; the defence itself is structural (fencing, no tools/secrets, code-computed numbers).
    already = {e.split(" ", 2)[1] for e in state.get("security_events") or [] if e.startswith("Posting ")}
    sec = []
    for p in unique:
        sig = injection_signals(f"{p['title']} {p['company']} {p['description']}")
        if sig and p["id"] not in already:
            sec.append(f"Posting {p['id']} ({fence_untrusted(p['company'], 60)}) contains instruction-like "
                       f"text {sig}; treated as data only.")
    return {"postings": relevant, "security_events": sec,
            "notes": [f"Attempt {state['fetch_attempts']}: {len(state.get('raw_postings') or [])} fetched, "
                      f"{len(unique)} unique, {len(relevant)} with a matching title."]}




def _can_broaden(state: ScoutState, n_relevant: int) -> bool:
    s = get_settings()
    return (n_relevant < s.min_postings
            and state["fetch_attempts"] <= s.max_broaden_retries
            and not _has_fatal(state.get("fetch_errors"))
            and state.get("api_credits_used", 0) < s.jobs_credits_per_run)


def route_after_collect(state: ScoutState):
    """Decision #2, cheap check: too few postings even by TITLE? -> broaden before spending LLM calls.
    Otherwise analyse only the postings not analysed in an earlier attempt."""
    n = len(state.get("postings") or [])
    if _can_broaden(state, n):
        return "broaden"
    if n == 0:
        return "write_brief"
    return make_batches(state) or "merge_analysis"  # nothing new to analyse -> recompute stats


def route_after_merge(state: ScoutState) -> str:
    """Decision #2, real check: too few RELEVANT postings after the LLM judged relevance?
    (Live bug: 59 postings passed the title filter, the model judged 35 off-target, 24 < 30 relevant,
    and the old check, done before analysis, never broadened.) Broaden; still max 2 times in total."""
    n = (state.get("stats") or {}).get("relevant_postings", 0)
    return "broaden" if _can_broaden(state, n) else "write_brief"


def broaden(state: ScoutState) -> dict:
    step = state["fetch_attempts"]  # 1 -> first broadening, 2 -> second
    plan: SearchPlan = state["plan"]
    stats = state.get("stats") or {}
    # after analysis, count what the model judged relevant; before it, the title-filtered count
    n = stats["relevant_postings"] if "relevant_postings" in stats else len(state.get("postings") or [])
    try:
        new = call_structured(SearchPlan, [
            SystemMessage(prompts.BROADEN_SYSTEM),
            HumanMessage(f"Current plan:\n{json.dumps(plan.model_dump(), indent=2)}\n"
                         f"Relevant postings found so far: {n} (need {get_settings().min_postings}).\n"
                         f"{prompts.BROADEN_STEPS[min(step, 2)]}")])
        new.country_code = plan.country_code  # never switch country
    except StructuredOutputError:
        new = plan.model_copy(update={
            "max_days_old": min(180, plan.max_days_old * 2),
            "location": plan.location if step == 1 else "",
        })
    return {"plan": new, "fetch_attempts": step + 1, "search_messages": [], "tool_rounds": 0,
            "notes": [f"Only {n} relevant postings"
                      + (" (as judged by the model during analysis)" if "relevant_postings" in stats
                         else " (after the title filter)")
                      + f"; broadened the search (retry {step}): "
                      f"titles={new.title_variants}, location='{new.location or 'whole country'}', "
                      f"max_days_old={new.max_days_old}."]}


# =============================================================================== analyse
def make_batches(state: ScoutState) -> list[Send]:
    """Fan out ONLY postings not analysed in an earlier attempt (a broadening re-runs this; the
    LLM never sees the same posting twice). Total analysed stays under MAX_POSTINGS_ANALYSED."""
    s = get_settings()
    done = state.get("batch_results") or []
    seen = {pid for r in done for pid in r["ids"]}
    room = max(0, s.max_postings_analysed - len(seen))
    fresh = [p for p in state["postings"] if p["id"] not in seen]
    postings = sorted(fresh, key=lambda p: p.get("created", ""), reverse=True)[:room]
    first_id = 1 + max((r["batch_id"] for r in done), default=-1)
    role = state["clarity"].best_guess_role
    return [Send("analyse_batch", BatchInput(batch_id=first_id + i // s.batch_size, role=role,
                                             postings=postings[i:i + s.batch_size]))
            for i in range(0, len(postings), s.batch_size)]


def _fenced(p: dict) -> str:
    """One posting as clearly delimited untrusted data. The id attribute is ours, not external."""
    return (f'<untrusted_posting id="{p["id"]}">\n'
            f'title: {fence_untrusted(p["title"], 200)}\n'
            f'company: {fence_untrusted(p["company"], 120)}\n'
            f'location: {fence_untrusted(p["location"], 120)}\n'
            f'text: {fence_untrusted(p["description"], get_settings().chars_per_posting)}\n'
            f'</untrusted_posting>')


def analyse_batch(inp: BatchInput) -> dict:
    """Runs once per batch, in parallel (Send). Returns extractions keyed by posting id."""
    sec: list[str] = []
    try:
        out = call_structured(BatchExtraction, [
            SystemMessage(prompts.EXTRACT_SYSTEM),
            HumanMessage(f"Requested role: {inp['role']}\n\nPOSTINGS:\n"
                         + "\n".join(_fenced(p) for p in inp["postings"]))])
        ids = {p["id"] for p in inp["postings"]}
        ex = {e.posting_id: e.model_dump() for e in out.postings if e.posting_id in ids}
        return {"batch_results": [{"batch_id": inp["batch_id"], "ids": sorted(ids), "extractions": ex,
                                   "error": None}], "security_events": sec}
    except StructuredOutputError as e:
        return {"batch_results": [{"batch_id": inp["batch_id"], "ids": [p["id"] for p in inp["postings"]],
                                   "extractions": {}, "error": str(e)[:200]}], "security_events": sec}


_LEVELS = {"intern": 0, "junior": 1, "entry": 1, "fresher": 1, "graduate": 1, "mid": 2, "intermediate": 2,
           "senior": 3, "lead": 4, "staff": 4, "principal": 4, "manager": 4}


def _requested_level(state: ScoutState) -> Optional[str]:
    """Seniority the user asked for (form field first, else the planner's reading of the request)."""
    req = state.get("request")
    plan = state.get("plan")
    for raw in (getattr(req, "seniority", None), getattr(plan, "seniority_filter", None)):
        for word in str(raw or "").lower().replace("-", " ").split():
            if word in _LEVELS:
                return word
    return None


_TITLE_LEVEL = [  # checked in order; first match wins. Used only when the model said "unknown".
    ("intern", r"\b(intern|internship|trainee|apprentice)\b"),
    ("lead", r"\b(lead|manager|head|principal|director|chief)\b"),
    ("senior", r"\b(senior|sr\.?|experienced)\b"),
    ("junior", r"\b(junior|jr\.?|fresher|freshers|graduate|entry[- ]level)\b"),
]


def _posting_level(extracted: Optional[str], title: str) -> Optional[str]:
    """The model's label, or (if it said unknown) a deterministic reading of the job title."""
    if extracted in _LEVELS:
        return extracted
    t = (title or "").lower()
    for lvl, pat in _TITLE_LEVEL:
        if re.search(pat, t):
            return lvl
    return None


def _seniority_mismatch(requested: Optional[str], extracted: Optional[str]) -> bool:
    """Deterministic: keep postings at the requested level or one level either side, and unknown ones.
    Junior request -> intern/junior/mid kept, senior/lead dropped. Senior -> mid/senior/lead kept."""
    if not requested or not extracted or extracted not in _LEVELS:
        return False
    return abs(_LEVELS[requested] - _LEVELS[extracted]) > 1


def merge_analysis(state: ScoutState) -> dict:
    results = sorted(state.get("batch_results") or [], key=lambda r: r["batch_id"])
    extractions: dict[str, dict] = {}
    analysed_ids: set[str] = set()
    notes = []
    recomputed: list[str] = []  # notes that depend on ALL attempts so far: replaced on every merge
    for r in results:
        extractions.update({k: dict(v) for k, v in r["extractions"].items()})  # copy: never mutate state
        analysed_ids.update(r["ids"])
        if r["error"]:
            notes.append(f"Analysis batch {r['batch_id']} failed after retries; its {len(r['ids'])} postings "
                         f"count toward volume/pay but contribute no skills.")
        missing = len(r["ids"]) - len(r["extractions"])
        if not r["error"] and missing:
            notes.append(f"Batch {r['batch_id']}: model skipped {missing} postings (treated as relevant, no skills).")
    postings = [p for p in state["postings"] if p["id"] in analysed_ids]
    # Seniority filter in CODE, not in the prompt. Live runs: the same "Junior Civil Engineer" request
    # gave 24 relevant postings once and 54 the next time, depending on whether the model kept
    # "Junior" in the role name. The model only labels each posting's level; code decides.
    level = _requested_level(state)
    off_level = 0
    if level:
        titles = {p["id"]: p.get("title", "") for p in state["postings"]}
        for pid, ex in extractions.items():
            got = _posting_level(ex.get("seniority"), titles.get(pid, ""))
            if ex.get("relevant", True) and _seniority_mismatch(level, got):
                ex["relevant"] = False
                ex["excluded"] = f"seniority {got} vs requested {level}"
                off_level += 1
        # Always stated, so a reader (and a reviewer) can see the filter ran, even when it removed nothing.
        recomputed.append(f"Seniority filter (code): requested {level}; excluded {off_level} posting(s) at "
                          f"another level, kept one level either side and postings with unknown level.")
    # Don't trust LLM-extracted pay: keep it only if the figure is actually written in the posting.
    sec = []
    by_id = {p["id"]: p for p in postings}
    for pid, ex in extractions.items():
        for k in ("text_pay_min", "text_pay_max"):
            v = ex.get(k)
            if v is not None and pid in by_id and not number_supported(
                    v, f'{by_id[pid].get("title", "")}\n{by_id[pid]["description"]}'):  # the LLM also sees the title
                sec.append(f"Rejected LLM-extracted pay {v:,.0f} for posting {pid}: figure not found in its text.")
                ex["text_pay_min"] = ex["text_pay_max"] = ex["text_pay_period"] = None
                break
    if len(state["postings"]) > len(postings):
        recomputed.append(f"Analysed the {len(postings)} most recent of {len(state['postings'])} postings "
                     f"(MAX_POSTINGS_ANALYSED cap, protects free-tier LLM quota).")
    ccy = state["request"].currency or "USD"
    stats = compute_stats(postings, extractions, ccy)
    src = {p.get("currency") for p in postings}
    if src and src != {ccy}:
        notes.append(f"Converted salaries from {', '.join(sorted(c for c in src if c))} to {ccy} "
                     f"with approximate FX rates as of {FX_AS_OF}.")
    stats["_extractions"] = extractions  # kept for traceability (stripped from the brief)
    stats["_notes"] = recomputed
    return {"stats": stats, "notes": notes, "security_events": sec}


# =============================================================================== brief
def _salary_band(stats: dict, ccy: str) -> SalaryBand:
    sal = stats["salary"]
    n = sal.get("used_in_band", 0)
    if "p25" in sal:
        note = f"Annualised; median and middle 50% of {n} postings that disclose pay."
        if sal.get("dropped_outliers"):
            note += f" {sal['dropped_outliers']} outlier(s) excluded."
        return SalaryBand(currency=ccy, p25=sal["p25"], median=sal["median"], p75=sal["p75"],
                          based_on_postings=n, note=note)
    return SalaryBand(currency=ccy, median=sal.get("median"), based_on_postings=n,
                      note=f"Only {n} posting(s) disclose pay; no reliable band. Benchmark with another source.")


def _salary_estimate(state: ScoutState, stats: dict, ccy: str) -> tuple[Optional[SalaryEstimate], list[str], int]:
    """External salary estimate, fetched ONLY when the postings can't support a band.
    Called by code with fixed arguments (not an LLM tool), 1 request, cached. Returns (estimate, notes, credits)."""
    s = get_settings()
    if not s.salary_estimates or "p25" in stats.get("salary", {}) or not state.get("plan"):
        return None, [], 0
    plan, c = state["plan"], state["clarity"]
    location = c.best_guess_location or plan.location
    res = providers.estimate_salary(c.best_guess_role, location, plan.country_code)
    credits = 0 if res.from_cache else res.credits_used
    if not res.postings:
        return None, [f"No external salary estimate available ({'; '.join(res.errors) or 'empty response'})."], credits
    lows, meds, highs, sources, sizes, skipped = [], [], [], [], [], 0
    for e in res.postings:
        mult = PERIOD_MULTIPLIER.get(e["period"], 1)
        if e["currency"] != ccy and not (e["currency"] in FX_PER_USD and ccy in FX_PER_USD):
            skipped += 1
            continue
        conv = (lambda v, e=e, mult=mult: None if v is None else
                (v * mult if e["currency"] == ccy else convert(v * mult, e["currency"], ccy)))
        meds.append(conv(e["median"]))
        if e["low"] is not None:
            lows.append(conv(e["low"]))
        if e["high"] is not None:
            highs.append(conv(e["high"]))
        sources.append(e["source"])
        if e["sample_size"]:
            sizes.append(e["sample_size"])
    if not meds:
        return None, [f"External salary estimate was in an unconvertible currency ({skipped} skipped)."], credits
    mid = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    bases = sorted({e["basis"] for e in res.postings})
    fx = any(e["currency"] != ccy for e in res.postings)
    detail = []
    for e in res.postings:
        bits = [f"{e['sample_size']:,} salaries" if e.get("sample_size") else "",
                f"source confidence {e['confidence']}" if e.get("confidence") else "",
                f"updated {e['updated']}" if e.get("updated") else ""]
        if any(bits):
            detail.append(f"{e['source']}: " + ", ".join(b for b in bits if b))
    note = (f"External estimate for '{c.best_guess_role}' in '{location}' from {', '.join(dict.fromkeys(sources))} "
            + (f"({'; '.join(detail)}) " if detail else "") +
            f"via JSearch ({'/'.join(bases)}, annualised"
            + (f", converted to {ccy} at approximate {FX_AS_OF} rates" if fx else "") +
            "). NOT derived from the postings in this brief; use as a benchmark only.")
    est = SalaryEstimate(currency=ccy, low=mid(lows), median=mid(meds), high=mid(highs),
                         sources=list(dict.fromkeys(sources)), sample_size=sum(sizes) or None, note=note)
    return est, [f"Too few postings disclose pay; added an external salary estimate "
                 f"({'from cache, free' if res.from_cache else f'{credits} JSearch request(s)'})."], credits


def _band_with_pointer(band: SalaryBand, est: Optional[SalaryEstimate]) -> SalaryBand:
    if est and band.p25 is None:
        band.note = band.note.replace("Benchmark with another source.", "See the external estimate below.")
    return band


def _fallback_draft(stats: dict, role: str, location: str) -> BriefDraft:
    n = stats["relevant_postings"]
    skills = [s["skill"] for s in stats["skills"]["top"][:6]] or ["(not extracted)"] * 3
    ins = [{"dimension": "demand", "finding": f"{n} relevant postings found.", "evidence_key": "volume"}]
    if stats["top_employers"]:
        e = stats["top_employers"][0]
        ins.append({"dimension": "demand", "finding": f"{e['employer']} posted the most ({e['postings']}).",
                    "evidence_key": f"employer:{e['employer']}"})
    ins.append({"dimension": "compensation",
                "finding": f"{stats['salary']['disclosed_postings']} postings disclose pay.",
                "evidence_key": "pay_disclosure"})
    for s in stats["skills"]["top"][:2]:
        ins.append({"dimension": "skills", "finding": f"{s['skill']} appears in {s['postings']} postings.",
                    "evidence_key": f"skill:{s['skill']}"})
    while len(ins) < 3:
        ins.append({"dimension": "other", "finding": "Limited data.", "evidence_key": "volume"})
    outlook = "Hard to fill" if n < 10 else "Competitive" if stats["unique_employers"] >= 20 else "Favourable"
    return BriefDraft(summary=f"{n} relevant {role} postings in {location} were analysed. "
                              f"(Narrative generation failed; this brief is a template.)",
                      insights=ins, suggested_job_title=role, lead_skills=skills[:6] if len(skills) >= 3 else skills * 3,
                      hiring_outlook=outlook, outlook_reason=f"Rule-based: {n} postings, "
                      f"{stats['unique_employers']} employers.", assumptions=[])


def _empty_brief(state: ScoutState) -> MarketBrief:
    r, c = state["request"], state["clarity"]
    errs = state.get("fetch_errors") or []
    reason = ("The jobs API returned errors: " + "; ".join(errs[:2])) if errs else \
             "No matching postings were found even after broadening the search twice."
    return MarketBrief(
        role=c.best_guess_role, location=c.best_guess_location,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=f"No usable postings for {c.best_guess_role} in {c.best_guess_location}. {reason} "
                f"No market figures can be given from this run.",
        insights=[Insight(dimension="demand", finding="Zero relevant postings found.", confidence="Low",
                          supporting_postings=0, evidence_key="volume")],
        recommendations=Recommendations(suggested_job_title=c.best_guess_role,
                                        salary_band=SalaryBand(currency=r.currency or "USD",
                                                               note="No pay data."),
                                        lead_skills=[]),
        hiring_outlook=HiringOutlook(rating="Hard to fill", reason=(
            "Not measured: the jobs API failed, so this run says nothing about the market. Re-run later."
            if errs else "No postings found; this signals a niche role or an unusual title, "
                         "not measured scarcity. Treat as unknown.")),
        market_stats={}, sample_postings=[], run_notes=RunNotes())


def _sanitise_strings(x):
    if isinstance(x, str):
        return fence_untrusted(x, 200)
    if isinstance(x, dict):
        return {k: _sanitise_strings(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sanitise_strings(v) for v in x]
    return x


def validate_insights(drafts, ev: dict, facts: dict, below: bool) -> tuple[list[Insight], list[str]]:
    """Output validation: an LLM insight survives only if it cites a real evidence key AND every
    number in it exists in the computed facts. Counts and confidence are set here, by code."""
    lower_ev = {k.lower(): k for k in ev}
    kept, rejected = [], []
    for d in drafts:
        key = lower_ev.get(d.evidence_key.strip().lower())
        if key is None:
            rejected.append(f"Rejected insight (cites unknown evidence '{d.evidence_key}'): {d.finding}")
            continue
        bad = unverified_numbers(d.finding, facts)
        if bad:
            rejected.append(f"Rejected insight (number(s) {bad} not in the data): {d.finding}")
            continue
        kept.append(Insight(dimension=d.dimension, finding=d.finding, confidence=confidence_for(ev[key], below),
                            supporting_postings=ev[key], evidence_key=key))
    return kept, rejected


def posting_verdict(state: ScoutState, pid: str) -> str:
    """How a posting was used: 'counted', 'off-target', 'excluded: <reason>' or 'not analysed'."""
    ex = ((state.get("stats") or {}).get("_extractions") or {})
    analysed = {i for r in state.get("batch_results") or [] for i in r["ids"]}
    if pid not in analysed:
        return "not analysed"
    e = ex.get(pid)
    if e is None or e.get("relevant", True):
        return "counted"
    return f"excluded: {e['excluded']}" if e.get("excluded") else "off-target (model)"


def _relevant_postings(state: ScoutState) -> list[dict]:
    return [p for p in state.get("postings") or [] if posting_verdict(state, p["id"]) == "counted"]


def _location_scope(state: ScoutState) -> tuple[str, Optional[str]]:
    """(location label for the brief, note). If a broadening widened the search to the whole country,
    the brief must not keep saying 'Nagpur': live run 'Junior Electrician, Nagpur' did exactly that."""
    c, plan = state["clarity"], state.get("plan")
    orig = c.best_guess_location or ""
    if not plan or plan.location or not orig:
        return orig, None
    country = COUNTRY_NAMES.get(plan.country_code, plan.country_code.upper())
    city = orig.split(",")[0].strip()
    if city.lower() in (country.lower(), country.lower().removeprefix("the ")):
        return orig, None  # the user asked for the whole country anyway
    counted = _relevant_postings(state)
    local = sum(1 for p in counted if city.lower() in (p.get("location") or "").lower())
    return (f"{country} (widened from {orig})",
            f"Location widened: too few postings in {city}, so a broadening searched the whole of {country}. "
            f"These figures are not {city}-only: {local} of {len(counted)} counted postings are in {city}.")


def _skills_note(stats: dict) -> Optional[str]:
    """Warn when skill evidence is too thin to recommend from (live: 4 of 30 electrician postings
    listed any skill, yet 'Communication' was recommended on 3 postings)."""
    n = stats.get("relevant_postings") or 0
    with_skills = (stats.get("skills") or {}).get("postings_with_skills", 0)
    top = ((stats.get("skills") or {}).get("top") or [{}])[0].get("postings", 0)
    if n and (with_skills < 0.3 * n or top < 5):
        return (f"Skills data is thin: only {with_skills} of {n} postings list any skills (most common skill "
                f"appears in {top}). Treat these as weak signals, not market requirements.")
    return None


def write_brief(state: ScoutState) -> dict:
    s = get_settings()
    r, c = state["request"], state["clarity"]
    stats = {k: v for k, v in (state.get("stats") or {}).items() if not k.startswith("_")}
    notes = list(state.get("notes") or []) + list((state.get("stats") or {}).get("_notes") or [])
    new_notes: list[str] = []
    security: list[str] = []
    n_relevant = (state.get("stats") or {}).get("relevant_postings", len(state.get("postings") or []))
    below = n_relevant < s.min_postings
    est_credits = 0

    loc_label, loc_note = _location_scope(state)
    if loc_note:
        new_notes.append(loc_note)
    if not stats or stats.get("relevant_postings", 0) == 0:
        brief = _empty_brief(state)
    else:
        ev = evidence_table(stats)
        # The estimate is NOT shown to the LLM: insights must rest on the postings, and keeping it
        # out of FACTS means the model can't present an external estimate as posting evidence.
        est, est_notes, est_credits = _salary_estimate(state, stats, r.currency or "USD")
        new_notes += est_notes
        facts = {"role": c.best_guess_role, "location": loc_label, "currency": r.currency,
                 "requested_seniority": r.seniority, "requested_work_mode": r.work_mode,
                 "below_target": below, "fetch_attempts": state["fetch_attempts"], **stats}
        facts_for_llm = _sanitise_strings(facts)  # employer names/titles are external text
        try:
            draft = call_structured(BriefDraft, [
                SystemMessage(prompts.BRIEF_SYSTEM),
                HumanMessage(f"FACTS:\n{json.dumps(facts_for_llm, indent=1, default=str)}\n\n"
                             f"EVIDENCE_KEYS (key: postings):\n{json.dumps(ev, indent=1)}\n\n"
                             f"Run notes so far:\n- " + "\n- ".join(notes or ['none']))])
        except StructuredOutputError as e:
            draft = _fallback_draft(stats, c.best_guess_role, loc_label)
            new_notes.append(f"Brief writing failed ({e}); produced a rule-based template brief.")

        insights, rejected = validate_insights(draft.insights, ev, facts, below)
        security += rejected
        if len(insights) < 3:  # too many rejected: top up with code-written insights
            for d in _fallback_draft(stats, c.best_guess_role, loc_label).insights:
                if len(insights) >= 3:
                    break
                more, _ = validate_insights([d], ev, facts, below)
                insights += [i for i in more if i.evidence_key not in {x.evidence_key for x in insights}]
            new_notes.append("Some LLM insights were rejected; added rule-based insights computed from the data.")

        # Lead skills must be common enough to matter: >= 2 postings and >= 5% of relevant postings
        # (a live run recommended "Construction", asked for in 1 of 66 postings).
        floor = max(2, 0.05 * n_relevant)
        common = [sk for sk in stats["skills"]["top"] if sk["postings"] >= floor] or stats["skills"]["top"][:3]
        top_skill_names = {sk["skill"].lower(): sk["skill"] for sk in common}
        lead = [top_skill_names[x.lower()] for x in draft.lead_skills if x.lower() in top_skill_names]
        for sk in common:
            if len(lead) >= 5:
                break
            if sk["skill"] not in lead:
                lead.append(sk["skill"])
        brief = MarketBrief(
            role=c.best_guess_role, location=loc_label,
            generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            summary=pretty_numbers(draft.summary, r.currency or "") + (
                " An external salary benchmark (not from these postings) is included under Recommendations."
                if est else "") + (f" Note: {loc_note}" if loc_note else ""),
            insights=[i.model_copy(update={"finding": pretty_numbers(i.finding, r.currency or "")})
                      for i in insights],
            recommendations=Recommendations(suggested_job_title=draft.suggested_job_title,
                                            salary_band=_band_with_pointer(_salary_band(stats, r.currency or "USD"), est),
                                            lead_skills=lead[:6], skills_note=_skills_note(stats),
                                            salary_estimate=est),
            hiring_outlook=HiringOutlook(rating=draft.hiring_outlook, reason=draft.outlook_reason),
            market_stats=stats,
            sample_postings=[{k: p.get(k) for k in ("title", "company", "location", "created", "url")}
                             for p in _relevant_postings(state)[:10]],  # evidence = postings actually counted
            run_notes=RunNotes(), )
        new_notes += [f"Assumption: {a}" for a in draft.assumptions]

    all_notes = list(dict.fromkeys(notes + new_notes))  # merge runs once per attempt: no repeated notes
    if below:
        all_notes.append(f"Below target: {n_relevant} relevant postings after "
                         f"{state.get('fetch_attempts', 1) - 1} broadening(s) "
                         f"(minimum for a full-confidence brief is {s.min_postings}).")
    brief.run_notes = RunNotes(
        questions_and_answers=state.get("clarifications") or [],
        search_plan=state["plan"].model_dump() if state.get("plan") else None,
        fetch_attempts=state.get("fetch_attempts", 0),
        postings_fetched=len(state.get("raw_postings") or []),
        postings_after_dedupe=len(state.get("postings") or []),
        postings_analysed=stats.get("postings_analysed", 0),
        postings_relevant=stats.get("relevant_postings", 0),
        analysis_batches=len(state.get("batch_results") or []),
        below_target=below,
        assumptions=all_notes,
        warnings=list(state.get("fetch_errors") or []),
        jobs_provider=s.jobs_provider,
        api_requests_used=state.get("api_credits_used", 0) + est_credits,
        api_cache_hits=state.get("api_cache_hits", 0),
        api_requests_this_month=monthly_usage(s.jobs_provider),
        llm_calls=llm_calls_for_current_thread(),
        security_events=list(state.get("security_events") or []) + security,
    )
    save_prefs(state.get("user_id", "default"),
               {"country": (state["plan"].country_code if state.get("plan") else None)})
    return {"brief": brief, "brief_markdown": render_markdown(brief), "notes": new_notes,
            "security_events": security}
