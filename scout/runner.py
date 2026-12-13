"""Helpers shared by the CLI, the Streamlit UI and the sample script."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.types import Command

from .config import get_settings
from .graph import build_graph
from .schemas import HiringRequest
from .security import install_log_redaction

install_log_redaction()  # every entry point (CLI, UI, scripts) imports this module first


STEP_LABELS = {
    "intake": "Reading the request",
    "assess_request": "Checking whether the request is clear",
    "plan_search": "Planning the search",
    "search_agent": "Choosing searches",
    "run_tools": "Fetching job postings",
    "collect": "De-duplicating and filtering postings",
    "broaden": "Too few postings: broadening the search",
    "analyse_batch": "Analysed a batch of postings",
    "merge_analysis": "Computing salary and skill statistics",
    "write_brief": "Writing the brief",
}

_KEYS_FOR_LLM = {"google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY"), "anthropic": ("ANTHROPIC_API_KEY",),
                 "openai": ("OPENAI_API_KEY",), "groq": ("GROQ_API_KEY",)}
_KEYS_FOR_JOBS = {"jsearch": ("RAPIDAPI_KEY",), "adzuna": ("ADZUNA_APP_ID", "ADZUNA_APP_KEY")}


def missing_keys() -> list[str]:
    """Names (never values) of required keys that are not set, checked before the run starts."""
    import os
    s = get_settings()
    missing = []
    llm_provider = s.llm_model.split(":", 1)[0] if ":" in s.llm_model else ""
    names = _KEYS_FOR_LLM.get(llm_provider, ())
    if names and not any(os.getenv(n, "").strip() for n in names):
        missing.append(" or ".join(names))
    for n in _KEYS_FOR_JOBS.get(s.jobs_provider, ()):
        if not os.getenv(n, "").strip():
            missing.append(n)
    return missing


def open_store(path: Optional[str] = None):
    """Persistent LangGraph Store (SQLite) for long-term user preferences."""
    from langgraph.store.sqlite import SqliteStore

    path = path or get_settings().store_path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
    store.setup()
    return store


def new_thread_config(thread_id: Optional[str] = None) -> dict:
    # max_concurrency limits parallel analyse_batch calls (protects free-tier LLM rate limits)
    return {"configurable": {"thread_id": thread_id or uuid.uuid4().hex},
            "max_concurrency": get_settings().llm_concurrency,
            "recursion_limit": 60}


def pending_interrupt(graph, config) -> Optional[dict]:
    """The payload of the interrupt the thread is paused on, or None if it is finished."""
    snap = graph.get_state(config)
    for task in snap.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def _run(graph, inp, config, on_step: Optional[Callable[[str], None]]):
    """Run until the graph finishes or pauses. With on_step, stream node-by-node progress so the
    user can see the agent is working (free-tier rate limits make some steps take a while)."""
    if on_step is None:
        graph.invoke(inp, config)
        return
    for chunk in graph.stream(inp, config, stream_mode="updates"):
        for node in chunk:
            if not node.startswith("__"):
                on_step(node)


def start(graph, config, request: HiringRequest, user_id: str = "default", review_plan: bool = False,
          on_step: Optional[Callable[[str], None]] = None):
    _run(graph, {"request": request, "user_id": user_id, "review_plan": review_plan}, config, on_step)
    return pending_interrupt(graph, config)


def resume(graph, config, value: Any, on_step: Optional[Callable[[str], None]] = None):
    _run(graph, Command(resume=value), config, on_step)
    return pending_interrupt(graph, config)


def save_outputs(graph, config, out_dir: str | Path, transcript: list[dict]) -> Path:
    state = graph.get_state(config).values
    brief = state["brief"]
    slug = re.sub(r"[^a-z0-9]+", "-", f"{brief.role} {brief.location}".lower()).strip("-")
    d = Path(out_dir) / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (d / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    (d / "questions.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
    extractions = (state.get("stats") or {}).get("_extractions", {})
    postings = [{**p, "extraction": extractions.get(p["id"])} for p in state.get("postings") or []]
    (d / "postings.json").write_text(json.dumps(postings, indent=1, ensure_ascii=False), encoding="utf-8")
    return d


__all__ = ["STEP_LABELS", "missing_keys", "build_graph", "open_store", "new_thread_config", "pending_interrupt", "start", "resume",
           "save_outputs"]
