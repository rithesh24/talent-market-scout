"""LLM access: one place that builds chat models, with pacing, retries and an optional fallback.

Free-tier aware:
  * every model gets LangChain's InMemoryRateLimiter (LLM_RPM requests/minute), so parallel
    analysis batches queue politely instead of tripping 429s
  * rate-limit errors (429 / RESOURCE_EXHAUSTED) are retried after a real wait (10s, 20s, 40s);
    malformed output is retried quickly; then the fallback model; then the caller's rule-based fallback
  * every call is counted per run (thread_id) and reported in the brief's run notes
"""
from __future__ import annotations

import logging
import random
import threading
import time
from collections import Counter
from functools import lru_cache
from typing import Any, TypeVar

from pydantic import BaseModel

from .config import get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Tests replace this with a fake model; None means "build the real one from settings".
_MODEL_OVERRIDE: Any = None
_SLEEP = time.sleep  # patched in tests


def set_model_override(model: Any) -> None:
    global _MODEL_OVERRIDE
    _MODEL_OVERRIDE = model
    _build.cache_clear()


@lru_cache(maxsize=1)
def _rate_limiter():
    from langchain_core.rate_limiters import InMemoryRateLimiter

    rpm = get_settings().llm_rpm
    return InMemoryRateLimiter(requests_per_second=rpm / 60.0, check_every_n_seconds=0.1, max_bucket_size=1)


@lru_cache(maxsize=4)
def _build(model_string: str):
    from langchain.chat_models import init_chat_model

    # temperature=0: we want repeatable extraction, not creativity.
    # max_retries=0: retries are handled below, where we can tell rate limits from bad output.
    return init_chat_model(model_string, temperature=0, timeout=120, max_retries=0,
                           rate_limiter=_rate_limiter())


def get_model(fallback: bool = False):
    if _MODEL_OVERRIDE is not None:
        return _MODEL_OVERRIDE
    s = get_settings()
    name = s.llm_fallback_model if fallback else s.llm_model
    return _build(name) if name else None


# ------------------------------------------------------------------ per-run call counter
_calls: Counter = Counter()
_calls_lock = threading.Lock()


def _thread_id() -> str:
    try:
        from langgraph.config import get_config
        return str(get_config()["configurable"].get("thread_id", "-"))
    except Exception:  # noqa: BLE001 - called outside a graph run
        return "-"


def count_llm_call() -> None:
    with _calls_lock:
        _calls[_thread_id()] += 1


def llm_calls_for_current_thread() -> int:
    return _calls[_thread_id()]


# ------------------------------------------------------------------ structured calls
class StructuredOutputError(RuntimeError):
    pass


def is_rate_limit(e: Exception) -> bool:
    text = f"{e.__class__.__name__} {e}".lower()
    return any(k in text for k in ("429", "resource_exhausted", "resourceexhausted", "rate limit",
                                   "ratelimit", "quota", "too many requests"))


def is_transient(e: Exception) -> bool:
    """Server-side overload / outage (e.g. Gemini 503 "model is experiencing high demand").
    Not our fault and not bad output: wait and retry, like a rate limit."""
    text = f"{e.__class__.__name__} {e}".lower()
    return any(k in text for k in ("503", "unavailable", "overloaded", "high demand", "500 internal",
                                   "502", "504", "deadline", "service unavailable", "try again later"))


def call_structured(schema: type[T], messages: list, attempts: int = 3) -> T:
    """Ask for `schema` via the provider's native structured-output support.

    Rate limits and server overload (503) -> wait ~10s/20s/40s and retry. Malformed output -> retry after 1s.
    Then LLM_FALLBACK_MODEL (if set). Raises StructuredOutputError so the node can fall back.
    """
    last_err: Exception | None = None
    for use_fallback in (False, True):
        model = get_model(fallback=use_fallback)
        if model is None:
            continue
        runnable = model.with_structured_output(schema)
        n_attempts = attempts
        attempt = 0
        while attempt < n_attempts:
            attempt += 1
            try:
                count_llm_call()
                out = runnable.invoke(messages)
                if out is None:
                    raise StructuredOutputError("model returned no structured output")
                if isinstance(out, dict):  # some providers return dicts
                    out = schema.model_validate(out)
                return out
            except Exception as e:  # noqa: BLE001 - we really do want to retry anything
                last_err = e
                rate_limited = is_rate_limit(e)
                overloaded = not rate_limited and is_transient(e)
                if overloaded:
                    n_attempts = max(n_attempts, 4)  # server overload: give it ~70 s to recover
                kind = " [rate limit]" if rate_limited else " [server busy]" if overloaded else ""
                log.warning("%s attempt %d (%s) failed%s: %s", schema.__name__, attempt,
                            "fallback" if use_fallback else "primary", kind, str(e)[:200])
                if attempt < n_attempts:
                    if rate_limited or overloaded:
                        # 10 s, 20 s, 40 s with +/-25% jitter so parallel batches don't retry in lockstep
                        _SLEEP(10 * 2 ** (attempt - 1) * random.uniform(0.75, 1.25))
                    else:
                        _SLEEP(1)
        if _MODEL_OVERRIDE is not None:
            break  # tests: no separate fallback model
    raise StructuredOutputError(f"{schema.__name__}: {str(last_err)[:200]}")
