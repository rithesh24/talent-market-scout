"""Long-term memory (stretch goal): user preferences kept in a LangGraph Store across runs.

Namespace ("prefs", <user_id>) holds one item "defaults" =
{"country": <last searched country>, "currency_by_country": {"in": "USD", ...}}.
Only currencies the user explicitly asked for are stored, and only for that country.
The CLI/UI pass a SqliteStore so preferences survive restarts; tests use InMemoryStore.
"""
from __future__ import annotations

import logging

from langgraph.config import get_store

log = logging.getLogger(__name__)


def _store():
    try:
        return get_store()
    except Exception:  # noqa: BLE001 - graph compiled without a store
        return None


def load_prefs(user_id: str) -> dict:
    store = _store()
    if store is None:
        return {}
    item = store.get(("prefs", user_id), "defaults")
    return dict(item.value) if item else {}


def save_prefs(user_id: str, updates: dict) -> None:
    store = _store()
    if store is None:
        return
    current = load_prefs(user_id)
    current.update({k: v for k, v in updates.items() if v})
    store.put(("prefs", user_id), "defaults", current)
