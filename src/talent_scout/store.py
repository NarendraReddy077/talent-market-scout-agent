"""LangGraph Store persistence for user preferences (e.g. currency) across runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore


PREF_KEY = "preferences"


def _namespace_for_user(user_id: str) -> tuple[str, str]:
    clean_id = (user_id or "default-csm").strip() or "default-csm"
    return ("users", clean_id)


class PersistentInMemoryStore(InMemoryStore):
    """InMemoryStore backed by a JSON file so preferences survive process restarts."""

    def __init__(self, persist_path: Optional[str | Path] = None) -> None:
        super().__init__()
        self._persist_path = Path(persist_path) if persist_path else None
        if self._persist_path and self._persist_path.exists():
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            data = json.loads(self._persist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        for user_id, prefs in data.items():
            if isinstance(prefs, dict):
                super().put(_namespace_for_user(user_id), PREF_KEY, prefs)

    def _save_to_disk(self) -> None:
        if not self._persist_path:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot: dict[str, dict[str, Any]] = {}
        for item in self.search(("users",)):
            if len(item.namespace) >= 2 and item.key == PREF_KEY and isinstance(item.value, dict):
                snapshot[item.namespace[1]] = item.value
        self._persist_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any], **kwargs: Any) -> None:
        super().put(namespace, key, value, **kwargs)
        self._save_to_disk()


def load_user_preferences(store: Optional[BaseStore], user_id: str) -> dict[str, Any]:
    """Fetch stored user preferences (such as currency) from a LangGraph Store."""
    if store is None:
        return {}
    item = store.get(_namespace_for_user(user_id), PREF_KEY)
    if item and isinstance(item.value, dict):
        return dict(item.value)
    return {}


def save_user_preferences(
    store: Optional[BaseStore], user_id: str, updates: dict[str, Any]
) -> dict[str, Any]:
    """Merge and persist user preferences in the LangGraph Store."""
    if store is None:
        return {}
    existing = load_user_preferences(store, user_id)
    cleaned = {k: v for k, v in updates.items() if v is not None and v != ""}
    merged = {**existing, **cleaned}
    store.put(_namespace_for_user(user_id), PREF_KEY, merged)
    return merged
