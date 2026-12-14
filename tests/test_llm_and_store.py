"""Tests for StructuredLLMRunner retries/fallback and LangGraph Store persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from talent_scout import llm as llm_module
from talent_scout.config import Settings
from talent_scout.llm import StructuredLLMRunner
from talent_scout.store import (
    PersistentInMemoryStore,
    load_user_preferences,
    save_user_preferences,
)


class _DummySchema(BaseModel):
    value: int


class _FakeStructuredRunnable:
    def __init__(self, behavior):
        self._behavior = behavior

    def invoke(self, messages: Any):
        return self._behavior(messages)


class _FakeChatModel:
    def __init__(self, behavior):
        self._behavior = behavior

    def with_structured_output(self, schema):
        return _FakeStructuredRunnable(self._behavior)


def test_structured_runner_retries_then_falls_back():
    primary_calls = {"n": 0}
    fallback_calls = {"n": 0}

    def primary_behavior(_messages):
        primary_calls["n"] += 1
        raise OutputParserException("Malformed JSON from primary")

    def fallback_behavior(_messages):
        fallback_calls["n"] += 1
        return _DummySchema(value=42)

    runner = StructuredLLMRunner(
        primary_model=_FakeChatModel(primary_behavior),
        fallback_model=_FakeChatModel(fallback_behavior),
        max_attempts_per_model=2,
        backoff_seconds=0.0,
    )
    out, notes = runner.invoke_structured(_DummySchema, [HumanMessage(content="test")])

    assert out.value == 42
    assert primary_calls["n"] == 2
    assert fallback_calls["n"] == 1
    assert any("fallback model" in n for n in notes)


def test_persistent_store_remembers_preferences_across_instances(tmp_path: Path):
    store_file = tmp_path / "prefs.json"
    store1 = PersistentInMemoryStore(store_file)
    save_user_preferences(store1, "csm-alex", {"currency": "INR", "last_country_code": "in"})

    # Fresh instance simulating a separate process / server restart
    store2 = PersistentInMemoryStore(store_file)
    loaded = load_user_preferences(store2, "csm-alex")
    assert loaded["currency"] == "INR"
    assert loaded["last_country_code"] == "in"


def test_structured_runner_uses_api_key_override(monkeypatch):
    seen_keys: list[str] = []

    def fake_build_gemini_model(model_name: str, api_key: str, temperature: float = 0.1):
        seen_keys.append(api_key)
        return _FakeChatModel(lambda _msgs: _DummySchema(value=7))

    monkeypatch.setattr(llm_module, "build_gemini_model", fake_build_gemini_model)

    runner = StructuredLLMRunner(settings=Settings(gemini_api_key=""))
    out, _notes = runner.invoke_structured(
        _DummySchema,
        [HumanMessage(content="hi")],
        api_key_override="user-entered-key-123",
    )
    assert out.value == 7
    assert seen_keys == ["user-entered-key-123"]
