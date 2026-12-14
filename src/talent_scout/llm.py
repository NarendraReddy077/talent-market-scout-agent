"""Gemini LLM client helpers with structured output retries and fallback model."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, Optional, Type, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from talent_scout.config import Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMInvocationError(RuntimeError):
    """Raised when primary and fallback LLMs fail after all retry attempts."""


def build_gemini_model(
    model_name: str,
    api_key: str,
    temperature: float = 0.1,
) -> ChatGoogleGenerativeAI:
    """Instantiate a Gemini chat model via LangChain."""
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to your .env file."
        )
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )


class StructuredLLMRunner:
    """Runs structured Pydantic LLM calls with retries and fallback model recovery."""

    def __init__(
        self,
        primary_model: Optional[BaseChatModel] = None,
        fallback_model: Optional[BaseChatModel] = None,
        settings: Optional[Settings] = None,
        max_attempts_per_model: int = 2,
        backoff_seconds: float = 0.8,
    ) -> None:
        self._settings = settings or get_settings()
        self._primary_model = primary_model
        self._fallback_model = fallback_model
        self._injected_primary = primary_model is not None
        self._injected_fallback = fallback_model is not None
        self._override_models: dict[tuple[str, str], BaseChatModel] = {}
        self._max_attempts_per_model = max(1, max_attempts_per_model)
        self._backoff_seconds = backoff_seconds

    def get_primary_model(self, api_key_override: Optional[str] = None) -> BaseChatModel:
        clean_key = (api_key_override or "").strip()
        if clean_key and not self._injected_primary:
            cache_key = (self._settings.gemini_primary_model, clean_key)
            if cache_key not in self._override_models:
                self._override_models[cache_key] = build_gemini_model(
                    self._settings.gemini_primary_model,
                    clean_key,
                    temperature=0.1,
                )
            return self._override_models[cache_key]

        if self._primary_model is None:
            self._primary_model = build_gemini_model(
                self._settings.gemini_primary_model,
                self._settings.effective_gemini_api_key,
                temperature=0.1,
            )
        return self._primary_model

    def get_fallback_model(self, api_key_override: Optional[str] = None) -> BaseChatModel:
        clean_key = (api_key_override or "").strip()
        if clean_key and not self._injected_fallback:
            cache_key = (f"fallback:{self._settings.gemini_fallback_model}", clean_key)
            if cache_key not in self._override_models:
                self._override_models[cache_key] = build_gemini_model(
                    self._settings.gemini_fallback_model,
                    clean_key,
                    temperature=0.0,
                )
            return self._override_models[cache_key]

        if self._fallback_model is None:
            self._fallback_model = build_gemini_model(
                self._settings.gemini_fallback_model,
                self._settings.effective_gemini_api_key,
                temperature=0.0,
            )
        return self._fallback_model

    def invoke_structured(
        self,
        schema: Type[T],
        messages: list[Any],
        *,
        repair_hint: Optional[str] = None,
        api_key_override: Optional[str] = None,
    ) -> tuple[T, list[str]]:
        """Invoke structured output on primary model with retries, then fallback model.

        Returns (validated_model, recovery_notes).
        """
        notes: list[str] = []
        last_exc: Optional[Exception] = None

        models: list[tuple[str, Callable[[], BaseChatModel]]] = [
            ("primary", lambda: self.get_primary_model(api_key_override=api_key_override)),
            ("fallback", lambda: self.get_fallback_model(api_key_override=api_key_override)),
        ]

        for label, model_getter in models:
            try:
                model = model_getter()
            except Exception as exc:  # pragma: no cover - defensive config guard
                last_exc = exc
                notes.append(f"{label} model initialization failed: {exc}")
                continue

            structured = model.with_structured_output(schema)
            attempt_messages = list(messages)

            for attempt in range(1, self._max_attempts_per_model + 1):
                try:
                    result = structured.invoke(attempt_messages)
                    if isinstance(result, schema):
                        if label == "fallback" or attempt > 1:
                            notes.append(
                                f"Structured output succeeded on {label} model (attempt {attempt})."
                            )
                        return result, notes
                    # Some model adapters return a dict when include_raw isn't used
                    if isinstance(result, dict):
                        validated = schema.model_validate(result)
                        if label == "fallback" or attempt > 1:
                            notes.append(
                                f"Structured output succeeded on {label} model (attempt {attempt})."
                            )
                        return validated, notes
                    raise OutputParserException(
                        f"Expected {schema.__name__}, got {type(result).__name__}"
                    )
                except (ValidationError, OutputParserException, ValueError, TypeError) as exc:
                    last_exc = exc
                    logger.warning(
                        "Malformed structured output (%s attempt %d/%d): %s",
                        label,
                        attempt,
                        self._max_attempts_per_model,
                        exc,
                    )
                    if attempt < self._max_attempts_per_model:
                        extra = repair_hint or (
                            f"Your previous output failed {schema.__name__} validation ({exc}). "
                            "Return strictly valid schema fields only."
                        )
                        attempt_messages = [*messages, ("user", extra)]
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "LLM call failed (%s attempt %d/%d): %s",
                        label,
                        attempt,
                        self._max_attempts_per_model,
                        exc,
                    )
                    if attempt < self._max_attempts_per_model and self._backoff_seconds > 0:
                        wait = self._backoff_seconds * attempt
                        match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                        if match:
                            wait = max(wait, min(float(match.group(1)) + 1.0, 25.0))
                        elif "503" in str(exc) or "UNAVAILABLE" in str(exc):
                            wait = max(wait, 3.0 * attempt)
                        time.sleep(wait)

            notes.append(f"{label} model failed after {self._max_attempts_per_model} attempts.")

        raise LLMInvocationError(
            f"All structured output attempts failed for {schema.__name__}: {last_exc}"
        )
