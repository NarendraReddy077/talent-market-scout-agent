"""Adzuna Jobs API client and LangChain @tool wrapper with retry and deduplication."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from langchain_core.tools import BaseTool, tool

from talent_scout.schemas import JobPosting

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

SUPPORTED_COUNTRIES: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
    "br": "BRL",
    "pl": "PLN",
    "ch": "CHF",
    "mx": "MXN",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "be": "EUR",
    "it": "EUR",
    "es": "EUR",
}


def default_currency_for_country(country_code: str) -> str:
    """Return the default ISO currency code for an Adzuna country code."""
    return SUPPORTED_COUNTRIES.get((country_code or "us").lower(), "USD")


def _compute_days_old(created_at: Optional[str]) -> Optional[int]:
    if not created_at:
        return None
    try:
        dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = datetime.now(timezone.utc) - dt
        return max(0, delta.days)
    except ValueError:
        return None


def _infer_salary_period(
    salary_min: Optional[float],
    salary_max: Optional[float],
    country_code: str,
) -> str:
    val = salary_min or salary_max
    if val is None or val <= 0:
        return "unknown"
    if val < 250:
        return "hourly"
    if country_code.lower() == "in":
        if val >= 100_000:
            return "annual"
        if 8_000 <= val < 100_000:
            return "monthly"
        return "unknown"
    if val >= 12_000:
        return "annual"
    if 1_000 <= val < 12_000:
        return "monthly"
    return "unknown"


def normalize_adzuna_item(
    raw: dict[str, Any],
    country_code: str,
    source_query: str = "",
) -> JobPosting:
    """Convert a single raw Adzuna JSON result into a canonical JobPosting."""
    company_obj = raw.get("company") or {}
    company = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else str(company_obj)
    ) or "Undisclosed"

    loc_obj = raw.get("location") or {}
    location = (
        loc_obj.get("display_name") if isinstance(loc_obj, dict) else str(loc_obj)
    ) or ""

    cat_obj = raw.get("category") or {}
    category = cat_obj.get("label") if isinstance(cat_obj, dict) else None

    s_min = raw.get("salary_min")
    s_max = raw.get("salary_max")
    salary_min = float(s_min) if s_min is not None else None
    salary_max = float(s_max) if s_max is not None else None

    is_pred_raw = raw.get("salary_is_predicted", False)
    salary_is_predicted = str(is_pred_raw).lower() in {"1", "true", "yes"}

    created_at = raw.get("created")
    posting_id = str(raw.get("id") or "") or f"{raw.get('title','')}-{company}-{location}"

    return JobPosting(
        posting_id=posting_id,
        title=str(raw.get("title") or "Untitled Role").strip(),
        company=company.strip(),
        location=location.strip(),
        description=str(raw.get("description") or "").strip(),
        created_at=created_at,
        days_old=_compute_days_old(created_at),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=salary_is_predicted,
        salary_currency=default_currency_for_country(country_code),
        salary_period=_infer_salary_period(salary_min, salary_max, country_code),
        contract_type=raw.get("contract_type"),
        contract_time=raw.get("contract_time"),
        category=category,
        redirect_url=raw.get("redirect_url"),
        source_query=source_query,
    )


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate postings by ID or normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for p in postings:
        pid = p.posting_id.strip()
        fp = (_norm_key(p.title), _norm_key(p.company), _norm_key(p.location))
        if (pid and pid in seen_ids) or fp in seen_fingerprints:
            continue
        if pid:
            seen_ids.add(pid)
        seen_fingerprints.add(fp)
        unique.append(p)
    return unique


class AdzunaClient:
    """Resilient HTTP client for the Adzuna Jobs Search API."""

    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.app_id = app_id
        self.app_key = app_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._http_client = http_client

    def search(
        self,
        *,
        query: str,
        location: str = "",
        country: str = "us",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> dict[str, Any]:
        """Query Adzuna Jobs API and return structured JSON payload with error handling."""
        if not self.app_id or not self.app_key:
            return {
                "ok": False,
                "error": "ADZUNA_APP_ID or ADZUNA_APP_KEY is not configured.",
                "country": country,
                "total_available": 0,
                "postings": [],
            }

        cc = (country or "us").lower().strip()
        if cc not in SUPPORTED_COUNTRIES:
            return {
                "ok": False,
                "error": f"Unsupported Adzuna country code '{cc}'. Supported: {sorted(SUPPORTED_COUNTRIES)}",
                "country": cc,
                "total_available": 0,
                "postings": [],
            }

        safe_page = max(1, int(page))
        safe_rpp = min(50, max(1, int(results_per_page)))
        safe_days = min(365, max(1, int(max_days_old)))

        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": safe_rpp,
            "what": query.strip(),
            "max_days_old": safe_days,
        }
        clean_loc = (location or "").strip()
        if clean_loc and clean_loc.lower() not in {"remote", "anywhere", "global", "any"}:
            params["where"] = clean_loc

        url = f"{ADZUNA_BASE_URL}/{cc}/search/{safe_page}"
        last_error = "Unknown Adzuna error"

        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.get(url, params=params, timeout=self.timeout_seconds)
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.get(url, params=params)

                if resp.status_code == 200:
                    payload = resp.json()
                    raw_results = payload.get("results") or []
                    postings = [
                        normalize_adzuna_item(item, cc, source_query=query).model_dump()
                        for item in raw_results
                    ]
                    return {
                        "ok": True,
                        "error": None,
                        "country": cc,
                        "query": query,
                        "location": clean_loc,
                        "page": safe_page,
                        "total_available": int(payload.get("count") or len(postings)),
                        "returned": len(postings),
                        "postings": postings,
                    }

                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    retry_after = resp.headers.get("Retry-After")
                    wait = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else self.backoff_seconds * (attempt + 1)
                    )
                    last_error = f"Adzuna HTTP {resp.status_code}: {resp.text[:200]}"
                    logger.warning("%s (attempt %d)", last_error, attempt + 1)
                    if attempt < self.max_retries:
                        time.sleep(min(wait, 5.0))
                        continue
                else:
                    return {
                        "ok": False,
                        "error": f"Adzuna HTTP {resp.status_code}: {resp.text[:200]}",
                        "country": cc,
                        "total_available": 0,
                        "postings": [],
                    }
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_error = f"Adzuna request error: {exc}"
                logger.warning("%s (attempt %d)", last_error, attempt + 1)
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * (attempt + 1))

        return {
            "ok": False,
            "error": last_error,
            "country": cc,
            "total_available": 0,
            "postings": [],
        }


def make_adzuna_search_tool(client: AdzunaClient) -> BaseTool:
    """Create a LangChain @tool bound to the given AdzunaClient instance."""

    @tool("search_adzuna_jobs")
    def search_adzuna_jobs(
        query: str,
        location: str = "",
        country: str = "us",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> str:
        """Search live job postings from the Adzuna Jobs API.

        Args:
            query: Job title or keyword query (e.g., "Data Analyst").
            location: City, region, or state string (e.g., "Bangalore", "Austin, TX").
            country: 2-letter Adzuna country code (e.g., "us", "in", "gb", "ca", "au").
            page: 1-based result page number.
            results_per_page: Number of postings per page (1 to 50).
            max_days_old: Filter postings created within this many days (1 to 365).
        """
        result = client.search(
            query=query,
            location=location,
            country=country,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
        )
        return json.dumps(result)

    return search_adzuna_jobs
