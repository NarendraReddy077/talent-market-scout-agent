"""Tests for Adzuna client, normalization, deduplication, and @tool wrapper."""

from __future__ import annotations

import json
import httpx

from talent_scout.tools.adzuna import (
    AdzunaClient,
    deduplicate_postings,
    make_adzuna_search_tool,
    normalize_adzuna_item,
)


def test_normalize_and_deduplicate_postings():
    raw_items = [
        {
            "id": "101",
            "title": "Data Analyst",
            "company": {"display_name": "Acme Corp"},
            "location": {"display_name": "Bangalore, Karnataka"},
            "description": "SQL, Python, PowerBI required.",
            "salary_min": 800000,
            "salary_max": 1200000,
            "salary_is_predicted": "0",
            "created": "2026-12-10T10:00:00Z",
        },
        # Duplicate by ID
        {
            "id": "101",
            "title": "Data Analyst",
            "company": {"display_name": "Acme Corp"},
            "location": {"display_name": "Bangalore, Karnataka"},
            "description": "SQL, Python, PowerBI required.",
        },
        # Duplicate by normalized fingerprint (different id, punctuation difference)
        {
            "id": "999",
            "title": "Data Analyst!",
            "company": {"display_name": "Acme Corp."},
            "location": {"display_name": "Bangalore Karnataka"},
            "description": "Duplicate job reposted.",
        },
        # Distinct hourly posting
        {
            "id": "102",
            "title": "Junior Data Analyst",
            "company": {"display_name": "Beta Labs"},
            "location": {"display_name": "Austin, TX"},
            "description": "Hourly contract",
            "salary_min": 35,
            "salary_max": 45,
            "salary_is_predicted": "0",
        },
    ]
    postings = [
        normalize_adzuna_item(raw_items[0], "in", "Data Analyst"),
        normalize_adzuna_item(raw_items[1], "in", "Data Analyst"),
        normalize_adzuna_item(raw_items[2], "in", "Analytics"),
        normalize_adzuna_item(raw_items[3], "us", "Data Analyst"),
    ]
    deduped = deduplicate_postings(postings)
    assert len(deduped) == 2
    assert deduped[0].salary_period == "annual"
    assert deduped[1].salary_period == "hourly"


def test_adzuna_client_handles_rate_limit_and_success():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, text="Rate limit exceeded")
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "555",
                        "title": "Senior Data Analyst",
                        "company": {"display_name": "FinTech Co"},
                        "location": {"display_name": "Bangalore"},
                        "description": "PostgreSQL and Python.",
                        "salary_min": 1500000,
                        "salary_max": 2000000,
                        "salary_is_predicted": "0",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = AdzunaClient(
            app_id="test_id",
            app_key="test_key",
            max_retries=1,
            backoff_seconds=0.0,
            http_client=http_client,
        )
        tool = make_adzuna_search_tool(client)
        raw_out = tool.invoke({"query": "Data Analyst", "location": "Bangalore", "country": "in"})
        parsed = json.loads(raw_out)

    assert parsed["ok"] is True
    assert parsed["returned"] == 1
    assert parsed["postings"][0]["posting_id"] == "555"


def test_adzuna_client_missing_keys_and_bad_country():
    client_no_keys = AdzunaClient(app_id="", app_key="")
    res1 = client_no_keys.search(query="Data Analyst", country="us")
    assert res1["ok"] is False
    assert "not configured" in res1["error"]

    client = AdzunaClient(app_id="id", app_key="key")
    res2 = client.search(query="Data Analyst", country="zz")
    assert res2["ok"] is False
    assert "Unsupported" in res2["error"]
