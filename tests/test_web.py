"""Tests for the FastAPI minimal web UI and API pause/resume lifecycle."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from talent_scout.cli import build_parser
from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph
from talent_scout.llm import StructuredLLMRunner
from talent_scout.store import PersistentInMemoryStore
from talent_scout.web import create_app
from tests.test_graph import FakeAdzunaClient, ScriptedChatModel, _make_structured_handler


def test_web_api_two_pauses_and_store_preferences(tmp_path):
    settings = Settings(min_postings_threshold=5, default_target_postings=15, analysis_batch_size=10)
    store = PersistentInMemoryStore(tmp_path / "web_store.json")

    def tool_calls_fn(_messages):
        return [
            {
                "id": "tc-1",
                "name": "search_adzuna_jobs",
                "args": {
                    "query": "Software Engineer",
                    "location": "Austin, TX",
                    "country": "us",
                    "page": 1,
                    "results_per_page": 15,
                    "max_days_old": 30,
                },
            }
        ]

    model = ScriptedChatModel(_make_structured_handler(is_clear=False), tool_calls_fn)
    runner = StructuredLLMRunner(primary_model=model, fallback_model=model, settings=settings)
    graph = build_scout_graph(
        settings=settings,
        llm_runner=runner,
        adzuna_client=FakeAdzunaClient(total_count=12),
        checkpointer=MemorySaver(),
        store=store,
    )
    app = create_app(settings=settings, graph=graph, store=store)
    client = TestClient(app)

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert 'id="gemini_api_key"' in html_resp.text
    assert client.get("/api/health").status_code == 200
    assert "mermaid" in client.get("/api/graph/mermaid").json()

    start_resp = client.post(
        "/api/runs",
        json={
            "role": "Engineer",
            "location": "Texas",
            "user_id": "web-user",
            "gemini_api_key": "custom-ui-key",
        },
    )
    assert start_resp.status_code == 200
    d1 = start_resp.json()
    assert d1["status"] == "interrupted"
    assert d1["interrupt"]["pause_type"] == "clarification"
    tid = d1["thread_id"]
    assert app.state.thread_api_keys[tid] == "custom-ui-key"

    res_clarify = client.post(
        f"/api/runs/{tid}/resume",
        json={"resume": {"answers": ["Software Engineer", "Austin, TX"]}},
    )
    d2 = res_clarify.json()
    assert d2["status"] == "interrupted"
    assert d2["interrupt"]["pause_type"] == "search_plan_approval"

    res_plan = client.post(
        f"/api/runs/{tid}/resume",
        json={"resume": {"approved": True, "edits": {"currency": "GBP"}}},
    )
    d3 = res_plan.json()
    assert d3["status"] == "completed"
    assert d3["brief"]["currency"] == "GBP"
    assert "Talent Market Brief" in d3["brief_markdown"]
    assert tid not in app.state.thread_api_keys

    pref_resp = client.get("/api/preferences/web-user").json()
    assert pref_resp["preferences"]["currency"] == "GBP"


def test_web_requires_gemini_key_when_env_missing(tmp_path):
    settings = Settings(gemini_api_key="", google_api_key="", store_persist_path=str(tmp_path / "s.json"))
    app = create_app(settings=settings, store=PersistentInMemoryStore(tmp_path / "s.json"))
    client = TestClient(app)

    resp = client.post("/api/runs", json={"role": "Data Analyst", "location": "Bangalore"})
    assert resp.status_code == 400
    assert "Gemini API key is required" in resp.json()["detail"]


def test_cli_parser_supports_gemini_api_key():
    args = build_parser().parse_args(
        ["--role", "Data Analyst", "--location", "Bangalore", "--gemini-api-key", "abc-123"]
    )
    assert args.gemini_api_key == "abc-123"
