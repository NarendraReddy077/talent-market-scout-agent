"""End-to-end LangGraph workflow tests covering HITL interrupts, Store, Send batching, and edge cases."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph
from talent_scout.llm import StructuredLLMRunner
from talent_scout.schemas import (
    BatchExtractionOutput,
    BriefDraftOutput,
    BriefInsight,
    BriefRecommendations,
    ClarificationNormalization,
    ClarityAssessment,
    ExtractedPostingSignal,
    HiringOutlook,
    HiringRequest,
    SearchPlan,
)
from talent_scout.store import PersistentInMemoryStore, load_user_preferences
from talent_scout.tools.adzuna import AdzunaClient


class _ScriptedStructuredRunnable:
    def __init__(self, schema, handler):
        self._schema = schema
        self._handler = handler

    def invoke(self, messages):
        return self._handler(self._schema, messages)


class _ScriptedToolModel:
    def __init__(self, tool_calls_fn):
        self._tool_calls_fn = tool_calls_fn

    def invoke(self, messages):
        return AIMessage(content="", tool_calls=self._tool_calls_fn(messages))


class ScriptedChatModel:
    """Deterministic chat model supporting both with_structured_output and bind_tools."""

    def __init__(self, structured_handler, tool_calls_fn):
        self._structured_handler = structured_handler
        self._tool_calls_fn = tool_calls_fn

    def with_structured_output(self, schema):
        return _ScriptedStructuredRunnable(schema, self._structured_handler)

    def bind_tools(self, _tools):
        return _ScriptedToolModel(self._tool_calls_fn)


class FakeAdzunaClient(AdzunaClient):
    """In-memory AdzunaClient returning deterministic job postings."""

    def __init__(self, total_count: int = 20):
        super().__init__(app_id="test", app_key="test")
        self.total_count = total_count
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "query": query,
                "location": location,
                "country": country,
                "page": page,
                "max_days_old": max_days_old,
            }
        )
        start = (page - 1) * results_per_page
        end = min(self.total_count, start + results_per_page)
        postings = []
        for idx in range(start, end):
            postings.append(
                {
                    "posting_id": f"{country}-{idx}",
                    "title": f"{query} #{idx}",
                    "company": f"Employer {idx % 4}",
                    "location": location or "Remote",
                    "description": "Requires SQL, Postgres, Python, and Power BI.",
                    "created_at": "2026-12-10T00:00:00Z",
                    "days_old": 3,
                    "salary_min": 80000 + (idx % 5) * 5000,
                    "salary_max": 100000 + (idx % 5) * 5000,
                    "salary_is_predicted": False,
                    "salary_currency": "INR" if country == "in" else "USD",
                    "salary_period": "annual",
                }
            )
        return {
            "ok": True,
            "error": None,
            "country": country,
            "total_available": self.total_count,
            "returned": len(postings),
            "postings": postings,
        }


def _make_structured_handler(is_clear: bool = True):
    import json

    def handler(schema, messages):
        content = messages[-1].content
        if schema is ClarityAssessment:
            if is_clear:
                return ClarityAssessment(
                    is_clear=True,
                    ambiguity_reasons=[],
                    clarifying_questions=[],
                    inferred_country_code="in",
                    inferred_currency="INR",
                )
            return ClarityAssessment(
                is_clear=False,
                ambiguity_reasons=["'Engineer' can mean software, civil, or mechanical; 'Texas' is a whole state."],
                clarifying_questions=[
                    "Which engineering discipline (e.g., Software, Civil, Mechanical)?",
                    "Should we search a specific city like Austin or all of Texas?",
                ],
                inferred_country_code="us",
                inferred_currency="USD",
            )
        if schema is ClarificationNormalization:
            payload = json.loads(content)
            ans_text = " ".join(payload.get("user_answers") or []).lower()
            vague = "idk" in ans_text or "whatever" in ans_text
            return ClarificationNormalization(
                refined_role="Software Engineer",
                refined_location="Austin, TX" if not vague else "Texas",
                country_code="us",
                currency="USD",
                answers_were_vague=vague,
                assumptions_made=(
                    ["User gave vague answer; defaulted 'Engineer' to 'Software Engineer'."]
                    if vague
                    else []
                ),
            )
        if schema is SearchPlan:
            payload = json.loads(content)
            return SearchPlan(
                primary_role=payload["role"],
                title_variants=[payload["role"], f"Senior {payload['role']}"],
                location=payload["location"],
                country_code=payload["inferred_country_code"],
                max_days_old=30,
                target_postings=payload["default_target_postings"],
                currency=payload["preferred_currency"],
            )
        if schema is BatchExtractionOutput:
            payload = json.loads(content)
            sigs = [
                ExtractedPostingSignal(
                    posting_id=p["posting_id"],
                    is_relevant=True,
                    canonical_skills=["SQL", "Postgres", "Python"],
                )
                for p in payload["postings"]
            ]
            return BatchExtractionOutput(signals=sigs)
        if schema is BriefDraftOutput:
            payload = json.loads(content)
            m = payload["merged_metrics"]
            return BriefDraftOutput(
                summary=(
                    f"Analysed {m['relevant_count']} relevant {payload['role']} postings in {payload['location']}. "
                    f"Pay is disclosed in {m['pay_disclosure_share']*100:.0f}% of listings."
                ),
                insights=[
                    BriefInsight(
                        dimension="Demand & Volume",
                        finding=f"{m['relevant_count']} active postings observed.",
                        confidence="High",
                        supporting_postings=m["relevant_count"],
                    ),
                    BriefInsight(
                        dimension="Compensation",
                        finding=f"Median annual pay is {m['target_currency']} {m['salary_median_annual']}.",
                        confidence="High",
                        supporting_postings=m["pay_disclosed_count"],
                    ),
                    BriefInsight(
                        dimension="Skills",
                        finding="SQL and PostgreSQL are top skills.",
                        confidence="High",
                        supporting_postings=m["relevant_count"],
                    ),
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title=payload["role"],
                    salary_band=f"{m['target_currency']} {m['salary_p25_annual']}-{m['salary_p75_annual']}",
                    top_skills=["SQL", "PostgreSQL", "Python"],
                    rationale="Lead with SQL and PostgreSQL.",
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive",
                    reason="Healthy demand across multiple employers.",
                ),
            )
        raise AssertionError(f"Unexpected schema {schema}")

    return handler


def test_clear_request_skips_clarify_pauses_at_plan_and_batches_over_200(tmp_path):
    settings = Settings(
        min_postings_threshold=15,
        default_target_postings=250,
        analysis_batch_size=50,
    )
    store = PersistentInMemoryStore(tmp_path / "store.json")
    batch_invocations = {"count": 0}

    def structured_handler(schema, messages):
        if schema is BatchExtractionOutput:
            batch_invocations["count"] += 1
        return _make_structured_handler(is_clear=True)(schema, messages)

    def tool_calls_fn(_messages):
        # Simulate fetching 5 pages of 50 = 250 postings (> 200 threshold)
        return [
            {
                "id": f"tc-{p}",
                "name": "search_adzuna_jobs",
                "args": {
                    "query": "Data Analyst",
                    "location": "Bangalore",
                    "country": "in",
                    "page": p,
                    "results_per_page": 50,
                    "max_days_old": 30,
                },
            }
            for p in range(1, 6)
        ]

    model = ScriptedChatModel(structured_handler, tool_calls_fn)
    runner = StructuredLLMRunner(primary_model=model, fallback_model=model, settings=settings)
    adzuna = FakeAdzunaClient(total_count=250)

    graph = build_scout_graph(
        settings=settings,
        llm_runner=runner,
        adzuna_client=adzuna,
        checkpointer=MemorySaver(),
        store=store,
    )
    config = {"configurable": {"thread_id": "clear-250"}}

    # First invoke: should skip clarification and pause at Pause #2 (search_plan_approval)
    res1 = graph.invoke(
        {"raw_request": HiringRequest(role="Data Analyst", location="Bangalore", user_id="csm1")},
        config=config,
    )
    assert "__interrupt__" in res1
    intr = res1["__interrupt__"][0].value
    assert intr["pause_type"] == "search_plan_approval"

    # Resume with plan approval & currency preference
    res2 = graph.invoke(
        Command(resume={"approved": True, "edits": {"currency": "INR", "target_postings": 250}}),
        config=config,
    )
    assert "__interrupt__" not in res2
    brief = res2["market_brief"]
    assert brief.metrics.total_fetched == 250
    assert brief.metrics.relevant_count == 250
    # 250 postings / 50 per batch = 5 parallel Send batches
    assert batch_invocations["count"] == 5
    # Verify Store persisted currency preference
    assert load_user_preferences(store, "csm1")["currency"] == "INR"
    assert "Talent Market Brief: Data Analyst" in res2["brief_markdown"]


def test_ambiguous_request_triggers_clarification_then_plan_edit(tmp_path):
    settings = Settings(min_postings_threshold=10, default_target_postings=20, analysis_batch_size=10)
    store = PersistentInMemoryStore(tmp_path / "store.json")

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
                    "results_per_page": 20,
                    "max_days_old": 30,
                },
            }
        ]

    model = ScriptedChatModel(_make_structured_handler(is_clear=False), tool_calls_fn)
    runner = StructuredLLMRunner(primary_model=model, fallback_model=model, settings=settings)
    adzuna = FakeAdzunaClient(total_count=20)

    graph = build_scout_graph(
        settings=settings,
        llm_runner=runner,
        adzuna_client=adzuna,
        checkpointer=MemorySaver(),
        store=store,
    )
    config = {"configurable": {"thread_id": "ambig-1"}}

    # Pause #1: Clarification
    res1 = graph.invoke(
        {"raw_request": HiringRequest(role="Engineer", location="Texas", user_id="csm2")},
        config=config,
    )
    intr1 = res1["__interrupt__"][0].value
    assert intr1["pause_type"] == "clarification"
    assert 1 <= len(intr1["questions"]) <= 3

    # Resume Pause #1 -> Pause #2 (search_plan_approval)
    res2 = graph.invoke(
        Command(resume={"answers": ["Software Engineer", "Austin, TX"]}),
        config=config,
    )
    intr2 = res2["__interrupt__"][0].value
    assert intr2["pause_type"] == "search_plan_approval"
    assert intr2["search_plan"]["primary_role"] == "Software Engineer"

    # Resume Pause #2 -> Complete
    res3 = graph.invoke(Command(resume={"approved": True}), config=config)
    brief = res3["market_brief"]
    assert len(brief.run_notes.questions_and_answers) == 2
    assert brief.metrics.relevant_count == 20


def test_broaden_search_stops_after_at_most_two_retries_and_handles_zero_postings(tmp_path):
    settings = Settings(min_postings_threshold=15, default_target_postings=50, analysis_batch_size=40)
    store = PersistentInMemoryStore(tmp_path / "store.json")

    def tool_calls_fn(_messages):
        return [
            {
                "id": "tc-1",
                "name": "search_adzuna_jobs",
                "args": {
                    "query": "Data Analyst",
                    "location": "Tiny Village",
                    "country": "us",
                    "page": 1,
                    "results_per_page": 50,
                    "max_days_old": 30,
                },
            }
        ]

    model = ScriptedChatModel(_make_structured_handler(is_clear=True), tool_calls_fn)
    runner = StructuredLLMRunner(primary_model=model, fallback_model=model, settings=settings)
    adzuna = FakeAdzunaClient(total_count=0)

    graph = build_scout_graph(
        settings=settings,
        llm_runner=runner,
        adzuna_client=adzuna,
        checkpointer=MemorySaver(),
        store=store,
    )
    config = {"configurable": {"thread_id": "zero-1"}}

    res1 = graph.invoke(
        {"raw_request": HiringRequest(role="Data Analyst", location="Tiny Village")},
        config=config,
    )
    assert res1["__interrupt__"][0].value["pause_type"] == "search_plan_approval"

    res2 = graph.invoke(Command(resume={"approved": True}), config=config)
    brief = res2["market_brief"]
    assert brief.run_notes.search_retries_used == 2
    assert brief.metrics.relevant_count == 0
    assert brief.hiring_outlook.rating == "Hard to fill"
    assert all(ins.confidence == "Low" for ins in brief.insights)


def test_vague_clarification_answer_and_store_reuse_and_empty_tool_call_fallback(tmp_path):
    settings = Settings(min_postings_threshold=5, default_target_postings=15, analysis_batch_size=10)
    store_path = tmp_path / "store_reuse.json"
    store1 = PersistentInMemoryStore(store_path)

    # Model intentionally returns 0 tool calls so direct @tool fallback is exercised
    model = ScriptedChatModel(_make_structured_handler(is_clear=False), lambda _msgs: [])
    runner = StructuredLLMRunner(primary_model=model, fallback_model=model, settings=settings)
    adzuna = FakeAdzunaClient(total_count=10)

    graph1 = build_scout_graph(
        settings=settings,
        llm_runner=runner,
        adzuna_client=adzuna,
        checkpointer=MemorySaver(),
        store=store1,
    )
    cfg1 = {"configurable": {"thread_id": "vague-1"}}
    r1 = graph1.invoke(
        {"raw_request": HiringRequest(role="Engineer", location="Texas", user_id="repeat-csm")},
        config=cfg1,
    )
    assert r1["__interrupt__"][0].value["pause_type"] == "clarification"

    r2 = graph1.invoke(Command(resume={"answers": ["idk whatever"]}), config=cfg1)
    assert r2["__interrupt__"][0].value["pause_type"] == "search_plan_approval"

    r3 = graph1.invoke(
        Command(resume={"approved": True, "edits": {"currency": "EUR"}}),
        config=cfg1,
    )
    brief = r3["market_brief"]
    assert brief.metrics.relevant_count == 10
    assert any("vague answer" in a.lower() for a in brief.run_notes.assumptions_made)
    assert any("no tool calls" in a.lower() for a in brief.run_notes.assumptions_made)

    # Second run on a fresh Store instance for the same user_id should auto-apply EUR
    store2 = PersistentInMemoryStore(store_path)
    model_clear = ScriptedChatModel(_make_structured_handler(is_clear=True), lambda _msgs: [])
    runner_clear = StructuredLLMRunner(primary_model=model_clear, fallback_model=model_clear, settings=settings)
    graph2 = build_scout_graph(
        settings=settings,
        llm_runner=runner_clear,
        adzuna_client=adzuna,
        checkpointer=MemorySaver(),
        store=store2,
    )
    cfg2 = {"configurable": {"thread_id": "repeat-2"}}
    r_next = graph2.invoke(
        {"raw_request": HiringRequest(role="Data Analyst", location="Berlin", user_id="repeat-csm")},
        config=cfg2,
    )
    plan_intr = r_next["__interrupt__"][0].value
    assert plan_intr["pause_type"] == "search_plan_approval"
    assert plan_intr["search_plan"]["currency"] == "EUR"


def test_review_phase_target_postings_caps_and_paginates(tmp_path):
    """Updating target_postings in Pause #2 should cap over-fetching and paginate when >50."""
    # Case 1: User lowers target_postings to 20 even when LLM calls results_per_page=50 across variants
    settings_low = Settings(min_postings_threshold=10, default_target_postings=50, analysis_batch_size=40)
    store_low = PersistentInMemoryStore(tmp_path / "store_low.json")

    def overfetching_tool_calls(_messages):
        return [
            {
                "id": "tc-1",
                "name": "search_adzuna_jobs",
                "args": {
                    "query": "Data Analyst",
                    "location": "Bangalore",
                    "country": "in",
                    "page": 1,
                    "results_per_page": 50,
                    "max_days_old": 30,
                },
            },
            {
                "id": "tc-2",
                "name": "search_adzuna_jobs",
                "args": {
                    "query": "Senior Data Analyst",
                    "location": "Bangalore",
                    "country": "in",
                    "page": 1,
                    "results_per_page": 50,
                    "max_days_old": 30,
                },
            },
        ]

    model_low = ScriptedChatModel(_make_structured_handler(is_clear=True), overfetching_tool_calls)
    runner_low = StructuredLLMRunner(primary_model=model_low, fallback_model=model_low, settings=settings_low)
    adzuna_low = FakeAdzunaClient(total_count=120)
    graph_low = build_scout_graph(
        settings=settings_low,
        llm_runner=runner_low,
        adzuna_client=adzuna_low,
        checkpointer=MemorySaver(),
        store=store_low,
    )
    cfg_low = {"configurable": {"thread_id": "cap-20"}}
    graph_low.invoke(
        {"raw_request": HiringRequest(role="Data Analyst", location="Bangalore")},
        config=cfg_low,
    )
    res_low = graph_low.invoke(
        Command(resume={"approved": True, "edits": {"target_postings": 20}}),
        config=cfg_low,
    )
    assert res_low["market_brief"].metrics.total_fetched == 20
    # Stopped after the first call once 20 postings were gathered
    assert len(adzuna_low.calls) == 1

    # Case 2: User raises target_postings to 80 even when LLM only requests page 1 (50 postings)
    settings_high = Settings(min_postings_threshold=15, default_target_postings=50, analysis_batch_size=40)
    store_high = PersistentInMemoryStore(tmp_path / "store_high.json")

    def single_page_tool_call(_messages):
        return [
            {
                "id": "tc-1",
                "name": "search_adzuna_jobs",
                "args": {
                    "query": "Data Analyst",
                    "location": "Bangalore",
                    "country": "in",
                    "page": 1,
                    "results_per_page": 50,
                    "max_days_old": 30,
                },
            }
        ]

    model_high = ScriptedChatModel(_make_structured_handler(is_clear=True), single_page_tool_call)
    runner_high = StructuredLLMRunner(primary_model=model_high, fallback_model=model_high, settings=settings_high)
    adzuna_high = FakeAdzunaClient(total_count=120)
    graph_high = build_scout_graph(
        settings=settings_high,
        llm_runner=runner_high,
        adzuna_client=adzuna_high,
        checkpointer=MemorySaver(),
        store=store_high,
    )
    cfg_high = {"configurable": {"thread_id": "paginate-80"}}
    graph_high.invoke(
        {"raw_request": HiringRequest(role="Data Analyst", location="Bangalore")},
        config=cfg_high,
    )
    res_high = graph_high.invoke(
        Command(resume={"approved": True, "edits": {"target_postings": 80}}),
        config=cfg_high,
    )
    assert res_high["market_brief"].metrics.total_fetched == 80
    assert len(adzuna_high.calls) == 2

