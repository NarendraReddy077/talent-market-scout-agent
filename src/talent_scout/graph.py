"""LangGraph StateGraph definition for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command, Send, interrupt

from talent_scout.analysis import (
    CONFIDENCE_THRESHOLDS_DOC,
    determine_confidence,
    merge_batch_results,
)
from talent_scout.config import Settings, get_settings
from talent_scout.llm import LLMInvocationError, StructuredLLMRunner
from talent_scout.prompts import (
    BATCH_ANALYSIS_SYSTEM_PROMPT,
    BRIEF_SYNTHESIS_SYSTEM_PROMPT,
    CLARITY_SYSTEM_PROMPT,
    FETCH_TOOL_SYSTEM_PROMPT,
    NORMALIZE_CLARIFICATION_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
)
from talent_scout.schemas import (
    BatchAnalysisResult,
    BatchExtractionOutput,
    BriefDraftOutput,
    BriefInsight,
    BriefRecommendations,
    BriefRunNotes,
    ClarificationNormalization,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MergedAnalysis,
    ScoutGraphState,
    SearchPlan,
)
from talent_scout.store import load_user_preferences, save_user_preferences
from talent_scout.tools.adzuna import (
    SUPPORTED_COUNTRIES,
    AdzunaClient,
    deduplicate_postings,
    default_currency_for_country,
    make_adzuna_search_tool,
)

logger = logging.getLogger(__name__)


def _coerce_request(raw: HiringRequest | dict[str, Any]) -> HiringRequest:
    if isinstance(raw, HiringRequest):
        return raw
    return HiringRequest.model_validate(raw)


def _format_clarification_answers(raw_answer: Any) -> list[str]:
    if raw_answer is None:
        return []
    if isinstance(raw_answer, str):
        stripped = raw_answer.strip()
        return [stripped] if stripped else []
    if isinstance(raw_answer, list):
        return [str(item).strip() for item in raw_answer if str(item).strip()]
    if isinstance(raw_answer, dict):
        if "answers" in raw_answer:
            return _format_clarification_answers(raw_answer["answers"])
        return [f"{k}: {v}" for k, v in raw_answer.items() if str(v).strip()]
    return [str(raw_answer).strip()]


def _strip_seniority(role: str, seniority: Optional[str]) -> str:
    words = role.split()
    drop = {"junior", "jr", "jr.", "mid", "mid-level", "senior", "sr", "sr.", "lead", "staff", "principal"}
    if seniority:
        drop.add(seniority.lower())
    filtered = [w for w in words if w.lower() not in drop]
    return " ".join(filtered) if filtered else role


def _broaden_location_text(location: str) -> str:
    parts = [p.strip() for p in location.split(",") if p.strip()]
    if len(parts) >= 2:
        return parts[-1]
    return ""


def _api_key_from_config(config: Optional[RunnableConfig]) -> Optional[str]:
    if not config:
        return None
    configurable = config.get("configurable") or {}
    key = configurable.get("gemini_api_key")
    if isinstance(key, str) and key.strip():
        return key.strip()
    return None


def build_scout_graph(
    *,
    settings: Optional[Settings] = None,
    llm_runner: Optional[StructuredLLMRunner] = None,
    adzuna_client: Optional[AdzunaClient] = None,
    checkpointer: Optional[Any] = None,
    store: Optional[BaseStore] = None,
):
    """Compile the Talent Market Scout LangGraph StateGraph."""
    cfg = settings or get_settings()
    runner = llm_runner or StructuredLLMRunner(settings=cfg)
    client = adzuna_client or AdzunaClient(
        app_id=cfg.adzuna_app_id,
        app_key=cfg.adzuna_app_key,
    )
    adzuna_tool = make_adzuna_search_tool(client)

    def intake_node(state: ScoutGraphState, *, store: Optional[BaseStore] = None) -> dict[str, Any]:
        req = _coerce_request(state["raw_request"])
        prefs = load_user_preferences(store, req.user_id)
        notes: list[str] = []

        if not req.currency and prefs.get("currency"):
            req = req.model_copy(update={"currency": str(prefs["currency"]).upper()})
            notes.append(
                f"Applied saved currency preference '{req.currency}' from LangGraph Store for user '{req.user_id}'."
            )

        return {
            "raw_request": req,
            "user_preferences": prefs,
            "search_retries": 0,
            "postings": [],
            "fetch_errors": [],
            "clarification_questions": [],
            "clarification_answers": [],
            "needs_clarification": False,
            "enough_postings": False,
            "assumptions": notes,
        }

    def assess_clarity_node(
        state: ScoutGraphState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        req = _coerce_request(state["raw_request"])
        notes: list[str] = []
        api_key = _api_key_from_config(config)

        prompt_payload = {
            "role": req.role,
            "location": req.location,
            "seniority": req.seniority,
            "work_mode": req.work_mode,
            "currency": req.currency,
        }
        try:
            clarity, rec_notes = runner.invoke_structured(
                ClarityAssessment,
                [
                    SystemMessage(content=CLARITY_SYSTEM_PROMPT),
                    HumanMessage(content=f"Hiring request:\n{json.dumps(prompt_payload, indent=2)}"),
                ],
                api_key_override=api_key,
            )
            notes.extend(rec_notes)
        except LLMInvocationError as exc:
            notes.append(f"Clarity check fallback used due to LLM error: {exc}")
            clarity = ClarityAssessment(
                is_clear=True,
                ambiguity_reasons=[],
                clarifying_questions=[],
                inferred_country_code="us",
                inferred_currency=req.currency or "USD",
            )

        questions = [q.strip() for q in clarity.clarifying_questions if q.strip()][:3]
        needs = (not clarity.is_clear) and len(questions) > 0

        return {
            "clarity": clarity,
            "clarification_questions": questions,
            "needs_clarification": needs,
            "assumptions": notes,
        }

    def route_after_clarity(state: ScoutGraphState) -> str:
        if state.get("needs_clarification"):
            return "clarify_with_user"
        return "draft_search_plan"

    def clarify_with_user_node(
        state: ScoutGraphState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        req = _coerce_request(state["raw_request"])
        clarity = state.get("clarity") or ClarityAssessment(is_clear=False)
        api_key = _api_key_from_config(config)
        questions = state.get("clarification_questions") or [
            "Could you clarify the exact job specialization and target city?"
        ]

        # HITL Pause #1: wait for user answers via Command(resume=...)
        raw_resume = interrupt(
            {
                "pause_type": "clarification",
                "role": req.role,
                "location": req.location,
                "ambiguity_reasons": clarity.ambiguity_reasons,
                "questions": questions,
            }
        )

        answers = _format_clarification_answers(raw_resume)
        qa_payload = {
            "original_request": req.model_dump(),
            "questions": questions,
            "user_answers": answers,
        }

        notes: list[str] = []
        if not answers:
            notes.append(
                "User provided empty clarification answers; proceeding with original request and broad defaults."
            )
            return {
                "clarification_answers": ["(No details provided; proceeded with defaults)"],
                "assumptions": notes,
            }

        try:
            norm, rec_notes = runner.invoke_structured(
                ClarificationNormalization,
                [
                    SystemMessage(content=NORMALIZE_CLARIFICATION_PROMPT),
                    HumanMessage(content=json.dumps(qa_payload, indent=2)),
                ],
                api_key_override=api_key,
            )
            notes.extend(rec_notes)
        except LLMInvocationError as exc:
            notes.append(f"Clarification normalization fallback used: {exc}")
            joined = "; ".join(answers)
            norm = ClarificationNormalization(
                refined_role=f"{req.role} ({joined})" if len(joined) < 40 else req.role,
                refined_location=req.location,
                seniority=req.seniority,
                work_mode=req.work_mode,
                country_code=clarity.inferred_country_code,
                currency=req.currency or clarity.inferred_currency,
                answers_were_vague=True,
                assumptions_made=["Used raw clarification text directly due to LLM fallback."],
            )

        updated_req = req.model_copy(
            update={
                "role": norm.refined_role.strip() or req.role,
                "location": norm.refined_location.strip() or req.location,
                "seniority": norm.seniority or req.seniority,
                "work_mode": norm.work_mode or req.work_mode,
                "currency": (req.currency or norm.currency).upper(),
            }
        )
        updated_clarity = clarity.model_copy(
            update={
                "inferred_country_code": norm.country_code.lower(),
                "inferred_currency": updated_req.currency or norm.currency.upper(),
            }
        )
        if norm.assumptions_made:
            notes.extend(norm.assumptions_made)

        return {
            "raw_request": updated_req,
            "clarity": updated_clarity,
            "clarification_answers": answers,
            "assumptions": notes,
        }

    def draft_search_plan_node(
        state: ScoutGraphState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        req = _coerce_request(state["raw_request"])
        clarity = state.get("clarity") or ClarityAssessment(is_clear=True)
        notes: list[str] = []
        api_key = _api_key_from_config(config)

        preferred_currency = (
            req.currency
            or state.get("user_preferences", {}).get("currency")
            or clarity.inferred_currency
            or "USD"
        ).upper()

        payload = {
            "role": req.role,
            "location": req.location,
            "seniority": req.seniority,
            "work_mode": req.work_mode,
            "preferred_currency": preferred_currency,
            "inferred_country_code": clarity.inferred_country_code,
            "default_target_postings": cfg.default_target_postings,
        }

        try:
            plan, rec_notes = runner.invoke_structured(
                SearchPlan,
                [
                    SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(payload, indent=2)),
                ],
                api_key_override=api_key,
            )
            notes.extend(rec_notes)
        except LLMInvocationError as exc:
            notes.append(f"Search plan fallback used due to LLM error: {exc}")
            plan = SearchPlan(
                primary_role=req.role,
                title_variants=[req.role],
                location=req.location,
                country_code=clarity.inferred_country_code,
                max_days_old=30,
                target_postings=cfg.default_target_postings,
                currency=preferred_currency,
                seniority=req.seniority,
                work_mode=req.work_mode,
                rationale="Fallback search plan generated deterministically.",
            )

        cc = plan.country_code.lower().strip()
        if cc not in SUPPORTED_COUNTRIES:
            notes.append(
                f"Country code '{cc}' is not supported by Adzuna; defaulted to 'us'."
            )
            cc = "us"

        final_currency = (req.currency or plan.currency or default_currency_for_country(cc)).upper()
        variants = list(dict.fromkeys([v.strip() for v in plan.title_variants if v.strip()]))
        if not variants:
            variants = [req.role]

        plan = plan.model_copy(
            update={
                "country_code": cc,
                "currency": final_currency,
                "title_variants": variants[:5],
                "target_postings": max(10, min(250, plan.target_postings or cfg.default_target_postings)),
            }
        )

        return {
            "search_plan": plan,
            "assumptions": notes,
        }

    def approve_search_plan_node(
        state: ScoutGraphState, *, store: Optional[BaseStore] = None
    ) -> dict[str, Any]:
        req = _coerce_request(state["raw_request"])
        plan = state["search_plan"]
        notes: list[str] = []

        # HITL Pause #2: allow user to approve or edit the search plan before calling Adzuna
        resume_val = interrupt(
            {
                "pause_type": "search_plan_approval",
                "search_plan": plan.model_dump(),
            }
        )

        updated_plan = plan
        if isinstance(resume_val, dict):
            edits = resume_val.get("edits") if "edits" in resume_val else resume_val.get("search_plan")
            if edits is None and any(k in resume_val for k in SearchPlan.model_fields):
                edits = resume_val
            if isinstance(edits, dict) and edits:
                merged_data = plan.model_dump()
                for k, v in edits.items():
                    if k in SearchPlan.model_fields and v is not None:
                        merged_data[k] = v
                if isinstance(merged_data.get("title_variants"), str):
                    merged_data["title_variants"] = [
                        t.strip() for t in merged_data["title_variants"].split(",") if t.strip()
                    ]
                updated_plan = SearchPlan.model_validate(merged_data)
                notes.append("User edited and approved the search plan before fetching.")

        if updated_plan.country_code.lower() not in SUPPORTED_COUNTRIES:
            notes.append(
                f"Edited country code '{updated_plan.country_code}' unsupported; defaulted to 'us'."
            )
            updated_plan = updated_plan.model_copy(update={"country_code": "us"})

        # Persist currency preference to LangGraph Store across runs
        save_user_preferences(
            store,
            req.user_id,
            {
                "currency": updated_plan.currency.upper(),
                "last_country_code": updated_plan.country_code.lower(),
            },
        )

        return {
            "search_plan": updated_plan,
            "assumptions": notes,
        }

    def fetch_postings_node(
        state: ScoutGraphState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        plan = state["search_plan"]
        existing_postings = list(state.get("postings") or [])
        errors = list(state.get("fetch_errors") or [])
        notes: list[str] = []
        api_key = _api_key_from_config(config)

        tool_calls_to_run: list[dict[str, Any]] = []
        try:
            model_with_tools = runner.get_primary_model(api_key_override=api_key).bind_tools(
                [adzuna_tool]
            )
            ai_msg = model_with_tools.invoke(
                [
                    SystemMessage(content=FETCH_TOOL_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Approved SearchPlan (retry #{state.get('search_retries', 0)}):\n"
                            f"{plan.model_dump_json(indent=2)}\n"
                            f"Already collected {len(existing_postings)} postings."
                        )
                    ),
                ]
            )
            for tc in getattr(ai_msg, "tool_calls", []) or []:
                if tc.get("name") == "search_adzuna_jobs" and isinstance(tc.get("args"), dict):
                    tool_calls_to_run.append(tc["args"])
        except Exception as exc:
            logger.warning("Tool-calling invocation failed, using direct tool fallback: %s", exc)
            notes.append(f"Model tool-calling fallback used during fetch: {exc}")

        if not tool_calls_to_run:
            notes.append("Model emitted no tool calls; executed planned Adzuna queries directly.")
            pages_needed = max(1, (plan.target_postings + 49) // 50)
            for page_num in range(1, min(pages_needed, 5) + 1):
                for variant in plan.title_variants[:2]:
                    tool_calls_to_run.append(
                        {
                            "query": variant,
                            "location": plan.location,
                            "country": plan.country_code,
                            "page": page_num,
                            "results_per_page": min(50, plan.target_postings),
                            "max_days_old": plan.max_days_old,
                        }
                    )

        newly_fetched: list[JobPosting] = []
        max_calls = 6
        calls_made = 0
        # Track queries that still have more Adzuna pages available if target_postings > 50
        paginatable_queries: list[dict[str, Any]] = []
        seen_query_pages: set[tuple[str, str, str, int, int]] = set()

        def _current_combined() -> list[JobPosting]:
            return deduplicate_postings([*existing_postings, *newly_fetched])

        def _run_adzuna_call(call_args: dict[str, Any], remaining: int) -> None:
            nonlocal calls_made
            sanitized = dict(call_args)
            requested_rpp = min(50, max(1, int(sanitized.get("results_per_page") or 50)))
            page_num = max(1, int(sanitized.get("page") or 1))
            sanitized["page"] = page_num
            # Keep page > 1 offsets aligned with Adzuna's (page - 1) * results_per_page paging;
            # single-page (page == 1) requests can be capped directly to `remaining`.
            sanitized["results_per_page"] = (
                min(requested_rpp, remaining) if page_num == 1 else requested_rpp
            )

            q_key = (
                str(sanitized.get("query") or "").strip().lower(),
                str(sanitized.get("location") or "").strip().lower(),
                str(sanitized.get("country") or plan.country_code).strip().lower(),
                page_num,
                int(sanitized.get("max_days_old") or plan.max_days_old),
            )
            if q_key in seen_query_pages:
                return
            seen_query_pages.add(q_key)
            calls_made += 1

            try:
                raw_json = adzuna_tool.invoke(sanitized)
                parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            except Exception as exc:
                errors.append(f"Tool execution failed for {sanitized}: {exc}")
                return

            if not parsed.get("ok"):
                err_msg = parsed.get("error") or "Unknown Adzuna API failure"
                errors.append(str(err_msg))
                return

            batch_postings: list[JobPosting] = []
            for item in parsed.get("postings") or []:
                try:
                    batch_postings.append(JobPosting.model_validate(item))
                except Exception:
                    continue
            newly_fetched.extend(batch_postings)

            total_avail = int(parsed.get("total_available") or 0)
            returned = len(batch_postings)
            if returned > 0 and (returned >= sanitized["results_per_page"] or total_avail > page_num * sanitized["results_per_page"]):
                paginatable_queries.append(
                    {
                        **sanitized,
                        "page": page_num + 1,
                    }
                )

        for args in tool_calls_to_run:
            if calls_made >= max_calls:
                break
            remaining = plan.target_postings - len(_current_combined())
            if remaining <= 0:
                break
            _run_adzuna_call(args, remaining)

        # If target_postings still isn't met and Adzuna has more pages, paginate up to max_calls
        while calls_made < max_calls and paginatable_queries:
            remaining = plan.target_postings - len(_current_combined())
            if remaining <= 0:
                break
            next_call = paginatable_queries.pop(0)
            before_count = len(newly_fetched)
            _run_adzuna_call(next_call, remaining)
            if len(newly_fetched) == before_count:
                continue

        combined = _current_combined()[: plan.target_postings]
        threshold = min(cfg.min_postings_threshold, plan.target_postings)
        enough = len(combined) >= threshold

        return {
            "postings": combined,
            "fetch_errors": errors,
            "enough_postings": enough,
            "assumptions": notes,
        }

    def route_after_fetch(state: ScoutGraphState) -> str:
        if state.get("enough_postings"):
            return "dispatch_analysis"
        if state.get("search_retries", 0) < cfg.max_search_retries:
            return "broaden_search"
        return "dispatch_analysis"

    def broaden_search_node(state: ScoutGraphState) -> dict[str, Any]:
        plan = state["search_plan"]
        retry_num = state.get("search_retries", 0) + 1
        notes: list[str] = []

        if retry_num == 1:
            relaxed_role = _strip_seniority(plan.primary_role, plan.seniority)
            new_variants = list(dict.fromkeys([*plan.title_variants, relaxed_role]))[:5]
            new_days = max(plan.max_days_old, 60)
            updated_plan = plan.model_copy(
                update={
                    "title_variants": new_variants,
                    "max_days_old": new_days,
                    "seniority": None,
                }
            )
            notes.append(
                f"Broadening retry #1: expanded title variants to {new_variants} and window to {new_days} days."
            )
        else:
            broader_loc = _broaden_location_text(plan.location)
            new_days = 90
            updated_plan = plan.model_copy(
                update={
                    "location": broader_loc,
                    "max_days_old": new_days,
                }
            )
            loc_desc = f"'{broader_loc}'" if broader_loc else "country-wide"
            notes.append(
                f"Broadening retry #2: widened location to {loc_desc} and window to {new_days} days."
            )

        return {
            "search_plan": updated_plan,
            "search_retries": retry_num,
            "assumptions": notes,
        }

    def dispatch_analysis_node(state: ScoutGraphState) -> dict[str, Any]:
        postings = state.get("postings") or []
        plan = state["search_plan"]
        retries = state.get("search_retries", 0)
        notes: list[str] = []
        threshold = min(cfg.min_postings_threshold, plan.target_postings)

        if len(postings) < threshold and retries >= cfg.max_search_retries:
            notes.append(
                f"Proceeded with {len(postings)} postings after exhausting {retries} broadening retries "
                f"(target minimum was {threshold})."
            )
        return {"assumptions": notes}

    def fan_out_batches(state: ScoutGraphState) -> list[Send] | str:
        postings = state.get("postings") or []
        if not postings:
            return "merge_analyses"

        plan = state["search_plan"]
        batch_size = max(1, min(200, cfg.analysis_batch_size))
        chunks = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]

        return [
            Send(
                "analyse_batch",
                {
                    "batch_index": idx,
                    "total_batches": len(chunks),
                    "batch_postings": [p.model_dump() for p in chunk],
                    "search_plan": plan.model_dump(),
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

    def analyse_batch_node(
        payload: dict[str, Any], config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        batch_index = int(payload["batch_index"])
        plan = SearchPlan.model_validate(payload["search_plan"])
        postings = [JobPosting.model_validate(p) for p in payload["batch_postings"]]
        notes: list[str] = []
        api_key = _api_key_from_config(config)

        compact_postings = [
            {
                "posting_id": p.posting_id,
                "title": p.title,
                "company": p.company,
                "location": p.location,
                "days_old": p.days_old,
                "salary_min": p.salary_min,
                "salary_max": p.salary_max,
                "salary_is_predicted": p.salary_is_predicted,
                "salary_currency": p.salary_currency,
                "salary_period": p.salary_period,
                "description": p.description[:1200],
            }
            for p in postings
        ]

        prompt_body = {
            "target_role": plan.primary_role,
            "target_location": plan.location,
            "target_currency": plan.currency,
            "seniority": plan.seniority,
            "postings": compact_postings,
        }

        try:
            extraction, rec_notes = runner.invoke_structured(
                BatchExtractionOutput,
                [
                    SystemMessage(content=BATCH_ANALYSIS_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(prompt_body)),
                ],
                api_key_override=api_key,
            )
            notes.extend(rec_notes)
            result = BatchAnalysisResult(
                batch_index=batch_index,
                total_in_batch=len(postings),
                signals=extraction.signals,
                batch_notes=extraction.batch_notes,
            )
        except LLMInvocationError as exc:
            notes.append(f"Batch {batch_index} LLM extraction failed; kept postings with raw salary fields: {exc}")
            result = BatchAnalysisResult(
                batch_index=batch_index,
                total_in_batch=len(postings),
                signals=[],
                batch_notes=[f"Fallback raw retention due to LLM failure: {exc}"],
            )

        return {
            "batch_results": [result],
            "assumptions": notes,
        }

    def merge_analyses_node(state: ScoutGraphState) -> dict[str, Any]:
        postings = state.get("postings") or []
        batch_results = state.get("batch_results") or []
        plan = state["search_plan"]

        merged = merge_batch_results(
            postings=postings,
            batch_results=batch_results,
            target_currency=plan.currency,
        )
        return {
            "merged_analysis": merged,
            "assumptions": merged.salary_notes,
        }

    def generate_brief_node(
        state: ScoutGraphState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        req = _coerce_request(state["raw_request"])
        api_key = _api_key_from_config(config)
        plan = state["search_plan"]
        merged: MergedAnalysis = state["merged_analysis"]
        questions = state.get("clarification_questions") or []
        answers = state.get("clarification_answers") or []
        fetch_errors = state.get("fetch_errors") or []
        assumptions = list(dict.fromkeys(state.get("assumptions") or []))
        retries = state.get("search_retries", 0)

        qa_entries: list[str] = []
        for idx, q in enumerate(questions):
            ans = answers[idx] if idx < len(answers) else (answers[0] if answers else "(No answer)")
            qa_entries.append(f"Q: {q} | A: {ans}")

        if fetch_errors:
            assumptions.extend([f"API issue encountered: {e}" for e in fetch_errors[:3]])

        run_notes = BriefRunNotes(
            questions_and_answers=qa_entries,
            postings_fetched=merged.total_fetched,
            postings_analysed=merged.total_fetched,
            relevant_postings=merged.relevant_count,
            search_retries_used=retries,
            assumptions_made=assumptions,
            confidence_thresholds=CONFIDENCE_THRESHOLDS_DOC,
        )

        if merged.relevant_count == 0:
            fallback_brief = MarketBrief(
                role=plan.primary_role,
                location=plan.location or req.location,
                currency=plan.currency,
                summary=(
                    f"No relevant active postings were returned for '{plan.primary_role}' in "
                    f"'{plan.location or req.location}' after {retries} broadening retries. "
                    "Treat this result as directional only and review API/query constraints before advising the client."
                ),
                insights=[
                    BriefInsight(
                        dimension="Demand & Volume",
                        finding="0 relevant postings matched the search criteria across all fetch attempts.",
                        confidence="Low",
                        supporting_postings=0,
                        confidence_rationale="Low confidence (< 8 relevant postings).",
                    ),
                    BriefInsight(
                        dimension="Compensation",
                        finding="No salary data available because no relevant postings were returned.",
                        confidence="Low",
                        supporting_postings=0,
                        confidence_rationale="Low confidence (< 4 pay-disclosing postings).",
                    ),
                    BriefInsight(
                        dimension="Skills",
                        finding="No skill frequencies could be measured from 0 postings.",
                        confidence="Low",
                        supporting_postings=0,
                        confidence_rationale="Low confidence (< 8 relevant postings).",
                    ),
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title=plan.primary_role,
                    salary_band="Insufficient market data — benchmark internally before publishing",
                    top_skills=["Clarify core must-have skills with hiring manager"],
                    rationale="Broaden geography, relax title specificity, or verify Adzuna coverage for this region.",
                ),
                hiring_outlook=HiringOutlook(
                    rating="Hard to fill",
                    reason="Zero matching active postings found; market supply or board coverage appears severely limited.",
                ),
                run_notes=run_notes,
                metrics=merged,
            )
            return {
                "market_brief": fallback_brief,
                "brief_markdown": fallback_brief.to_markdown(),
            }

        synthesis_input = {
            "role": plan.primary_role,
            "location": plan.location or req.location,
            "currency": plan.currency,
            "merged_metrics": merged.model_dump(),
            "assumptions": assumptions,
            "search_retries_used": retries,
        }

        notes: list[str] = []
        try:
            draft, rec_notes = runner.invoke_structured(
                BriefDraftOutput,
                [
                    SystemMessage(content=BRIEF_SYNTHESIS_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(synthesis_input, indent=2)),
                ],
                api_key_override=api_key,
            )
            notes.extend(rec_notes)
        except LLMInvocationError as exc:
            notes.append(f"Brief narrative synthesis fallback used: {exc}")
            top_skill_names = [s.skill for s in merged.top_skills[:5]] or ["Core domain skills"]
            band = (
                f"{merged.target_currency} {merged.salary_p25_annual:,.0f}–{merged.salary_p75_annual:,.0f}/yr "
                f"(median {merged.salary_median_annual:,.0f})"
                if merged.salary_median_annual is not None
                else "Insufficient disclosed salary data"
            )
            draft = BriefDraftOutput(
                summary=(
                    f"Analysed {merged.relevant_count} relevant '{plan.primary_role}' postings in "
                    f"'{plan.location or req.location}'. Pay disclosure stands at "
                    f"{merged.pay_disclosure_share * 100:.1f}% across observed listings."
                ),
                insights=[
                    BriefInsight(
                        dimension="Demand & Volume",
                        finding=f"Found {merged.relevant_count} relevant postings ({merged.recent_7d_count} posted in the last 7 days).",
                        confidence=determine_confidence(
                            "Demand & Volume", merged.relevant_count, merged.pay_disclosed_count
                        ),
                        supporting_postings=merged.relevant_count,
                        confidence_rationale=CONFIDENCE_THRESHOLDS_DOC,
                    ),
                    BriefInsight(
                        dimension="Compensation",
                        finding=f"Pay band summary: {band}.",
                        confidence=determine_confidence(
                            "Compensation", merged.relevant_count, merged.pay_disclosed_count
                        ),
                        supporting_postings=merged.pay_disclosed_count,
                        confidence_rationale=CONFIDENCE_THRESHOLDS_DOC,
                    ),
                    BriefInsight(
                        dimension="Skills",
                        finding=f"Top requested skills include {', '.join(top_skill_names)}.",
                        confidence=determine_confidence(
                            "Skills", merged.relevant_count, merged.pay_disclosed_count
                        ),
                        supporting_postings=merged.relevant_count,
                        confidence_rationale=CONFIDENCE_THRESHOLDS_DOC,
                    ),
                ],
                recommendations=BriefRecommendations(
                    suggested_job_title=plan.primary_role,
                    salary_band=band,
                    top_skills=top_skill_names,
                    rationale="Grounded directly in observed posting frequencies and pay disclosures.",
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive" if merged.relevant_count >= 15 else "Hard to fill",
                    reason=f"Based on {merged.relevant_count} active postings and {merged.recent_7d_count} posted this week.",
                ),
            )

        # Enforce deterministic confidence thresholds on every insight
        calibrated_insights: list[BriefInsight] = []
        for ins in draft.insights:
            expected_conf = determine_confidence(
                ins.dimension, merged.relevant_count, merged.pay_disclosed_count
            )
            supporting = (
                merged.pay_disclosed_count
                if ins.dimension == "Compensation"
                else merged.relevant_count
            )
            rationale = ins.confidence_rationale
            if ins.confidence != expected_conf:
                rationale = (
                    f"Calibrated to {expected_conf} confidence ({supporting} supporting postings). "
                    f"{CONFIDENCE_THRESHOLDS_DOC}"
                )
            calibrated_insights.append(
                ins.model_copy(
                    update={
                        "confidence": expected_conf,
                        "supporting_postings": supporting,
                        "confidence_rationale": rationale,
                    }
                )
            )

        final_run_notes = run_notes.model_copy(
            update={"assumptions_made": list(dict.fromkeys([*assumptions, *notes]))}
        )

        brief = MarketBrief(
            role=plan.primary_role,
            location=plan.location or req.location,
            currency=plan.currency,
            summary=draft.summary,
            insights=calibrated_insights,
            recommendations=draft.recommendations,
            hiring_outlook=draft.hiring_outlook,
            run_notes=final_run_notes,
            metrics=merged,
        )

        return {
            "market_brief": brief,
            "brief_markdown": brief.to_markdown(),
        }

    graph = StateGraph(ScoutGraphState)
    graph.add_node("intake", intake_node)
    graph.add_node("assess_clarity", assess_clarity_node)
    graph.add_node("clarify_with_user", clarify_with_user_node)
    graph.add_node("draft_search_plan", draft_search_plan_node)
    graph.add_node("approve_search_plan", approve_search_plan_node)
    graph.add_node("fetch_postings", fetch_postings_node)
    graph.add_node("broaden_search", broaden_search_node)
    graph.add_node("dispatch_analysis", dispatch_analysis_node)
    graph.add_node("analyse_batch", analyse_batch_node)
    graph.add_node("merge_analyses", merge_analyses_node)
    graph.add_node("generate_brief", generate_brief_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {
            "clarify_with_user": "clarify_with_user",
            "draft_search_plan": "draft_search_plan",
        },
    )
    graph.add_edge("clarify_with_user", "draft_search_plan")
    graph.add_edge("draft_search_plan", "approve_search_plan")
    graph.add_edge("approve_search_plan", "fetch_postings")
    graph.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "dispatch_analysis": "dispatch_analysis",
        },
    )
    graph.add_edge("broaden_search", "fetch_postings")
    graph.add_conditional_edges(
        "dispatch_analysis",
        fan_out_batches,
        ["analyse_batch", "merge_analyses"],
    )
    graph.add_edge("analyse_batch", "merge_analyses")
    graph.add_edge("merge_analyses", "generate_brief")
    graph.add_edge("generate_brief", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=active_checkpointer, store=store)
