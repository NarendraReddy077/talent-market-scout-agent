"""Minimal FastAPI web server and API for the Talent Market Scout Agent."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from talent_scout.config import Settings, get_settings
from talent_scout.graph import build_scout_graph
from talent_scout.schemas import HiringRequest, MarketBrief
from talent_scout.store import PersistentInMemoryStore, load_user_preferences

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StartRunRequest(BaseModel):
    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    currency: Optional[str] = None
    user_id: str = "default-csm"
    gemini_api_key: Optional[str] = None


class ResumeRunRequest(BaseModel):
    resume: Any
    gemini_api_key: Optional[str] = None


class RunResponse(BaseModel):
    thread_id: str
    status: str  # "interrupted" | "completed"
    interrupt: Optional[dict[str, Any]] = None
    brief: Optional[dict[str, Any]] = None
    brief_markdown: Optional[str] = None


def _extract_interrupt(result: dict[str, Any]) -> Optional[dict[str, Any]]:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    val = getattr(first, "value", first)
    return val if isinstance(val, dict) else {"raw": val}


def _to_run_response(thread_id: str, result: dict[str, Any]) -> RunResponse:
    intr = _extract_interrupt(result)
    if intr is not None:
        return RunResponse(
            thread_id=thread_id,
            status="interrupted",
            interrupt=intr,
        )
    brief = result.get("market_brief")
    brief_dict = brief.model_dump() if isinstance(brief, MarketBrief) else brief
    return RunResponse(
        thread_id=thread_id,
        status="completed",
        brief=brief_dict,
        brief_markdown=result.get("brief_markdown"),
    )


def create_app(
    *,
    settings: Optional[Settings] = None,
    graph: Optional[Any] = None,
    store: Optional[PersistentInMemoryStore] = None,
) -> FastAPI:
    """Create the FastAPI application wired to the compiled LangGraph agent."""
    cfg = settings or get_settings()
    active_store = store or PersistentInMemoryStore(cfg.store_persist_path)
    active_graph = graph or build_scout_graph(
        settings=cfg,
        checkpointer=MemorySaver(),
        store=active_store,
    )

    app = FastAPI(title="Talent Market Scout Agent", version="0.1.0")
    app.state.graph = active_graph
    app.state.store = active_store
    app.state.settings = cfg
    app.state.require_gemini_key = graph is None
    app.state.thread_api_keys = {}

    @app.get("/", response_class=FileResponse)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "gemini_configured": bool(cfg.effective_gemini_api_key),
            "adzuna_configured": bool(cfg.adzuna_app_id and cfg.adzuna_app_key),
            "primary_model": cfg.gemini_primary_model,
            "fallback_model": cfg.gemini_fallback_model,
        }

    @app.get("/api/preferences/{user_id}")
    def get_preferences(user_id: str) -> dict[str, Any]:
        return {
            "user_id": user_id,
            "preferences": load_user_preferences(app.state.store, user_id),
        }

    @app.get("/api/graph/mermaid")
    def get_graph_mermaid() -> dict[str, str]:
        return {"mermaid": app.state.graph.get_graph().draw_mermaid()}

    @app.post("/api/runs", response_model=RunResponse)
    def start_run(payload: StartRunRequest) -> RunResponse:
        api_key = (payload.gemini_api_key or "").strip() or None
        if app.state.require_gemini_key and not (api_key or cfg.effective_gemini_api_key):
            raise HTTPException(
                status_code=400,
                detail="Gemini API key is required. Enter it in the UI or configure GEMINI_API_KEY in .env.",
            )

        thread_id = f"web-{uuid.uuid4().hex[:12]}"
        req = HiringRequest(
            role=payload.role.strip(),
            location=payload.location.strip(),
            seniority=payload.seniority.strip() if payload.seniority else None,
            work_mode=payload.work_mode or None,  # type: ignore[arg-type]
            currency=payload.currency.strip().upper() if payload.currency else None,
            user_id=payload.user_id.strip() or cfg.default_user_id,
        )
        configurable: dict[str, Any] = {"thread_id": thread_id}
        if api_key:
            configurable["gemini_api_key"] = api_key
            app.state.thread_api_keys[thread_id] = api_key
        config = {"configurable": configurable}
        try:
            result = app.state.graph.invoke({"raw_request": req}, config=config)
        except Exception as exc:
            app.state.thread_api_keys.pop(thread_id, None)
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
        resp = _to_run_response(thread_id, result)
        if resp.status == "completed":
            app.state.thread_api_keys.pop(thread_id, None)
        return resp

    @app.post("/api/runs/{thread_id}/resume", response_model=RunResponse)
    def resume_run(thread_id: str, payload: ResumeRunRequest) -> RunResponse:
        api_key = (payload.gemini_api_key or "").strip() or app.state.thread_api_keys.get(thread_id)
        configurable: dict[str, Any] = {"thread_id": thread_id}
        if api_key:
            configurable["gemini_api_key"] = api_key
            app.state.thread_api_keys[thread_id] = api_key
        config = {"configurable": configurable}
        try:
            snapshot = app.state.graph.get_state(config)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.") from exc
        if snapshot is None or not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

        try:
            result = app.state.graph.invoke(Command(resume=payload.resume), config=config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Resume failed: {exc}") from exc
        resp = _to_run_response(thread_id, result)
        if resp.status == "completed":
            app.state.thread_api_keys.pop(thread_id, None)
        return resp

    @app.get("/api/runs/{thread_id}")
    def get_run(thread_id: str) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = app.state.graph.get_state(config)
        if snapshot is None or not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        values = snapshot.values
        brief = values.get("market_brief")
        return {
            "thread_id": thread_id,
            "next": list(snapshot.next or []),
            "search_retries": values.get("search_retries", 0),
            "postings_count": len(values.get("postings") or []),
            "brief": brief.model_dump() if isinstance(brief, MarketBrief) else brief,
            "brief_markdown": values.get("brief_markdown"),
        }

    return app


app = create_app()


def run_server() -> None:
    uvicorn.run("talent_scout.web:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run_server()
