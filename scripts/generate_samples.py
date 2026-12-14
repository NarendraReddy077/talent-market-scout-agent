"""Helper script to generate the two required sample runs in samples/ using live APIs."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph import build_scout_graph
from talent_scout.schemas import HiringRequest
from talent_scout.store import PersistentInMemoryStore


def _save_run(out_dir: Path, result: dict, qa_log: list) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = result["market_brief"]
    markdown = result["brief_markdown"]
    (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(markdown, encoding="utf-8")
    (out_dir / "questions_and_interactions.json").write_text(
        json.dumps(qa_log, indent=2), encoding="utf-8"
    )
    print(f"Saved sample run to {out_dir}")


def main() -> None:
    settings = get_settings()
    if not settings.effective_gemini_api_key or not settings.adzuna_app_id or not settings.adzuna_app_key:
        raise SystemExit(
            "Missing GEMINI_API_KEY or ADZUNA_APP_ID/ADZUNA_APP_KEY in .env. "
            "Configure .env before running live sample generation."
        )

    store = PersistentInMemoryStore(settings.store_persist_path)
    graph = build_scout_graph(settings=settings, store=store)

    # 1. Clear request: Data Analyst, Bangalore
    clear_cfg = {"configurable": {"thread_id": f"sample-clear-{uuid.uuid4().hex[:6]}"}}
    clear_qa = []
    r1 = graph.invoke(
        {
            "raw_request": HiringRequest(
                role="Data Analyst",
                location="Bangalore",
                currency="INR",
                user_id="sample-csm",
            )
        },
        config=clear_cfg,
    )
    while "__interrupt__" in r1:
        intr = r1["__interrupt__"][0].value
        clear_qa.append(intr)
        if intr["pause_type"] == "search_plan_approval":
            r1 = graph.invoke(Command(resume={"approved": True}), config=clear_cfg)
        else:
            r1 = graph.invoke(Command(resume={"answers": []}), config=clear_cfg)
    _save_run(Path("samples/clear_data_analyst_bangalore"), r1, clear_qa)

    # Brief cooldown between runs to avoid Gemini free-tier RPM bursts
    time.sleep(25)

    # 2. Ambiguous request: Engineer, Texas
    ambig_cfg = {"configurable": {"thread_id": f"sample-ambig-{uuid.uuid4().hex[:6]}"}}
    ambig_qa = []
    r2 = graph.invoke(
        {
            "raw_request": HiringRequest(
                role="Engineer",
                location="Texas",
                currency="USD",
                user_id="sample-csm",
            )
        },
        config=ambig_cfg,
    )
    while "__interrupt__" in r2:
        intr = r2["__interrupt__"][0].value
        if intr["pause_type"] == "clarification":
            answers = [
                "Software Engineer (Backend / Full-Stack)",
                "Austin, TX",
                "Mid to Senior level",
            ][: len(intr.get("questions") or [])]
            ambig_qa.append({"pause_type": "clarification", "questions": intr.get("questions"), "answers": answers})
            r2 = graph.invoke(Command(resume={"answers": answers}), config=ambig_cfg)
        elif intr["pause_type"] == "search_plan_approval":
            ambig_qa.append({"pause_type": "search_plan_approval", "decision": "approved"})
            r2 = graph.invoke(Command(resume={"approved": True}), config=ambig_cfg)
    if not any(item.get("pause_type") == "clarification" for item in ambig_qa):
        raise RuntimeError(
            "Ambiguous sample run did not trigger Pause #1 (clarification). "
            "Check Gemini availability and retry."
        )
    _save_run(Path("samples/ambiguous_engineer_texas"), r2, ambig_qa)


if __name__ == "__main__":
    main()
