"""Interactive CLI runner for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Optional

from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from talent_scout.config import get_settings
from talent_scout.graph import build_scout_graph
from talent_scout.schemas import HiringRequest, MarketBrief
from talent_scout.store import PersistentInMemoryStore

console = Console()


def _extract_interrupt(result: dict[str, Any]) -> Optional[dict[str, Any]]:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    val = getattr(first, "value", first)
    return val if isinstance(val, dict) else {"raw": val}


def _prompt_clarification(payload: dict[str, Any]) -> list[str]:
    questions = payload.get("questions") or []
    reasons = payload.get("ambiguity_reasons") or []
    console.print(
        Panel.fit(
            f"[bold yellow]Clarification Needed[/bold yellow]\n"
            f"Role: {payload.get('role')} | Location: {payload.get('location')}\n"
            + ("Reasons: " + "; ".join(reasons) if reasons else ""),
            border_style="yellow",
        )
    )
    answers: list[str] = []
    for idx, q in enumerate(questions, start=1):
        ans = Prompt.ask(f"[bold cyan]Q{idx}[/bold cyan]: {q}", default="")
        answers.append(ans.strip())
    return answers


def _prompt_search_plan(payload: dict[str, Any], auto_approve: bool) -> dict[str, Any]:
    plan = payload.get("search_plan") or {}
    table = Table(title="Proposed Search Plan (Pause #2)", show_header=True)
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")
    for key in [
        "primary_role",
        "title_variants",
        "location",
        "country_code",
        "max_days_old",
        "target_postings",
        "currency",
        "rationale",
    ]:
        val = plan.get(key)
        if isinstance(val, list):
            val = ", ".join(str(v) for v in val)
        table.add_row(key, str(val or ""))
    console.print(table)

    if auto_approve:
        console.print("[green]Auto-approving search plan.[/green]")
        return {"approved": True}

    choice = Prompt.ask("Press Enter to approve, or type 'edit' to modify", default="approve")
    if choice.strip().lower() not in {"edit", "e"}:
        return {"approved": True}

    edits: dict[str, Any] = {}
    edits["primary_role"] = Prompt.ask("primary_role", default=str(plan.get("primary_role", "")))
    variants_str = Prompt.ask(
        "title_variants (comma-separated)",
        default=", ".join(plan.get("title_variants") or []),
    )
    edits["title_variants"] = [v.strip() for v in variants_str.split(",") if v.strip()]
    edits["location"] = Prompt.ask("location", default=str(plan.get("location", "")))
    edits["country_code"] = Prompt.ask("country_code", default=str(plan.get("country_code", "us")))
    edits["max_days_old"] = int(
        Prompt.ask("max_days_old", default=str(plan.get("max_days_old", 30)))
    )
    edits["target_postings"] = int(
        Prompt.ask("target_postings", default=str(plan.get("target_postings", 50)))
    )
    edits["currency"] = Prompt.ask("currency", default=str(plan.get("currency", "USD"))).upper()
    return {"approved": True, "edits": edits}


def run_cli_session(args: argparse.Namespace) -> int:
    settings = get_settings()
    store = PersistentInMemoryStore(settings.store_persist_path)
    graph = build_scout_graph(settings=settings, store=store)

    role = args.role or Prompt.ask("[bold]Target job role[/bold]")
    location = args.location or Prompt.ask("[bold]Target location[/bold]")
    gemini_api_key = (args.gemini_api_key or "").strip()
    if not gemini_api_key and (not settings.effective_gemini_api_key or not args.auto_approve_plan):
        prompt_label = (
            "[bold]Gemini API Key[/bold] (press Enter to use .env)"
            if settings.effective_gemini_api_key
            else "[bold]Gemini API Key[/bold]"
        )
        gemini_api_key = Prompt.ask(prompt_label, password=True, default="").strip()

    if not gemini_api_key and not settings.effective_gemini_api_key:
        console.print(
            "[bold red]Gemini API key is required. Pass --gemini-api-key, enter it at the prompt, or set GEMINI_API_KEY in .env.[/bold red]"
        )
        return 1

    req = HiringRequest(
        role=role,
        location=location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency.upper() if args.currency else None,
        user_id=args.user_id or settings.default_user_id,
    )

    thread_id = args.thread_id or f"cli-{uuid.uuid4().hex[:10]}"
    configurable: dict[str, Any] = {"thread_id": thread_id}
    if gemini_api_key:
        configurable["gemini_api_key"] = gemini_api_key
    config = {"configurable": configurable}

    console.print(f"[dim]Starting run on thread {thread_id}...[/dim]")
    result = graph.invoke({"raw_request": req}, config=config)

    qa_transcript: list[dict[str, Any]] = []
    while True:
        intr = _extract_interrupt(result)
        if intr is None:
            break
        pause_type = intr.get("pause_type")
        if pause_type == "clarification":
            answers = _prompt_clarification(intr)
            qa_transcript.append(
                {"pause_type": "clarification", "questions": intr.get("questions", []), "answers": answers}
            )
            result = graph.invoke(Command(resume={"answers": answers}), config=config)
        elif pause_type == "search_plan_approval":
            decision = _prompt_search_plan(intr, auto_approve=args.auto_approve_plan)
            qa_transcript.append({"pause_type": "search_plan_approval", "decision": decision})
            result = graph.invoke(Command(resume=decision), config=config)
        else:
            raw = Prompt.ask(f"Resume interrupt ({pause_type})", default="")
            result = graph.invoke(Command(resume=raw), config=config)

    brief: MarketBrief = result["market_brief"]
    markdown: str = result["brief_markdown"]

    console.print()
    console.print(Panel(markdown, title="Talent Market Brief", border_style="green"))

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "brief.md").write_text(markdown, encoding="utf-8")
        (out_dir / "questions_and_interactions.json").write_text(
            json.dumps(qa_transcript, indent=2), encoding="utf-8"
        )
        console.print(f"[bold green]Saved outputs to {out_dir}[/bold green]")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--role", help="Target job role (e.g., 'Data Analyst')")
    parser.add_argument("--location", help="Target location (e.g., 'Bangalore')")
    parser.add_argument("--seniority", default=None, help="Optional seniority (e.g., Senior)")
    parser.add_argument(
        "--work-mode",
        choices=["remote", "hybrid", "on-site", "any"],
        default=None,
        help="Optional work arrangement",
    )
    parser.add_argument("--currency", default=None, help="Preferred 3-letter currency (e.g., USD, INR)")
    parser.add_argument(
        "--gemini-api-key",
        default=None,
        help="Optional Gemini API key override (falls back to prompt or GEMINI_API_KEY in .env)",
    )
    parser.add_argument("--user-id", default=None, help="User ID for LangGraph Store preferences")
    parser.add_argument("--thread-id", default=None, help="Optional LangGraph thread ID")
    parser.add_argument(
        "--auto-approve-plan",
        action="store_true",
        help="Automatically approve the drafted SearchPlan without prompting",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write brief.json, brief.md, and questions_and_interactions.json",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_cli_session(args)


if __name__ == "__main__":
    raise SystemExit(main())
