# Talent Market Scout Agent — Design Write-Up

## 1. Architecture
The agent is modeled as an explicit LangGraph `StateGraph` (`ScoutGraphState`) separating **conversational control**, **external tool execution**, **parallel map-reduce analysis**, and **deterministic aggregation**:

- **Typed State (`ScoutGraphState`):** Tracks the normalized `HiringRequest`, `user_preferences` (loaded from a LangGraph `Store`), `ClarityAssessment`, editable `SearchPlan`, `search_retries` (0–2), deduplicated `JobPosting` list, `BatchAnalysisResult` list (combined via an `operator.add` reducer), deterministic `MergedAnalysis`, `assumptions` reducer, and the final Pydantic `MarketBrief` + Markdown string.
- **Hybrid LLM + Deterministic Split:** LLMs excel at ambiguity judgment, query planning, per-posting skill extraction, and executive narrative synthesis, while Python is exact at arithmetic. Each `Send("analyse_batch", ...)` worker extracts per-posting `ExtractedPostingSignal` records (relevance, canonical skills, any salary text omitted from structured fields), and `merge_analyses` deterministically computes posting counts, recency, top employers, skill deduplication (using a shared alias table so `"Postgres"` and `"PostgreSQL"` never split across parallel batches), annualized salary median/IQR, and calibrated confidence tags (`generate_brief` also enforces deterministic confidence labels and rationales). Every number in the brief traces directly to observed postings.
- **Reliability & Per-Run Credentials:** `StructuredLLMRunner` wraps `with_structured_output()` with validation-aware retries, provider retry-delay parsing on HTTP 429 rate limits, and automatic switching from `gemini-2.5-flash` to `gemini-3.5-flash-lite` on malformed output or transient errors. Callers can also supply a per-run `gemini_api_key` via LangGraph `RunnableConfig` (exposed in both the Web UI and CLI) without storing user keys on disk.

## 2. Human-in-the-Loop (HITL)
Two explicit `interrupt()` checkpoints pause execution on a checkpointer thread (`MemorySaver`) and resume via `Command(resume=...)`:

1. **Pause #1 — Clarification (`clarify_with_user`):** A conditional edge after `assess_clarity` routes ambiguous requests (e.g., `"Engineer, Texas"`) into `interrupt()` with 1–3 targeted questions, while clear requests (e.g., `"Data Analyst, Bangalore"`) skip straight to `draft_search_plan`. Upon resume, user answers are normalized into a refined request; vague or empty answers do not re-loop—defaults are applied and recorded in `run_notes.assumptions_made`.
2. **Pause #2 — Search Plan Approval (`approve_search_plan`):** Before hitting the Adzuna API, the drafted `SearchPlan` (title variants, location, country code, recency window, target volume `10–250`, currency) is surfaced via `interrupt()`. Users can approve as-is or edit any field; `fetch_postings` enforces `target_postings` (capping single-page calls and deduplicated results when lowered, and auto-paginating when raised above 50), and any updated `currency` is persisted to `PersistentInMemoryStore` (`users/<user_id>/preferences`) so subsequent runs remember it automatically.

The FastAPI web UI (`/api/runs` and `/api/runs/{thread_id}/resume`) and CLI drive both interrupts through the exact same compiled graph.

## 3. Failure Modes (Honest Assessment)
1. **Salary Normalization Noise:** Job descriptions sometimes state OTE/commission, daily contractor rates, or misclassified monthly/annual figures. Adzuna also emits `salary_is_predicted` estimates; we exclude predicted pay from disclosed-pay stats, which improves honesty but can drop `Compensation` confidence to `Low` in markets with sparse disclosure (e.g., India).
2. **LLM Tool-Call Under-/Over-Fetching:** With `bind_tools`, a model can ignore `target_postings`—either issuing only one page when more postings are requested or defaulting to `results_per_page=50` when fewer are wanted. We enforce `target_postings` deterministically in `fetch_postings` (capping `page=1` size, stopping once `target_postings` is met, auto-paginating up to `max_calls=6`, and falling back to planned queries if no tool calls are emitted), while relying on the 2-retry `broaden_search` loop when volume is thin (noting that retry #2 widens to state/country level and can introduce broader geographic variance).
3. **In-Process Checkpointer State:** `MemorySaver` keeps paused runs fast with zero setup, but restarting the FastAPI server drops in-flight `thread_id` checkpoints (unlike `PersistentInMemoryStore`, which flushes user preferences to JSON on disk).
4. **Skill Granularity Drift:** Parallel batches can extract compound strings (e.g., `"Python/SQL"` instead of `["Python", "SQL"]`) if a job description formats skills compactly, slightly undercounting individual skills unless split by prompt compliance.

## 4. What's Next
- Swap `MemorySaver` for `SqliteSaver` / `PostgresSaver` and store run transcripts so paused threads survive server restarts and CSMs can revisit past briefs.
- Add live FX conversion and multi-source aggregation (e.g., Greenhouse/Lever public boards or USAJOBS) alongside Adzuna to reduce single-board bias.
- Add a post-merge skill-splitting pass and per-posting citation links in the Markdown brief so CSMs can click directly to the source postings backing any insight.
