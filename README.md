# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, **Google Gemini**, and the **Adzuna Jobs API** that turns a hiring request into an evidence-backed talent market brief (JSON + Markdown) for a Customer Success Manager (CSM) to hand to a client.

## What It Does

1. **Typed Intake & Long-Term Preferences (`Store`):** Captures role, location, and optional details (`seniority`, `work_mode`, `currency`, `user_id`) and loads saved user preferences (such as preferred currency) from a persisted LangGraph `Store`.
2. **HITL Pause #1 — Clarification (`interrupt` / `Command(resume=...)`):** Evaluates whether the request is specific enough. Ambiguous requests (e.g., `"Engineer"`, `"Texas"`) pause and ask 1–3 targeted clarifying questions; clear requests (e.g., `"Data Analyst"`, `"Bangalore"`) skip straight past. Vague answers fall back cleanly to documented defaults.
3. **HITL Pause #2 — Search Plan Review:** Drafts a `SearchPlan` (title variants, location, Adzuna country code, recency window, target posting count `10–250`, currency) and pauses so the user can approve or edit parameters before querying the jobs API. Currency edits are saved back to the `Store`, and `target_postings` strictly caps or paginates the fetch.
4. **Tool-Calling Fetch & Broadening Loop:** Binds `search_adzuna_jobs` (`@tool`) to Gemini so the model decides query/page calls, deduplicates postings, caps single-page requests and final results to `target_postings`, auto-paginates when `target_postings > 50`, and handles rate limits/timeouts. If relevant volume is below threshold, the graph broadens the search **at most twice** before continuing.
5. **Parallel Batch Analysis (`Send` API):** Splits postings into batches (configurable `ANALYSIS_BATCH_SIZE`, capped at `<= 200` to protect context windows), fans out across parallel `analyse_batch` workers via LangGraph `Send`, and deterministically merges results (`MergedAnalysis`) to eliminate LLM arithmetic errors.
6. **Structured Brief & Reliability:** Uses Pydantic structured output with rate-limit delay parsing, retries, automatic fallback model switching (`GEMINI_FALLBACK_MODEL`, default `gemini-3.5-flash-lite`), and deterministic confidence calibration to produce both **JSON** and **Markdown** briefs with calibrated **Confidence Tags** (`High` / `Medium` / `Low`) and a single **Hiring Outlook** (`Favourable` / `Competitive` / `Hard to fill`).

## Architecture

![Talent Market Scout Agent — LangGraph StateGraph Architecture](docs/graph_architecture.jpg)

```text
START -> intake -> assess_clarity
  ├─ (ambiguous) -> clarify_with_user [interrupt #1] -> draft_search_plan
  └─ (clear) -----------------------------------------> draft_search_plan
draft_search_plan -> approve_search_plan [interrupt #2] -> fetch_postings
  ├─ (too few & retries < 2) -> broaden_search -> fetch_postings
  └─ (enough or retries == 2) -> dispatch_analysis
       ├─ (0 postings) -> merge_analyses
       └─ (>0 postings) -> Send("analyse_batch") x N -> merge_analyses
merge_analyses -> generate_brief -> END
```

### Confidence Thresholds
- **Demand & Volume / Skills:** `High` >= 25 relevant postings; `Medium` 8–24; `Low` < 8.
- **Compensation:** `High` >= 12 non-predicted pay-disclosing postings (and >= 15 relevant total); `Medium` 4–11 pay-disclosing postings; `Low` < 4.

## Setup

### 1. Prerequisites
- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A **Gemini API key** ([Google AI Studio](https://aistudio.google.com/))
- Free **Adzuna API credentials** (`ADZUNA_APP_ID` & `ADZUNA_APP_KEY` from [Adzuna Developer](https://developer.adzuna.com/))

### 2. Install & Configure
```bash
git clone https://github.com/NarendraReddy077/talent-market-scout-agent.git
cd talent-market-scout-agent
uv sync
```
Copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

## How to Run

### Option A: Minimal Web UI (Recommended)
```bash
uv run scout-web
# or: python main.py --web
```
Open `http://127.0.0.1:8000` in your browser. The UI renders the stepped intake form (including an optional per-run Gemini API key field if `GEMINI_API_KEY` is omitted from `.env`), Pause #1 clarifying questions, Pause #2 editable search plan, and the final brief with Markdown/JSON export.

### Option B: Interactive CLI
```bash
# Clear request
uv run scout --role "Data Analyst" --location "Bangalore" --currency INR --output-dir samples/clear_data_analyst_bangalore

# Ambiguous request (triggers Pause #1)
uv run scout --role "Engineer" --location "Texas" --output-dir samples/ambiguous_engineer_texas

# Optional per-run key override
uv run scout --role "Data Analyst" --location "Bangalore" --gemini-api-key "AIza..."
```

### Run Tests
```bash
uv run pytest -v
# or without uv: python -m pytest -v
```

### Deploying to Render (Web Service)
- **Build Command:** `pip install .`
- **Start Command:** `uvicorn talent_scout.web:app --host 0.0.0.0 --port $PORT` (keep single worker `--workers 1` because `MemorySaver` stores active threads in-process)
- **Health Check Path:** `/api/health`
- **Environment Variables:** Set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and optionally `GEMINI_API_KEY` in the Render dashboard. Note that without a Render Persistent Disk, `.data/user_preferences.json` resets on redeploy/spin-down.

## Repository Layout
- `src/talent_scout/schemas.py` — Typed `ScoutGraphState` and Pydantic input/output models
- `src/talent_scout/graph.py` — LangGraph `StateGraph`, `interrupt()` pauses, conditional edges, and `Send` fan-out
- `src/talent_scout/tools/adzuna.py` — Resilient Adzuna client, `@tool` wrapper, normalization, deduplication
- `src/talent_scout/analysis.py` — Deterministic skill canonicalization, salary annualization/IQR, confidence rules
- `src/talent_scout/llm.py` — Gemini structured output runner with rate-limit backoff retries and fallback model
- `src/talent_scout/store.py` — Disk-persisted LangGraph `InMemoryStore` for cross-run preferences
- `src/talent_scout/cli.py` & `src/talent_scout/web.py` — Terminal and FastAPI web interfaces (`src/talent_scout/static/index.html`)
- `WRITEUP.md` — 1-page architecture, HITL, failure-modes, and roadmap write-up
- `scripts/generate_samples.py` & `samples/` — Sample run generator and live-generated sample outputs (JSON, Markdown, and clarifying Q&A)

## Known Limitations
- **Adzuna Coverage & Pay Bias:** Adzuna pay disclosure varies widely by country/seniority; predicted salaries are excluded from disclosed-pay statistics so `Compensation` confidence may be `Low` even when posting volume is `High`.
- **Static FX Table:** Cross-currency normalization uses approximate static FX rates (documented in `run_notes` whenever triggered) rather than live exchange rates.
- **Checkpointer Persistence:** Uses `MemorySaver` per process/server session; paused threads do not survive a server restart unless swapped for `SqliteSaver`/`PostgresSaver`.
- **Keyword Relevance Filtering:** Adzuna uses broad keyword matching; batch LLM filtering removes clear false positives, though borderline titles can still pass through.
