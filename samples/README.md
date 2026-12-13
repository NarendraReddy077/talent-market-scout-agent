# Sample Runs

Generate the two required live sample runs (JSON, Markdown, and clarifying Q&A) using real Gemini and Adzuna API calls after configuring `.env`:

```bash
uv run python scripts/generate_samples.py
```

This creates:
- `samples/clear_data_analyst_bangalore/` (`brief.json`, `brief.md`, `questions_and_interactions.json`) — clear request skipping Pause #1
- `samples/ambiguous_engineer_texas/` (`brief.json`, `brief.md`, `questions_and_interactions.json`) — ambiguous request triggering Pause #1
