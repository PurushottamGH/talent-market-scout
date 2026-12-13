# Talent Market Scout

A LangGraph agent that turns a job-market question into a grounded market
brief from live Google Jobs postings (via SerpApi): salary median/P25/P75 and
disclosure rate, top employers, top skills, recency buckets, and an explicit
confidence level. Ambiguous questions are clarified with a human-in-the-loop
interrupt; every number in the brief is computed deterministically in Python.

## How it works

```
assess_query ──ambiguous──▶ ask_clarification (interrupt) ──▶ assess_query
     │ clear / rounds exhausted
     ▼
plan_search ─▶ fetch_jobs (SerpApi, ≤3 pages/query) ─▶ dedupe_jobs
     ─▶ extract_batch ×N  (Send, batches of 25) ─▶ analyze ─▶ synthesize ─▶ END
```

- `src/scout/analytics.py` — pure-Python dedupe, salary normalization
  (hourly ×2080, monthly ×12), median/P25/P75, disclosure rate, employer and
  skill counts, skill-alias merging. The LLM never computes numbers.
- `src/scout/tools/jobs.py` — SerpApi `google_jobs` fetcher with
  `next_page_token` pagination, a 3-page-per-query cap, and retries
  (`MAX_RETRIES = 2`, exponential backoff). Errors are returned, never
  fabricated postings.
- `src/scout/nodes.py` / `graph.py` — LangGraph nodes and graph with
  conditional edges, `Send()` batching, `MemorySaver` checkpointer and
  `InMemoryStore`. If an LLM key is configured, the LLM does ambiguity
  judging, search planning, per-batch skill extraction, and summary/caveat
  drafting (its numeric fields are overridden by the deterministic stats);
  without one, the same nodes use deterministic heuristics/templates.
- `src/scout/cli.py` — interactive CLI (`interrupt()` / `Command(resume=...)`).
- `src/scout/web.py` — minimal FastAPI + single-page UI with the same
  pause/resume flow.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; source .venv/bin/activate on macOS/Linux
pip install -e ".[dev]"
copy .env.example .env        # then put your keys in .env (never commit it)
```

`.env` keys (placeholder names in `.env.example`):

- `SERPAPI_API_KEY` — required for live postings.
- One LLM key to enable LLM steps: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `GOOGLE_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`
  (auto-selected in that order; override with `LLM_PROVIDER` / `LLM_MODEL`).
  With no LLM key the agent still runs end-to-end deterministically.

Quota discipline: at most 3 SerpApi pages per query variant and 2 query
variants per run by default (≤6 calls/run), while batching/splitting logic
handles 200+ postings.

## Usage

CLI:

```bash
python -m scout.cli --query "Senior Data Analyst" --location "New York"
python -m scout.cli --query "data jobs"            # will ask a clarifying question
python -m scout.cli --query "Senior Data Analyst" --location "New York" \
    --save-sample samples/clear-run                # writes .json/.md/-qa.json
```

Web:

```bash
uvicorn scout.web:app --reload
# open http://127.0.0.1:8000 — POST /api/runs, then POST /api/runs/{id}/resume
```

## Tests

```bash
pytest -q
```

`tests/test_analytics.py` covers salary normalization, dedupe, skill merging,
percentiles, disclosure, and >200 batch splitting. `tests/test_graph.py`
covers HITL interrupt/resume, vague-answer handling, the retry cap, SerpApi
pagination/failure honesty, and batched extraction. Mocks live only in tests.

## Samples

Two real runs (no fabricated postings) live in `samples/`:

- `clear-run.json` / `.md` / `-qa.json` — "Senior Data Analyst" in New York,
  answered directly: 45 unique postings, median advertised salary
  USD 120,000 (P25 95,209 / P75 175,000), salary disclosed in 82%.
- `ambiguous-run.json` / `.md` / `-qa.json` — "data jobs" resolved through one
  clarification round ("Data Analyst in New York with 2 years of
  experience"): 56 unique postings, median USD 109,250 (P25 85,000 /
  P75 174,792), disclosed in 82%.

## Layout

See `WRITEUP.md` for design decisions, trade-offs, and lessons.
