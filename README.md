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
     ▲                                                    │ <15 unique postings
     └──────────── broaden_search (≤2 retries) ◀──────────┘   and retries left
                                                          │ otherwise
                                                          ▼
     extract_batch ×N (Send, batches of 25) ─▶ analyze ─▶ synthesize ─▶ END
```

After dedupe, if fewer than 15 unique postings remain and fewer than 2
search retries have been used, `broaden_search` widens the queries (first
dropping seniority words like "Senior", then relaxing location), increments
`search_retry_count`, and loops back to `fetch_jobs`. A caveat records this
whenever it happens.

- `src/scout/analytics.py` — pure-Python dedupe, salary normalization
  (hourly ×2080, monthly ×12), median/P25/P75, disclosure rate, employer and
  skill counts, skill-alias merging. The LLM never computes numbers.
- `src/scout/tools/jobs.py` — SerpApi `google_jobs` fetcher with
  `next_page_token` pagination, a 3-page-per-query cap, and retries
  (`MAX_RETRIES = 2`, exponential backoff). Errors are returned, never
  fabricated postings.
- `src/scout/nodes.py` / `graph.py` — LangGraph nodes and graph with both
  conditional edges (clarification after assessment; broaden-or-extract after
  dedupe), `Send()` batching, `MemorySaver` checkpointer and `InMemoryStore`.
  If an LLM key is configured, the LLM judges ambiguity, plans the search,
  chooses `search_google_jobs` arguments via `llm.bind_tools([...])` in
  `fetch_jobs`, extracts skills per batch, and drafts the summary/caveats
  via `with_structured_output(MarketBrief)` (its numeric fields are
  overridden by the deterministic stats). Without a key — or if binding the
  tool fails — `fetch_jobs` falls back to calling the same fetcher
  deterministically with the planned query/location, and the other nodes use
  deterministic heuristics/templates over the same grounded stats.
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
  `GOOGLE_API_KEY` or its alias `GEMINI_API_KEY`, `GROQ_API_KEY`, or
  `OPENROUTER_API_KEY` (auto-selected in that order; override with
  `LLM_PROVIDER` / `LLM_MODEL`). With no LLM key the agent still runs
  end-to-end deterministically. If your environment sets
  `GOOGLE_GEMINI_BASE_URL` to a third-party gateway, unset it to call the
  Gemini API directly — some gateways reject generic API clients (see
  `WRITEUP.md`).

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
covers HITL interrupt/resume, vague-answer handling, the specificity rule for
pausing, the `dedupe → broaden_search → fetch_jobs` loop (<15 postings, capped
at 2 retries), LLM tool binding in `fetch_jobs`, the SerpApi retry cap,
pagination/failure honesty, and batched extraction. Mocks live only in tests.

## Samples

Two real runs through the live LLM path (Gemini tool-calling plus structured
output, with deterministic fallbacks when rate-limited; no fabricated
postings) live in `samples/`:

- `clear-run.json` / `.md` / `-qa.json` — "Data Analyst, Bangalore", answered
  directly with no pause: 28 unique postings, confidence medium, and honestly
  **no usable salary** — SerpApi returns no salary fields or pay figures for
  these Bangalore roles (see the salary-leakage fix in `WRITEUP.md`).
- `ambiguous-run.json` / `.md` / `-qa.json` — "Engineer, Texas" paused for
  clarification and resumed with "Software Engineer in Austin, TX,
  mid-level": 32 unique postings, median advertised salary USD 174,225
  (P25 168,750 / P75 190,625), disclosed in 38%, confidence high.

## Layout

See `WRITEUP.md` for design decisions, trade-offs, and lessons.
