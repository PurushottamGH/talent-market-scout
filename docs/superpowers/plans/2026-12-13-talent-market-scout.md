# Talent Market Scout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LangGraph/LangChain agent that turns a job-market question into a grounded `MarketBrief` (salary median/P25/P75 + disclosure, top employers/skills, recency, confidence), with HITL clarification, Send-batched skill extraction, CLI + minimal web UI, tests, and two real SerpApi sample runs.

**Architecture:** StateGraph `assess -> ask_clarification (interrupt) -> plan_search -> fetch_jobs -> dedupe -> Send extract batches -> analyze -> synthesize -> END`. All numbers computed in pure Python (`analytics.py`); LLM (when a provider key is present in `.env`) is used only for structured planning/extraction/synthesis, otherwise the same nodes fall back to deterministic heuristics/templates over the same grounded stats — never fabricated postings. SerpApi is called via `requests` with `next_page_token` pagination capped at 3 pages/variant.

**Tech Stack:** Python 3.11, langgraph, langchain-core (+ provider packages installed but imported lazily), pydantic v2, pydantic-settings, python-dotenv, requests, fastapi, uvicorn, pytest.

**Spec:** User prompt (project layout, secret protocol, quota discipline, deterministic-math rule) — this plan is written and executed in one shot per that prompt.

## Global Constraints

- `.gitignore` (with `.env`, `.env.*`, `!.env.example`, `__pycache__/`, `.venv/`, `.pytest_cache/`, `*.pdf`) exists before any `git add`/`commit`; secrets only in local `.env`, loaded via `config.py`; `.env.example` placeholder-only; final `git status` + regex scan must show zero secrets/PDFs tracked.
- No AI comment clutter: comments only for non-obvious domain rules (hourly `* 2080`, `next_page_token`, confidence thresholds).
- LLM never computes medians/quartiles/counts/percentages; pure-Python `analytics.py` owns dedupe, salary normalization, IQR stats, disclosure rate, skill alias merge.
- No fabricated postings in production code; zero/failure results are reported honestly (low confidence). Mocks only in `tests/`.
- Quota: `max_pages=3` per query variant, ≤3 variants, batch size 25 (supports >200 postings in splitting logic/tests).
- Retry cap: `MAX_RETRIES = 2` (3 attempts total) with backoff in the SerpApi fetcher.
- Natural incremental commits, short lowercase imperative messages; never one giant commit.

## Review Focus

- Vague clarification answer ("anything", one word): re-ask once, then proceed with a caveat instead of looping forever.
- SerpApi 429/timeout/0 results: brief still renders, confidence `low`, errors surfaced in caveats.
- Mixed-currency or single annual figure salaries: stats use the dominant currency group; a lone figure counts as its own min=max.
- >200 postings: dedupe/chunking handles them via `Send` batches of 25 without loading the LLM with all text at once.
- Duplicate postings across query variants (same title/company/location, different links): deduped before counting employers/skills.

## Approaches considered

1. **Full LangGraph spec build (chosen)** — interrupt/resume, `Send` batching, MemorySaver + InMemoryStore; matches the spec and demonstrates each primitive, at the cost of more moving parts.
2. Linear script + single LLM agent loop — simpler, but loses interrupt/resume semantics and parallel batching.
3. LangGraph without `Send` (sequential extraction) — simpler graph, fails the >200-postings batching requirement in spirit.

---

### Task 1: Scaffold + secret safety

**Files:**
- Create: `.gitignore`, `.env.example`, `pyproject.toml`, this plan
- Local only (never committed): `.env`

**Interfaces:**
- Produces: package `scout` under `src/` ( hatchling/`setuptools` src layout), console entry handled in Task 5.

- [ ] Write `.gitignore`/`.env.example`; write the provided SerpApi key only into local `.env`; `git init -b main` (verify `.env` ignored).
- [ ] Write `pyproject.toml` (deps: langgraph, langchain-core, langchain-openai, langchain-anthropic, langchain-google-genai, langchain-groq, pydantic, pydantic-settings, python-dotenv, requests, fastapi, uvicorn; dev: pytest, httpx).
- [ ] Commit: `add project scaffold and secret safety files`

### Task 2: Analytics (TDD) — `schemas.py`, `analytics.py`

**Files:**
- Test: `tests/test_analytics.py`
- Create: `src/scout/__init__.py`, `src/scout/schemas.py`, `src/scout/analytics.py`, `src/scout/config.py`

**Interfaces:**
- Produces: `JobPosting`, `SalaryStats`, `NamedCount`, `MarketBrief`, `SearchPlan`, `SkillExtraction`, `BatchExtraction` (pydantic); `Settings` + `get_llm(settings) -> chat model | None`; `normalize_salary(text) -> tuple[float,float,str] | None` (annual low, high, currency); `percentile(values, p)`, `dedupe_postings(list[JobPosting])`, `chunk_batches(items, size=25)`, `merge_skill_aliases(counter)`, `extract_skills_deterministic(text)`, `compute_stats(postings, skill_map) -> dict`.

- [ ] **Step 1: Write failing tests** — hourly `* 2080`, monthly `* 12`, `$120k` range, single figure, no salary; dedupe by normalized title/company/location and by link; alias merge `JS -> JavaScript`; `chunk_batches` on 205 items at size 25 gives 9 batches; median/P25/P75 on a known set; disclosure rate.
- [ ] **Step 2: Run** `pytest tests/test_analytics.py -v` — expect FAIL (modules missing).
- [ ] **Step 3: Implement** minimal `schemas.py`/`analytics.py`/`config.py` to pass.
- [ ] **Step 4: Run tests** — expect PASS.
- [ ] **Step 5: Commit** `add deterministic analytics and schemas`

### Task 3: SerpApi tool + graph (TDD) — `tools/jobs.py`, `state.py`, `prompts.py`, `nodes.py`, `graph.py`

**Files:**
- Test: `tests/test_graph.py`
- Create: `src/scout/tools/__init__.py`, `src/scout/tools/jobs.py`, `src/scout/state.py`, `src/scout/prompts.py`, `src/scout/nodes.py`, `src/scout/graph.py`

**Interfaces:**
- Produces: `fetch_postings(query, location="", api_key=..., http_get=None, max_pages=3, sleeper=None) -> tuple[list[JobPosting], str | None]`, `search_google_jobs` (`@tool`); `ScoutState` (TypedDict, `add_messages`, `operator.add` reducers for postings/extractions/errors/answers); `build_graph(llm=None, fetch_fn=None, checkpointer=None, store=None)` returning compiled graph with `MemorySaver` + `InMemoryStore` defaults; node names `assess_query`, `ask_clarification`, `plan_search`, `fetch_jobs`, `dedupe_jobs`, `extract_batch`, `analyze`, `synthesize`.

- [ ] **Step 1: Write failing tests** — clear query completes with fake `fetch_fn` and no interrupt; ambiguous query interrupts, resume with a concrete answer completes, resume with vague answer re-asks then proceeds; retry cap: failing `http_get` is called exactly 3 times (`MAX_RETRIES=2`); fetch returning `([], error)` yields a low-confidence brief, not a crash; 60 postings produce >1 extraction batch.
- [ ] **Step 2: Run** `pytest tests/test_graph.py -v` — expect FAIL.
- [ ] **Step 3: Implement** tool (pagination via `serpapi_pagination.next_page_token`, backoff), nodes (LLM structured calls guarded by `llm is not None`, deterministic fallbacks otherwise), graph with conditional edges and `Send` dispatch.
- [ ] **Step 4: Run tests** — expect PASS.
- [ ] **Step 5: Commit** `add serpapi tool and langgraph scout graph`

### Task 4: Render, CLI, web UI

**Files:**
- Create: `src/scout/render.py`, `src/scout/cli.py`, `src/scout/web.py`
- Modify: `pyproject.toml` (console script `scout`)

**Interfaces:**
- Produces: `brief_to_json(brief) -> dict`, `brief_to_markdown(brief) -> str`; CLI `python -m scout.cli [--query Q] [--location L] [--save-sample DIR/NAME]` handling `__interrupt__` via `Command(resume=...)` and writing `.json`/`.md`/`-qa.json`; FastAPI app `app` with `GET /`, `POST /api/runs`, `POST /api/runs/{run_id}/resume`.

- [ ] Smoke-test CLI help and web `/` + a fake-fetcher run through `TestClient` if cheap; commit `add render cli and web ui`

### Task 5: Docs + two real samples + verification

**Files:**
- Create: `README.md`, `WRITEUP.md`, `samples/clear-run.{json,md}`, `samples/clear-run-qa.json`, `samples/ambiguous-run.{json,md}`, `samples/ambiguous-run-qa.json`

- [ ] One 1-page SerpApi probe to confirm the key works (counts against quota, max_pages=1).
- [ ] Real run 1 (clear, e.g. `Senior Data Analyst in New York`) and run 2 (ambiguous, e.g. `data jobs`, answered via resume) using the real fetcher; save via CLI `--save-sample`.
- [ ] Full `pytest` green; `grep` scans for the key prefix / `sk-` patterns across tracked files; `git status` clean of `.env`/PDFs; commits `add docs and real sample runs`, `final verification fixes` if needed.
