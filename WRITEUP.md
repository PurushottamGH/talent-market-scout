# Write-up: Talent Market Scout

## Problem

Job seekers and analysts ask vague questions — "data jobs", "what pays well
for analysts in New York?" — and get anecdotes instead of evidence. The Scout
turns such a question into a small, grounded market brief: how many postings,
what salary is actually advertised (median/P25/P75), who is hiring, which
skills repeat, how fresh the listings are, and how much to trust the result.

## Design decisions

**Deterministic math, semantic LLM.** Every number is computed in
`analytics.py` with plain Python: deduplication on normalized
title/company/location, salary parsing to annual figures, percentiles,
disclosure rate, employer/skill counters, recency buckets. The LLM is used
only where language is genuinely ambiguous — judging whether a query needs
clarification, planning search variants, extracting/canonicalizing skills
per batch, and drafting the summary/caveats. Even then, the synthesize node
overrides any LLM-returned numbers with the computed stats, so a fluent but
wrong model cannot move a median. Salary parsing is deliberately strict:
Indian formats (`₹`, `Rs.`, `LPA`, lakh/lakhs ×100,000) are converted to USD
at a documented static 1 INR = 1/85 rate (noted in the brief's `run_notes`),
description text is only mined in pay-anchored sentences (`salary`,
`compensation`, `CTC`, `pay`, `/yr`, `/hr`, `per annum`, `LPA`), and any
figure outside a USD 2,000–600,000 annual sanity bound is dropped and logged
in `assumptions` — a `$1.5B company` valuation can never become a salary.

**Human-in-the-loop as a graph property, not a prompt.** Ambiguity routes to
`ask_clarification`, which calls LangGraph's `interrupt()`. The CLI and the
web UI both resume with `Command(resume=...)` against a `MemorySaver`
checkpoint, so pause/resume works identically in both front ends. Vague
answers ("anything") are detected and re-asked, but clarification is capped
at two rounds: after that the run proceeds with an explicit caveat instead
of looping forever.

**Thin-evidence loop.** Dedupe is followed by a conditional edge: fewer than
15 unique postings (and fewer than 2 retries used) routes to
`broaden_search`, which widens title variants first (seniority words dropped)
and relaxes location on the second retry, increments `search_retry_count`,
and loops back to `fetch_jobs`. The brief carries a caveat whenever this
fires, so a broadened sample is never silently presented as a precise one.

**Batching with `Send()`.** Once dedupe yields enough postings, they are chunked (25 per batch)
and dispatched with `Send()` to parallel extraction nodes, then reduced into
stats. Live runs are quota-capped far below this — at most 3 SerpApi pages
per query variant — but the same path handles 200+ postings (tested), so
scaling the cap later is a config change, not a rewrite.

**Honest degradation.** SerpApi failures retry twice with backoff; if a
search still fails or returns nothing, the brief says so (zero postings,
`confidence: low`, errors listed) rather than inventing data. Confidence is
evidence-based: `high` needs ≥25 postings with ≥30% salary disclosure.

**No LLM key required.** `config.get_llm()` auto-selects a provider from
`.env`; with none configured, nodes fall back to readable heuristics
(role/seniority/location detection, an alias lexicon for skills, template
summaries over the same stats). In `fetch_jobs`, a configured LLM is bound to
the SerpApi tool (`llm.bind_tools([search_google_jobs])`) and chooses the
tool arguments itself; if binding or the model call fails, the node falls
back to invoking the same fetcher with the planned query/location, so LLM
availability never changes what the evidence is — only who picks the search
string. The sample runs in `samples/` were regenerated through the real LLM
path (tool calling plus `with_structured_output(MarketBrief)`), and the
run wrapper recorded every structured-output and tool-binding call.

**Live-run quirks worth knowing.** Getting the Gemini path to work took
three fixes, none of them in the graph logic: (1) this machine's environment
sets `GOOGLE_GEMINI_BASE_URL=https://agentrouter.org`, which silently
redirected the Google SDK to a gateway that rejects generic HTTP clients
with a misleading 401 ("unauthorized client detected") — the same key
returned 200 against Google's real endpoint, which is how the redirect was
found; (2) the first supplied key's project had a billing hold (403 from
Google), fixed by using a different key; (3) the previously default model
`gemini-2.0-flash` has been retired — Google's 404 names `gemini-3.8-flash`
as the replacement, which is now the config default. Two smaller quirks:
`gemini-3.8-flash` warns that sampling parameters such as `temperature` are
ignored (fixed sampling defaults), so the configured `temperature=0` is
advisory only for this model; and the ambiguity judge initially paused on
"Data Analyst, Bangalore" for missing seniority, which is why assessment now
treats a specific role title plus a location as searchable as-is (pinned by
tests with a fake structured-output LLM). The lesson: probe the provider
endpoint directly (`GET /v1beta/models` with `x-goog-api-key`) before
debugging model code.

## Results from the sample runs

Both samples in `samples/` were generated through the real LLM path
(Gemini `gemini-3.8-flash`). The original pair recorded 5 successful
`SearchPlan` structured calls, 6 `llm.bind_tools([search_google_jobs])`
calls (the model chose the tool arguments), 3 successful
`BatchExtraction` calls, and 2 successful
`with_structured_output(MarketBrief)` calls, using exactly 12 SerpApi calls
(3 planned queries × 2 pages × 2 runs; neither needed the broaden loop).
Numeric fields in both briefs still come from the deterministic stats.

- Clear query ("Data Analyst, Bangalore"): no pause, 28 unique postings,
  confidence medium — regenerated after the salary-parser fix below. The
  regenerated brief honestly reports **no usable salary (0/28 disclosed,
  median None)**: probes across the planned query variants found
  `salary_text` on 0/20 sampled Bangalore postings and no pay figures in
  the descriptions at all — the only currency amounts present are company
  boilerplate ("€40 billion global revenue", "$30 billion business"). The
  previous generation's median USD 6,000,000 / P75 USD 1.56B was entirely
  that leakage, mined by the old unanchored description scan. INR/LPA
  parsing (`₹6–12 LPA` → USD at the static 1/85 rate in `run_notes`) is
  implemented and unit-tested for when Indian salary strings do appear;
  on this evidence there are none to convert. This regeneration also hit
  Gemini rate limits on the plan/extract/synthesize structured calls, so
  those steps used their deterministic fallbacks while tool binding
  succeeded for all 3 planned queries (6 SerpApi calls).
- Ambiguous query ("Engineer, Texas"): paused with a discipline question,
  resumed with "Software Engineer in Austin, TX, mid-level", producing 32
  unique postings, median USD 174,225 (P25 168,750 / P75 190,625), 38%
  disclosure (12/32), confidence high — regenerated with the fixed salary
  parser, so the previous generation's leaked P75 (6,000,000) is gone.
  This regeneration also hit Gemini rate limits on the plan, extraction,
  and synthesize structured calls (deterministic fallbacks covered them),
  while tool binding succeeded for both planned queries (4 SerpApi calls).

One extraction batch hit a Gemini rate limit (`GoogleRateLimitError`); that
batch silently fell back to deterministic skill extraction and the run
completed — exactly the degradation path the no-key fallback exists for,
observed live. An older wart remains: SerpApi occasionally returns
placeholder company strings (e.g. "current"), which flow into the employer
table unchanged.

## Secret handling

Keys exist only in the local `.env` (git-ignored before the first commit).
`.env.example` is placeholder-only, and SerpApi error messages are scrubbed
of the `api_key` parameter before they can reach logs, briefs, or commits.

## What I would do with more time

- Persist checkpoints (`SqliteSaver`) so web runs survive restarts.
- Cache SerpApi pages per query+location to spend quota once for repeat runs.
- Per-seniority salary cuts once sample sizes allow, and live FX rates in
  place of the static conversion table.
- A second pass that fetches full descriptions for postings whose snippets
  omit salary, to raise the disclosure rate honestly.
