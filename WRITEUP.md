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
wrong model cannot move a median.

**Human-in-the-loop as a graph property, not a prompt.** Ambiguity routes to
`ask_clarification`, which calls LangGraph's `interrupt()`. The CLI and the
web UI both resume with `Command(resume=...)` against a `MemorySaver`
checkpoint, so pause/resume works identically in both front ends. Vague
answers ("anything") are detected and re-asked, but clarification is capped
at two rounds: after that the run proceeds with an explicit caveat instead
of looping forever.

**Batching with `Send()`.** After dedupe, postings are chunked (25 per batch)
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
summaries over the same stats). The sample runs in `samples/` were produced
this way against live SerpApi data, so they are reproducible without any
LLM spend. Adding a key upgrades the same nodes to structured-output LLM
calls without changing interfaces.

## Results from the sample runs

Both samples in `samples/` are real SerpApi runs (13 searches total including
a one-page probe), produced without an LLM key:

- Clear query ("Senior Data Analyst", New York): 45 unique postings, median
  advertised salary USD 120,000 (P25 95,209 / P75 175,000), 82% salary
  disclosure, top skills SQL (37) and Python (26).
- Ambiguous query ("data jobs"): one clarification round produced 56 unique
  postings, median USD 109,250 (P25 85,000 / P75 174,792), 82% disclosure.
  The same employers/skills dominating both runs is a useful sanity signal
  that clarification converged on the intended market.

One honest wart: SerpApi occasionally returns placeholder company strings
(e.g. "current"), which flow into the employer table unchanged. Filtering
those would be a one-line denylist in `analytics.py` once more samples show
which placeholders actually recur.

## Secret handling

Keys exist only in the local `.env` (git-ignored before the first commit).
`.env.example` is placeholder-only, and SerpApi error messages are scrubbed
of the `api_key` parameter before they can reach logs, briefs, or commits.

## What I would do with more time

- Persist checkpoints (`SqliteSaver`) so web runs survive restarts.
- Cache SerpApi pages per query+location to spend quota once for repeat runs.
- Location-aware currency handling beyond the dominant-currency rule, and
  per-seniority salary cuts once sample sizes allow.
- A second pass that fetches full descriptions for postings whose snippets
  omit salary, to raise the disclosure rate honestly.
