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

Both samples in `samples/` were regenerated through the real LLM path
(Gemini `gemini-3.8-flash`): the run recorded 5 successful `SearchPlan`
structured calls, 6 `llm.bind_tools([search_google_jobs])` calls (the model
chose the tool arguments from the planned queries), 3 successful
`BatchExtraction` calls, and 2 successful `with_structured_output(MarketBrief)`
calls. Total SerpApi usage across both runs: exactly 12 calls (3 planned
queries × 2 pages × 2 runs; neither run needed the broaden loop). Numeric
fields in both briefs still come from the deterministic stats — the LLM
drafted only the summaries/caveats.

- Clear query ("Data Analyst, Bangalore"): no pause, 27 unique postings,
  confidence medium. Salary was disclosed in only 7/27 postings (26%), and
  the resulting quartiles are implausible as USD figures (median
  6,000,000, P75 1,560,000,000): Bangalore salary strings arrive in mixed
  formats/currencies, the parser groups by the dominant detected currency,
  and large non-salary numbers in snippets leak through the description
  fallback. The brief's low-disclosure caveat flags the thin evidence, but
  ₹/INR-aware parsing plus outlier rejection is the honest follow-up fix
  (below) — the sample is kept as generated rather than hand-corrected.
- Ambiguous query ("Engineer, Texas"): paused with a discipline question,
  resumed with "Software Engineer in Austin, TX, mid-level", producing 42
  unique postings, median USD 172,750 (P25 113,750), 67% disclosure,
  confidence high. Its P75 (6,000,000) shows the same outlier leak from
  salary strings in descriptions, at the top quartile only.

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
- Location-aware currency handling beyond the dominant-currency rule
  (₹/INR lakh/crore formats and outlier rejection for non-salary figures in
  descriptions, both observed in the Bangalore/Austin samples), and
  per-seniority salary cuts once sample sizes allow.
- A second pass that fetches full descriptions for postings whose snippets
  omit salary, to raise the disclosure rate honestly.
