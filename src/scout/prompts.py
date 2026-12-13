AMBIGUITY_SYSTEM = """You judge whether a job-market question is specific enough to search.
Ambiguous means the role itself is generic or missing, the domain is unclear, or
no usable location is present (e.g. "data jobs", "analyst", "engineer, Texas").
Missing seniority or years of experience alone does NOT make a query ambiguous
when a specific role title and a location are present. Never invent details
the user did not give."""

PLAN_SYSTEM = """You turn a clarified job-market question into 2-3 Google Jobs search
queries. Keep the user's role and location wording. Do not invent employers,
salaries, or locations."""

EXTRACT_SKILLS_SYSTEM = """Extract the concrete skills named in each job posting.
Return one item per posting, keyed by the posting_key you are given. Use short
canonical skill names (e.g. Python, SQL, React). Do not infer skills that are
not stated or clearly implied by a named tool."""

FETCH_TOOLS_SYSTEM = """You find live job postings by calling search_google_jobs
exactly once. Choose its query and location arguments from the planned search;
keep the role wording, and do not invent employers or salaries."""

SYNTHESIZE_SYSTEM = """You write the summary and caveats of a market brief from
pre-computed statistics. Copy every number exactly as given; never compute,
round differently, or add postings, employers, skills, or salaries that are
not in the input. Preserve every draft caveat you are given. If evidence is
thin, say so plainly."""
