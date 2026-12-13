import re
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.analytics import (
    compute_stats,
    dedupe_postings,
    extract_skills_deterministic,
    posting_key,
)
from scout.prompts import (
    AMBIGUITY_SYSTEM,
    EXTRACT_SKILLS_SYSTEM,
    FETCH_TOOLS_SYSTEM,
    PLAN_SYSTEM,
    SYNTHESIZE_SYSTEM,
)
from scout.schemas import (
    BatchExtraction,
    JobPosting,
    MarketBrief,
    NamedCount,
    SalaryStats,
    SearchPlan,
)

MAX_CLARIFICATION_ROUNDS = 2
# Fewer unique postings than this is too thin to brief on, so the search is
# broadened and retried (at most MAX_SEARCH_RETRIES times) before extraction.
ENOUGH_POSTINGS_THRESHOLD = 15
MAX_SEARCH_RETRIES = 2
DEFAULT_QUESTION = (
    "To narrow the search: which role are you interested in (title or domain), "
    "which location, and what experience level?"
)
_ROLE_WORDS = {
    "analyst", "engineer", "scientist", "developer", "designer", "manager",
    "administrator", "consultant", "marketer", "architect", "recruiter",
    "writer", "specialist", "operator", "intern", "lead",
}
_SENIORITY_WORDS = {"senior", "junior", "lead", "principal", "staff", "head"}
_VAGUE_CORES = {
    "data jobs", "analyst jobs", "engineer jobs", "jobs", "job", "work",
    "data", "analyst", "engineer", "any jobs", "anything", "roles",
}
_VAGUE_ANSWER_MARKERS = [
    "anything", "whatever", "dunno", "no preference", "don't care",
    "do not care", "all of them", "everywhere", "any",
]


def is_vague_answer(answer: str) -> bool:
    text = (answer or "").strip().lower()
    words = text.split()
    if len(words) <= 2:
        return True
    return len(words) <= 4 and any(marker in text for marker in _VAGUE_ANSWER_MARKERS)


def clean_core(text: str) -> str:
    cleaned = re.sub(r"\s+with\s+.*$", "", text or "", flags=re.IGNORECASE).strip()
    cleaned = re.sub(
        r",\s*(mid-level|entry-level|senior-level)\b.*$", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(
        r"\s+in\s+[A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?(?:,\s*[A-Z]{2})?$", "", cleaned
    )
    cleaned = re.sub(r",\s*[A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?(?:,\s*[A-Z]{2})?$", "", cleaned)
    return cleaned.strip(" .!?") or (text or "").strip()


def extract_location(text: str, explicit: str = "") -> str:
    if explicit:
        return explicit
    match = re.search(
        r"\bin ([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)(?:,|\s+with\b|$)", text or ""
    )
    if match:
        return match.group(1).strip()
    match = re.search(r",\s*([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)\s*(?:,|$)", text or "")
    return match.group(1).strip() if match else ""


def _assess(basis: str, location: str) -> tuple[bool, str]:
    core = clean_core(basis).lower()
    words = re.findall(r"[a-z0-9+#]+", core)
    has_role = any(word in _ROLE_WORDS for word in words)
    has_specific = bool(
        location
        or any(char.isdigit() for char in basis)
        or any(word in _SENIORITY_WORDS for word in words)
        or extract_skills_deterministic(basis)
    )
    ambiguous = (
        core in _VAGUE_CORES
        or not has_role
        or (len(words) < 3 and not has_specific)
    )
    return ambiguous, (DEFAULT_QUESTION if ambiguous else "")


def _has_specific_role_and_location(basis: str, location: str) -> bool:
    core = clean_core(basis).lower()
    words = re.findall(r"[a-z0-9+#]+", core)
    return bool(
        location
        and len(words) >= 2
        and any(word in _ROLE_WORDS for word in words)
        and core not in _VAGUE_CORES
    )


def _structured(llm, model, system: str, user: str):
    try:
        return llm.with_structured_output(model).invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
    except Exception:
        return None


def make_assess_node(llm=None):
    def assess_query(state: dict, config=None) -> dict:
        answers = state.get("clarification_answers") or []
        concrete = [
            a["answer"] for a in answers if not is_vague_answer(a.get("answer", ""))
        ]
        basis = concrete[-1] if concrete else state.get("raw_query", "")
        location = extract_location(basis, state.get("location", ""))
        ambiguous, question = _assess(basis, location)
        if llm is not None:
            judged = _structured(
                llm, SearchPlan, AMBIGUITY_SYSTEM,
                f"Query: {basis!r} Location: {location!r}",
            )
            if judged is not None:
                # Ask when either judge flags ambiguity; a missed clarification
                # costs more than one unnecessary question.
                ambiguous = ambiguous or judged.ambiguous
                if judged.ambiguous and judged.clarifying_question:
                    question = judged.clarifying_question
                elif ambiguous:
                    question = DEFAULT_QUESTION
                if judged.location:
                    location = judged.location
        # A specific role title plus a location is searchable as-is; do not
        # pause only because seniority or years of experience were not stated.
        if _has_specific_role_and_location(basis, location):
            ambiguous = False
            question = ""
        unresolved = ambiguous and state.get("clarification_rounds", 0) >= MAX_CLARIFICATION_ROUNDS
        return {
            "effective_query": basis,
            "location": location,
            "is_ambiguous": ambiguous,
            "clarifying_question": question,
            "clarification_unresolved": bool(unresolved),
        }

    return assess_query


def make_ask_node(store=None):
    def ask_clarification(state: dict, config=None) -> dict:
        question = state.get("clarifying_question") or DEFAULT_QUESTION
        answer_text = str(interrupt(question)).strip()
        rounds = state.get("clarification_rounds", 0) + 1
        qa = {"question": question, "answer": answer_text}
        if store is not None:
            thread_id = ((config or {}).get("configurable") or {}).get("thread_id", "default")
            try:
                store.put(("runs", thread_id, "qa"), f"round-{rounds}", qa)
            except Exception:
                pass
        return {
            "clarification_answers": [qa],
            "clarification_rounds": rounds,
        }

    return ask_clarification


def make_plan_node(llm=None):
    def plan_search(state: dict) -> dict:
        basis = state.get("effective_query") or state.get("raw_query", "")
        location = state.get("location", "")
        queries: list[str] = []
        if llm is not None:
            plan = _structured(
                llm, SearchPlan, PLAN_SYSTEM,
                f"Question: {basis!r} Location: {location!r}",
            )
            if plan is not None and plan.queries:
                queries = plan.queries
                location = plan.location or location
        if not queries:
            core = clean_core(basis)
            queries = [f"{core} jobs in {location}" if location else core, core]
        deduped = list(dict.fromkeys(q.strip() for q in queries if q.strip()))[:3]
        plan = SearchPlan(
            queries=deduped,
            ambiguous=False,
            location=location,
            keywords=extract_skills_deterministic(basis),
        )
        return {"search_plan": plan.model_dump(), "queries_used": deduped}

    return plan_search


def make_fetch_node(fetch_fn, llm=None, search_tool=None):
    def _fetch_one(query: str, location: str):
        if llm is not None and search_tool is not None:
            try:
                response = llm.bind_tools([search_tool]).invoke(
                    [
                        SystemMessage(content=FETCH_TOOLS_SYSTEM),
                        HumanMessage(
                            content=(
                                f"Planned query: {query!r}\n"
                                f"Planned location: {location!r}"
                            )
                        ),
                    ]
                )
                calls = getattr(response, "tool_calls", None) or []
                if calls and calls[0].get("name", "search_google_jobs") == "search_google_jobs":
                    args = calls[0].get("args") or {}
                    result = search_tool.invoke(
                        {
                            "query": args.get("query") or query,
                            "location": args.get("location") or location,
                        }
                    )
                    if (
                        isinstance(result, list)
                        and len(result) == 1
                        and isinstance(result[0], dict)
                        and "error" in result[0]
                    ):
                        return [], result[0]["error"]
                    return result, None
            except Exception:
                pass
        return fetch_fn(query, location)

    def fetch_jobs(state: dict) -> dict:
        postings: list[dict] = []
        errors: list[dict] = []
        for query in state.get("queries_used") or []:
            result = _fetch_one(query, state.get("location", ""))
            if isinstance(result, tuple):
                items, error = result
            else:
                items, error = result, None
            for item in items or []:
                postings.append(item.model_dump() if hasattr(item, "model_dump") else dict(item))
            if error:
                errors.append({"query": query, "error": str(error)})
        return {"postings": postings, "errors": errors}

    return fetch_jobs


def broaden_search(state: dict) -> dict:
    retry = state.get("search_retry_count", 0) + 1
    queries = state.get("queries_used") or (state.get("search_plan") or {}).get("queries") or []
    widened: list[str] = []
    for query in queries:
        stripped = re.sub(
            r"\b(senior|sr\.?|lead|principal|staff|junior|jr\.?)\b\s*",
            "",
            query,
            flags=re.IGNORECASE,
        )
        stripped = re.sub(r"\s+", " ", stripped).strip(" ,")
        widened.append(stripped)
        if retry >= 2:
            widened.append(re.sub(r"\s+(jobs\s+)?in\s+[^,]+$", "", stripped).strip())
    deduped = list(dict.fromkeys(q for q in widened if q))[:3]
    update = {
        "queries_used": deduped,
        "search_retry_count": retry,
        "search_plan": {**(state.get("search_plan") or {}), "queries": deduped},
    }
    if retry >= 2:
        update["location"] = ""
    return update


def dedupe_jobs(state: dict) -> dict:
    raw = [JobPosting(**p) for p in state.get("postings") or []]
    return {"deduped_postings": [p.model_dump() for p in dedupe_postings(raw)]}


def make_extract_node(llm=None):
    def extract_batch(state: dict) -> dict:
        batch = [JobPosting(**p) for p in state.get("batch_postings") or []]
        items: list[dict] | None = None
        if llm is not None and batch:
            listing = "\n".join(
                f"- posting_key={posting_key(p)!r} title={p.title!r} "
                f"company={p.company!r} description={p.description[:600]!r}"
                for p in batch
            )
            result = _structured(llm, BatchExtraction, EXTRACT_SKILLS_SYSTEM, listing)
            if result is not None:
                items = [item.model_dump() for item in result.items]
        if items is None:
            items = [
                {
                    "posting_key": posting_key(p),
                    "skills": extract_skills_deterministic(f"{p.title} {p.description}"),
                }
                for p in batch
            ]
        return {"skill_extractions": items}

    return extract_batch


def analyze(state: dict) -> dict:
    postings = [JobPosting(**p) for p in state.get("deduped_postings") or []]
    skill_map = {
        item["posting_key"]: item.get("skills") or []
        for item in state.get("skill_extractions") or []
    }
    return {"stats": compute_stats(postings, skill_map)}


def make_synthesize_node(llm=None):
    def synthesize(state: dict) -> dict:
        stats = state.get("stats") or compute_stats([], {})
        total = stats["total_postings"]
        salary = stats["salary"]
        errors = [
            f"{e.get('query', 'search')}: {e.get('error', '')}".strip(": ")
            for e in state.get("errors") or []
        ]
        caveats: list[str] = []
        if total == 0:
            caveats.append(
                "No postings were returned for these queries; salary, employer, "
                "and skill figures are unavailable rather than estimated."
            )
        elif salary["disclosure_rate"] < 0.3:
            caveats.append(
                f"Salary was disclosed in only {salary['disclosure_rate']:.0%} of "
                "postings, so the salary range rests on a minority of the sample."
            )
        if state.get("clarification_unresolved"):
            caveats.append(
                "Clarification was not resolved after repeated prompts; "
                "the search may be broader than intended."
            )
        if state.get("search_retry_count", 0):
            caveats.append(
                f"Initial results were thin (under {ENOUGH_POSTINGS_THRESHOLD} unique "
                f"postings), so the search was broadened and refetched "
                f"{state['search_retry_count']} time(s); title seniority and, on the "
                "second retry, location filters may have been relaxed."
            )
        if errors:
            caveats.append(f"{len(errors)} search(es) reported errors; see errors field.")

        if total == 0:
            summary = "No unique job postings were found for this query, so no market figures can be reported."
        elif salary["median"] is None:
            summary = (
                f"Found {total} unique postings, but none disclosed a usable salary "
                "in the dominant currency, so no salary range is reported."
            )
        else:
            summary = (
                f"Based on {total} unique postings for '{state.get('raw_query', '')}'"
                + (f" in {state.get('location')}" if state.get("location") else "")
                + f", the median advertised salary is {salary['currency']} "
                f"{salary['median']:,.0f} (P25 {salary['p25']:,.0f}, P75 {salary['p75']:,.0f}), "
                f"disclosed in {salary['disclosure_rate']:.0%} of postings."
            )
        if stats["top_employers"]:
            summary += " Most frequent employers: " + ", ".join(
                f"{e['name']} ({e['count']})" for e in stats["top_employers"][:3]
            ) + "."
        if stats["top_skills"]:
            summary += " Most requested skills: " + ", ".join(
                f"{s['name']} ({s['count']})" for s in stats["top_skills"][:5]
            ) + "."

        if llm is not None and total > 0:
            import json

            drafted = _structured(
                llm, MarketBrief, SYNTHESIZE_SYSTEM,
                json.dumps({"stats": stats, "draft_caveats": caveats}, default=str)[:6000],
            )
            if drafted is not None:
                if drafted.summary:
                    summary = drafted.summary
                if drafted.caveats:
                    caveats = drafted.caveats

        brief = MarketBrief(
            query=state.get("raw_query", ""),
            location=state.get("location", ""),
            generated_at=datetime.now(timezone.utc).isoformat(),
            total_postings=total,
            salary=SalaryStats(**salary),
            top_employers=[NamedCount(**e) for e in stats["top_employers"]],
            top_skills=[NamedCount(**s) for s in stats["top_skills"]],
            recency=stats["recency"],
            confidence=stats["confidence"],
            summary=summary,
            caveats=caveats,
            assumptions=stats.get("assumptions") or [],
            run_notes=stats.get("run_notes") or [],
            queries_used=state.get("queries_used") or [],
            errors=errors,
        )
        return {"brief": brief.model_dump(), "messages": [("ai", brief.summary)]}

    return synthesize
