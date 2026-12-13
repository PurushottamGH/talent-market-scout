from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from scout.analytics import chunk_batches
from scout.config import Settings, get_settings
from scout.nodes import (
    ENOUGH_POSTINGS_THRESHOLD,
    MAX_CLARIFICATION_ROUNDS,
    MAX_SEARCH_RETRIES,
    analyze,
    broaden_search,
    dedupe_jobs,
    make_assess_node,
    make_ask_node,
    make_extract_node,
    make_fetch_node,
    make_plan_node,
    make_synthesize_node,
)
from scout.state import ScoutState


def build_graph(
    *,
    llm=None,
    fetch_fn=None,
    settings: Settings | None = None,
    checkpointer=None,
    store=None,
    batch_size: int | None = None,
):
    settings = settings or get_settings()
    if fetch_fn is None:
        from scout.tools.jobs import fetch_postings

        def fetch_fn(query, location=""):
            return fetch_postings(
                query,
                location=location,
                api_key=settings.serpapi_api_key,
                max_pages=settings.max_pages,
            )

    search_tool = None
    if llm is not None:
        from scout.tools.jobs import make_search_tool

        search_tool = make_search_tool(
            settings.serpapi_api_key, max_pages=settings.max_pages
        )

    size = batch_size or settings.batch_size
    graph = StateGraph(ScoutState)
    graph.add_node("assess_query", make_assess_node(llm))
    graph.add_node("ask_clarification", make_ask_node(store))
    graph.add_node("plan_search", make_plan_node(llm))
    graph.add_node("fetch_jobs", make_fetch_node(fetch_fn, llm=llm, search_tool=search_tool))
    graph.add_node("dedupe_jobs", dedupe_jobs)
    graph.add_node("broaden_search", broaden_search)
    graph.add_node("extract_batch", make_extract_node(llm))
    graph.add_node("analyze", analyze)
    graph.add_node("synthesize", make_synthesize_node(llm))

    graph.add_edge(START, "assess_query")

    def route_after_assess(state: ScoutState):
        if state.get("is_ambiguous") and (
            state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS
        ):
            return "ask_clarification"
        return "plan_search"

    graph.add_conditional_edges(
        "assess_query",
        route_after_assess,
        {"ask_clarification": "ask_clarification", "plan_search": "plan_search"},
    )
    graph.add_edge("ask_clarification", "assess_query")
    graph.add_edge("plan_search", "fetch_jobs")
    graph.add_edge("fetch_jobs", "dedupe_jobs")

    def route_after_dedupe(state: ScoutState):
        unique = len(state.get("deduped_postings") or [])
        if (
            unique < ENOUGH_POSTINGS_THRESHOLD
            and state.get("search_retry_count", 0) < MAX_SEARCH_RETRIES
        ):
            return "broaden_search"
        batches = chunk_batches(state.get("deduped_postings") or [], size=size)
        if not batches:
            return "analyze"
        return [
            Send("extract_batch", {"batch_postings": batch, "batch_index": i})
            for i, batch in enumerate(batches)
        ]

    graph.add_conditional_edges(
        "dedupe_jobs",
        route_after_dedupe,
        {
            "broaden_search": "broaden_search",
            "extract_batch": "extract_batch",
            "analyze": "analyze",
        },
    )
    graph.add_edge("broaden_search", "fetch_jobs")
    graph.add_edge("extract_batch", "analyze")
    graph.add_edge("analyze", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
    )
