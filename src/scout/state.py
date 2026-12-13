import operator
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ScoutState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    raw_query: str
    location: str
    effective_query: str
    is_ambiguous: bool
    clarifying_question: str
    clarification_rounds: int
    clarification_answers: Annotated[list[dict], operator.add]
    clarification_unresolved: bool
    search_plan: dict | None
    queries_used: list[str]
    search_retry_count: int
    postings: Annotated[list[dict], operator.add]
    deduped_postings: list[dict]
    batch_postings: list[dict]
    batch_index: int
    skill_extractions: Annotated[list[dict], operator.add]
    stats: dict | None
    brief: dict | None
    errors: Annotated[list[dict], operator.add]
