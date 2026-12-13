from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas import JobPosting
from scout.tools.jobs import MAX_RETRIES, fetch_postings


def sample_postings(n=3):
    titles = ["Senior Data Analyst", "Data Analyst", "BI Analyst"]
    return [
        JobPosting(
            title=titles[i % len(titles)] + (f" #{i}" if i >= len(titles) else ""),
            company="Acme",
            location="New York",
            description="Python SQL dashboards",
            salary_text="$120,000 a year",
        )
        for i in range(n)
    ]


def fake_fetch(postings=None, error=None):
    def _fetch(query, location=""):
        return (list(postings or []), error)

    return _fetch


def config(thread):
    return {"configurable": {"thread_id": thread}}


def test_clear_query_completes_without_interrupt():
    graph = build_graph(llm=None, fetch_fn=fake_fetch(sample_postings(3)))
    result = graph.invoke(
        {"messages": [], "raw_query": "Senior Data Analyst", "location": "New York"},
        config("clear-1"),
    )
    assert "__interrupt__" not in result
    brief = result["brief"]
    assert brief["total_postings"] == 3
    assert brief["salary"]["median"] == 120000
    assert brief["confidence"] == "low"
    assert brief["summary"]


def test_ambiguous_query_interrupts_and_resume_completes():
    graph = build_graph(llm=None, fetch_fn=fake_fetch(sample_postings(2)))
    result = graph.invoke({"messages": [], "raw_query": "data jobs"}, config("amb-1"))
    assert "__interrupt__" in result
    question = result["__interrupt__"][0].value
    assert "role" in question.lower()

    result = graph.invoke(
        Command(resume="Data Analyst in New York with 2 years of experience"),
        config("amb-1"),
    )
    assert "__interrupt__" not in result
    assert result["brief"]["total_postings"] == 2
    answers = result["clarification_answers"]
    assert answers[0]["answer"].startswith("Data Analyst")


def test_vague_answer_reasks_then_proceeds_after_round_cap():
    graph = build_graph(llm=None, fetch_fn=fake_fetch(sample_postings(1)))
    result = graph.invoke({"messages": [], "raw_query": "data jobs"}, config("vague-1"))
    assert "__interrupt__" in result

    result = graph.invoke(Command(resume="anything"), config("vague-1"))
    assert "__interrupt__" in result

    result = graph.invoke(Command(resume="anything"), config("vague-1"))
    assert "__interrupt__" not in result
    assert "clarification" in " ".join(result["brief"]["caveats"]).lower()


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_fetch_retries_are_capped_at_two():
    calls = {"n": 0}

    def failing_http_get(url, params, timeout):
        calls["n"] += 1
        raise RuntimeError("boom for url api_key=SUPERSECRET")

    postings, error = fetch_postings(
        "Data Analyst",
        api_key="SUPERSECRET",
        http_get=failing_http_get,
        sleeper=lambda seconds: None,
    )
    assert MAX_RETRIES == 2
    assert calls["n"] == 3
    assert postings == []
    assert error
    assert "SUPERSECRET" not in error


def test_fetch_paginates_with_next_page_token_up_to_cap():
    calls = []

    def http_get(url, params, timeout):
        calls.append(dict(params))
        if "next_page_token" not in params:
            return FakeResponse(
                {
                    "jobs_results": [{"title": "Analyst", "company_name": "Acme"}],
                    "serpapi_pagination": {"next_page_token": "tok2"},
                }
            )
        return FakeResponse({"jobs_results": [{"title": "Analyst 2", "company_name": "Beta"}]})

    postings, error = fetch_postings(
        "Data Analyst", api_key="k", http_get=http_get, max_pages=3, sleeper=lambda s: None
    )
    assert error is None
    assert [p.title for p in postings] == ["Analyst", "Analyst 2"]
    assert len(calls) == 2
    assert calls[1]["next_page_token"] == "tok2"


def test_api_failure_yields_honest_zero_evidence_brief():
    graph = build_graph(llm=None, fetch_fn=fake_fetch([], error="SerpApi timeout"))
    result = graph.invoke(
        {"messages": [], "raw_query": "Senior Data Analyst", "location": "New York"},
        config("fail-1"),
    )
    brief = result["brief"]
    assert brief["total_postings"] == 0
    assert brief["confidence"] == "low"
    assert brief["salary"]["median"] is None
    assert brief["errors"]


def test_many_postings_flow_through_extraction_batches():
    graph = build_graph(llm=None, fetch_fn=fake_fetch(sample_postings(60)), batch_size=25)
    result = graph.invoke(
        {"messages": [], "raw_query": "Senior Data Analyst", "location": "New York"},
        config("batch-1"),
    )
    assert result["brief"]["total_postings"] == 60
    assert len(result["skill_extractions"]) == 60
    assert result["brief"]["top_skills"]


def test_dedupe_broaden_loop_triggers_below_15_and_caps_at_two_retries():
    recorded = []

    def thin_fetch(query, location=""):
        recorded.append(query)
        return (sample_postings(3), None)

    graph = build_graph(llm=None, fetch_fn=thin_fetch)
    result = graph.invoke(
        {"messages": [], "raw_query": "Senior Data Analyst", "location": "New York"},
        config("broaden-cap-1"),
    )
    assert result["search_retry_count"] == 2
    assert result["brief"]["total_postings"] == 3
    # Initial round uses the planned (seniority-specific) queries; the two
    # broaden retries fetch again with widened, seniority-free variants.
    assert len(recorded) > 2
    assert any("Senior" not in query for query in recorded[2:])


def test_broaden_loop_stops_once_enough_postings_found():
    def fetch(query, location=""):
        if "Senior" in query:
            return (sample_postings(3), None)
        return (sample_postings(20), None)

    graph = build_graph(llm=None, fetch_fn=fetch)
    result = graph.invoke(
        {"messages": [], "raw_query": "Senior Data Analyst", "location": "New York"},
        config("broaden-stop-1"),
    )
    assert result["search_retry_count"] == 1
    assert result["brief"]["total_postings"] >= 20


class _FakeStructuredLLM:
    def __init__(self, ambiguous):
        self._ambiguous = ambiguous

    def with_structured_output(self, model):
        from scout.schemas import BatchExtraction, MarketBrief, SearchPlan

        if model is SearchPlan:
            judged = SearchPlan(ambiguous=self._ambiguous, clarifying_question="Which level?")
        elif model is BatchExtraction:
            judged = BatchExtraction()
        elif model is MarketBrief:
            judged = MarketBrief(query="fake")
        else:
            judged = model()

        class _Runnable:
            def invoke(self, messages):
                return judged

        return _Runnable()


def test_specific_role_and_location_not_paused_by_llm_ambiguity_flag():
    graph = build_graph(
        llm=_FakeStructuredLLM(ambiguous=True),
        fetch_fn=fake_fetch(sample_postings(20)),
    )
    result = graph.invoke(
        {"messages": [], "raw_query": "Data Analyst, Bangalore"}, config("llm-clear-1")
    )
    assert "__interrupt__" not in result
    assert result["brief"]["total_postings"] == 20


def test_vague_core_pauses_even_when_llm_says_clear():
    graph = build_graph(
        llm=_FakeStructuredLLM(ambiguous=False),
        fetch_fn=fake_fetch(sample_postings(20)),
    )
    result = graph.invoke({"messages": [], "raw_query": "Engineer, Texas"}, config("llm-vague-1"))
    assert "__interrupt__" in result


def test_fetch_jobs_binds_tool_and_uses_model_chosen_arguments():
    from types import SimpleNamespace

    from scout.nodes import make_fetch_node

    class BoundFake:
        def invoke(self, messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_google_jobs",
                        "args": {"query": "Model Chosen Query", "location": "Bangalore"},
                    }
                ]
            )

    class FakeLLM:
        def __init__(self):
            self.bound_tools = None

        def bind_tools(self, tools):
            self.bound_tools = tools
            return BoundFake()

    class StubTool:
        def __init__(self):
            self.calls = []

        def invoke(self, args):
            self.calls.append(args)
            return [JobPosting(title="Analyst", company="Acme").model_dump()]

    llm = FakeLLM()
    tool = StubTool()
    fallback_calls = []

    def fallback_fetch(query, location=""):
        fallback_calls.append(query)
        return ([], None)

    node = make_fetch_node(fallback_fetch, llm=llm, search_tool=tool)
    out = node({"queries_used": ["Planned Query"], "location": "New York"})
    assert llm.bound_tools == [tool]
    assert tool.calls == [{"query": "Model Chosen Query", "location": "Bangalore"}]
    assert fallback_calls == []
    assert out["postings"][0]["title"] == "Analyst"
