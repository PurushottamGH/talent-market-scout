import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command


def run_scout(query, location="", *, graph, input_fn=input, print_fn=print):
    thread_id = f"cli-{uuid.uuid4().hex[:12]}"
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [], "raw_query": query, "location": location}, config
    )
    while "__interrupt__" in result:
        interrupt = result["__interrupt__"][0]
        question = getattr(interrupt, "value", str(interrupt))
        print_fn(f"\nClarification needed: {question}")
        answer = input_fn("Your answer: ")
        result = graph.invoke(Command(resume=answer), config)
    return result, result.get("clarification_answers") or []


def save_sample(base_path, brief, qa_log):
    from scout.render import brief_to_json, brief_to_markdown

    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    data = brief_to_json(brief)
    base.with_suffix(".json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    base.with_suffix(".md").write_text(brief_to_markdown(brief), encoding="utf-8")
    qa_path = base.parent / f"{base.name}-qa.json"
    qa_path.write_text(json.dumps(qa_log, indent=2), encoding="utf-8")
    return base


def main(argv=None):
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("--query", default="", help="Job-market question to scout")
    parser.add_argument("--location", default="", help="Optional location filter")
    parser.add_argument(
        "--save-sample",
        default="",
        metavar="PATH",
        help="Write PATH.json, PATH.md and PATH-qa.json for this run",
    )
    args = parser.parse_args(argv)

    from scout.config import get_llm, get_settings
    from scout.graph import build_graph
    from scout.render import brief_to_markdown

    query = args.query or input("What job market do you want to scout? ").strip()
    if not query:
        parser.error("a query is required (pass --query or type one)")

    settings = get_settings()
    graph = build_graph(llm=get_llm(settings), settings=settings)
    result, qa_log = run_scout(query, args.location, graph=graph)
    brief = result.get("brief") or {}
    print("\n" + brief_to_markdown(brief))
    if args.save_sample:
        saved = save_sample(args.save_sample, brief, qa_log)
        print(f"Saved sample to {saved}.json / {saved}.md / {saved}-qa.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
