from scout.schemas import MarketBrief


def brief_to_json(brief: MarketBrief | dict) -> dict:
    if isinstance(brief, MarketBrief):
        return brief.model_dump(mode="json")
    return dict(brief)


def _money(value, currency: str) -> str:
    return f"{currency} {value:,.0f}" if value is not None else "Not disclosed"


def brief_to_markdown(brief: MarketBrief | dict) -> str:
    brief = brief if isinstance(brief, MarketBrief) else MarketBrief(**brief)
    salary = brief.salary
    lines = [
        f"# Market brief: {brief.query}",
        "",
        f"- Location: {brief.location or 'Not specified'}",
        f"- Generated: {brief.generated_at}",
        f"- Postings analyzed: {brief.total_postings}",
        f"- Confidence: {brief.confidence}",
        "",
        "## Summary",
        "",
        brief.summary or "No summary available.",
        "",
        "## Salary",
        "",
        "| Currency | Disclosed | Median | P25 | P75 |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| {salary.currency} | {salary.disclosed}/{salary.total} "
            f"({salary.disclosure_rate:.0%}) | {_money(salary.median, salary.currency)} "
            f"| {_money(salary.p25, salary.currency)} | {_money(salary.p75, salary.currency)} |"
        ),
        "",
        "## Top employers",
        "",
    ]
    if brief.top_employers:
        lines += ["| Employer | Postings |", "| --- | --- |"]
        lines += [f"| {e.name} | {e.count} |" for e in brief.top_employers]
    else:
        lines.append("No employer data in the returned postings.")
    lines += ["", "## Top skills", ""]
    if brief.top_skills:
        lines += ["| Skill | Postings |", "| --- | --- |"]
        lines += [f"| {s.name} | {s.count} |" for s in brief.top_skills]
    else:
        lines.append("No skills extracted from the returned postings.")
    lines += ["", "## Recency", "", "| Window | Postings |", "| --- | --- |"]
    lines += [f"| {bucket} | {count} |" for bucket, count in brief.recency.items()]
    lines += ["", "## Queries used", ""]
    lines += [f"- {query}" for query in brief.queries_used] or ["- None recorded"]
    lines += ["", "## Caveats", ""]
    lines += [f"- {caveat}" for caveat in brief.caveats] or ["- None recorded"]
    if brief.assumptions:
        lines += ["", "## Assumptions", ""]
        lines += [f"- {note}" for note in brief.assumptions]
    if brief.run_notes:
        lines += ["", "## Run notes", ""]
        lines += [f"- {note}" for note in brief.run_notes]
    if brief.errors:
        lines += ["", "## Errors", ""]
        lines += [f"- {error}" for error in brief.errors]
    lines.append("")
    return "\n".join(lines)
