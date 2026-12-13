from scout.render import brief_to_json, brief_to_markdown
from scout.schemas import MarketBrief, NamedCount, SalaryStats


def sample_brief():
    return MarketBrief(
        query="Senior Data Analyst",
        location="New York",
        generated_at="2026-12-13T00:00:00+00:00",
        total_postings=12,
        salary=SalaryStats(
            currency="USD", disclosed=9, total=12, disclosure_rate=0.75,
            median=120000, p25=110000, p75=130000,
        ),
        top_employers=[NamedCount(name="Acme", count=5)],
        top_skills=[NamedCount(name="Python", count=8)],
        recency={"last_7_days": 4, "last_30_days": 5, "older_or_unknown": 3},
        confidence="medium",
        summary="Median roles cluster around USD 120,000.",
        caveats=["Salary disclosure is incomplete."],
        queries_used=["Senior Data Analyst jobs in New York"],
    )


def test_markdown_contains_grounded_sections():
    md = brief_to_markdown(sample_brief())
    assert "# Market brief" in md
    assert "120,000" in md
    assert "Acme" in md
    assert "| Python | 8 |" in md
    assert "Salary disclosure is incomplete." in md


def test_markdown_handles_missing_salary():
    brief = sample_brief()
    brief.salary = SalaryStats(total=3, disclosed=0)
    md = brief_to_markdown(brief)
    assert "Not disclosed" in md


def test_json_round_trips():
    data = brief_to_json(sample_brief())
    assert data["total_postings"] == 12
    assert data["salary"]["median"] == 120000
    assert MarketBrief(**data).query == "Senior Data Analyst"
