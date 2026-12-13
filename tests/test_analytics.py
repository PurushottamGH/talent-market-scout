import pytest

from scout.analytics import (
    chunk_batches,
    compute_stats,
    dedupe_postings,
    extract_skills_deterministic,
    merge_skill_aliases,
    normalize_salary,
    percentile,
    posting_key,
    salary_from_description,
)
from scout.schemas import JobPosting


def posting(title="Data Analyst", company="Acme", location="New York", **kw):
    return JobPosting(title=title, company=company, location=location, **kw)


def test_hourly_salary_annualizes_with_2080():
    low, high, currency = normalize_salary("$65 an hour")
    assert (low, high, currency) == (65 * 2080, 65 * 2080, "USD")


def test_monthly_salary_annualizes_with_12():
    low, high, currency = normalize_salary("$4,000 a month")
    assert (low, currency) == (4000 * 12, "USD")
    assert high == 4000 * 12


def test_yearly_range_with_k_suffix():
    low, high, currency = normalize_salary("$120K - $150K a year")
    assert (low, high, currency) == (120000, 150000, "USD")


def test_single_yearly_figure_and_gbp():
    assert normalize_salary("£50,000 per year") == (50000, 50000, "GBP")


def test_no_salary_returns_none():
    assert normalize_salary("Competitive package") is None
    assert normalize_salary(None) is None
    assert normalize_salary("") is None


def test_percentile_median_p25_p75():
    values = [100, 200, 300, 400, 500]
    assert percentile(values, 50) == 300
    assert percentile(values, 25) == 200
    assert percentile(values, 75) == 400
    assert percentile([], 50) is None


def test_dedupe_by_normalized_title_company_location():
    a = posting(title="Data Analyst!", company="ACME Inc.", location="New York, NY")
    b = posting(title="data analyst", company="acme inc", location="new york ny")
    c = posting(title="Data Analyst", company="Other Co", location="New York")
    assert dedupe_postings([a, b, c]) == [a, c]


def test_dedupe_falls_back_to_link_when_title_missing():
    a = posting(title="", company="", location="", link="https://example.com/j/1")
    b = posting(title="", company="", location="", link="https://example.com/j/1")
    assert posting_key(a) == posting_key(b)
    assert len(dedupe_postings([a, b])) == 1


def test_skill_alias_merge_canonicalizes():
    merged = merge_skill_aliases({"JS": 3, "JavaScript": 2, "React.js": 4, "reactjs": 1})
    assert merged["JavaScript"] == 5
    assert merged["React"] == 5


def test_deterministic_skill_extraction_uses_aliases():
    skills = extract_skills_deterministic("We need Python, JS and React.js with SQL")
    assert {"Python", "JavaScript", "React", "SQL"} <= set(skills)


def test_chunk_batches_splits_over_200():
    batches = chunk_batches(list(range(205)), size=25)
    assert len(batches) == 9
    assert batches[0] == list(range(25))
    assert batches[-1] == list(range(200, 205))
    assert chunk_batches([], size=25) == []


def test_compute_stats_salary_disclosure_and_counts():
    postings = [
        posting(title="Data Analyst", company="Acme", salary_text="$100,000 a year", description="Python SQL"),
        posting(title="Senior Data Analyst", company="Acme", salary_text="$120,000 a year", description="Python"),
        posting(title="BI Analyst", company="Beta", salary_text="Competitive", description="SQL Excel"),
        posting(title="Reporting Analyst", company="Beta", salary_text="$140,000 a year", description="Tableau"),
    ]
    skill_map = {posting_key(p): extract_skills_deterministic(p.description) for p in postings}
    stats = compute_stats(postings, skill_map)
    assert stats["total_postings"] == 4
    assert stats["salary"]["disclosed"] == 3
    assert stats["salary"]["total"] == 4
    assert stats["salary"]["disclosure_rate"] == 0.75
    assert stats["salary"]["median"] == 120000
    assert stats["salary"]["p25"] == 110000
    assert stats["salary"]["p75"] == 130000
    assert stats["top_employers"][0]["name"] == "Acme"
    assert {s["name"] for s in stats["top_skills"]} >= {"Python", "SQL"}


def test_compute_stats_zero_postings_is_honest():
    stats = compute_stats([], {})
    assert stats["total_postings"] == 0
    assert stats["salary"]["median"] is None
    assert stats["salary"]["disclosure_rate"] == 0.0
    assert stats["confidence"] == "low"


def test_inr_lpa_range_parses_to_annual_inr():
    assert normalize_salary("₹6 - ₹12 LPA") == (600000, 1200000, "INR")


def test_inr_lakh_word_and_rs_marker():
    assert normalize_salary("Rs. 12 lakhs per annum") == (1200000, 1200000, "INR")
    assert normalize_salary("INR 18 LPA") == (1800000, 1800000, "INR")


def test_inr_converts_to_usd_at_static_rate():
    result = normalize_salary("₹12 LPA", target_currency="USD")
    assert result == pytest.approx((1200000 / 85, 1200000 / 85, "USD"))


def test_description_valuation_and_bare_numbers_are_not_salaries():
    assert salary_from_description("Acme is a $1.5B company hiring analysts") is None
    stats = compute_stats(
        [
            posting(description="Acme, a $1.5B company, has 6,000,000 users"),
            posting(title="Other", description="Our platform serves 6,000,000 customers"),
        ],
        {},
    )
    assert stats["salary"]["disclosed"] == 0
    assert stats["salary"]["median"] is None


def test_description_salary_requires_pay_context_and_drops_outliers():
    stats = compute_stats(
        [
            posting(
                title="Analyst A",
                description="Acme is a $1.5B company. Salary for this role is $95,000 per year.",
            ),
            posting(title="Analyst B", salary_text="$6,000,000 a year"),
        ],
        {},
    )
    assert stats["target_currency"] == "USD"
    assert stats["salary"]["disclosed"] == 1
    assert stats["salary"]["median"] == 95000
    assert any("Dropped" in note for note in stats["assumptions"])


def test_inr_salaries_convert_into_sane_usd_stats_with_run_note():
    postings = [
        posting(title="Analyst A", salary_text="₹6 - ₹12 LPA"),
        posting(title="Analyst B", salary_text="₹18 LPA"),
    ]
    stats = compute_stats(postings, {})
    assert stats["salary"]["currency"] == "USD"
    assert stats["salary"]["disclosed"] == 2
    assert stats["salary"]["median"] == pytest.approx(((900000 / 85) + (1800000 / 85)) / 2)
    assert any("1/85" in note for note in stats["run_notes"])


def test_recency_buckets_parse_relative_dates():
    postings = [
        posting(posted_at="Today"),
        posting(posted_at="3 days ago"),
        posting(posted_at="2 weeks ago"),
        posting(posted_at="45 days ago"),
        posting(posted_at=None),
    ]
    stats = compute_stats(postings, {})
    assert stats["recency"] == {"last_7_days": 2, "last_30_days": 1, "older_or_unknown": 2}
