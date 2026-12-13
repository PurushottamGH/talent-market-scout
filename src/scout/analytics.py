import re
from collections import Counter

from scout.schemas import JobPosting

_CURRENCY_BY_SYMBOL = {"$": "USD", "£": "GBP", "€": "EUR"}
_CURRENCY_BY_CODE = {"USD": "USD", "GBP": "GBP", "EUR": "EUR"}

# Canonical skill -> aliases seen in postings. Keep this list interview-readable;
# extraction is substring/word matching over title + description.
SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node.js", "nodejs", "node"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo"],
    "Java": ["java"],
    "Go": ["golang", "go"],
    "Rust": ["rust"],
    "C++": ["c++"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Excel": ["excel"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Git": ["git"],
    "Spark": ["spark", "pyspark"],
    "Kafka": ["kafka"],
    "Snowflake": ["snowflake"],
    "Airflow": ["airflow"],
    "Communication": ["communication", "stakeholder"],
    "A/B Testing": ["a/b testing", "ab testing"],
    "Statistics": ["statistics", "statistical"],
}

_ALIAS_TO_CANONICAL = {
    alias: canonical
    for canonical, aliases in SKILL_ALIASES.items()
    for alias in aliases
}
_ALIAS_TO_CANONICAL.update({c.lower(): c for c in SKILL_ALIASES})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def posting_key(posting: JobPosting) -> str:
    key = "|".join(
        [_norm(posting.title), _norm(posting.company), _norm(posting.location)]
    ).strip("|")
    return key or (posting.link or "").strip()


def dedupe_postings(postings: list[JobPosting]) -> list[JobPosting]:
    seen: set[str] = set()
    unique: list[JobPosting] = []
    for posting in postings:
        key = posting_key(posting)
        if key and key in seen:
            continue
        seen.add(key)
        unique.append(posting)
    return unique


def chunk_batches(items: list, size: int = 25) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def normalize_salary(text: str | None) -> tuple[float, float, str] | None:
    if not text:
        return None
    currency = "USD"
    symbol_match = re.search(r"[$£€]", text)
    if symbol_match:
        currency = _CURRENCY_BY_SYMBOL[symbol_match.group(0)]
    else:
        code_match = re.search(r"\b(USD|GBP|EUR)\b", text, re.IGNORECASE)
        if code_match:
            currency = _CURRENCY_BY_CODE[code_match.group(1).upper()]

    # An amount counts only with a currency marker or a k/M suffix; bare numbers
    # in prose ("5 years", "2024") are not salaries.
    amounts: list[float] = []
    for match in re.finditer(
        r"(?:[$£€]\s*|\b(?:USD|GBP|EUR)\s*)?(\d[\d,]*\.?\d*)\s*([kKmM])?", text
    ):
        has_marker = bool(re.search(r"[$£€]", match.group(0))) or bool(
            re.search(r"\b(USD|GBP|EUR)\b", match.group(0), re.IGNORECASE)
        )
        suffix = (match.group(2) or "").lower()
        if not (has_marker or suffix):
            continue
        value = float(match.group(1).replace(",", ""))
        if suffix == "k":
            value *= 1_000
        elif suffix == "m":
            value *= 1_000_000
        amounts.append(value)
        if len(amounts) == 2:
            break
    if not amounts:
        return None

    lowered = text.lower()
    if re.search(r"\bper hour\b|\ban hour\b|/hr\b|\bhourly\b", lowered):
        multiplier = 2080  # 40 hrs/week * 52 weeks: hourly -> annual
    elif re.search(r"\bper month\b|\ba month\b|/mo\b|\bmonthly\b", lowered):
        multiplier = 12
    elif re.search(r"\bper week\b|\ba week\b|weekly\b", lowered):
        multiplier = 52
    elif re.search(r"\bper day\b|\ba day\b|daily\b", lowered):
        multiplier = 260
    else:
        multiplier = 1
    low, high = min(amounts) * multiplier, max(amounts) * multiplier
    return low, high, currency


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (p / 100) * (len(ordered) - 1)
    low_index = int(rank)
    high_index = min(low_index + 1, len(ordered) - 1)
    fraction = rank - low_index
    return ordered[low_index] + fraction * (ordered[high_index] - ordered[low_index])


def merge_skill_aliases(counts) -> Counter:
    merged: Counter = Counter()
    for raw, count in counts.items():
        canonical = _ALIAS_TO_CANONICAL.get((raw or "").strip().lower(), (raw or "").strip())
        if canonical:
            merged[canonical] += count
    return merged


def extract_skills_deterministic(text: str) -> list[str]:
    lowered = f" {(text or '').lower()} "
    found: list[str] = []
    for canonical, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            if canonical == "Go" and alias == "go":
                pattern = r"\bgo\b|\bgolang\b"
            elif alias in ("js", "ts", "ml", "k8s"):
                pattern = rf"\b{re.escape(alias)}\b"
            elif re.fullmatch(r"[a-z0-9.+\-/ ]+", alias) and " " not in alias:
                pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            else:
                pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if re.search(pattern, lowered):
                found.append(canonical)
                break
    return found


def _days_ago(posted_at: str | None) -> int | None:
    if not posted_at:
        return None
    text = posted_at.lower()
    if "today" in text or "hour" in text:
        return 0
    if "yesterday" in text:
        return 1
    match = re.search(r"(\d+)\s*(day|week|month)s?\s*ago", text)
    if not match:
        match = re.search(r"(\d+)\s*(day|week|month)s?\b", text)
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2)
    return amount * {"day": 1, "week": 7, "month": 30}[unit]


def compute_stats(postings: list[JobPosting], skill_map: dict[str, list[str]]) -> dict:
    total = len(postings)
    parsed: list[tuple[float, str]] = []
    for posting in postings:
        result = normalize_salary(posting.salary_text) or normalize_salary(posting.description)
        if result:
            low, high, currency = result
            parsed.append(((low + high) / 2, currency))

    currency = "USD"
    values: list[float] = []
    if parsed:
        currency = Counter(c for _, c in parsed).most_common(1)[0][0]
        values = [v for v, c in parsed if c == currency]

    skill_counts: Counter = Counter()
    for skills in skill_map.values():
        skill_counts.update(skills)
    skill_counts = merge_skill_aliases(skill_counts)

    employer_counts: Counter = Counter()
    display_names: dict[str, str] = {}
    for posting in postings:
        name = (posting.company or "").strip()
        if not name:
            continue
        key = _norm(name)
        display_names.setdefault(key, name)
        employer_counts[key] += 1

    recency = {"last_7_days": 0, "last_30_days": 0, "older_or_unknown": 0}
    for posting in postings:
        days = _days_ago(posting.posted_at)
        if days is not None and days <= 7:
            recency["last_7_days"] += 1
        elif days is not None and days <= 30:
            recency["last_30_days"] += 1
        else:
            recency["older_or_unknown"] += 1

    disclosure_rate = (len(parsed) / total) if total else 0.0
    # Confidence reflects evidence volume, not how good the numbers look:
    # high needs a decent sample with real salary disclosure.
    if total >= 25 and disclosure_rate >= 0.3:
        confidence = "high"
    elif total >= 10:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "total_postings": total,
        "salary": {
            "currency": currency,
            "disclosed": len(parsed),
            "total": total,
            "disclosure_rate": round(disclosure_rate, 4),
            "median": percentile(values, 50),
            "p25": percentile(values, 25),
            "p75": percentile(values, 75),
        },
        "top_employers": [
            {"name": display_names[key], "count": count}
            for key, count in employer_counts.most_common(10)
        ],
        "top_skills": [
            {"name": name, "count": count} for name, count in skill_counts.most_common(10)
        ],
        "recency": recency,
        "confidence": confidence,
    }
