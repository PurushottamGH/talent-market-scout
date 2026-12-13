import re
from collections import Counter

from scout.schemas import JobPosting

_CURRENCY_BY_SYMBOL = {"$": "USD", "£": "GBP", "€": "EUR", "₹": "INR"}
_CURRENCY_BY_CODE = {"USD": "USD", "GBP": "GBP", "EUR": "EUR", "INR": "INR", "RS": "INR"}

# Static FX rates to USD, reviewed manually (not live rates). Every brief is
# normalized to target_currency="USD" so quartiles never mix currencies.
FX_TO_USD = {"USD": 1.0, "INR": 1 / 85, "GBP": 1.27, "EUR": 1.08}
SALARY_MIN_USD = 2000
SALARY_MAX_USD = 600000
_LAKH_SUFFIXES = {"l", "lpa", "lakh", "lakhs"}
_PAY_CONTEXT_RE = re.compile(
    r"\b(salary|compensation|ctc|pay)\b|/yr\b|/hr\b|per\s+annum|\blpa\b", re.IGNORECASE
)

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


def _detect_currency(text: str) -> str:
    markers: list[tuple[int, str]] = []
    for symbol, currency in _CURRENCY_BY_SYMBOL.items():
        for match in re.finditer(re.escape(symbol), text):
            markers.append((match.start(), currency))
    for match in re.finditer(r"\b(USD|GBP|EUR|INR|Rs\.?)\b", text, re.IGNORECASE):
        markers.append((match.start(), _CURRENCY_BY_CODE[match.group(1).upper().rstrip(".")]))
    if markers:
        return min(markers)[1]
    if re.search(r"\blakhs?\b|\blpa\b", text, re.IGNORECASE):
        return "INR"
    return "USD"


def _extract_amounts(text: str | None) -> tuple[float, float, str] | None:
    """Annual (low, high, source_currency), or None when no salary-like amount."""
    if not text:
        return None
    currency = _detect_currency(text)

    # An amount counts only with a currency marker or a unit suffix (k/M/lakh);
    # bare numbers in prose ("5 years", "2024", "6,000,000 users") are not salaries.
    raw: list[tuple[float, float]] = []
    for match in re.finditer(
        r"(?:[$£€₹]\s*|\b(?:USD|GBP|EUR|INR|Rs\.?)\s*)?(\d[\d,]*\.?\d*)\s*(lakhs?|lpa|[kKmMl])?\b",
        text,
        re.IGNORECASE,
    ):
        suffix = (match.group(2) or "").lower()
        has_marker = (
            bool(re.search(r"[$£€₹]|\b(?:USD|GBP|EUR|INR|Rs\.?)\b", match.group(0), re.IGNORECASE))
            or suffix in _LAKH_SUFFIXES
            or suffix in ("k", "m")
        )
        if not has_marker:
            continue
        multiplier = 1.0
        if suffix == "k":
            multiplier = 1_000
        elif suffix == "m":
            multiplier = 1_000_000
        elif suffix in _LAKH_SUFFIXES and currency == "INR":
            multiplier = 100_000
        raw.append((float(match.group(1).replace(",", "")), multiplier))
        if len(raw) == 2:
            break
    if not raw:
        return None

    # A range like "₹6 - ₹12 LPA" shares the suffix with the first amount.
    shared = max(multiplier for _, multiplier in raw)
    amounts = [
        (value * shared if multiplier == 1 and shared > 1 and value < 10000 else value) * multiplier
        for value, multiplier in raw
    ]

    lowered = text.lower()
    if re.search(r"\bper hour\b|\ban hour\b|/hr\b|\bhourly\b", lowered):
        multiplier = 2080  # 40 hrs/week * 52 weeks: hourly -> annual
    elif re.search(r"\blpa\b", lowered):
        multiplier = 1  # LPA is already per annum (in lakhs, handled above)
    elif re.search(r"\bper month\b|\ba month\b|/mo\b|\bmonthly\b", lowered):
        multiplier = 12
    elif re.search(r"\bper week\b|\ba week\b|weekly\b", lowered):
        multiplier = 52
    elif re.search(r"\bper day\b|\ba day\b|daily\b", lowered):
        multiplier = 260
    else:
        multiplier = 1
    return min(amounts) * multiplier, max(amounts) * multiplier, currency


def _convert_salary(
    low: float, high: float, source: str, target_currency: str
) -> tuple[float, float, str] | None:
    usd_low = low * FX_TO_USD.get(source, 1.0)
    usd_high = high * FX_TO_USD.get(source, 1.0)
    if usd_low < SALARY_MIN_USD or usd_high > SALARY_MAX_USD:
        return None
    target_rate = FX_TO_USD.get(target_currency.upper(), 1.0)
    return usd_low / target_rate, usd_high / target_rate, target_currency.upper()


def normalize_salary(
    text: str | None, target_currency: str | None = None
) -> tuple[float, float, str] | None:
    parsed = _extract_amounts(text)
    if parsed is None:
        return None
    if target_currency is None:
        return parsed
    return _convert_salary(parsed[0], parsed[1], parsed[2], target_currency)


def salary_from_description(text: str | None) -> str | None:
    """Pay-anchored sentences only; bare figures in prose are never salaries."""
    if not text:
        return None
    segments = [s for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]
    anchored = [segment for segment in segments if _PAY_CONTEXT_RE.search(segment)]
    return " ".join(anchored) if anchored else None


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


def compute_stats(
    postings: list[JobPosting],
    skill_map: dict[str, list[str]],
    target_currency: str = "USD",
) -> dict:
    total = len(postings)
    target = target_currency.upper()
    values: list[float] = []
    dropped_outliers = 0
    inr_converted = 0
    other_converted = 0
    for posting in postings:
        candidates: list[str] = []
        if posting.salary_text:
            candidates.append(posting.salary_text)
        segment = salary_from_description(posting.description)
        if segment:
            candidates.append(segment)
        for candidate in candidates:
            parsed = _extract_amounts(candidate)
            if parsed is None:
                continue
            converted = _convert_salary(parsed[0], parsed[1], parsed[2], target)
            if converted is None:
                dropped_outliers += 1
                continue
            values.append((converted[0] + converted[1]) / 2)
            if parsed[2] == "INR":
                inr_converted += 1
            elif parsed[2] != "USD":
                other_converted += 1
            break

    currency = target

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

    disclosure_rate = (len(values) / total) if total else 0.0
    # Confidence reflects evidence volume, not how good the numbers look:
    # high needs a decent sample with real salary disclosure.
    if total >= 25 and disclosure_rate >= 0.3:
        confidence = "high"
    elif total >= 10:
        confidence = "medium"
    else:
        confidence = "low"

    assumptions: list[str] = []
    if dropped_outliers:
        assumptions.append(
            f"Dropped {dropped_outliers} salary figure(s) outside the USD "
            f"{SALARY_MIN_USD:,}-{SALARY_MAX_USD:,} annual sanity bound."
        )
    run_notes: list[str] = []
    if inr_converted:
        run_notes.append(
            f"Converted {inr_converted} INR salary figure(s) to {target} at a static "
            "1 INR = 1/85 USD rate."
        )
    if other_converted:
        run_notes.append(
            "Converted non-USD salaries to "
            f"{target} at static FX rates (GBP 1.27, EUR 1.08 USD)."
        )

    return {
        "total_postings": total,
        "target_currency": target,
        "assumptions": assumptions,
        "run_notes": run_notes,
        "salary": {
            "currency": currency,
            "disclosed": len(values),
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
