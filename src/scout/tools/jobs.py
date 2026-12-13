import re
import time

import requests
from langchain_core.tools import tool

from scout.schemas import JobPosting

SERPAPI_URL = "https://serpapi.com/search.json"
MAX_RETRIES = 2


def _safe_error(exc: Exception, api_key: str) -> str:
    message = f"{type(exc).__name__}: {exc}"
    if api_key:
        message = message.replace(api_key, "***")
    message = re.sub(r"api_key=[^&\s]+", "api_key=***", message)
    return message[:300]


def _salary_text(item: dict) -> str | None:
    detected = item.get("detected_extensions") or {}
    salary = detected.get("salary") or item.get("salary")
    if isinstance(salary, dict):
        return str(salary.get("value") or salary) or None
    return str(salary) if salary else None


def _posted_at(item: dict) -> str | None:
    if item.get("date"):
        return str(item["date"])
    for extension in item.get("extensions") or []:
        text = str(extension)
        if re.search(r"ago|today|yesterday", text, re.IGNORECASE):
            return text
    return None


def _to_posting(item: dict, source_query: str) -> JobPosting:
    return JobPosting(
        title=str(item.get("title") or ""),
        company=str(item.get("company_name") or item.get("company") or ""),
        location=str(item.get("location") or ""),
        description=str(item.get("description") or ""),
        salary_text=_salary_text(item),
        link=item.get("share_link") or item.get("link"),
        posted_at=_posted_at(item),
        source_query=source_query,
    )


def fetch_postings(
    query: str,
    location: str = "",
    *,
    api_key: str = "",
    http_get=None,
    max_pages: int = 3,
    timeout: int = 15,
    sleeper=time.sleep,
) -> tuple[list[JobPosting], str | None]:
    http_get = http_get or (lambda url, params, timeout: requests.get(url, params=params, timeout=timeout))
    params: dict = {
        "engine": "google_jobs",
        "q": query,
        "api_key": api_key,
        "hl": "en",
        "gl": "us",
    }
    if location:
        params["location"] = location

    postings: list[JobPosting] = []
    # SerpApi paginates via serpapi_pagination.next_page_token; stop when it
    # disappears or the page cap (quota discipline) is hit.
    for _page in range(max_pages):
        data = None
        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = http_get(SERPAPI_URL, params, timeout)
                response.raise_for_status()
                data = response.json()
                break
            except Exception as exc:
                last_error = exc
                if attempt < MAX_RETRIES:
                    sleeper(0.5 * (2**attempt))
        if data is None:
            error = _safe_error(last_error, api_key) if last_error else "SerpApi request failed"
            return postings, f"SerpApi fetch failed for query {query!r}: {error}"
        for item in data.get("jobs_results") or []:
            postings.append(_to_posting(item, query))
        token = (data.get("serpapi_pagination") or {}).get("next_page_token")
        if not token:
            break
        params["next_page_token"] = token
    return postings, None


def make_search_tool(api_key: str, max_pages: int = 3):
    @tool
    def search_google_jobs(query: str, location: str = "") -> list[dict]:
        """Search Google Jobs via SerpApi for a query, optionally in a location."""
        postings, error = fetch_postings(
            query, location=location, api_key=api_key, max_pages=max_pages
        )
        if error and not postings:
            return [{"error": error}]
        return [posting.model_dump() for posting in postings]

    return search_google_jobs
