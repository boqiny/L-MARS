"""Tavily search tool for L-MARS.

Tavily is designed for AI-agent use: it returns clean, extracted page content
rather than raw HTML snippets, which avoids the 403-blocked / Quizlet-noise
problem we see with Serper.

search_depth="advanced" makes Tavily actually crawl and extract content from
each result page server-side — no client-side scraping needed.
"""
from __future__ import annotations

import os
import random as _random
import sys
import threading
import time


# Key pool read from the environment. Provide a single key via TAVILY_API_KEY,
# or a comma-separated pool via TAVILY_API_KEYS to spread quota across keys.
# Each call random-selects one from the pool. When a key trips an auth/quota
# error we drop it for the rest of the process so later calls do not pick it.
_FAILED_KEYS: set[str] = set()
_FAILED_LOCK = threading.Lock()


def _mark_key_dead(api_key: str, reason: str) -> None:
    with _FAILED_LOCK:
        if api_key not in _FAILED_KEYS:
            _FAILED_KEYS.add(api_key)
            print(
                f"Tavily key …{api_key[-6:]} excluded from pool ({reason}). "
                f"{len(_FAILED_KEYS)} key(s) now excluded.",
                file=sys.stderr,
                flush=True,
            )


def _load_keys() -> list[str]:
    """Collect Tavily keys from TAVILY_API_KEYS (comma-separated) and TAVILY_API_KEY."""
    pool: list[str] = []
    for raw in (os.getenv("TAVILY_API_KEYS") or "").split(","):
        k = raw.strip()
        if k and k not in pool:
            pool.append(k)
    single = (os.getenv("TAVILY_API_KEY") or "").strip()
    if single and single not in pool:
        pool.append(single)
    return pool


def _pick_key() -> str | None:
    with _FAILED_LOCK:
        pool = [k for k in _load_keys() if k not in _FAILED_KEYS]
    if not pool:
        return None
    return _random.choice(pool)


def search_tavily(
    query: str,
    max_results: int = 5,
    search_depth: str = "advanced",
    max_retries: int = 5,
) -> str:
    """Search via Tavily and return a formatted string of results.

    Retries up to ``max_retries`` times with exponential backoff on rate-limit
    errors (the dev key has lower QPS limits than production keys).

    Args:
        query:        Search query string.
        max_results:  Maximum number of results to return (default 5).
        search_depth: "basic" (fast, snippets only) or "advanced" (extracts
                      full page content server-side). Default: "advanced".
        max_retries:  Max attempts before giving up (default 5).

    Returns:
        Formatted string with title, URL, and extracted content per result.
        Returns an error string on failure — never raises.
    """
    try:
        from tavily import TavilyClient
    except ImportError:
        return "Error: tavily-python not installed. Run: pip install tavily-python"

    response = None
    for attempt in range(max_retries):
        api_key = _pick_key()
        if not api_key:
            if not _load_keys():
                return "Error: no Tavily API key set (TAVILY_API_KEY or TAVILY_API_KEYS)."
            return "Error: no Tavily API key available (all keys excluded)."
        client = TavilyClient(api_key)
        try:
            response = client.search(
                query=query,
                max_results=max_results,
                search_depth=search_depth,
            )
            break  # success
        except Exception as e:
            err_str = str(e).lower()
            is_rate_limit = any(
                kw in err_str for kw in ("excessive", "rate", "429", "too many", "blocked")
            )
            # Auth, payment, quota, or key-invalid errors → permanently drop key
            is_auth_or_quota = any(
                kw in err_str for kw in (
                    "401", "403", "402", "unauthorized", "forbidden", "invalid",
                    "expired", "quota", "exceeded", "payment", "billing", "api_key",
                    "api key", "usage_limit",
                )
            )
            if is_auth_or_quota and not is_rate_limit:
                _mark_key_dead(api_key, str(e)[:100])
                # Retry immediately with a different key; do not consume backoff
                continue
            wait = 2 ** attempt  # 1s, 2s, 4s, 8s, 16s
            if is_rate_limit and attempt < max_retries - 1:
                print(
                    f"Tavily rate limit on key …{api_key[-6:]} "
                    f"(attempt {attempt + 1}/{max_retries}), retrying in {wait}s…",
                    file=sys.stderr,
                )
                time.sleep(wait)
            else:
                print(f"Tavily API error on key …{api_key[-6:]}: {e}", file=sys.stderr)
                return f"Error during Tavily search: {e}"
    else:
        return "Error during Tavily search: max retries exceeded"

    if response is None:
        return "Error during Tavily search: no response after retries"

    results = response.get("results", [])
    if not results:
        return "No Tavily search results found."

    lines = [f"Found {len(results)} web results:\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.get('title', '(no title)')}")
        lines.append(f"   URL: {r.get('url', '')}")
        content = r.get("content", "").strip()
        if content:
            lines.append(f"   Content: {content}")
        lines.append("")

    return "\n".join(lines)
