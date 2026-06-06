"""
Three-provider web search: Claude native → Tavily → Brave.

All three providers expose the same normalised interface (list[WebResult]).
Missing API keys, unavailable accounts, and network errors all cause a provider
to return None — the caller falls through to the next one. search() never raises.

Provider priority (auto mode):
  1. Claude native  — Anthropic's server-side web_search_20250305 tool
  2. Tavily         — deep research API; best for multi-step / advanced queries
  3. Brave          — broad cheap fallback

Callers can request a specific provider explicitly. This module is NEVER called
automatically — only on explicit user action. Results are NEVER injected into the
drafting context; that only happens when the user saves a result.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional

from . import config

_TIMEOUT = 15


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str
    provider: str  # "claude" | "tavily" | "brave"


# ── public interface ──────────────────────────────────────────────────────────

def search(
    query: str,
    depth: str = "standard",
    provider: str = "auto",
) -> list[WebResult]:
    """Run a web search. Never raises; returns [] if nothing works.

    query    — the search query
    depth    — "standard" (fast) or "advanced" (deeper, more Tavily calls)
    provider — "auto"  : layered fallback (claude → tavily → brave)
               "claude": native Anthropic tool only
               "tavily": Tavily API only
               "brave" : Brave Search API only
    """
    q = (query or "").strip()
    if not q:
        return []

    if provider == "claude":
        return _search_claude(q, depth) or []
    if provider == "tavily":
        return _search_tavily(q, depth) or []
    if provider == "brave":
        return _search_brave(q) or []

    # auto: try providers in priority order; stop at the first that returns results
    for attempt in (_search_claude(q, depth), _search_tavily(q, depth), _search_brave(q)):
        if attempt is not None:
            return attempt
    return []


# ── Claude native (Anthropic web_search_20250305 server tool) ─────────────────

def _search_claude(query: str, depth: str) -> Optional[list[WebResult]]:
    """Call AnthropicProvider.web_search_native and normalise to WebResult list.
    Returns None (not []) when the provider is unavailable or unsupported so
    callers can fall through to the next provider.
    """
    try:
        from .llm.providers import AnthropicProvider, ProviderUnavailable
        prov = AnthropicProvider("claude-3-5-haiku-20241022")
    except Exception:
        return None

    try:
        raw = prov.web_search_native(query, depth)
    except Exception:
        return None

    if raw is None:
        return None

    synthesis, sources = raw
    results: list[WebResult] = []
    for s in sources:
        results.append(WebResult(
            title=s.get("title", "") or s.get("url", ""),
            url=s.get("url", ""),
            snippet=s.get("snippet", "")[:400],
            provider="claude",
        ))

    # If Claude answered but returned no structured sources, surface the synthesis
    if not results and synthesis:
        results.append(WebResult(
            title=f"Claude: {query[:60]}",
            url="",
            snippet=synthesis[:500],
            provider="claude",
        ))

    return results if results else None


# ── Tavily ────────────────────────────────────────────────────────────────────

def _search_tavily(query: str, depth: str) -> Optional[list[WebResult]]:
    """Search via Tavily API. Returns None if the key is missing or the call fails."""
    key = config.get_secret("tavily")
    if not key:
        return None

    payload = json.dumps({
        "api_key": key,
        "query": query,
        "search_depth": "advanced" if depth == "advanced" else "basic",
        "include_answer": True,
        "max_results": 8,
    }).encode()
    try:
        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None

    answer = data.get("answer", "")
    results: list[WebResult] = []
    for r in (data.get("results") or [])[:10]:
        url = r.get("url", "")
        title = r.get("title", "") or url
        snippet = r.get("content", "") or answer or ""
        results.append(WebResult(title=title, url=url, snippet=snippet[:400], provider="tavily"))

    if not results and answer:
        results.append(WebResult(
            title=f"Tavily: {query[:60]}",
            url="",
            snippet=answer[:500],
            provider="tavily",
        ))

    return results if results else None


# ── Brave ─────────────────────────────────────────────────────────────────────

def _search_brave(query: str) -> Optional[list[WebResult]]:
    """Search via Brave Search API. Returns None if the key is missing or the call fails."""
    key = config.get_secret("brave")
    if not key:
        return None

    qs = urllib.parse.urlencode({"q": query, "count": 10})
    url = f"https://api.search.brave.com/res/v1/web/search?{qs}"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": key,
            },
        )
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None

    results: list[WebResult] = []
    for r in (data.get("web", {}).get("results") or [])[:10]:
        url_r = r.get("url", "")
        title = r.get("title", "") or url_r
        snippet = r.get("description", "")
        results.append(WebResult(title=title, url=url_r, snippet=snippet[:400], provider="brave"))

    return results if results else None
