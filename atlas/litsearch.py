"""
Literature search — METADATA ONLY, from open APIs.

Sources (all free, no key required by default):
  * Semantic Scholar  — best recall for CS / engineering / interdisciplinary work;
                        returns structured abstracts, citation counts, influence scores.
  * OpenAlex          — broad coverage, open-access status, funder metadata.
  * Crossref          — canonical DOI resolution, good for older literature.
  * IEEE Xplore       — metadata + abstracts via official API (requires an API key
                        you obtain from IEEE; left optional as before).

Semantic Scholar is now the PRIMARY source: it is queried first and tends to return
the most relevant, best-ranked results for academic engineering/science proposals.

What this module deliberately does NOT do:
  * no PDF scraping or download,
  * no bulk harvesting,
  * no access behind paywalls / VPN / cookies,
  * no full-text retrieval except an open-access URL it merely records.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

_UA = "ATLAS-proposal-tool/2.0 (academic metadata search; mailto:research@example.org)"
_TIMEOUT = 15


def _get(url: str, timeout: int = _TIMEOUT) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="ignore"))


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def _norm(**kw) -> dict:
    doi = (kw.get("doi") or "").strip().lower()
    title = (kw.get("title") or "").strip()
    pid = doi or ("t:" + re.sub(r"\s+", " ", title.lower())[:80])
    return {
        "id": pid, "title": title,
        "authors": ", ".join([a for a in kw.get("authors", []) if a][:6]),
        "year": str(kw.get("year") or ""),
        "venue": kw.get("venue") or "",
        "doi": doi,
        "url": kw.get("url") or (f"https://doi.org/{doi}" if doi else ""),
        "abstract": (kw.get("abstract") or "")[:2000],   # wider than v1 (was 1500)
        "is_oa": bool(kw.get("is_oa")),
        "oa_url": kw.get("oa_url") or "",
        "citation_count": int(kw.get("citation_count") or 0),
        "influence_score": float(kw.get("influence_score") or 0.0),
        "source": kw.get("source", ""),
    }


def _reconstruct_abstract(inv: dict) -> str:
    """Reconstruct OpenAlex inverted-index abstract."""
    if not inv:
        return ""
    pos: dict[int, str] = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


# ── Semantic Scholar ──────────────────────────────────────────────────────────

def search_semantic_scholar(query: str, rows: int = 8) -> list[dict]:
    """
    Semantic Scholar Graph API — free, no key required.
    Returns citation counts and influence scores, which help surface
    high-impact papers that bare keyword search misses.

    Fields requested: title, authors, year, venue, externalIds,
    openAccessPdf, citationCount, influentialCitationCount, abstract.
    """
    try:
        params = urllib.parse.urlencode({
            "query": query,
            "limit": rows,
            "fields": (
                "title,authors,year,venue,externalIds,"
                "openAccessPdf,citationCount,influentialCitationCount,abstract"
            ),
        })
        data = _get(f"https://api.semanticscholar.org/graph/v1/paper/search?{params}")
    except Exception:
        return []

    out: list[dict] = []
    for p in data.get("data") or []:
        ext = p.get("externalIds") or {}
        doi = (ext.get("DOI") or "").lower()
        oa_pdf = (p.get("openAccessPdf") or {}).get("url", "")
        authors = [
            a.get("name", "") for a in (p.get("authors") or [])
        ]
        out.append(_norm(
            title=p.get("title"),
            authors=authors,
            year=p.get("year"),
            venue=p.get("venue"),
            doi=doi,
            url=(f"https://doi.org/{doi}" if doi else
                 f"https://www.semanticscholar.org/paper/{p.get('paperId','')}"),
            abstract=p.get("abstract") or "",
            is_oa=bool(oa_pdf),
            oa_url=oa_pdf,
            citation_count=p.get("citationCount") or 0,
            influence_score=p.get("influentialCitationCount") or 0,
            source="semantic_scholar",
        ))
    return out


# ── OpenAlex ──────────────────────────────────────────────────────────────────

def search_openalex(query: str, rows: int = 8) -> list[dict]:
    try:
        url = ("https://api.openalex.org/works?per_page=%d&search=%s"
               % (rows, urllib.parse.quote(query)))
        data = _get(url)
    except Exception:
        return []
    out: list[dict] = []
    for w in data.get("results", []) or []:
        oa = w.get("open_access") or {}
        loc = w.get("primary_location") or {}
        src = (loc.get("source") or {}) if isinstance(loc, dict) else {}
        out.append(_norm(
            title=w.get("title"),
            authors=[(a.get("author") or {}).get("display_name", "")
                     for a in (w.get("authorships") or [])],
            year=w.get("publication_year"),
            venue=src.get("display_name", ""),
            doi=(w.get("doi") or "").replace("https://doi.org/", ""),
            url=w.get("doi") or loc.get("landing_page_url", ""),
            abstract=_reconstruct_abstract(w.get("abstract_inverted_index")),
            is_oa=oa.get("is_oa"),
            oa_url=oa.get("oa_url"),
            citation_count=w.get("cited_by_count") or 0,
            source="openalex",
        ))
    return out


# ── Crossref ──────────────────────────────────────────────────────────────────

def search_crossref(query: str, rows: int = 8) -> list[dict]:
    try:
        url = ("https://api.crossref.org/works?rows=%d&query=%s"
               % (rows, urllib.parse.quote(query)))
        data = _get(url)
    except Exception:
        return []
    out: list[dict] = []
    for it in (data.get("message") or {}).get("items", []) or []:
        authors = [f"{a.get('given','')} {a.get('family','')}".strip()
                   for a in (it.get("author") or [])]
        year = ""
        try:
            year = (it.get("issued") or {}).get("date-parts", [[None]])[0][0]
        except Exception:
            pass
        out.append(_norm(
            title=(it.get("title") or [""])[0],
            authors=authors,
            year=year,
            venue=(it.get("container-title") or [""])[0],
            doi=it.get("DOI", ""),
            url=it.get("URL", ""),
            abstract=_strip_tags(it.get("abstract", "")),
            is_oa=False, oa_url="",
            citation_count=it.get("is-referenced-by-count") or 0,
            source="crossref",
        ))
    return out


# ── IEEE Xplore (official metadata API) ──────────────────────────────────────

def search_ieee(query: str, api_key: str, rows: int = 8) -> list[dict]:
    """
    Official IEEE Xplore metadata API (requires a key from IEEE).
    Returns metadata + abstracts only — never full text.
    Falls back to [] if no key or the call fails.
    """
    if not api_key:
        return []
    try:
        params = urllib.parse.urlencode({
            "apikey": api_key, "format": "json", "max_records": rows,
            "querytext": query, "abstract": "true",
        })
        data = _get("https://ieeexploreapi.ieee.org/api/v1/search/articles?" + params)
    except Exception:
        return []
    out: list[dict] = []
    for a in data.get("articles", []) or []:
        authors = [
            au["full_name"]
            for au in ((a.get("authors") or {}).get("authors") or [])
            if au.get("full_name")
        ]
        out.append(_norm(
            title=a.get("title"), authors=authors,
            year=a.get("publication_year"),
            venue=a.get("publication_title", ""),
            doi=a.get("doi", ""),
            url=a.get("html_url", ""),
            abstract=a.get("abstract", ""),
            is_oa=(a.get("access_type", "").upper() == "OPEN_ACCESS"),
            oa_url="", source="ieee",
        ))
    return out


# ── combined search ───────────────────────────────────────────────────────────

def search_many(
    queries: list[str],
    per_query: int = 6,
    cap: int = 40,
    ieee_key: str = "",
) -> list[dict]:
    """
    Run each query against all available providers; dedupe by DOI/title;
    cap results; sort by influence (citation count) descending.

    Provider priority: IEEE (if key) → Semantic Scholar → OpenAlex → Crossref.
    Semantic Scholar is now the primary open source because it returns
    citation counts and influence scores, enabling quality-based ranking.
    The cap is raised from 30 to 40 to give the user more options.
    """
    seen: set[str] = set()
    out: list[dict] = []

    providers = []
    if ieee_key:
        providers.append(lambda q, rows: search_ieee(q, ieee_key, rows))
    providers += [search_semantic_scholar, search_openalex, search_crossref]

    for q in queries:
        for fn in providers:
            for r in fn(q, per_query):
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                out.append(r)
                if len(out) >= cap:
                    # Sort before returning: most-cited first
                    return sorted(out, key=lambda x: x.get("citation_count", 0), reverse=True)

    return sorted(out, key=lambda x: x.get("citation_count", 0), reverse=True)
