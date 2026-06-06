"""Shared parsing for red-team section reviews.

A review is stored as a JSON string on `Review.content` (or, for older/malformed
responses, free text). Both the orchestrator (to build a revision from the points
the user accepted) and the Streamlit UI (to display the points) need to turn that
content into the same structured points — so the parsing lives here, once.

Every point gets a STABLE key of the form ``"<category_index>:<point_index>"``.
Because a review's content is fixed for the life of that `Review` object (a fresh
review replaces it wholesale), these keys are stable for as long as the decisions
attached to them are meaningful.
"""
from __future__ import annotations

import json
import re

# Map every verdict spelling we have ever emitted onto three canonical tiers.
_TIER = {
    "weak": "weak", "medium": "medium", "strong": "strong",
    "must_address": "weak", "worth_improving": "medium", "keep_as_is": "strong",
    "red": "weak", "amber": "medium", "green": "strong",
}

_SKIP_WORDS = {"strengths", "weaknesses", "verdict", "summary",
               "overview", "comments", "issues", "recommendations"}

# Recover complete {name, verdict, points:[...]} category blocks from JSON that
# failed strict parsing — typically because the model's response was truncated at
# the token limit. The lookahead requires the points array to be properly closed,
# so an incomplete trailing category is skipped rather than mangled.
_CAT_SALVAGE = re.compile(
    r'"name"\s*:\s*"([^"]*)"\s*,\s*"verdict"\s*:\s*"([^"]*)"\s*,\s*"points"\s*:\s*\[(.*?)\]\s*(?=[},])',
    re.S)
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"', re.S)


def _salvage_categories(raw: str) -> list[dict]:
    """Best-effort recovery of category blocks from malformed/truncated JSON."""
    cats: list[dict] = []
    for m in _CAT_SALVAGE.finditer(raw):
        name, verdict, blob = m.group(1), m.group(2), m.group(3)
        pts = [q.replace('\\"', '"').replace('\\\\', '\\').strip()
               for q in _QUOTED.findall(blob)]
        pts = [p for p in pts if p]
        if pts:
            cats.append({"name": name, "verdict": verdict, "points": pts})
    return cats


def tier_of(verdict: str) -> str:
    """Canonical tier ('weak'|'medium'|'strong') for any verdict spelling."""
    return _TIER.get(str(verdict or "").strip().lower(), "medium")


def _parse_freeform(raw: str) -> list[dict]:
    """Best-effort structure for non-JSON reviews: detect headers and bullets."""
    cats: list[dict] = []
    cur_cat, cur_pts = None, []
    for raw_line in raw.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        is_header = (
            re.match(r"^#{1,4}\s+\d*\.?\s*.+", line)
            or (re.match(r"^\*\*[^*]+\*\*:?\s*$", line) and len(line) < 60)
            or (re.match(r"^\d+\.\s+[A-Z]", line) and len(line) < 80))
        bare = re.sub(r"[#*`_]", "", line).strip().rstrip(":").lower()
        is_sub = bare in _SKIP_WORDS or (
            line.rstrip(":").endswith(":") and len(line) < 50
            and bare.split()[-1].rstrip(":") in _SKIP_WORDS)
        if is_sub:
            continue
        if is_header:
            if cur_cat and cur_pts:
                cats.append({"name": cur_cat, "verdict": "medium", "points": cur_pts})
            cur_cat = re.sub(r"^[#\s\d.]+", "", line).strip("*").strip()[:60]
            cur_pts = []
        else:
            item = re.sub(r"^[-•*→✗✓]\s+", "", line).strip("*").strip()
            if len(item) > 25:
                cur_pts.append(item)
    if cur_cat and cur_pts:
        cats.append({"name": cur_cat, "verdict": "medium", "points": cur_pts})
    if not cats:
        pts = [l.strip() for l in raw.split("\n")
               if len(l.strip()) > 30 and not l.strip().startswith("#")][:12]
        cats = [{"name": "Review points", "verdict": "medium", "points": pts}]
    return cats


def parse_review(content: str) -> dict:
    """Parse review content into a stable, structured form.

    Returns::

        {
          "categories": [
             {"name": str, "verdict": str, "tier": "weak|medium|strong",
              "points": [{"key": "ci:pi", "text": str}]},
             ...],
          "overall_verdict": str, "overall_summary": str,
          "stop_signal": str, "recommendation": str,
        }
    """
    raw = (content or "").strip()
    data: dict = {}
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if d.get("categories"):
                data = d
        except Exception:
            data = {}

    def _overall_from_regex() -> dict:
        def g(field):
            mm = re.search(r'"%s"\s*:\s*"([^"]*)"' % field, raw)
            return mm.group(1) if mm else ""
        return {"overall_verdict": g("overall_verdict"),
                "overall_summary": g("overall_summary"),
                "stop_signal": g("stop_signal"),
                "recommendation": g("recommendation")}

    if data:
        raw_cats = data.get("categories", []) or []
        overall = {
            "overall_verdict": str(data.get("overall_verdict", "") or ""),
            "overall_summary": str(data.get("overall_summary", "") or ""),
            "stop_signal": str(data.get("stop_signal", "") or ""),
            "recommendation": str(data.get("recommendation", "") or ""),
        }
    else:
        # Strict parse failed. If it still looks like our JSON schema (e.g. the
        # response was truncated), salvage the complete category blocks rather
        # than dumping the raw JSON as one useless "point".
        salvaged = _salvage_categories(raw) if '"points"' in raw else []
        if salvaged:
            raw_cats = salvaged
            overall = _overall_from_regex()
        else:
            raw_cats = _parse_freeform(raw)
            overall = {"overall_verdict": "", "overall_summary": "",
                       "stop_signal": "", "recommendation": ""}

    categories = []
    for ci, cat in enumerate(raw_cats):
        verdict = str(cat.get("verdict", "medium") or "medium")
        points = [{"key": f"{ci}:{pi}", "text": str(pt)}
                  for pi, pt in enumerate(cat.get("points", []) or [])
                  if str(pt).strip()]
        categories.append({
            "name": str(cat.get("name", "Review category") or "Review category"),
            "verdict": verdict,
            "tier": tier_of(verdict),
            "points": points,
        })
    return {"categories": categories, **overall}


def short_label(name: str, idx: int) -> str:
    """Compact category prefix for point references (F1, S2, …)."""
    prefixes = {"epsrc criteria": "F", "criteria fit": "F", "specificity": "S",
                "evidence": "S", "narrative": "N", "missing": "M",
                "template": "T", "resources": "R", "novelty": "V",
                "technical": "T", "funder": "F", "risk": "K", "impact": "I",
                "team": "C", "clarity": "L", "delivery": "D"}
    low = (name or "").lower()
    for k, v in prefixes.items():
        if k in low:
            return v
    return chr(65 + (idx % 26))
