"""Shared constants and helpers used across panel modules."""
from __future__ import annotations

import io
import math

import pandas as pd
import streamlit as st

# ── status display ────────────────────────────────────────────────────────────
STATUS_STYLES = {
    "needs_information": ("#EDEAE3", "#857C6B"), "ready_to_draft": ("#FBEED0", "#9A6B00"),
    "drafted_needs_review": ("#DCE9F5", "#1F5C8B"), "reviewed_needs_decision": ("#E7E1F3", "#5B3FA6"),
    "approved": ("#D9EBDD", "#2E6B3E"),
}
STATUS_DOT = {
    "needs_information": "#C7BFB0", "ready_to_draft": "#E0A93B",
    "drafted_needs_review": "#4E8FC7", "reviewed_needs_decision": "#8A6DD1",
    "approved": "#3E9E5C",
}

# ── source / evidence vocabularies ───────────────────────────────────────────
ROLES = {"general": "General background", "gap": "Gap — weak/dated prior art",
         "foundation": "Foundation — build on", "justification": "Justification — why necessary",
         "evidence": "Evidence — backs a claim", "contrast": "Contrast — we beat it"}
PURPOSES = ["Literature review", "Justify necessity", "Strengthen impact", "Background",
            "Methodology support", "Track record", "Other"]
UMODES = ["user_owned", "open_access", "metadata_abstract", "licensed_metadata_only",
          "internal_doc", "do_not_use"]
UMODE_LABELS = {"user_owned": "My own / allowed — full use", "open_access": "Open access — AI-readable",
                "metadata_abstract": "Metadata + abstract — cite, don't copy",
                "licensed_metadata_only": "Licensed — metadata & my notes only (not sent to AI)",
                "internal_doc": "Internal / previous proposal — full use",
                "do_not_use": "Do not use in AI context"}


# ── pure helpers ─────────────────────────────────────────────────────────────

def _badge(status: str) -> str:
    bg, fg = STATUS_STYLES.get(status, ("#EEE", "#555"))
    return f'<span class="atlas-badge" style="background:{bg};color:{fg}">{status.replace("_"," ")}</span>'


def _read_upload(up) -> str:
    name = up.name.lower()
    data = up.read()
    if name.endswith(".docx"):
        try:
            from docx import Document
        except Exception:
            return ""
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def _cell(row, key) -> str:
    v = row.get(key)
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()


def _idx(options, value, default: int = 0) -> int:
    return options.index(value) if value in options else default


def _progress_ring(pct: int, size: int = 64) -> str:
    """SVG donut showing percent-approved."""
    r = (size - 10) / 2
    circ = 2 * math.pi * r
    off = circ * (1 - pct / 100)
    cx = cy = size / 2
    col = "#3E9E5C" if pct >= 100 else ("#0E8A7C" if pct >= 50 else "#B98514")
    return f"""<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#E0D8CB" stroke-width="7"/>
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{col}" stroke-width="7"
        stroke-linecap="round" stroke-dasharray="{circ:.1f}" stroke-dashoffset="{off:.1f}"
        transform="rotate(-90 {cx} {cy})"/>
      <text x="{cx}" y="{cy+5}" text-anchor="middle" font-family="Fraunces,serif"
        font-size="16" font-weight="700" fill="#1B1714">{pct}%</text>
    </svg>"""


def _copy_button(text: str, key: str, label: str = "📋 Copy") -> None:
    """Show a small copy control for generated text. Clicking reveals a plain-text
    box whose native copy icon gives a clean one-click copy (and copies to the
    local clipboard via pyperclip when available). No-op for empty text."""
    if not (text or "").strip():
        return
    flag = f"_copyshow_{key}"
    if st.button(label, key=key, help="Show a copyable plain-text box for this text"):
        st.session_state[flag] = not st.session_state.get(flag, False)
        if st.session_state[flag]:
            try:
                import pyperclip
                pyperclip.copy(text)
                st.session_state[f"{flag}_done"] = True
            except Exception:
                st.session_state[f"{flag}_done"] = False
        st.rerun()
    if st.session_state.get(flag):
        if st.session_state.get(f"{flag}_done"):
            st.caption("Copied to clipboard ✓  (or use the copy icon at the box's top-right)")
        else:
            st.caption("Use the copy icon at the top-right of the box below:")
        st.code(text, language=None)


# ── state-coupled helpers (get atlas from session state) ─────────────────────

def _say(turn) -> None:
    atlas = st.session_state.atlas
    st.session_state.chat.append(("assistant", turn.reply))
    atlas.save_chat(st.session_state.chat)


def _send(text: str) -> None:
    """Queue a user message and jump to Home so the reply is always seen."""
    atlas = st.session_state.atlas
    st.session_state.chat.append(("user", text))
    atlas.save_chat(st.session_state.chat)
    st.session_state["pending_msg"] = text
    st.session_state.nav = "Home"
    st.rerun()
