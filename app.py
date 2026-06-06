"""
ATLAS workbench (Streamlit) — v2 restructured interface.

Design goal: never lose your bearings.

The previous build had ten equal tabs, so when ATLAS acted on (say) a draft you
had to guess which tab to open and whether the chat was still "live". This build
fixes orientation in four ways:

  1. A pinned chat dock at the very bottom of the screen, visible on EVERY screen.
     You talk to ATLAS from anywhere without leaving where you are.
  2. A persistent cockpit sidebar with a live progress ring, a clickable section
     board, a "what ATLAS just did" feed and a single "next best step".
  3. Five clearly-labelled workspaces instead of ten flat tabs, each with a one-line
     guidance header telling you what it is for and whether you need to be there.
  4. Toast notifications after every action, telling you what changed and where to
     look — so you can stay in the chat and only move when it is genuinely useful.

All logic lives in the package; this file renders, routes and forwards.
Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import hashlib
import time

import pandas as pd
import streamlit as st

from atlas.config import load_settings
from atlas.models import UseMode
from atlas.orchestrator import Atlas
from atlas.templates_builtin import INFO_KEYS

st.set_page_config(
    page_title="ATLAS Proposal OS",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════ design ════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Inter:wght@400;500;600;700&display=swap');

:root{
  --ink:#1B1714;
  --ink2:#46403A;
  --paper:#F7F4EE;
  --surface:#FFFFFF;
  --panel:#EFEAE0;
  --panel2:#F3EFE6;
  --line:#E0D8CB;
  --line2:#ECE6DB;
  --accent:#0B6E63;
  --accent2:#0E8A7C;
  --accent-bg:#E7F2F0;
  --gold:#B98514;
  --gold-bg:#FBF1D8;
  --muted:#8C8475;
  --warn:#8A4B0E;
  --warn-bg:#FCEED9;
  --danger:#B3261E;
  --danger-bg:#FBE6E4;
  --ok:#2C6A3E;
  --ok-bg:#DEF1E2;
  --radius:14px;
  --shadow:0 1px 3px rgba(20,16,8,.05), 0 6px 18px rgba(20,16,8,.045);
  --shadow-md:0 2px 10px rgba(20,16,8,.08), 0 12px 32px rgba(20,16,8,.06);
}

html, body, .stApp{ font-family:'Inter', system-ui, sans-serif; color:var(--ink); background:
  radial-gradient(1200px 600px at 85% -10%, rgba(11,110,99,.05), transparent 60%),
  radial-gradient(900px 500px at -5% 10%, rgba(185,133,20,.045), transparent 55%),
  var(--paper); }

/* Typography */
h1,h2,h3,h4{ font-family:'Fraunces', Georgia, serif; font-weight:600; letter-spacing:-.018em; line-height:1.18; color:var(--ink); }
h3{ font-size:1.3rem; margin:.3rem 0 .6rem; }
h4{ font-size:1.06rem; margin:.25rem 0 .5rem; }
p, li{ line-height:1.66; }

/* Layout */
[data-testid="stHeader"]{ background:transparent; border-bottom:none; }
[data-testid="stMainBlockContainer"], .block-container{ padding-top:1.6rem; padding-bottom:8rem; max-width:1180px; }
[data-testid="stSidebar"]{ background:linear-gradient(180deg, var(--panel) 0%, var(--panel2) 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] section{ padding-top:.4rem; }

/* Workspace tabs — bigger, segmented, sticky */
.stTabs [data-baseweb="tab-list"]{
  gap:6px; background:var(--surface); padding:.4rem; border-radius:16px;
  border:1px solid var(--line); box-shadow:var(--shadow);
  position:sticky; top:.4rem; z-index:60;
}
.stTabs [data-baseweb="tab"]{
  font-weight:600; font-size:.9rem; letter-spacing:.005em;
  padding:.5rem 1.05rem; border-radius:11px; color:var(--muted); background:transparent; border:none;
  transition:all .14s ease;
}
.stTabs [data-baseweb="tab"]:hover{ color:var(--ink2); background:var(--panel2); }
.stTabs [aria-selected="true"][data-baseweb="tab"]{
  background:linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%);
  color:#fff !important; box-shadow:0 4px 14px rgba(11,110,99,.32);
}

/* Buttons */
.stButton>button{
  border-radius:11px; border:1.5px solid var(--line);
  background:var(--surface); font-weight:600; font-size:.85rem;
  color:var(--ink2); padding:.42rem .95rem; transition:all .13s ease;
  box-shadow:0 1px 2px rgba(20,16,8,.05);
}
.stButton>button:hover{ border-color:var(--accent); color:var(--accent); background:var(--accent-bg); transform:translateY(-1px); box-shadow:0 4px 12px rgba(11,110,99,.14); }
.stButton>button[kind="primary"]{ background:linear-gradient(135deg, var(--accent), var(--accent2)); color:#fff; border-color:var(--accent); }
.stButton>button[kind="primary"]:hover{ filter:brightness(1.05); color:#fff; }

/* Inputs */
.stTextInput input, .stTextArea textarea{
  border-radius:11px; border:1.5px solid var(--line); background:var(--surface);
  font-family:'Inter',sans-serif; font-size:.9rem; padding:.55rem .8rem; transition:border-color .13s;
}
.stTextInput input:focus, .stTextArea textarea:focus{ border-color:var(--accent); outline:none; box-shadow:0 0 0 3px rgba(11,110,99,.1); }
.stSelectbox>div>div{ border-radius:11px; border:1.5px solid var(--line); font-size:.9rem; }

/* Expanders */
[data-testid="stExpander"]{ border:1.5px solid var(--line); border-radius:var(--radius); background:var(--surface); overflow:hidden; box-shadow:var(--shadow); margin-bottom:.6rem; }
[data-testid="stExpander"] summary{ font-weight:600; font-size:.92rem; padding:.7rem 1.05rem; }

/* Progress & metrics */
.stProgress>div>div>div>div{ background:linear-gradient(90deg, var(--accent), var(--accent2)); border-radius:6px; }
[data-testid="stMetricValue"]{ font-family:'Fraunces',serif; font-size:1.8rem; font-weight:700; color:var(--ink); }
[data-testid="stMetricLabel"]{ font-size:.72rem; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:600; }

/* Chat */
[data-testid="stChatMessage"]{ background:var(--surface); border:1.5px solid var(--line2); border-radius:16px; padding:.25rem 1.05rem; box-shadow:var(--shadow); margin-bottom:.55rem; }
[data-testid="stChatMessage"][data-testid*="user"]{ background:var(--accent-bg); border-color:rgba(11,110,99,.16); }
/* pinned chat input bar */
[data-testid="stChatInput"]{ border-radius:14px; border:1.5px solid var(--line); box-shadow:var(--shadow-md); }
[data-testid="stBottomBlockContainer"]{ background:linear-gradient(180deg, rgba(247,244,238,0), var(--paper) 32%); padding-bottom:.5rem; }

/* ── custom shell components ── */
.atlas-hero{ display:flex; align-items:center; gap:13px; margin:0 0 .3rem; }
.atlas-mark{
  width:38px; height:38px; border-radius:11px; flex:0 0 auto;
  background:linear-gradient(135deg, var(--accent) 0%, #15B8A6 100%);
  color:#fff; display:flex; align-items:center; justify-content:center;
  font-family:'Fraunces',serif; font-weight:700; font-size:19px;
  box-shadow:0 4px 14px rgba(11,110,99,.35);
}
.atlas-hero h1{ font-size:1.5rem; margin:0; line-height:1; }
.atlas-hero p{ color:var(--muted); margin:.12rem 0 0; font-size:.82rem; }

.atlas-badge{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:10px; font-weight:700; letter-spacing:.04em; white-space:nowrap; }
.atlas-label{ font-weight:700; font-size:10.5px; text-transform:uppercase; letter-spacing:.07em; color:var(--muted); margin:.8rem 0 .3rem; }
.atlas-card{ background:var(--surface); border:1.5px solid var(--line); border-radius:var(--radius); padding:1.05rem 1.25rem; box-shadow:var(--shadow); margin-bottom:.55rem; }

/* guidance strip at the top of every workspace */
.atlas-guide{
  display:flex; align-items:center; gap:12px; margin:.2rem 0 1rem;
  background:linear-gradient(100deg, var(--accent-bg), rgba(231,242,240,.35));
  border:1.5px solid rgba(11,110,99,.18); border-left:4px solid var(--accent);
  border-radius:12px; padding:.7rem 1.05rem;
}
.atlas-guide .ico{ font-size:20px; }
.atlas-guide .txt b{ font-family:'Fraunces',serif; font-size:1.02rem; color:var(--ink); display:block; }
.atlas-guide .txt span{ font-size:.84rem; color:var(--ink2); }

/* cockpit (sidebar) */
.cockpit-ring-wrap{ display:flex; align-items:center; gap:14px; margin:.3rem 0 .6rem; }
.cockpit-ring-meta b{ font-family:'Fraunces',serif; font-size:1.55rem; line-height:1; color:var(--ink); display:block; }
.cockpit-ring-meta span{ font-size:10.5px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:600; }
.sec-dot-row{ display:flex; align-items:center; gap:8px; font-size:12.5px; padding:4px 0; }
.sec-dot{ width:9px; height:9px; border-radius:50%; flex:0 0 auto; }
.sec-name{ overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--ink2); }
.feed-item{ font-size:11.5px; color:var(--muted); padding:2px 0 2px 12px; border-left:2px solid var(--line); margin-left:2px; line-height:1.4; }
.feed-item b{ color:var(--ink2); font-weight:600; }
.next-step{
  background:var(--gold-bg); border:1.5px solid rgba(185,133,20,.28); border-radius:11px;
  padding:.6rem .8rem; font-size:12.5px; color:var(--ink); margin:.2rem 0 .4rem;
}
.next-step b{ display:block; font-size:10px; text-transform:uppercase; letter-spacing:.06em; color:var(--gold); margin-bottom:2px; }

.atlas-kpi{ display:flex; gap:26px; flex-wrap:wrap; margin:.4rem 0; }
.atlas-kpi b{ font-family:'Fraunces',serif; font-size:1.55rem; display:block; line-height:1; color:var(--ink); }
.atlas-kpi span{ color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:.05em; font-weight:600; }
.atlas-row{ display:flex; align-items:center; justify-content:space-between; gap:10px; padding:7px 0; border-bottom:1px solid var(--line2); font-size:13px; }
.atlas-row .atlas-sec{ overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-weight:500; }
.atlas-tier-tag{ display:inline-block; padding:3px 10px; border-radius:8px; font-size:.78rem; font-weight:600; line-height:1.4; margin:.3rem 0; }
.atlas-info-box{ background:var(--accent-bg); border:1.5px solid rgba(11,110,99,.2); border-radius:10px; padding:.7rem 1rem; margin:.4rem 0; font-size:.88rem; }
hr{ border:none; border-top:1px solid var(--line2); margin:1rem 0; }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════ constants / helpers ════
# These are re-exported from panels._shared so that any module-level code below
# (e.g. the pinned chat dock) can use them without a separate import.
from panels._shared import (
    STATUS_STYLES, STATUS_DOT, ROLES, PURPOSES, UMODES, UMODE_LABELS,
    _badge, _read_upload, _cell, _idx, _progress_ring, _say, _send,
)

# ════════════════════════════════════════════════════════════════ state ════
if "atlas" not in st.session_state:
    st.session_state.atlas = Atlas(load_settings())
    st.session_state.chat = st.session_state.atlas.load_chat()
if "nav" not in st.session_state:
    st.session_state.nav = "Home"
atlas: Atlas = st.session_state.atlas


def _goto(workspace: str):
    st.session_state.nav = workspace
    st.rerun()


def _guidance(icon: str, title: str, subtitle: str):
    st.markdown(
        f'<div class="atlas-guide"><div class="ico">{icon}</div>'
        f'<div class="txt"><b>{title}</b><span>{subtitle}</span></div></div>',
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════ panel render imports ════
from panels.cockpit import render_cockpit, render_voice_dictation
from panels.home import render_dashboard, render_chat
from panels.write import render_drafts, render_claims
from panels.evidence import render_sources, render_literature
from panels.webresearch import render_webresearch
from panels.setup import render_style, render_components
from panels.settings import render_models, render_guide

# ═══════════════════════════════════════════════════════ navigation shell ════
render_cockpit()

NAV = [
    ("Home", "🏠", "Home"),
    ("Write", "✍️", "Write"),
    ("Evidence", "📚", "Evidence"),
    ("Setup", "🎨", "Setup"),
    ("Settings", "⚙️", "Settings"),
]
labels = [f"{ico}  {name}" for name, ico, _ in NAV]
keys = [k for _, _, k in NAV]
current = st.session_state.nav if st.session_state.nav in keys else "Home"

choice = st.radio(
    "Workspace", labels, index=keys.index(current),
    horizontal=True, label_visibility="collapsed", key="nav_radio",
)
picked = keys[labels.index(choice)]
if picked != st.session_state.nav and "pending_msg" not in st.session_state:
    st.session_state.nav = picked
    st.rerun()
nav = st.session_state.nav

# ── HOME : command centre (live overview + the conversation) ──────────────────
if nav == "Home":
    if atlas.ws.get_active():
        _guidance("🧭", "Home — your command centre",
                  "Talk to ATLAS in the chat bar at the bottom (always there). "
                  "The sidebar shows live progress; click any section to work on it. "
                  "Deep editing lives in Write / Evidence / Setup.")
    render_dashboard(atlas, st, pd, io)
    st.divider()
    render_chat(atlas, st, pd, io)

# ── WRITE : drafts + claims ───────────────────────────────────────────────────
elif nav == "Write":
    _guidance("✍️", "Write — draft, review and evidence your sections",
              "ATLAS drafts here when you ask in chat; this is where you read, edit and "
              "approve. The chat bar below still works — you never have to leave.")
    sub = st.tabs(["✍ Drafts", "🔗 Claims & evidence"])
    with sub[0]:
        render_drafts(atlas, st, pd, io)
    with sub[1]:
        render_claims(atlas, st, pd, io)

# ── EVIDENCE : sources + literature + web research ────────────────────────────
elif nav == "Evidence":
    _guidance("📚", "Evidence — sources, literature search and web research",
              "Add papers, data and notes; profile them as evidence; find new papers; "
              "or run a live web search. Web results only enter the library when you save them.")
    sub = st.tabs(["📚 Sources", "🔎 Literature search", "🌐 Web research"])
    with sub[0]:
        render_sources(atlas, st, pd, io)
    with sub[1]:
        render_literature(atlas, st, pd, io)
    with sub[2]:
        render_webresearch(atlas, st, pd, io)

# ── SETUP : style + components ────────────────────────────────────────────────
elif nav == "Setup":
    _guidance("🎨", "Setup — writing style and submission components",
              "Teach ATLAS your house style from a funded proposal, and manage the "
              "non-narrative components (work plan, track record, partners).")
    sub = st.tabs(["🧩 Style & structure", "🗂 Components"])
    with sub[0]:
        render_style(atlas, st, pd, io)
    with sub[1]:
        render_components(atlas, st, pd, io)

# ── SETTINGS : models + guide ─────────────────────────────────────────────────
elif nav == "Settings":
    _guidance("⚙️", "Settings — models, control mode and the guide",
              "Choose providers and how much autonomy ATLAS has, and read the workflow guide.")
    sub = st.tabs(["⚙ Models & control", "❔ Guide"])
    with sub[0]:
        render_models(atlas, st, pd, io)
    with sub[1]:
        render_guide(atlas, st, pd, io)


# ═══════════════════════════════════════════════ pinned, always-on chat dock ════
# st.chat_input at the top level pins to the bottom of every screen, so the
# conversation is reachable from any workspace. Sending always routes the reply
# to Home, so an action never leaves you wondering where the result went.
CHAT_FILE_TYPES = [
    "pdf", "docx", "pptx", "xlsx", "xls", "csv", "tsv", "txt", "md",
    "png", "jpg", "jpeg", "webp", "gif", "wav", "mp3", "m4a", "mp4", "webm", "ogg", "flac",
]


def _upload_bytes(obj):
    if obj is None:
        return b""
    if isinstance(obj, bytes):
        return obj
    if hasattr(obj, "getvalue"):
        return obj.getvalue()
    if hasattr(obj, "read"):
        try:
            pos = obj.tell() if hasattr(obj, "tell") else None
            data = obj.read()
            if pos is not None and hasattr(obj, "seek"):
                obj.seek(pos)
            return data
        except Exception:
            return b""
    data = getattr(obj, "data", b"") or getattr(obj, "bytes", b"")
    return data if isinstance(data, bytes) else b""


def _normalise_chat_value(value):
    if value is None:
        return "", []
    if isinstance(value, str):
        return value, []
    if isinstance(value, dict):
        text = value.get("text") or value.get("message") or value.get("content") or ""
        files = value.get("files") or value.get("uploaded_files") or []
    else:
        text = getattr(value, "text", "") or getattr(value, "message", "") or ""
        files = getattr(value, "files", []) or getattr(value, "uploaded_files", []) or []
    if files is None:
        files = []
    if not isinstance(files, (list, tuple)):
        files = [files]
    return str(text or ""), list(files)


def _pinned_chat_input():
    try:
        import inspect
        params = inspect.signature(st.chat_input).parameters
        kwargs = {"key": "global_chat_input",
                  "placeholder": "Ask ATLAS, attach a file, or type /help — available on every screen"}
        if "accept_file" in params:
            kwargs["accept_file"] = "multiple"
        if "file_type" in params:
            kwargs["file_type"] = CHAT_FILE_TYPES
        try:
            return st.chat_input(**kwargs)
        except TypeError:
            if kwargs.get("accept_file") == "multiple":
                kwargs["accept_file"] = True
                return st.chat_input(**kwargs)
            return st.chat_input("Ask ATLAS anything — /help for commands",
                                 key="global_chat_input_fallback")
    except Exception:
        return st.chat_input("Ask ATLAS anything — /help for commands",
                             key="global_chat_input_basic")


# Practice / form-driven interview turns are handled inside render_chat (on Home).
# The pinned input handles ordinary chat + attachments from anywhere.
if not (hasattr(atlas, "_practice") and atlas._practice.get("active")):
    # Voice dictation sits immediately above the pinned chat input so speaking is
    # a first-class way to drive the chat. st.chat_input must be a top-level call
    # to stay pinned, so this is the closest a recorder can sit to it.
    render_voice_dictation(atlas, st)
    _val = _pinned_chat_input()
    if _val is not None:
        _msg, _files = _normalise_chat_value(_val)
        _msg = (_msg or "").strip()
        _att_lines = []
        if _files:
            if not atlas.ws.get_active():
                st.warning("Create or open a project before adding chat attachments.")
            else:
                with st.spinner("Adding attachment(s) to the project…"):
                    for _f in _files:
                        _name = getattr(_f, "name", "chat_attachment") or "chat_attachment"
                        _turn = atlas.add_chat_attachment(_name, _upload_bytes(_f), prompt=_msg)
                        _att_lines.append(f"Attachment added: {_name}. {_turn.reply}")
        if _att_lines:
            _msg = (_msg + "\n\n" if _msg else "") + "\n\n".join(_att_lines)
        if _msg:
            _send(_msg)
