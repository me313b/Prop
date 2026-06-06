"""Cockpit sidebar — persistent across all workspaces."""
from __future__ import annotations

import io as _io

import streamlit as st

from panels._shared import STATUS_DOT, _idx, _progress_ring, _say, _send


def _whisper_prompt(atlas) -> str:
    """Build a domain-context prompt that steers Whisper toward research vocabulary.

    Whisper uses up to ~224 tokens of prompt to bias its next-word predictions.
    Seeding it with the project title, funder, and EPSRC terminology significantly
    reduces mishearing of technical terms, acronyms, and proper nouns.
    """
    base = (
        "EPSRC research grant proposal. Academic and technical terminology: "
        "methodology, objectives, novelty, feasibility, impact, dissemination, "
        "exploitation, beneficiaries, stakeholders, PDRA, postdoc, PI, Co-I, "
        "work package, Gantt chart, Worktribe, Funding Service, peer review, "
        "criterion, criteria, national importance, track record."
    )
    extras = []
    try:
        p = atlas.ws.get_active()
        if p:
            if p.title:
                extras.append(f"Project: {p.title}.")
            if p.route:
                extras.append(f"Funder: {p.route}.")
            if p.scheme:
                extras.append(f"Scheme: {p.scheme}.")
            # Pull a few words from the brief to seed domain-specific terms
            for key in ("topic", "novelty", "objectives"):
                info = p.info.get(key)
                if info and info.content.strip():
                    extras.append(info.content.strip()[:120].replace("\n", " "))
    except Exception:
        pass
    prompt = base + " " + " ".join(extras)
    return prompt[:800]  # well under the ~224-token (~900-char) Whisper context window


# The text-area's own widget key is the single source of truth for the voice
# buffer. Streamlit gives a keyed widget's session_state priority over any
# value= argument, so the only reliable way to update the box programmatically
# (e.g. to append a new transcription) is to write this key *before* the widget
# is instantiated on the next run.
_VOICE_KEY = "sb_voice_ta"
_VOICE_CLEAR_FLAG = "_sb_voice_clear"


def _merge_transcript(existing: str, new: str) -> str:
    """Append a freshly transcribed snippet to whatever is already in the box,
    so every recording adds to the buffer instead of replacing it. Each snippet
    starts on its own line; empty input is a no-op."""
    existing = (existing or "").rstrip()
    new = (new or "").strip()
    if not new:
        return existing
    if not existing:
        return new
    return existing + "\n" + new


def render_voice_dictation(atlas, st) -> None:
    """Voice-to-text dictation control, rendered as part of the chat workflow.

    Placed right above the pinned chat input (via a compact popover when the
    Streamlit version supports one, else inline) so dictation feels like part of
    chatting rather than a sidebar afterthought.

    • OpenAI key set  → mic_recorder → Whisper with domain context prompt
    • No key          → browser Web Speech API (Chrome/Edge, no key needed)

    Each recording APPENDS to an edit box, so you can dictate several snippets,
    tidy them up, then Send the lot to chat. No-op if streamlit-mic-recorder is
    not installed.
    """
    try:
        from streamlit_mic_recorder import mic_recorder, speech_to_text  # noqa: F401
    except ImportError:
        return
    # A popover keeps the control compact and adjacent to the chat box; older
    # Streamlit versions without popover fall back to an inline strip.
    if hasattr(st, "popover"):
        with st.popover("🎤 Dictate", help="Speak instead of typing — transcribes, "
                                           "lets you edit, then sends to chat"):
            _voice_body(atlas, st)
    else:
        _voice_body(atlas, st)


def _voice_body(atlas, st) -> None:
    from streamlit_mic_recorder import mic_recorder, speech_to_text

    from atlas.config import get_secret
    openai_key = get_secret("openai")

    # Deferred clear: Send/Clear set a flag (they run *after* the widget, so they
    # cannot touch the widget key directly) and we honour it here, before the
    # text_area is rebuilt.
    if st.session_state.pop(_VOICE_CLEAR_FLAG, False):
        st.session_state[_VOICE_KEY] = ""

    st.markdown('<div class="atlas-label">🎤 Voice to chat</div>', unsafe_allow_html=True)

    if openai_key:
        # format="wav" asks the component to return uncompressed PCM — the format
        # Whisper handles most accurately.  The default "webm" would be mislabelled
        # as WAV in the API call, confusing the decoder and hurting accuracy.
        audio = mic_recorder(
            start_prompt="🎤 Record",
            stop_prompt="⏹ Stop",
            just_once=True,
            use_container_width=True,
            format="wav",
            key="sb_voice_mic",
        )
        if audio and audio.get("bytes"):
            with st.spinner("Transcribing…"):
                try:
                    import openai as _oai
                    # Use the actual format the component returned, not a hardcoded guess
                    fmt = audio.get("format", "wav").lower().split("/")[-1]
                    filename = f"recording.{fmt}"
                    client = _oai.OpenAI(api_key=openai_key)
                    result = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=(filename, _io.BytesIO(audio["bytes"])),
                        language="en",
                        prompt=_whisper_prompt(atlas),
                    )
                    # Append, not overwrite — set the widget key before it renders.
                    st.session_state[_VOICE_KEY] = _merge_transcript(
                        st.session_state.get(_VOICE_KEY, ""), result.text)
                except Exception as exc:
                    st.error(f"Whisper failed: {exc}")
        st.caption("🔒 Whisper — audio → OpenAI · domain-aware")
    else:
        text = speech_to_text(
            language="en",
            start_prompt="🎤 Speak",
            stop_prompt="⏹ Done",
            just_once=True,
            use_container_width=True,
            key="sb_voice_stt",
        )
        if text:
            st.session_state[_VOICE_KEY] = _merge_transcript(
                st.session_state.get(_VOICE_KEY, ""), text)
        st.caption("Browser speech (Chrome/Edge) · Add OpenAI key for Whisper")

    draft = st.session_state.get(_VOICE_KEY, "")
    if draft.strip():
        # No value= — the widget reads from its own session_state key, which we
        # updated above. Passing value= here would be ignored once the key exists.
        edited = st.text_area(
            "sb_voice_label",
            height=100,
            key=_VOICE_KEY,
            label_visibility="collapsed",
            placeholder="Transcribed — record again to add more, edit, then Send…",
        )
        st.caption(f"📝 {len(edited.split())} words · keep recording to add more")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("↑ Send", key="sb_voice_send", type="primary",
                         width="stretch"):
                to_send = (edited or "").strip()
                st.session_state[_VOICE_CLEAR_FLAG] = True
                if to_send:
                    _send(to_send)          # _send() reruns; flag clears next run
                else:
                    st.rerun()
        with c2:
            if st.button("✕ Clear", key="sb_voice_clear", width="stretch"):
                st.session_state[_VOICE_CLEAR_FLAG] = True
                st.rerun()


def render_cockpit() -> None:
    atlas = st.session_state.atlas
    with st.sidebar:
        st.markdown('<div class="atlas-hero"><div class="atlas-mark">A</div><div>'
                    '<h1>ATLAS</h1><p>Proposal operating system</p></div></div>',
                    unsafe_allow_html=True)

        # project selector
        projs = [p for p in atlas.ws.list_projects() if not p.get("archived")]
        active_id = atlas.ws.get_active_id()
        if projs:
            titles = [p["title"] for p in projs]
            id_by = {p["title"]: p["id"] for p in projs}
            cur = next((p["title"] for p in projs if p["id"] == active_id), titles[0])
            pick = st.selectbox("Active project", titles, index=_idx(titles, cur),
                                key="proj_pick", label_visibility="collapsed")
            if id_by[pick] != active_id:
                atlas._run_plan([{"name": "open_project", "args": {"project": id_by[pick]}}],
                                confirmed=True)
                st.session_state.chat = atlas.load_chat()
                st.rerun()
        else:
            st.caption("No projects yet — start one on Home.")

        c = atlas.cockpit()

        if c.get("active_project"):
            pct = c.get("pct", 0)
            ready = pct == 100 and not c.get("unsupported_claims")
            secs = c.get("sections", [])
            n_appr = sum(1 for s in secs if s["status"] == "approved")

            # live progress ring + headline numbers
            st.markdown(
                f'<div class="cockpit-ring-wrap">{_progress_ring(pct)}'
                f'<div class="cockpit-ring-meta"><b>{n_appr}/{len(secs)}</b>'
                f'<span>sections approved</span></div></div>',
                unsafe_allow_html=True)
            if ready:
                st.markdown('<div class="atlas-info-box">✓ Ready to assemble & export.</div>',
                            unsafe_allow_html=True)

            # the single next best step (pulled from the cockpit's next_actions)
            nxt = (c.get("next_actions") or [None])[0]
            if nxt:
                st.markdown(f'<div class="next-step"><b>Next best step</b>{nxt}</div>',
                            unsafe_allow_html=True)

            # clickable section board — the spine of orientation
            st.markdown('<div class="atlas-label">Sections — click to work on one</div>',
                        unsafe_allow_html=True)
            for s in secs:
                dot = STATUS_DOT.get(s["status"], "#C7BFB0")
                cols = st.columns([1, 12])
                with cols[1]:
                    if st.button(f"{s['number']} {s['title']}", key=f"cp_sec_{s['id']}",
                                 width='stretch'):
                        st.session_state["goto_section"] = s["id"]
                        _send(f"Let's work on section {s['number']} {s['title']} "
                              f"(status: {s['status'].replace('_',' ')}). "
                              "Analyse what's there and tell me what it needs.")
                with cols[0]:
                    st.markdown(
                        f'<div style="padding-top:9px"><span class="sec-dot" '
                        f'style="background:{dot};display:inline-block"></span></div>',
                        unsafe_allow_html=True)

            # what ATLAS just did
            ev = c.get("recent_events", [])
            if ev:
                st.markdown('<div class="atlas-label">Recent activity</div>', unsafe_allow_html=True)
                for e in ev[:4]:
                    label = str(e.get("kind", "")).replace("_", " ")
                    st.markdown(f'<div class="feed-item"><b>{label}</b></div>',
                                unsafe_allow_html=True)

            # guided + backup
            st.markdown('<div class="atlas-label">Guided</div>', unsafe_allow_html=True)
            if atlas._interview["active"]:
                if st.button("■ Stop interview", key="cp_iv_stop", width='stretch'):
                    _say(atlas.interview_stop()); st.rerun()
            else:
                if st.button("🎤 Interview me (fill gaps)", key="cp_iv_start", width='stretch'):
                    _say(atlas.interview_start()); st.session_state.nav = "Home"; st.rerun()
            bk = atlas.export_project_zip()
            if bk:
                st.download_button("⬇ Backup (.zip)", bk[1], file_name=bk[0],
                                   mime="application/zip", key="cp_bk", width='stretch')

        # Voice dictation now lives beside the pinned chat input (see app.py),
        # so it is part of the chat workflow rather than tucked in the sidebar.

        _cm = atlas.settings.control_mode
        _cmc = {"auto": "#2E6B3E", "confirm": "#9A6B00", "advisory": "#1F5C8B"}.get(_cm, "#857C6B")
        st.markdown(
            f'<span class="atlas-badge" style="background:{_cmc}22;color:{_cmc}">control: {_cm}</span>'
            f'&nbsp;<span class="atlas-badge" style="background:#0B6E6322;color:#0B6E63">'
            f'{", ".join(c.get("providers", [])) or "no LLM"}</span>',
            unsafe_allow_html=True)
