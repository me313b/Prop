"""Home workspace — dashboard overview and chat panel."""
from __future__ import annotations

import streamlit as st

from atlas.templates_builtin import INFO_KEYS
from panels._shared import _badge, _idx, _say


def render_dashboard(atlas, st, pd, io):
    st.markdown('<div class="atlas-hero"><div class="atlas-mark">A</div><div>'
                '<h1>ATLAS</h1><p>Proposal operating system — gather once, draft anywhere.</p>'
                '</div></div>', unsafe_allow_html=True)
    c = atlas.cockpit()
    if not c.get("active_project"):
        st.markdown("#### Start your first proposal")
        with st.form("onboard"):
            ob_t = st.text_input("Project title", placeholder="e.g. EHV aerospace machines")
            ob_r = st.text_input("Funder / route", placeholder="e.g. EPSRC")
            if st.form_submit_button("Create project") and ob_t.strip():
                atlas._run_plan([{"name": "create_project",
                                  "args": {"title": ob_t.strip(), "route": ob_r.strip()}}],
                                confirmed=True)
                st.rerun()
        existing = atlas.ws.list_projects()
        if existing:
            st.markdown('<div class="atlas-label">Or open an existing project</div>',
                        unsafe_allow_html=True)
            for pr in existing:
                if st.button(("📁 " if not pr.get("archived") else "🗄 ") + pr["title"],
                             key=f"open_{pr['id']}"):
                    atlas._run_plan([{"name": "open_project", "args": {"project": pr["id"]}}],
                                    confirmed=True)
                    st.session_state.chat = atlas.load_chat()
                    st.rerun()
    else:
        pct = c.get("pct", 0)
        ready = pct == 100 and not c.get("unsupported_claims")
        meta = " · ".join(x for x in [c.get("route"), atlas.ws.get_active().scheme,
                                      ("due " + atlas.ws.get_active().deadline)
                                      if atlas.ws.get_active().deadline else ""] if x)
        st.markdown(f"### {c['active_project']}")
        if meta:
            st.caption(meta)
        st.progress(pct / 100, text=f"{pct}% approved" +
                    ("  ·  ready to assemble" if ready else ""))
        st.markdown(
            f'<div class="atlas-card"><div class="atlas-kpi">'
            f'<div><b>{len(c.get("info_keys", []))}</b><span>info filled</span></div>'
            f'<div><b>{c.get("sources", 0)}</b><span>sources</span></div>'
            f'<div><b>{c.get("source_profiles", 0)}</b><span>profiled evidence</span></div>'
            f'<div><b>{c.get("claims", 0)}</b><span>claims</span></div>'
            f'<div><b>{len(c.get("unsupported_claims", []))}</b><span>unsupported</span></div>'
            f'<div><b>{c.get("final_readiness", "-")}</b><span>final gate</span></div>'
            f'<div><b>{c.get("backup_count", 0)}</b><span>safety backups</span></div>'
            f'<div><b>{sum(1 for s in c.get("sections", []) if s["status"]=="approved")}'
            f'/{len(c.get("sections", []))}</b><span>sections approved</span></div>'
            f'</div></div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="atlas-label">Next up</div>', unsafe_allow_html=True)
            if c.get("next_actions"):
                for n in c["next_actions"][:7]:
                    st.markdown(f"<div style='font-size:13px;padding:2px 0'>• {n}</div>",
                                unsafe_allow_html=True)
            else:
                st.caption("Nothing outstanding.")
            if c.get("unsupported_claims"):
                st.warning("Unsupported claims:\n" +
                           "\n".join(f"- {t}" for t in c["unsupported_claims"]))
        with col2:
            st.markdown('<div class="atlas-label">Sections</div>', unsafe_allow_html=True)
            st.markdown('<div class="atlas-label">Sections — click to work on one</div>',
                        unsafe_allow_html=True)
            for s in c.get("sections", []):
                sc = st.columns([4, 2])
                with sc[0]:
                    btn_label = f"{s['number']} {s['title']}"
                    if st.button(btn_label, key=f"sec_btn_{s['id']}",
                                 width='stretch'):
                        # pre-select in Drafts tab and fire a chat analysis
                        st.session_state["goto_section"] = s["id"]
                        msg = (f"Let's work on section **{s['number']} {s['title']}** "
                               f"(status: {s['status'].replace('_',' ')}). "
                               "Analyse what's there and tell me what it needs.")
                        st.session_state.chat.append(("user",
                            f"Work on section: {s['number']} {s['title']}"))
                        turn = atlas.handle(msg)
                        st.session_state.chat.append(("assistant", turn.reply))
                        atlas.save_chat(st.session_state.chat)
                        st.rerun()
                with sc[1]:
                    st.markdown(_badge(s["status"]), unsafe_allow_html=True)

        ab = st.columns(3)
        with ab[0]:
            if st.button("🔴 Red-team whole proposal", key="dash_epsrc_review",
                         width='stretch',
                         help="EPSRC peer review: score each criterion 1-6 with specific comments"):
                with st.spinner("Running EPSRC-style review…"):
                    _say(atlas._run_plan([{"name": "review_epsrc", "args": {}}], confirmed=True))
                st.rerun()
        with ab[1]:
            if st.button("🔗 Check coherence", key="dash_coherence",
                         width='stretch',
                         help="Are sections consistent? Do objectives appear in methodology?"):
                with st.spinner("Checking cross-section coherence…"):
                    _say(atlas.coherence_check())
                st.rerun()
        with ab[2]:
            if st.button("🧭 Check EPSRC remit fit", key="dash_remit",
                         width='stretch',
                         help="Is this in EPSRC's remit? Correct thematic area? Strategic fit?"):
                with st.spinner("Checking remit…"):
                    _say(atlas.remit_check())
                st.rerun()
        ab2 = st.columns(3)
        with ab2[0]:
            if st.button("📋 Audit claims", key="dash_audit",
                         width='stretch',
                         help="Which factual claims lack evidence in the source library?"):
                with st.spinner("Auditing claims…"):
                    _say(atlas.audit_claims())
                st.rerun()
        with ab2[1]:
            if st.button("✅ Coverage & eligibility", key="dash_coverage",
                         width='stretch',
                         help="Deterministic: which EPSRC criteria are covered, limits, reminders"):
                _say(atlas._run_plan([{"name": "check_coverage", "args": {}}], confirmed=True))
                st.rerun()
        with ab2[2]:
            if st.button("🎯 Practice interview", key="dash_practice",
                         width='stretch',
                         help="I'll play an EPSRC panel member and ask hard questions"):
                _say(atlas.practice_interview_start())
                st.rerun()
        ab4 = st.columns(2)
        with ab4[0]:
            if st.button("🧠 Proposal adviser — deeper next-step analysis", key="dash_strategy",
                         width='stretch',
                         help="Reviews funder logic, missing evidence, weak sections and next PI questions"):
                with st.spinner("Thinking through the proposal strategy…"):
                    _say(atlas.proposal_strategy_review())
                st.rerun()
        with ab4[1]:
            if st.button("🚦 Final readiness check", key="dash_final_ready",
                         width='stretch',
                         help="Final pre-export gate: approvals, placeholders, unsupported claims, word limits and reviewer warnings"):
                _say(atlas._run_plan([{"name": "final_readiness", "args": {}}], confirmed=True))
                st.rerun()

        fr = atlas.final_readiness()
        if fr:
            if fr["verdict"] == "Ready":
                st.success("🚦 Final readiness: Ready")
            elif fr["verdict"] == "Almost ready":
                st.warning("🚦 Final readiness: Almost ready — warnings remain")
            else:
                st.error("🚦 Final readiness: Not ready — blockers remain")
            with st.expander("View final readiness details", expanded=False):
                for ch in fr["checks"]:
                    icon = "✅" if ch["ok"] else ("⚠️" if ch["severity"] == "warning" else "❌")
                    detail = f" — {ch['detail']}" if ch.get("detail") else ""
                    st.markdown(f"{icon} **{ch['name']}**{detail}")

        ab3 = st.columns(2)
        with ab3[0]:
            ex = atlas.epsrc_export()
            if ex:
                st.download_button("📤 Export for Funding Service", ex[1], file_name=ex[0],
                                   mime="application/zip", key="dash_export",
                                   width='stretch',
                                   help="Per-section text blocks + formatted V&A document")

        with st.expander("Safety backups"):
            backups = atlas.list_project_backups()
            if backups:
                st.caption("Automatic JSON snapshots are created before major AI edits and approvals. Use the project zip backup for full-file backup.")
                for b in backups:
                    st.caption(f"{b['name']} — {b['size']} bytes")
            else:
                st.caption("No automatic backups yet. They are created before drafts, revisions and approvals.")

        with st.expander("Recent activity"):
            for e in c.get("recent_events", []):
                st.caption(f"{e['ts'][11:19]}  {e['kind']}")

        with st.expander("⚙ Project details — edit / archive / delete"):
            p = atlas.ws.get_active()
            ec1, ec2 = st.columns(2)
            with ec1:
                t = st.text_input("Title", p.title, key="pe_title")
                rte = st.text_input("Funder / route", p.route, key="pe_route")
            with ec2:
                sch = st.text_input("Scheme", p.scheme, key="pe_scheme")
                dl = st.text_input("Deadline", p.deadline, key="pe_dl",
                                   placeholder="e.g. 2026-09-30")
            if st.button("Save details", key="pe_save"):
                atlas._run_plan([{"name": "update_project", "args": {
                    "title": t, "route": rte, "scheme": sch, "deadline": dl}}], confirmed=True)
                st.rerun()
            st.divider()
            dc1, dc2 = st.columns(2)
            with dc1:
                if st.button("Archive project", key="pe_arch"):
                    atlas._run_plan([{"name": "archive_project",
                                      "args": {"project_id": p.id}}], confirmed=True)
                    st.rerun()
            with dc2:
                ok = st.checkbox("confirm delete", key="pe_delok")
                if st.button("Delete permanently", key="pe_del", disabled=not ok):
                    atlas._run_plan([{"name": "delete_project",
                                      "args": {"project_id": p.id}}], confirmed=True)
                    st.rerun()

        with st.expander("All projects"):
            for pr in atlas.ws.list_projects():
                tag = " [archived]" if pr.get("archived") else ""
                if st.button(f"Open: {pr['title']}{tag}", key=f"dopen_{pr['id']}"):
                    atlas._run_plan([{"name": "open_project", "args": {"project": pr["id"]}}],
                                    confirmed=True)
                    st.session_state.chat = atlas.load_chat()
                    st.rerun()


def render_chat(atlas, st, pd, io):
    st.markdown("#### Chat with ATLAS")
    if not atlas.ws.get_active():
        st.caption("Tip: “create an EPSRC project called …”, or use the Dashboard.")

    CHAT_FILE_TYPES = [
        "pdf", "docx", "pptx", "xlsx", "xls", "csv", "tsv", "txt", "md",
        "png", "jpg", "jpeg", "webp", "gif", "wav", "mp3", "m4a", "mp4", "webm", "ogg", "flac",
    ]
    CHAT_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".mp4", ".webm", ".ogg", ".oga", ".flac"}

    def _send(text):
        st.session_state.chat.append(("user", text))
        atlas.save_chat(st.session_state.chat)
        st.session_state["pending_msg"] = text
        st.rerun()

    def _hist(messages, with_tools=False, recent=8):
        """Render the conversation compactly: a toolbar (clear / compact) and older
        messages folded into an expander so only recent turns show by default."""
        if with_tools and messages:
            tb = st.columns([1.1, 1.1, 2.8])
            with tb[0]:
                if st.button("🧹 Clear chat", key="chat_clear_btn",
                             help="Remove this project's conversation. Cannot be undone."):
                    st.session_state["confirm_clear_chat"] = True
            with tb[1]:
                st.session_state.setdefault("chat_compact", True)
                st.session_state["chat_compact"] = st.toggle(
                    "Compact", value=st.session_state["chat_compact"], key="chat_compact_tg",
                    help="Fold older messages so the chat stays short.")
            with tb[2]:
                st.caption(f"{len(messages)} message(s) in this project")
            if st.session_state.get("confirm_clear_chat"):
                st.warning("Clear the whole conversation for this project? This can't be undone.")
                cc = st.columns([1, 1, 3])
                with cc[0]:
                    if st.button("Yes, clear", key="chat_clear_yes", type="primary"):
                        st.session_state.chat = []
                        atlas.save_chat([])
                        st.session_state.pop("confirm_clear_chat", None)
                        st.rerun()
                with cc[1]:
                    if st.button("Cancel", key="chat_clear_no"):
                        st.session_state.pop("confirm_clear_chat", None)
                        st.rerun()

        compact = st.session_state.get("chat_compact", True)
        n = len(messages)
        if compact and n > recent:
            earlier = messages[: n - recent]
            with st.expander(f"▸ Show {len(earlier)} earlier message(s)", expanded=False):
                for r, t in earlier:
                    with st.chat_message(r):
                        st.write(t)
            shown = messages[n - recent:]
        else:
            shown = messages
        for r, t in shown:
            with st.chat_message(r):
                st.write(t)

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
        """Normalise Streamlit chat-input value to (text, files)."""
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

    def _chat_input_multimodal():
        """Use Streamlit's multimodal chat input when available; degrade gracefully on older versions."""
        try:
            import inspect
            params = inspect.signature(st.chat_input).parameters
            kwargs = {"key": "chat_msg_input", "placeholder": "Ask ATLAS, attach images/files, or record a voice note…"}
            if "accept_file" in params:
                # Newer Streamlit accepts True/'multiple'. Try multiple first.
                kwargs["accept_file"] = "multiple"
            if "file_type" in params:
                kwargs["file_type"] = CHAT_FILE_TYPES
            try:
                return st.chat_input(**kwargs)
            except TypeError:
                # Some versions accept boolean only for accept_file.
                if kwargs.get("accept_file") == "multiple":
                    kwargs["accept_file"] = True
                    return st.chat_input(**kwargs)
                return st.chat_input("Ask ATLAS anything — /help for commands", key="chat_msg_input_fallback")
        except Exception:
            return st.chat_input("Ask ATLAS anything — /help for commands", key="chat_msg_input_basic")

    def _handle_multimodal_chat_value(value):
        msg, files = _normalise_chat_value(value)
        msg = msg.strip()
        attachment_lines = []

        if files:
            if not atlas.ws.get_active():
                st.warning("Create or open a project before adding chat attachments.")
            else:
                with st.spinner("Adding chat attachment(s) to the project…"):
                    for f_obj in files:
                        name = getattr(f_obj, "name", "chat_attachment") or "chat_attachment"
                        data = _upload_bytes(f_obj)
                        turn = atlas.add_chat_attachment(name, data, prompt=msg)
                        attachment_lines.append(f"Attachment added: {name}. {turn.reply}")

        if attachment_lines:
            msg = (msg + "\n\n" if msg else "") + "\n\n".join(attachment_lines)
        if msg:
            _send(msg)

    if "pending_msg" in st.session_state:
        pmsg = st.session_state.pop("pending_msg")
        _hist(st.session_state.chat, with_tools=False)
        result = atlas.chat_stream(pmsg)
        import types as _types
        with st.chat_message("assistant"):
            if isinstance(result, _types.GeneratorType):
                reply = st.write_stream(result)
            else:
                sfx = f"\n\n_({result.provenance})_" if result.provenance else ""
                reply = result.reply + sfx
                st.write(reply)
        st.session_state.chat.append(("assistant", reply))
        atlas.save_chat(st.session_state.chat)
        st.rerun()
    else:
        if hasattr(atlas, "_practice") and atlas._practice.get("active"):
            st.info("🎯 **Practice interview in progress** — answer as you would at panel.")
            _hist(st.session_state.chat, with_tools=False)
            with st.form("practf", clear_on_submit=True):
                msg = st.text_input("Your answer", key="pract_msg")
                if st.form_submit_button("Submit answer") and msg.strip():
                    st.session_state.chat.append(("user", msg))
                    turn = atlas.practice_interview_answer(msg)
                    st.session_state.chat.append(("assistant", turn.reply))
                    atlas.save_chat(st.session_state.chat)
                    st.rerun()
        else:
            if atlas._interview["active"]:
                from atlas.templates_builtin import INFO_KEYS as _IK
                _iv = atlas._interview
                _iv_label = _IK.get(_iv.get("key", ""), _iv.get("key", "topic"))
                _iv_phase = _iv.get("phase", "questioning")
                _iv_n = len(_iv.get("exchanges", []))
                _iv_draft = (_iv.get("draft") or "").strip()

                # Status banner
                if _iv_phase == "questioning":
                    _status = (f"💬 **Building {_iv_label}** — exchange {_iv_n + 1} "
                               f"{'(follow-up)' if _iv_n > 0 else '(opening question)'}")
                else:
                    _status = f"📝 **Refining draft for {_iv_label}**"
                st.info(_status + " · type your answer below and press Enter")

                # Show the running draft when in refining phase
                if _iv_draft and _iv_phase == "refining":
                    with st.expander("📄 Current draft (click to read/hide)", expanded=False):
                        st.markdown(_iv_draft)

                # Context-appropriate action buttons
                if _iv_phase == "refining" and _iv_draft:
                    ib = st.columns([2, 2, 2, 1])
                    with ib[0]:
                        if st.button("💾 Save & next topic", key="iv_save",
                                     type="primary", width='stretch'):
                            _send("save")
                    with ib[1]:
                        if st.button("🔄 Rebuild from scratch", key="iv_rebuild",
                                     width='stretch'):
                            _send("build it")
                    with ib[2]:
                        if st.button("↷ Skip this topic", key="iv_skip", width='stretch'):
                            _send("skip")
                    with ib[3]:
                        if st.button("■ Stop", key="iv_stopc", width='stretch'):
                            _send("stop")
                else:
                    ib = st.columns([2, 2, 2, 1])
                    with ib[0]:
                        if st.button("⚡ Build draft now", key="iv_draft",
                                     width='stretch',
                                     help="Compile everything said so far into a draft"):
                            _send("build it")
                    with ib[1]:
                        if _iv_n >= 1:
                            if st.button("💾 Save & next topic", key="iv_save",
                                         width='stretch'):
                                _send("save")
                        else:
                            st.button("💾 Save & next topic", key="iv_save",
                                      width='stretch', disabled=True,
                                      help="Answer the question first")
                    with ib[2]:
                        if st.button("↷ Skip this topic", key="iv_skip", width='stretch'):
                            _send("skip")
                    with ib[3]:
                        if st.button("■ Stop", key="iv_stopc", width='stretch'):
                            _send("stop")
            elif atlas.ws.get_active():
                ctx = atlas.cockpit()
                st.caption(f"Using active project context: {ctx.get('active_project')} · {ctx.get('sources', 0)} sources · {ctx.get('claims', 0)} claims")
                sp = st.columns(4)
                with sp[0]:
                    if st.button("Review proposal", key="chat_sp_review", width='stretch'):
                        _send("Review the current proposal like a funder and give the top weaknesses and next actions.")
                with sp[1]:
                    if st.button("Unsupported claims", key="chat_sp_claims", width='stretch'):
                        _send("Find unsupported claims and tell me what evidence is needed.")
                with sp[2]:
                    if st.button("Next actions", key="chat_sp_next", width='stretch'):
                        _send("Suggest the next 3 practical actions for this proposal.")
                with sp[3]:
                    if st.button("Rewrite in my style", key="chat_sp_style", width='stretch'):
                        _send("Help me rewrite the current section in my style: ask which section or text if needed.")
            _hist(st.session_state.chat, with_tools=True)
            st.caption("Type to ATLAS in the chat bar pinned at the bottom — it works from any workspace.")
