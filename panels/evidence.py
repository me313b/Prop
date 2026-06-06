"""Evidence workspace — source library and literature search."""
from __future__ import annotations

import streamlit as st

from atlas.models import UseMode
from atlas.templates_builtin import INFO_KEYS
from panels._shared import ROLES, PURPOSES, UMODES, UMODE_LABELS, _idx, _copy_button


def _pick_folder_dialog() -> str:
    """Open a native folder-chooser and return the selected path ("" if cancelled).

    Run in a SEPARATE process: Tkinter must own its thread's main loop, and
    Streamlit executes scripts on a worker thread (opening Tk there crashes on
    macOS). A short-lived child process owns its own main thread safely.
    """
    import subprocess
    import sys
    code = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "r = tk.Tk(); r.withdraw()\n"
        "try:\n"
        "    r.call('wm', 'attributes', '.', '-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "p = filedialog.askdirectory(title='Select a folder to scan')\n"
        "print(p or '')\n"
    )
    out = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True, timeout=180)
    return (out.stdout or "").strip()


def render_sources(atlas, st, pd, io):
    st.markdown("#### Source library")

    # Library diagnostic — shown once so the user knows what's available
    import sys as _sys, importlib as _il
    _pypdf_ok = _il.util.find_spec("pypdf") is not None
    _docx_ok  = _il.util.find_spec("docx")  is not None
    _pptx_ok  = _il.util.find_spec("pptx")  is not None
    _fitz_ok  = _il.util.find_spec("fitz")  is not None
    if not (_pypdf_ok and _docx_ok and _pptx_ok and _fitz_ok):
        _missing = []
        if not _pypdf_ok: _missing.append("pypdf (PDF text)")
        if not _docx_ok:  _missing.append("python-docx (Word .docx)")
        if not _pptx_ok:  _missing.append("python-pptx (PowerPoint .pptx)")
        if not _fitz_ok:  _missing.append("PyMuPDF (PDF embedded images)")
        st.warning(
            f"⚠️ **Optional extraction libraries missing: {', '.join(_missing)}**. "
            f"Install them to enable all automatic source extraction features.\n\n"
            f"**Python running the app:** `{_sys.executable}`\n\n"
            f"Run this in your terminal:\n"
            f"```\n{_sys.executable} -m pip install pypdf python-docx python-pptx PyMuPDF openpyxl\n```\n"
            "Then restart the app with `streamlit run app.py`.")
    elif not atlas.ws.get_active():
        pass
    else:
        st.caption("✓ PDF/DOCX/PPTX/spreadsheet extraction and PDF image extraction available.")

    if not atlas.ws.get_active():
        st.info("Open or create a project first.")
    else:
        with st.expander("⚡ Folder import with file selection", expanded=False):
            st.caption("Preview the supported files in a folder such as `~/Downloads`, untick anything you do not want, then import only the selected files. Duplicates are shown and skipped.")
            # A folder chosen via the Browse dialog last run is applied here, before
            # the text input is built (so its keyed value takes effect).
            if "_auto_folder_pending" in st.session_state:
                st.session_state["auto_folder"] = st.session_state.pop("_auto_folder_pending")
            if "auto_folder" not in st.session_state:
                st.session_state["auto_folder"] = "~/Downloads"
            ac1, ac2, ac3 = st.columns([3, 1, 1])
            with ac1:
                auto_folder = st.text_input("Folder to scan", key="auto_folder")
            with ac2:
                if st.button("📁 Browse…", key="auto_browse_btn",
                             help="Open a native folder picker (a dialog opens on this machine)"):
                    try:
                        with st.spinner("Waiting for folder selection…"):
                            picked = _pick_folder_dialog()
                        if picked:
                            st.session_state["_auto_folder_pending"] = picked
                            st.rerun()
                        else:
                            st.caption("No folder selected.")
                    except Exception as e:
                        st.warning(f"Couldn't open a folder dialog here ({type(e).__name__}). "
                                   "Paste the path instead.")
            with ac3:
                auto_recursive = st.checkbox("Include subfolders", value=False, key="auto_recursive")
            ac3, ac4 = st.columns(2)
            with ac3:
                auto_umode = st.selectbox("Use-mode for imported files", UMODES,
                                           index=_idx(UMODES, "user_owned"),
                                           format_func=lambda k: UMODE_LABELS[k],
                                           key="auto_umode")
            with ac4:
                auto_extract_assets = st.checkbox("Extract PDF/PPTX images", value=True,
                                                  key="auto_extract_assets")
            auto_feeds = st.multiselect("Sections for imported files (empty = whole proposal)",
                                        list(INFO_KEYS.keys()), key="auto_feeds")
            auto_pipeline = st.checkbox(
                "🔬 Auto-summarise, profile & recommend sections after import (recommended — uses LLM)",
                value=True, key="auto_pipeline",
                help="After importing each file, runs Summarise → Profile as evidence → "
                     "Recommend sections, so each source arrives with a suggested set of "
                     "sections you can approve or change. Adds ~15–30 s per file. "
                     "Untick if you want to review files first."
            )

            if st.button("1) Preview folder files", key="auto_preview_btn", type="primary"):
                with st.spinner("Scanning folder…"):
                    st.session_state["folder_scan_report"] = atlas.scan_source_folder(auto_folder, recursive=auto_recursive)

            report = st.session_state.get("folder_scan_report")
            if report:
                if not report.get("ok"):
                    st.error(report.get("message", "Folder scan failed."))
                else:
                    st.success(report.get("message", "Folder scanned."))
                    rows = report.get("files", [])
                    if rows:
                        edited = st.data_editor(
                            rows,
                            key="folder_scan_editor",
                            width="stretch",
                            hide_index=True,
                            disabled=["name", "path", "kind", "suffix", "size_kb", "duplicate", "status", "sha256"],
                            column_config={
                                "import": st.column_config.CheckboxColumn("Import", help="Untick files you do not want to add"),
                                "name": "File",
                                "kind": "Kind",
                                "suffix": "Type",
                                "size_kb": st.column_config.NumberColumn("KB", format="%.1f"),
                                "duplicate": "Duplicate",
                                "status": "Status",
                                "path": "Path",
                                "sha256": None,
                            },
                        )
                        selected = [r["path"] for r in edited if r.get("import") and not r.get("duplicate")]
                        st.caption(f"Selected {len(selected)} file(s) for import.")
                        if selected and len(selected) > 3:
                            st.caption(f"ℹ️ Each file will be summarised after import. "
                                       f"This takes ~10-20 seconds per file — {len(selected)} files "
                                       f"will take ~{len(selected)*15//60 + 1} min. "
                                       "You can cancel and use ➕ Add individually if you prefer.")
                        if st.button("2) Import selected files", key="auto_import_selected_btn", type="primary", disabled=not selected):
                            prog = st.progress(0, text="Importing…")
                            imp = atlas.import_selected_source_files(selected,
                                                                     info_keys=auto_feeds,
                                                                     use_mode=auto_umode,
                                                                     summarize=auto_pipeline,
                                                                     extract_assets=auto_extract_assets,
                                                                     progress_callback=lambda i, n, name:
                                                                         prog.progress(i / max(n, 1) * (0.6 if auto_pipeline else 1.0),
                                                                                       text=f"{'Importing & summarising' if auto_pipeline else 'Importing'} {i}/{n}: {name[:50]}…"))
                            prog.empty()
                            if imp.get("ok"):
                                if auto_pipeline:
                                    # Profile each newly added source as proposal evidence
                                    new_ids = imp.get("source_ids", [])
                                    if new_ids:
                                        prog2 = st.progress(0, text="Profiling & recommending…")
                                        for pi, sid in enumerate(new_ids):
                                            prog2.progress((pi + 1) / max(len(new_ids), 1),
                                                           text=f"Profiling & recommending {pi+1}/{len(new_ids)}…")
                                            try:
                                                atlas.profile_source(sid)
                                                atlas.recommend_sections_for_source(sid)
                                            except Exception:
                                                pass
                                        prog2.empty()
                                st.success(imp.get("message", "Import complete.")
                                           + (" Sources summarised and profiled — ready to feed drafting." if auto_pipeline else ""))
                                if imp.get("errors"):
                                    st.warning("Some files could not be imported:\n" + "\n".join(imp["errors"][:10]))
                                st.session_state.pop("folder_scan_report", None)
                                st.rerun()
                            else:
                                st.error(imp.get("message", "Import failed."))
                    else:
                        st.info("No supported source files found in this folder.")

        with st.expander("➕ Add a source (file or note)", expanded=False):
            up = st.file_uploader("File (PDF / DOCX / PPTX / XLSX / CSV / image / txt)",
                                  type=["pdf", "docx", "pptx", "xlsx", "xls", "csv", "tsv",
                                        "png", "jpg", "jpeg", "gif", "webp", "txt", "md"], key="src_up")
            sc1, sc2 = st.columns(2)
            with sc1:
                purpose = st.selectbox("Purpose", PURPOSES, key="src_purpose")
                strength = st.select_slider("Strength", ["weak", "medium", "strong"],
                                            value="medium", key="src_strength")
            with sc2:
                role = st.selectbox("Role in argument", list(ROLES),
                                    format_func=lambda k: ROLES[k], key="src_role",
                                    help="gap=cite to expose what's missing · foundation=build on · "
                                    "evidence=backs a claim · contrast=we beat it")
                feeds = st.multiselect(
                    "Sections (empty = feeds whole proposal)",
                    list(INFO_KEYS.keys()), key="src_keys",
                    help="Leave blank for a reference cited throughout, or a key dataset "
                    "that informs everything.")
            umode = st.selectbox("Copyright / use-mode", UMODES,
                                 format_func=lambda k: UMODE_LABELS[k], key="src_umode")
            note = st.text_area("Note", key="src_note", height=70)
            single_pipeline = st.checkbox(
                "🔬 Auto-summarise & profile after adding (recommended)",
                value=True, key="single_pipeline",
                help="Immediately summarises and profiles the source as proposal evidence "
                     "so it feeds drafting without extra clicks. Adds ~20 s."
            )
            if st.button("Add to library", key="src_btn"):
                if not up and not note.strip():
                    st.warning("Upload a file or write a note.")
                else:
                    with st.spinner("Ingesting…"):
                        if up:
                            turn = atlas.add_source_file(up.name, up.read(), purpose=purpose,
                                                         user_note=note, info_keys=feeds,
                                                         strength=strength, role=role, use_mode=umode)
                        else:
                            turn = atlas._run_plan([{"name": "add_evidence", "args": {
                                "description": note, "purpose": purpose, "strength": strength,
                                "role": role}}], confirmed=True)
                            p = atlas.ws.get_active()
                            if p.sources:
                                last = list(p.sources.values())[-1]
                                last.info_keys = feeds
                                try:
                                    last.use_mode = UseMode(umode)
                                except Exception:
                                    pass
                                atlas.ws.save_project(p)
                    # Auto-pipeline: summarise then profile if requested and LLM available
                    if single_pipeline and atlas.router.has_any:
                        p2 = atlas.ws.get_active()
                        if p2 and p2.sources:
                            new_sid = list(p2.sources.keys())[-1]
                            with st.spinner("Summarising…"):
                                try:
                                    atlas.summarise_source(new_sid)
                                except Exception:
                                    pass
                            with st.spinner("Profiling as evidence…"):
                                try:
                                    atlas.profile_source(new_sid)
                                except Exception:
                                    pass
                            with st.spinner("Recommending sections…"):
                                try:
                                    atlas.recommend_sections_for_source(new_sid)
                                except Exception:
                                    pass
                    st.success(turn.reply.split(chr(10))[0]
                               + (" · summarised & profiled ✓" if single_pipeline and atlas.router.has_any else ""))
                    st.rerun()

        proj = atlas.ws.get_active()
        st.caption(f"{len(proj.sources)} source(s). Click one to edit its tags or remove it.")
        for sid, s in list(proj.sources.items()):
            feeds_s = (" · feeds: " + ", ".join(s.info_keys)) if s.info_keys else ""
            with st.expander(f"[{s.kind.value}] {s.title[:70]} — {s.role.value} · {s.use_mode.value}"):
                # --- Summary: this is what actually gets used when drafting ---
                st.markdown('<div class="atlas-label">Summary used for drafting</div>',
                            unsafe_allow_html=True)
                # Display value: full summary if present, else first 600 chars of extracted text
                _sum_display = s.summary
                if s.summary:
                    st.caption(f"✓ {len(s.summary):,} characters — used IN FULL when drafting "
                               "(no truncation). Edit below if needed.")
                elif s.text_excerpt and s.text_excerpt.strip():
                    _sum_display = s.text_excerpt[:600]
                    st.caption(f"⚠ No structured summary yet — showing first 600 chars of raw "
                               f"extracted text ({len(s.text_excerpt):,} chars total). "
                               "Click **Summarise** for a full structured extraction that will be "
                               "used in full when drafting.")
                else:
                    st.caption("⚠ No text extracted from this source. Click **Summarise** to attempt "
                               "extraction, or add a note manually. Check the diagnostic if text is empty.")
                # Seed session state from source on first render to avoid widget conflict
                if f"esum_{sid}" not in st.session_state:
                    st.session_state[f"esum_{sid}"] = _sum_display or ""
                sum_edit = st.text_area("Summary (editable)",
                                        key=f"esum_{sid}", height=200,
                                        label_visibility="collapsed")
                if getattr(s, "extracted_assets", None):
                    st.caption(f"🖼 Extracted {len(s.extracted_assets)} embedded image(s) from this source.")
                    with st.expander("Show extracted image file paths", expanded=False):
                        for asset in s.extracted_assets[:30]:
                            st.code(asset, language=None)
                sc1, sc2, sc3 = st.columns([1, 1, 1])
                with sc1:
                    if st.button("🧠 Summarise (full, structured)", key=f"esumbtn_{sid}",
                                 help="Reads the full document, extracts everything useful, then "
                                      "proposes which sections it should feed for you to approve"):
                        with st.spinner("Reading the full document and extracting everything…"):
                            turn = atlas.summarise_source(sid)
                        if f"esum_{sid}" in st.session_state:
                            del st.session_state[f"esum_{sid}"]
                        if any(x in turn.reply.lower() for x in
                               ["not installed", "could not", "no readable", "fix —"]):
                            st.error(turn.reply)
                        else:
                            # Summarising also proposes how to file it — surface + pre-fill.
                            with st.spinner("Proposing sections, role, purpose and use-mode…"):
                                rec = atlas.recommend_sections_for_source(sid)
                            st.session_state[f"_rec_show_{sid}"] = rec
                            if not rec.get("error"):
                                st.session_state[f"_rec_keys_{sid}"] = [r["key"] for r in rec.get("recommendations", [])]
                                st.session_state[f"_rec_pending_{sid}"] = True
                                st.session_state[f"_recmeta_pending_{sid}"] = True
                            st.success("Summary generated; sections, role, purpose & use-mode proposed — review below.")
                        st.rerun()
                with sc2:
                    if st.button("🧾 Profile as evidence", key=f"eprofile_{sid}",
                                 help="Creates a proposal evidence profile: key facts, themes, supports and confidence"):
                        with st.spinner("Profiling source as proposal evidence…"):
                            turn = atlas.profile_source(sid)
                        st.info(turn.reply)
                        st.rerun()
                with sc3:
                    if st.button("💾 Save summary edits", key=f"esumsave_{sid}"):
                        atlas.save_source_summary(sid, sum_edit)
                        st.success("Summary saved.")
                        st.rerun()
                _copy_button(sum_edit, key=f"esum_copy_{sid}", label="📋 Copy summary")
                # Proposal evidence profile
                with st.expander("🧾 Proposal evidence profile", expanded=bool(getattr(s, "supports", None))):
                    if getattr(s, "supports", None):
                        st.markdown("**Supports:** " + ", ".join(s.supports))
                        st.caption(f"Confidence: {getattr(s, 'confidence', 'medium')}" +
                                   (f" · {s.source_quality_note}" if getattr(s, "source_quality_note", "") else ""))
                    if getattr(s, "proposal_themes", None):
                        st.markdown("**Themes:** " + ", ".join(s.proposal_themes[:10]))
                    if getattr(s, "key_facts", None):
                        st.markdown("**Key facts:**")
                        for fact in s.key_facts[:8]:
                            st.markdown(f"- {fact}")
                    if getattr(s, "evidence_snippets", None):
                        st.markdown("**Reusable evidence snippets:**")
                        for snip in s.evidence_snippets[:6]:
                            st.markdown(f"- {snip}")
                    if not getattr(s, "supports", None) and not getattr(s, "key_facts", None):
                        st.caption("No profile yet. Click **Profile as evidence**.")

                # Extraction diagnostic
                with st.expander("🔍 Extraction diagnostic (why isn't text being read?)"):
                    if st.button("Run diagnostic", key=f"ediag_{sid}"):
                        diag = atlas.source_extraction_diagnostic(sid)
                        st.markdown(f"**Python:** `{diag['python']}`")
                        st.markdown(f"**File path:** `{diag['file']}`")
                        st.markdown(f"**File exists:** {'✅' if diag['file_exists'] else '❌ NOT FOUND'}")
                        st.markdown(f"**Stored excerpt:** {diag['excerpt_chars']} chars")
                        if diag['excerpt_preview']:
                            st.code(diag['excerpt_preview'][:300], language=None)
                        if diag.get('extracted_assets'):
                            st.markdown(f"**Extracted images:** {len(diag['extracted_assets'])}")
                        if diag['file_exists']:
                            st.markdown(f"**Live extraction:** {diag['file_chars']} chars")
                            if diag['file_error']:
                                st.error(f"Error: {diag['file_error']}")
                                import sys
                                st.info(f"Install with: `{sys.executable} -m pip install pypdf python-docx`")
                            elif diag['file_preview']:
                                st.code(diag['file_preview'][:300], language=None)
                            else:
                                st.warning("Extraction returned empty — the file may be "
                                           "scanned/image-based (no text layer). "
                                           "Paste the key text into the Note field instead.")
                        else:
                            st.error("The original file is missing from disk. "
                                     "Re-upload it to enable summarisation.")
                st.divider()

                # Pre-fill Role(s) / Purpose / Use-mode from the proposal (if any) so the
                # user only confirms or tweaks. Role is multi-select — a source can play
                # more than one role. Seed once; a fresh recommendation pushes new values.
                sr = s.suggested_roles or {}
                sm = s.suggested_meta or {}
                _roles_seed = ([r for r in s.roles if r in ROLES] if s.roles
                               else ([r for r in sr if r in ROLES] if sr
                                     else ([s.role.value] if s.role.value in ROLES else [])))
                _purpose_seed = (sm.get("purpose") if sm.get("purpose") in PURPOSES
                                 else (s.purpose if s.purpose in PURPOSES else PURPOSES[0]))
                _umode_seed = sm.get("use_mode") if sm.get("use_mode") in UMODES else s.use_mode.value
                if f"er_{sid}" not in st.session_state:
                    st.session_state[f"er_{sid}"] = _roles_seed
                for _sk, _sv in ((f"ep_{sid}", _purpose_seed), (f"eu_{sid}", _umode_seed)):
                    if _sk not in st.session_state:
                        st.session_state[_sk] = _sv
                if st.session_state.pop(f"_recmeta_pending_{sid}", None):
                    if sr:
                        st.session_state[f"er_{sid}"] = [r for r in sr if r in ROLES]
                    if sm.get("purpose") in PURPOSES:
                        st.session_state[f"ep_{sid}"] = sm["purpose"]
                    if sm.get("use_mode") in UMODES:
                        st.session_state[f"eu_{sid}"] = sm["use_mode"]
                e1, e2 = st.columns(2)
                with e1:
                    ep = st.selectbox("Purpose" + (" 💡" if sm.get("purpose") else ""),
                                      PURPOSES, key=f"ep_{sid}")
                    es = st.select_slider("Strength", ["weak", "medium", "strong"],
                                          value=s.strength, key=f"es_{sid}")
                with e2:
                    er = st.multiselect("Role(s) — how this is used in the argument"
                                        + (" 💡" if sr else ""),
                                        list(ROLES), format_func=lambda k: ROLES[k], key=f"er_{sid}")
                    eu = st.selectbox("Use-mode" + (" 💡" if sm.get("use_mode") else ""),
                                      UMODES, format_func=lambda k: UMODE_LABELS[k], key=f"eu_{sid}")
                if sr or sm:
                    why_bits = []
                    for rv, why in sr.items():
                        if why:
                            why_bits.append(f"**Role {ROLES.get(rv, rv).split('—')[0].strip()}:** {why}")
                    for f, lbl in (("purpose", "Purpose"), ("use_mode", "Use-mode")):
                        if sm.get(f) and sm.get(f"{f}_why"):
                            why_bits.append(f"**{lbl}:** {sm.get(f'{f}_why')}")
                    if why_bits:
                        st.caption("💡 Proposed (confirm or change above): " + "  ·  ".join(why_bits))
                # ── Read → recommend sections → you approve or change ──────────
                # Apply a recommendation chosen last run BEFORE the widget builds
                # (Streamlit ignores changes to a keyed widget after it renders).
                if st.session_state.pop(f"_rec_pending_{sid}", None) is not None:
                    st.session_state[f"ek_{sid}"] = list(st.session_state.get(f"_rec_keys_{sid}", []))
                rc1, rc2 = st.columns([1, 3])
                with rc1:
                    if st.button("🎯 Recommend filing", key=f"erec_{sid}",
                                 help="Read this source and propose its sections, role, "
                                      "purpose and use-mode — you then confirm or change"):
                        with st.spinner("Reading the source and proposing how to file it…"):
                            rec = atlas.recommend_sections_for_source(sid)
                        st.session_state[f"_rec_show_{sid}"] = rec
                        if not rec.get("error"):
                            st.session_state[f"_rec_keys_{sid}"] = [r["key"] for r in rec.get("recommendations", [])]
                            st.session_state[f"_rec_pending_{sid}"] = True
                            st.session_state[f"_recmeta_pending_{sid}"] = True
                        st.rerun()
                with rc2:
                    rec_show = st.session_state.get(f"_rec_show_{sid}")
                    if rec_show and rec_show.get("error"):
                        st.warning(rec_show["error"])
                    elif rec_show and rec_show.get("recommendations"):
                        if rec_show.get("note"):
                            st.caption(rec_show["note"])
                        st.caption("💡 Recommended (pre-filled below — approve or change, then **Save tags**):")
                        for r in rec_show["recommendations"]:
                            st.markdown(f"- **{r['label']}**" + (f" — {r['why']}" if r.get("why") else ""))
                    elif s.suggested_info_keys:
                        st.caption("💡 Proposed sections (pre-filled below — adjust then **Save tags**):")
                        for k, why in s.suggested_info_keys.items():
                            st.markdown(f"- **{INFO_KEYS.get(k, k)}**" + (f" — {why}" if why else ""))

                # Seed the multiselect on first render: prefer the committed sections,
                # but if none are committed yet, PRE-FILL the proposed sections so the
                # user only has to adjust/approve rather than start from scratch.
                if f"ek_{sid}" not in st.session_state:
                    seed = [k for k in s.info_keys if k in INFO_KEYS]
                    if not seed and s.suggested_info_keys:
                        seed = [k for k in s.suggested_info_keys if k in INFO_KEYS]
                    st.session_state[f"ek_{sid}"] = seed
                _is_proposed = (not s.info_keys) and bool(st.session_state.get(f"ek_{sid}"))
                ek = st.multiselect(
                    "Sections" + (" — proposed; adjust then Save tags" if _is_proposed
                                  else " (empty = feeds whole proposal)"),
                    list(INFO_KEYS.keys()), key=f"ek_{sid}")
                en = st.text_area("Note", s.user_note, key=f"en_{sid}", height=60)
                bc1, bc2 = st.columns([1, 4])
                with bc1:
                    if st.button("Save tags", key=f"esave_{sid}"):
                        atlas._run_plan([{"name": "tag_source", "args": {
                            "source_id": sid, "purpose": ep, "strength": es, "roles": er,
                            "use_mode": eu, "note": en, "info_keys": ek}}], confirmed=True)
                        # The user has confirmed — drop the proposal so it stops showing
                        # as "proposed" and won't re-seed.
                        p_save = atlas.ws.get_active()
                        if p_save and sid in p_save.sources:
                            p_save.sources[sid].suggested_info_keys = {}
                            p_save.sources[sid].suggested_roles = {}
                            p_save.sources[sid].suggested_meta = {}
                            atlas.ws.save_project(p_save)
                        st.session_state.pop(f"_rec_show_{sid}", None)
                        st.rerun()
                with bc2:
                    if st.button("Delete source", key=f"edel_{sid}"):
                        atlas._run_plan([{"name": "delete_source", "args": {"source_id": sid}}],
                                        confirmed=True); st.rerun()


def render_literature(atlas, st, pd, io):
    st.markdown("#### Literature search (metadata only)")
    if not atlas.ws.get_active():
        st.info("Open or create a project first.")
    else:
        st.caption("**When to use this:** before drafting any section that cites prior work — "
                   "typically Background/Vision (to find and map what already exists), Approach "
                   "(for methodology references), and Impact (for sector context). Do this early "
                   "so sources are in the library when you draft. Sources you add here feed "
                   "drafting automatically.")
        st.caption("Crossref + OpenAlex (and IEEE Xplore if you add a key) — metadata & "
                   "abstracts only, no paywalled PDFs, no scraping. AI suggests queries, ranks "
                   "results; you choose what to add. Use-mode controls what reaches the AI.")
        with st.expander("IEEE Xplore API key (optional) — for IEEE metadata"):
            st.caption("Official IEEE route: returns metadata & abstracts only (never full "
                       "text). Get a key from IEEE Xplore's developer portal. To use IEEE "
                       "full text legitimately: read the paper yourself and add it as a source "
                       "with your own summary, or upload a copy you're licensed to use.")
            ik = st.text_input("IEEE API key", type="password", key="ieee_key_in")
            if st.button("Save IEEE key", key="ieee_key_btn") and ik.strip():
                from atlas.config import set_secret
                set_secret("ieee", ik.strip())
                st.success("Saved. IEEE will be queried first in searches.")
        if st.button("① Suggest searches from brief", key="ls_plan_btn"):
            with st.spinner("Reading the brief…"):
                st.session_state["ls_plan_data"] = atlas.generate_search_plan()
            st.session_state.pop("ls_cands", None)
        plan = st.session_state.get("ls_plan_data")
        if plan:
            if plan.get("error"):
                st.warning(plan["error"])
            if plan.get("research_problem"):
                st.caption("Problem: " + plan["research_problem"])
            qtext = st.text_area("Search queries (one per line)",
                                 "\n".join(plan.get("search_queries", [])), key="ls_q", height=110)
            if st.button("② Search", key="ls_search"):
                with st.spinner("Searching…"):
                    cands = atlas.search_literature(qtext.splitlines())
                    st.session_state["ls_cands"] = atlas.triage_candidates(cands)
                if not st.session_state["ls_cands"]:
                    st.info("No results (or no internet). Try different queries.")
        cands = st.session_state.get("ls_cands", [])
        if cands:
            st.caption(f"{len(cands)} ranked candidates. Tick to add.")
            for i, cd in enumerate(cands[:20]):
                score = cd.get("relevance_score")
                st.markdown(f"**{cd['title'][:90]}**" + (f"  · {score}" if score is not None else ""))
                meta = " · ".join(x for x in [cd.get("authors", "")[:60], str(cd.get("year") or ""),
                                              cd.get("venue", "")[:40], "OA" if cd.get("is_oa") else ""] if x)
                st.caption(meta + (f"  ·  {cd['doi']}" if cd.get("doi") else ""))
                if cd.get("why_relevant"):
                    st.caption("Why: " + cd["why_relevant"][:200])
                if cd.get("cautions"):
                    st.caption("⚠ " + cd["cautions"][:160])
                cc = st.columns([1, 2, 2])
                with cc[0]:
                    st.checkbox("Add", key=f"ls_add_{i}")
                with cc[1]:
                    st.selectbox("Use-mode", UMODES, index=0 if cd.get("is_oa") else 2,
                                 format_func=lambda k: UMODE_LABELS[k], key=f"ls_um_{i}",
                                 label_visibility="collapsed")
                with cc[2]:
                    st.multiselect("Sections", list(INFO_KEYS.keys()),
                                   default=[s for s in cd.get("suggested_sections", []) if s in INFO_KEYS],
                                   key=f"ls_sec_{i}", label_visibility="collapsed")
            if st.button("③ Add ticked papers", key="ls_addbtn"):
                n = 0
                for i, cd in enumerate(cands[:20]):
                    if st.session_state.get(f"ls_add_{i}"):
                        atlas.add_paper(cd, info_keys=st.session_state.get(f"ls_sec_{i}", []),
                                        use_mode=st.session_state.get(f"ls_um_{i}", "metadata_abstract"))
                        n += 1
                st.success(f"Added {n} paper(s)."); st.rerun()
