"""Setup workspace — writing style and submission components."""
from __future__ import annotations

import hashlib
import json

import streamlit as st

from atlas.templates_builtin import INFO_KEYS
from panels._shared import _cell, _idx, _say, _copy_button


def render_style(atlas, st, pd, io):
    st.markdown("#### Style & structure")
    from atlas.models import TemplateSection
    if not atlas.ws.get_active():
        st.info("Open or create a project first.")
    else:
        proj = atlas.ws.get_active()

        # ── Step 0: validate template against EPSRC official guidance ──────
        st.divider()
        st.markdown("**Step 0 — Validate template against EPSRC guidelines**")
        st.caption(
            "Checks word limits, assessment focus, section numbers, and source keys against the "
            "official EPSRC standard research grant (responsive mode, Nov 2023) guidance. "
            "Fixes only structural/metadata columns — does NOT change drafting guidance text. "
            "Run this if you are unsure whether the template table is correct.")
        if st.button("🔍 Check & fix template against EPSRC Nov 2023 guidance",
                     key="validate_epsrc_btn",
                     help="Compares word limits, assessment focus, source keys, and section numbers "
                          "against EPSRC official guidance and auto-corrects any discrepancies"):
            with st.spinner("Validating template against EPSRC guidance…"):
                turn = atlas.validate_and_fix_template_epsrc()
            if turn.reply.startswith("✅"):
                st.success(turn.reply)
            else:
                st.error(turn.reply)
            st.rerun()

        # ── SECTION A: Style learning from a past proposal ──────────────────
        st.markdown("**Learn writing style from a past proposal**")
        st.caption(
            "Upload a previous funded proposal and ATLAS will extract specific, reusable "
            "style rules — tone, sentence structure, section patterns, evidence style, etc. "
            "You review each rule, tick the ones you want to keep, edit any you want to refine, "
            "and approve. Nothing is applied until you approve. Once approved, every draft "
            "for this project will follow those rules precisely.")

        with st.expander("📂 Upload a past proposal to extract style", expanded=not proj.style_items):
            style_up = st.file_uploader("Past funded proposal (PDF / DOCX / TXT / MD)",
                                        type=["pdf","docx","txt","md"], key="style_file_up")
            if st.button("🎨 Extract writing style from this proposal", key="style_extract_btn"):
                if not style_up:
                    st.warning("Upload a proposal file first.")
                else:
                    # Add as internal_doc source temporarily for extraction
                    with st.spinner("Reading and extracting style rules — this takes 20-40 seconds…"):
                        from atlas.ingest import extract_text, kind_from_name
                        import io, time, re
                        from atlas.storage import atomic_write_bytes
                        data = style_up.read()
                        fn = style_up.name
                        safe = re.sub(r"[^A-Za-z0-9._-]", "_", fn)
                        stored = atlas.ws._proj_dir(proj.id) / "sources" / f"style_{int(time.time())}_{safe}"
                        atomic_write_bytes(stored, data)
                        full_text = extract_text(stored)
                        if not full_text.strip() or full_text.startswith("["):
                            st.error(f"Could not read text from this file. "
                                     f"Extraction returned: {full_text[:200]}\n\n"
                                     f"Try a .txt or .md version instead.")
                        else:
                            import sys
                            from atlas.orchestrator import Atlas
                            # Use the style learning method
                            try:
                                from atlas import actions as _acts_style
                                # Build a quick source dict for extraction
                                atlas._pending_style = []
                                res = atlas.router.generate(
                                    system=atlas._STYLE_EXTRACT_SYSTEM,
                                    messages=[{"role":"user","content":f"PROPOSAL:\n\n{full_text[:50000]}"}],
                                    mode="single", role="style_learn")
                                import re as _re
                                m = _re.search(r'\{.*\}', res.text, _re.S)
                                if m:
                                    items = json.loads(m.group(0)).get("items",[])
                                    atlas._pending_style = [
                                        {"id":f"sty_{i}","category":it.get("category",""),
                                         "rule":it.get("rule",""),"example":it.get("example",""),
                                         "approved":True,"source":fn}
                                        for i,it in enumerate(items)]
                                    st.success(f"Extracted {len(items)} style rules. "
                                               "Review, edit and approve them below.")
                            except Exception as e:
                                st.error(f"Style extraction error: {e}")

        # ── Pending style items (just extracted, not yet saved) ─────────────
        pending = atlas.get_pending_style()
        if pending:
            st.markdown("**Review extracted style rules — tick what to keep, edit as needed**")
            st.caption("🟢 = ticked (will be used in drafting) · Edit any rule directly · "
                       "Click **Approve & save** when done. Nothing is saved until you approve.")

            # Group by category
            from collections import defaultdict as _dd
            by_cat = _dd(list)
            for item in pending:
                by_cat[item["category"]].append(item)

            updated = []
            for cat, items in by_cat.items():
                st.markdown(f"**{cat}**")
                for item in items:
                    c1, c2 = st.columns([0.5, 9.5])
                    with c1:
                        checked = st.checkbox(f"Keep rule {item['id']}",
                                              value=item.get("approved", True),
                                              key=f"sty_chk_{item['id']}",
                                              label_visibility="collapsed")
                    with c2:
                        rule_edited = st.text_input(
                            f"Rule ({item['id']})", item["rule"],
                            key=f"sty_rule_{item['id']}",
                            label_visibility="collapsed")
                        if item.get("example"):
                            st.caption(f"Example from proposal: _{item['example']}_")
                    updated.append({**item, "rule": rule_edited, "approved": checked})

            if st.button("✅ Approve & save selected style rules", key="style_approve_btn",
                         type="primary"):
                approved = [u for u in updated if u["approved"]]
                atlas.approve_style_items(updated)
                st.success(f"Saved {len(approved)} style rules. Now run Step 2 below.")
                st.rerun()

        # ── Step 2: align section guidance ─────────────────────────────────
        if proj.style_items:
            st.divider()
            st.markdown("**Step 2 — Align section guidance with your style rules**")
            st.caption(
                "Rewrites each section's drafting guidance to explicitly incorporate "
                "your approved style rules. Without this step the style and section "
                "guidance can contradict each other. Run once after approving style.")
            if st.button("🔄 Revise all section guidance to match approved style",
                         key="revise_guidance_btn", type="primary",
                         help="Updates all section drafting guidelines — ~30 seconds"):
                with st.spinner("Revising section guidance for all sections…"):
                    turn = atlas.revise_section_guidance_for_style()
                st.success(turn.reply)
                st.rerun()
        # ── Current approved style ───────────────────────────────────────────
        if proj.style_items:
            approved_count = sum(1 for i in proj.style_items if i.get('approved', True))
            with st.expander(f"📋 Active style table ({approved_count} approved)", expanded=True):
                st.caption("This is the saved style table used by drafting. Edit cells here or ask Chat to fix/update/fill the style table.")
                style_rows = []
                for item in proj.style_items:
                    applies = item.get("applies_to", ["all"])
                    if isinstance(applies, list):
                        applies_txt = ", ".join(str(a) for a in applies)
                    else:
                        applies_txt = str(applies or "all")
                    style_rows.append({
                        "id": item.get("id", ""),
                        "category": item.get("category", "General"),
                        "rule": item.get("rule", ""),
                        "example": item.get("example", ""),
                        "applies_to": applies_txt,
                        "approved": bool(item.get("approved", True)),
                    })
                fp = hashlib.sha1(json.dumps(style_rows, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]
                style_df = pd.DataFrame(style_rows)
                edited_style = st.data_editor(
                    style_df, width="stretch", key=f"active_style_df_{fp}", num_rows="dynamic",
                    column_config={
                        "id": st.column_config.TextColumn("id", disabled=True),
                        "approved": st.column_config.CheckboxColumn("approved"),
                    })
                sc1, sc2 = st.columns([1, 1])
                with sc1:
                    if st.button("💾 Save active style table", key=f"style_table_save_{fp}", type="primary", width="stretch"):
                        source_by_id = {str(i.get("id", "")): i.get("source", "") for i in proj.style_items}
                        new_items = []
                        for idx, r in edited_style.iterrows():
                            rule = str(r.get("rule", "")).strip()
                            if not rule:
                                continue
                            rid = str(r.get("id", "")).strip() or f"sty_manual_{idx+1}"
                            applies_txt = str(r.get("applies_to", "all") or "all")
                            applies = [x.strip().lower() for x in applies_txt.split(",") if x.strip()] or ["all"]
                            new_items.append({
                                "id": rid,
                                "category": str(r.get("category", "General") or "General").strip(),
                                "rule": rule,
                                "example": str(r.get("example", "") or "").strip(),
                                "applies_to": applies,
                                "approved": bool(r.get("approved", True)),
                                "source": source_by_id.get(rid, "manual"),
                            })
                        proj.style_items = new_items
                        atlas.ws.save_project(proj)
                        st.success(f"Saved {len(new_items)} style rule(s).")
                        st.rerun()
                with sc2:
                    if st.button("🗑 Clear all style rules", key=f"style_clear_{fp}", width="stretch"):
                        proj.style_items = []
                        atlas.ws.save_project(proj)
                        st.rerun()

        # ── Free-form style notes (supplementary) ───────────────────────────
        st.divider()
        st.markdown("**Free-form style notes** (supplementary to the rules above)")
        style_txt = st.text_area("Additional style notes", proj.style_notes,
                                 key="proj_style", height=90,
                                 placeholder="e.g. 'Always use we/our · avoid passive voice · "
                                 "lead each paragraph with a strong claim'")
        if st.button("Save notes", key="style_save"):
            atlas.set_style(style_txt); st.rerun()

        st.divider()
        st.markdown('<div class="atlas-label">The six EPSRC sections (edit guidance & limits)</div>',
                    unsafe_allow_html=True)
        tpl = atlas.ws.get_template(proj.active_template_id)
        df = pd.DataFrame([{"id": s.id, "number": s.number, "title": s.title,
                            "word_limit": s.word_limit, "assessment_focus": s.assessment_focus,
                            "drafting_guidance": s.drafting_guidance,
                            "source_keys": ", ".join(s.source_keys)} for s in tpl.sections])
        section_fp = hashlib.sha1(df.to_json(orient="records", force_ascii=False).encode("utf-8")).hexdigest()[:10]
        edited = st.data_editor(
            df, width="stretch", key=f"edit_df_{tpl.id}_{section_fp}", num_rows="fixed",
            column_config={"id": st.column_config.TextColumn("id", disabled=True),
                           "title": st.column_config.TextColumn("title", disabled=True),
                           "word_limit": st.column_config.NumberColumn("word_limit", min_value=0)})
        st.caption("Word limits are indicative — set them to your specific opportunity's "
                   "published limits. allowed source keys: " + ", ".join(INFO_KEYS.keys()))
        if st.button("💾 Save section settings", key="edit_save"):
            valid = set(INFO_KEYS)
            secs = []
            for _, r in edited.iterrows():
                base = next((x for x in tpl.sections if x.id == _cell(r, "id")), None)
                ts = TemplateSection(
                    id=_cell(r, "id") or None, number=_cell(r, "number"),
                    title=base.title if base else _cell(r, "title"),
                    purpose=base.purpose if base else "",
                    drafting_guidance=_cell(r, "drafting_guidance"),
                    assessment_focus=_cell(r, "assessment_focus"),
                    word_limit=int(r.get("word_limit") or 0),
                    source_keys=[k.strip() for k in _cell(r, "source_keys").split(",")
                                 if k.strip() in valid])
                secs.append(ts)
            target = tpl
            if tpl.builtin:
                target = atlas.ws.duplicate_as_custom(tpl)
                if proj.active_template_id == tpl.id:
                    proj.active_template_id = target.id
                    atlas.ws.save_project(proj)
            target.sections = secs
            atlas.ws.save_custom_template(target)
            st.success("Saved section settings."); st.rerun()


def render_components(atlas, st, pd, io):
    st.markdown("#### Components")
    if not atlas.ws.get_active():
        st.info("Open or create a project first.")
    else:
        from atlas.epsrc import COMPONENT_DEFS, COMPONENT_GUIDANCE

        # --- Non-narrative components (JoR, DMP, work plan, track record) ---
        st.markdown('<div class="atlas-label">Submission components</div>',
                    unsafe_allow_html=True)
        st.caption("These are separate from the narrative sections but required for submission. "
                   "Each can be drafted by ATLAS or written manually.")
        for key, title in COMPONENT_DEFS.items():
            with st.expander(f"📄 {title}"):
                cv = atlas.component_view(key)
                comp_edited = st.text_area("Content", cv["content"], height=260,
                                           key=f"comp_{key}")
                cc = st.columns(3)
                with cc[0]:
                    if st.button("💾 Save", key=f"csave_{key}"):
                        atlas.save_component(key, comp_edited); st.rerun()
                with cc[1]:
                    if st.button("🤖 Draft with AI", key=f"cdraft_{key}"):
                        with st.spinner(f"Drafting {title}…"):
                            _say(atlas.draft_component(key))
                        st.rerun()
                with cc[2]:
                    guidance_key = key
                    st.caption(COMPONENT_GUIDANCE.get(guidance_key, "")[:200])
                _copy_button(comp_edited, key=f"comp_copy_{key}", label="📋 Copy")

        st.divider()

        st.info("Costing and budget entry are deliberately not included here. Use UCL Worktribe for the formal costing; keep only non-cost resource/capability narrative in ATLAS.")

        # --- R4RI capability builder ---
        st.divider()
        st.markdown('<div class="atlas-label">R4RI capability builder</div>',
                    unsafe_allow_html=True)
        st.caption(
            "The Applicant and team capability section uses **R4RI format** (four specific "
            "headings — not a CV). Paste your achievements, papers, and team contributions "
            "as bullet points and ATLAS will map them onto the correct R4RI headings with "
            "the right framing for an EPSRC grant. Result is saved to the project and used "
            "when drafting the Capability section.")
        r4ri_raw = st.text_area(
            "Your achievements / CV bullet points (paste anything — papers, grants, "
            "team contributions, impact examples, outreach)",
            key="r4ri_raw", height=200,
            placeholder=(
                "e.g.\n"
                "- Published 12 papers in IEEE Trans Power Electronics on EHV machine design\n"
                "- Supervised 3 PhD students (2 graduated), 2 currently in industry\n"
                "- Invited reviewer for Nature Energy and IEEE TIE\n"
                "- Collaborated with Rolls-Royce on MW-class motor project (£2.1M)\n"
                "- UCL EHV lab: unique 25 kV partial-discharge test rig (my design)\n"
                "- Team: Dr X (power electronics), Dr Y (materials), industry PI from Z"))
        if st.button("🔨 Build R4RI section", key="r4ri_btn",
                     help="Maps your achievements to the four R4RI headings with EPSRC-appropriate "
                     "framing — outputs ~1,000 words ready to refine"):
            if not r4ri_raw.strip():
                st.warning("Paste your achievements first.")
            else:
                with st.spinner("Building R4RI capability narrative…"):
                    turn = atlas.r4ri_build(r4ri_raw)
                _say(turn)
                st.rerun()
        r4ri_saved = (atlas.ws.get_active().info.get("r4ri") if atlas.ws.get_active() else None)
        if r4ri_saved and r4ri_saved.content.strip():
            with st.expander("Current R4RI content (saved to project)"):
                st.write(r4ri_saved.content)
                _copy_button(r4ri_saved.content, key="r4ri_copy", label="📋 Copy R4RI")

        st.divider()

        # --- Project partners ---
        st.markdown('<div class="atlas-label">Project partners</div>',
                    unsafe_allow_html=True)
        st.caption("Partners who contribute directly or in-kind. Letters of support required.")
        p = atlas.ws.get_active()
        if p.partners:
            for pt in p.partners:
                pr = st.columns([3, 2, 1, 1])
                with pr[0]: st.caption(f"**{pt.name}** — {pt.role}")
                with pr[1]: st.caption(pt.contribution[:80])
                with pr[2]: st.caption("✉ received" if pt.letter else "✉ pending")
                with pr[3]:
                    if st.button("✕", key=f"ptdel_{pt.id}"):
                        atlas.delete_partner(pt.id); st.rerun()
        with st.form("partner_form"):
            pa1, pa2 = st.columns(2)
            with pa1:
                pname = st.text_input("Partner name / organisation", key="pa_name")
                prole = st.text_input("Role", key="pa_role",
                                      placeholder="e.g. industrial co-investigator")
            with pa2:
                pcontrib = st.text_input("Contribution (direct/in-kind, value)",
                                         key="pa_contrib")
                pletter = st.checkbox("Letter of support received", key="pa_letter")
            if st.form_submit_button("Add partner") and pname.strip():
                atlas.add_partner(pname, prole, pcontrib, pletter); st.rerun()
