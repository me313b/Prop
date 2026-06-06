"""Write workspace — drafts and claims/evidence matrix."""
from __future__ import annotations

import streamlit as st

from atlas.templates_builtin import INFO_KEYS
from panels._shared import _badge, _idx, _copy_button


def _format_review_comments(cats) -> str:
    """Plain-text dump of review comments grouped by CATEGORY, in the order shown
    (Novelty, Technical credibility, …), each header being the category name with
    its tier — so comments stay grouped per category rather than lumped by strength.
    One comment per line with a dash prefix, a blank line between groups; empty
    categories are omitted. Pastes cleanly into any chat or document."""
    blocks = []
    for cat in cats:
        pts = [str(pt.get("text", "")).strip()
               for pt in cat.get("points", []) if str(pt.get("text", "")).strip()]
        if not pts:
            continue
        name = str(cat.get("name", "Review category")).strip().upper()
        tier = str(cat.get("tier") or cat.get("verdict") or "").strip().upper()
        header = f"{name} — {tier}" if tier else name
        blocks.append(header + "\n\n" + "\n".join(f"- {t}" for t in pts))
    return "\n\n".join(blocks)


def render_drafts(atlas, st, pd, io):
    from atlas import actions as _acts
    st.markdown("#### Drafts")
    proj = atlas.ws.get_active()
    if not proj:
        st.info("Open or create a project first.")
    else:
        refs = atlas.section_refs()
        if not refs:
            st.info("Set a template (Templates tab) to get sections.")
        else:
            labels = [r["label"] for r in refs]; ids = [r["id"] for r in refs]
            # honour a section pre-selected from Dashboard
            default_ref = st.session_state.pop("goto_section", None)
            default_idx = ids.index(default_ref) if default_ref in ids else 0
            pick = st.selectbox("Section", labels, index=default_idx, key="dr_pick")
            ref = ids[labels.index(pick)]
            v = atlas.section_view(ref)
            st.markdown(_badge(v["status"]), unsafe_allow_html=True)
            if v.get("assessment_focus"):
                st.caption("Assessed on: " + v["assessment_focus"])
            wl = v.get("word_limit", 0)
            wc = v.get("words", 0)
            if wl:
                over = wc > wl * 1.02
                st.caption(("⚠ " if over else "") + f"{wc} / {wl} words"
                           + (" — over limit" if over else ""))
            else:
                st.caption(f"{wc} words")

            # Read the draft — rendered so it's actually legible
            if v["latest"]:
                with st.expander("📄 Read draft", expanded=True):
                    st.markdown(v["latest"])
            else:
                st.info("No draft yet — click **Draft (AI)** below to generate one, or type "
                        "your own text in the edit box and click **Save edit**.")

            # Edit box — key includes version so a fresh draft always shows (not session cache)
            ver_n = len(v["versions"])
            edit_key = f"dr_text_{ref}_v{ver_n}"
            # Seed session state from the real content so first render is never blank
            if edit_key not in st.session_state:
                st.session_state[edit_key] = v["latest"] or ""
            edited = st.text_area("✏ Edit (make changes, then Save edit)",
                                  height=280, key=edit_key)
            _copy_button(edited, key=f"dr_copy_{ref}", label="📋 Copy draft text")

            st.caption(
                "🔄 **Fresh draft** = regenerate from brief (no review influence) · "
                "✏ **Quick revise** = your own direct words · "
                "🔴 **Red-team review** → accept/reject each point (saved as you go) → "
                "Apply accepted → auto-reruns review. "
                "For whole-document review: see **Dashboard → 🔴 Red-team whole proposal**.")

            REVIEW_LEVELS = {
                "standard": "Standard — balanced peer review",
                "supportive": "Supportive — constructive mentor",
                "harsh": "Harsh — hostile referee",
                "expert": "Expert — deep technical scrutiny",
                "panel_chair": "Panel chair — strategic fundability",
            }

            # Style status indicator — users need to know when style is active
            _n_style = sum(1 for i in proj.style_items
                           if i.get("approved", True) and i.get("rule",""))
            if _n_style:
                st.markdown(
                    f'<div class="atlas-info-box">🎨 <b>Style profile active</b> — '
                    f'{_n_style} rules from approved reference proposal. Every draft '
                    f'follows these as hard constraints. Manage in the 🧩 Style tab.</div>',
                    unsafe_allow_html=True)
            elif proj.style_notes.strip():
                st.caption(f"📝 Free-form style notes active — go to 🧩 Style to "
                           "extract a full style profile from a reference proposal.")
            else:
                st.caption("⚠️ No style rules set. Go to 🧩 Style → upload a reference "
                           "proposal to extract writing style rules.")

            # --- Knowledge preview: exactly what the model will use to draft ---
            with st.expander("🧠 What knowledge will be used to draft this? (preview before drafting)"):
                prev = atlas.draft_knowledge_preview(ref)
                if not prev:
                    st.caption("No project/section to preview.")
                else:
                    ROLE_TIER = {
                        "gap":          ("🔴 Gap / state-of-the-art limitation", "#FEE2E2", "#B91C1C"),
                        "contrast":     ("🔴 Contrast (to outperform)",          "#FEE2E2", "#B91C1C"),
                        "justification":("🟡 Justification (supports the need)",  "#FEF3C7", "#92400E"),
                        "evidence":     ("🟢 Evidence (backs a claim)",          "#DCFCE7", "#14532D"),
                        "foundation":   ("🟢 Foundation (build on)",             "#DCFCE7", "#14532D"),
                        "general":      ("⚪ Background",                         "#EEF2F7", "#334155"),
                    }
                    st.caption(f"When you press **Fresh draft**, the model receives the following "
                               f"for *{prev['section']}* "
                               f"(limit ~{prev['word_limit'] or 'n/a'} words), plus the writing "
                               f"style below. Nothing else.")
                    # Writing style that will be enforced (EPSRC house style + your learned voice)
                    if prev.get("style"):
                        st.markdown("**✍️ Writing style applied to this draft:**")
                        st.code(prev["style"], language=None)
                    else:
                        st.caption("✍️ No custom style set — the model uses the template's default "
                                   "EPSRC conventions. Add a reference proposal in 🧩 Style to enforce a voice.")
                    if prev.get("assessment_focus"):
                        st.caption(f"🎯 Assessed on: {prev['assessment_focus']}")
                    # Brief info
                    st.markdown("**Brief information (your own notes for this section):**")
                    for it in prev["info"]:
                        if it["present"]:
                            st.markdown(f"- **{it['key']}** — {it['preview']}"
                                        + ("…" if len(it["preview"]) >= 400 else ""))
                        else:
                            st.markdown(f"- **{it['key']}** — _(empty — add this in Chat or interview)_")
                    # Sources, colour-coded by role
                    if prev["sources"]:
                        st.markdown("**Supporting sources selected (top 5 by relevance):**")
                        for s in prev["sources"]:
                            label, bg, fg = ROLE_TIER.get(s["role"], ROLE_TIER["general"])
                            tag = "cite-only" if s["cite_only"] else f"{s['chars']} chars"
                            sm = "✓ full summary" if s["has_summary"] else "⚠ no summary (600-char fallback)"
                            st.markdown(
                                f'<div style="background:{bg};color:{fg};padding:4px 10px;'
                                f'border-radius:8px;margin:.35rem 0;font-size:.9rem">'
                                f'{label} · {sm} · {tag}<br><b>{s["title"][:90]}</b></div>',
                                unsafe_allow_html=True)
                            if s.get("supports"):
                                st.caption("Evidence profile: supports " + ", ".join(s["supports"]) +
                                           f" · confidence {s.get('confidence','medium')}")
                            if s.get("key_facts"):
                                st.markdown("<small><b>Key facts:</b> " +
                                            " • ".join(s["key_facts"][:3]) + "</small>",
                                            unsafe_allow_html=True)
                            if s["preview"]:
                                st.caption(s["preview"][:300] + ("…" if len(s["preview"]) >= 300 else ""))
                    else:
                        st.caption("No sources wired to this section. Add some in the Sources tab, "
                                   "or leave a source's 'Sections' field empty to feed all sections.")
                    if prev["excluded"]:
                        st.caption("Wired but not selected this time (lower relevance): "
                                   + ", ".join(prev["excluded"][:6]))
                    if prev["cautions"]:
                        st.markdown("**⚠️ Claims with no linked evidence (won't be stated as fact):**")
                        for c in prev["cautions"][:8]:
                            st.markdown(f"- {c}")

            adviser_cols = st.columns([1, 1])
            with adviser_cols[0]:
                if st.button("🧠 Section adviser before drafting/revising", key="dr_adviser",
                             help="Uses the template, current draft and evidence to say what this section must prove"):
                    with st.spinner("Analysing section logic and evidence…"):
                        turn = atlas.section_advisor(ref)
                    st.info(turn.reply)
            with adviser_cols[1]:
                st.caption("Use this before Fresh draft or Quick revise when the section feels thin or generic.")

            b = st.columns(5)
            with b[0]:
                if st.button("💾 Save edit", key="dr_save",
                             help="Save your manual edits as a new version"):
                    atlas.save_section_edit(ref, edited); st.rerun()
            with b[1]:
                if st.button("🔄 Fresh draft", key="dr_draft",
                             help="Regenerate from brief & sources — ignores any review"):
                    with st.spinner("Drafting…"):
                        r = _acts.execute(atlas._ctx(), "draft_section", {"section": ref})
                    st.success(r.summary) if r.ok else st.error(r.summary)
                    st.rerun()
            with b[2]:
                if st.button("🔴 Red-team review", key="dr_review",
                             help="Runs a complete fresh review at the level selected below"):
                    level = st.session_state.get("rv_level", "standard")
                    # A fresh review replaces the Review (decisions reset on the model);
                    # drop any stale per-category note boxes and overall instruction too.
                    for k in list(st.session_state.keys()):
                        if k.startswith(f"rv_note_{ref}_") or k == f"rv_overall_{ref}":
                            del st.session_state[k]
                    lbl = REVIEW_LEVELS[level].split("—")[0].strip()
                    with st.spinner(f"Running {lbl} review — always a complete fresh analysis…"):
                        r = _acts.execute(atlas._ctx(), "review_section",
                                          {"section": ref, "level": level})
                    st.success("Review ready — see the panel below.") if r.ok else st.error(r.summary)
                    st.rerun()
            with b[3]:
                if st.button("✏ Quick revise", key="dr_revise",
                             help="Your own direct instruction — nothing to do with the review"):
                    instr = st.session_state.get("dr_instr", "").strip()
                    if not instr:
                        st.warning("Add your direct instruction in the box below first.")
                    else:
                        with st.spinner("Revising…"):
                            r = _acts.execute(atlas._ctx(), "revise_section",
                                              {"section": ref, "instructions": instr})
                        st.success(r.summary) if r.ok else st.error(r.summary)
                        st.rerun()
            with b[4]:
                if st.button("✅ Approve", key="dr_appr",
                             help="Mark final — approved sections go into the assembled export"):
                    _acts.execute(atlas._ctx(), "approve_section", {"section": ref})
                    st.rerun()

            # Intensity selector placed directly below the review button (b[2])
            ic = st.columns([1, 3, 1])
            with ic[1]:
                st.selectbox(
                    "🔴 Review intensity (changing level always runs a complete fresh review)",
                    options=list(REVIEW_LEVELS.keys()),
                    format_func=lambda k: REVIEW_LEVELS[k],
                    key="rv_level",
                    help="Standard for routine checks · Supportive early on · "
                         "Harsh before you think it's done · Expert for technical depth · "
                         "Panel chair for strategic fit")

            st.caption(
                "🔄 Fresh draft = regenerate from brief · ✏ Quick revise = your own instruction · "
                "🔴 Red-team review → accept/reject each point below → Apply accepted → auto-reruns. "
                "**Whole-document review:** Dashboard → 🔴 Red-team whole proposal.")
            qc1, qc2 = st.columns(2)
            with qc1:
                if st.button("🎯 Calibrate quality before approving", key="dr_cal",
                             help="Honest rating: funded level / nearly there / needs work / not yet"):
                    with st.spinner("Calibrating…"):
                        turn = atlas.calibrate_quality(ref)
                    st.info(turn.reply)
            with qc2:
                if st.button("🔗 Extract claims from this draft", key="dr_claim_extract",
                             help="Pull out factual/technical claims so each can be linked to evidence"):
                    with st.spinner("Extracting claims for evidence linking…"):
                        turn = atlas.extract_claims_from_section(ref)
                    st.info(turn.reply)
                    st.rerun()
            if not v["latest"]:
                if st.button("🔍 Get specific facts for this section first", key="dr_spec",
                             help="Section-specific questions to gather the verifiable facts "
                             "an EPSRC reviewer needs — before you draft"):
                    with st.spinner("Generating specificity check…"):
                        turn = atlas.specificity_elicitation(ref)
                    st.info(turn.reply)
            else:
                with st.expander("🔍 Re-run specificity check (what's still missing?)"):
                    if st.button("Check what specific facts are still needed", key="dr_spec2"):
                        with st.spinner("Checking…"):
                            turn = atlas.specificity_elicitation(ref)
                        st.info(turn.reply)
            st.text_input(
                "Quick revise instruction (your own direct words — not linked to any review)",
                key="dr_instr",
                placeholder="e.g. 'cut to 1200 words and sharpen national importance'")
            # --- structured review panel (deferred per-point accept/reject) ---
            if v["review"]:
                rev = atlas.review_view(ref)
                if not rev:
                    st.caption("A review is present but could not be parsed — re-run the review.")
                else:
                    cats = rev["categories"]
                    tc, dc = rev["tier_counts"], rev["decision_counts"]
                    must_n, worth_n, keep_n = tc.get("weak", 0), tc.get("medium", 0), tc.get("strong", 0)
                    overall = rev.get("overall_verdict", "")
                    summary = rev.get("overall_summary", "")
                    stop_signal = rev.get("stop_signal", "")
                    recommendation = rev.get("recommendation", "")
                    TIER_BADGE = {
                        "weak":   ("\U0001F534 Weak \u2014 must address", "#FEE2E2", "#B91C1C"),
                        "medium": ("\U0001F7E1 Medium \u2014 improve",    "#FEF3C7", "#92400E"),
                        "strong": ("\U0001F7E2 Strong \u2014 keep",       "#DCFCE7", "#14532D"),
                    }

                    with st.expander("\U0001F4CB Red-team review \u2014 accept / reject each point", expanded=True):
                        worth_s = "s" if worth_n != 1 else ""
                        must_s = "s" if must_n != 1 else ""
                        if stop_signal == "ready_to_approve" or (must_n == 0 and worth_n == 0):
                            st.success("\u2705 **This section looks ready to approve.** No critical "
                                       "issues \u2014 approve it and move on.")
                        elif stop_signal == "fix_critical_then_stop" or must_n == 0:
                            st.warning(f"\u26A0\uFE0F **{worth_n} improvement{worth_s} worth making.** "
                                       "No critical issues. \U0001F7E2 sections are strong \u2014 do not over-revise.")
                        else:
                            st.error(f"\U0001F534 **Fix {must_n} critical issue{must_s} first.** "
                                     "Accept the \U0001F534 points and apply, then re-assess.")
                            if st.button("\u26A1 Accept all \U0001F534 weak & apply now",
                                         key=f"rv_fixall_{ref}", type="primary",
                                         help="Accepts every weak point, revises against them, then re-runs the review"):
                                atlas.set_review_decisions_bulk(ref, "accepted", tier="weak")
                                with st.spinner("Revising against critical points\u2026"):
                                    rr = atlas.revise_from_review(ref)
                                if rr.result and rr.result.ok:
                                    lvl = st.session_state.get("rv_level", "standard")
                                    with st.spinner("Re-running review\u2026"):
                                        from atlas import actions as _ra
                                        _ra.execute(atlas._ctx(), "review_section", {"section": ref, "level": lvl})
                                    st.success("Critical points applied and review re-run.")
                                else:
                                    st.warning(rr.reply)
                                st.rerun()

                        if recommendation:
                            st.caption(f"ATLAS recommendation: {recommendation}")
                        if overall:
                            clr = {"FUNDED LEVEL": "#2E6B3E", "NEARLY THERE": "#9A6B00",
                                   "NEEDS WORK": "#B91C1C", "NOT YET": "#7C1D1D"}.get(overall, "#555")
                            st.markdown(
                                f'<span style="font-weight:700;color:{clr}">Overall: {overall} | '
                                f'\U0001F534 {must_n} weak \u00B7 \U0001F7E1 {worth_n} medium \u00B7 '
                                f'\U0001F7E2 {keep_n} strong</span>', unsafe_allow_html=True)
                        if summary:
                            st.caption(summary)
                        st.caption(f"Decisions so far: \u2705 {dc['accepted']} accepted \u00B7 "
                                   f"\u2715 {dc['rejected']} rejected \u00B7 \u2022 {dc['pending']} undecided. "
                                   "Decisions are saved \u2014 triage now, apply when ready.")

                        bc = st.columns(4)
                        with bc[0]:
                            if st.button("Accept all \U0001F534", key=f"rv_acc_weak_{ref}", width="stretch"):
                                atlas.set_review_decisions_bulk(ref, "accepted", tier="weak"); st.rerun()
                        with bc[1]:
                            if st.button("Accept all \U0001F7E1", key=f"rv_acc_med_{ref}", width="stretch"):
                                atlas.set_review_decisions_bulk(ref, "accepted", tier="medium"); st.rerun()
                        with bc[2]:
                            if st.button("Reject all", key=f"rv_rej_all_{ref}", width="stretch"):
                                atlas.set_review_decisions_bulk(ref, "rejected"); st.rerun()
                        with bc[3]:
                            if st.button("Reset all", key=f"rv_reset_{ref}", width="stretch"):
                                atlas.set_review_decisions_bulk(ref, "pending"); st.rerun()
                        st.divider()

                        # Copy ALL comments (strong+medium+weak) as one plain-text block.
                        _all_comments = _format_review_comments(cats)
                        if _all_comments:
                            if st.button("📋 Copy all comments", key=f"rev_copyall_{ref}",
                                         help="Copy every comment across all three groups as plain text"):
                                st.session_state[f"_rev_copyall_show_{ref}"] = True
                                try:
                                    import pyperclip
                                    pyperclip.copy(_all_comments)
                                    st.session_state[f"_rev_copyall_done_{ref}"] = True
                                except Exception:
                                    st.session_state[f"_rev_copyall_done_{ref}"] = False
                                st.rerun()
                            if st.session_state.get(f"_rev_copyall_show_{ref}"):
                                if st.session_state.get(f"_rev_copyall_done_{ref}"):
                                    st.success("Copied all comments to the clipboard.")
                                else:
                                    st.caption("Use the copy icon at the top-right of the box below "
                                               "(or select-all and copy):")
                                st.code(_all_comments, language=None)

                        for ci, cat in enumerate(cats):
                            badge, bg, fg = TIER_BADGE.get(cat["tier"], TIER_BADGE["medium"])
                            st.markdown(
                                f'<div style="background:{bg};color:{fg};font-weight:700;'
                                f'padding:4px 10px;border-radius:8px;margin:.7rem 0 .3rem;'
                                f'font-size:.95rem">{badge} \u2014 {cat["name"]}</div>',
                                unsafe_allow_html=True)
                            for pt in cat["points"]:
                                dec = pt["decision"]
                                pcols = st.columns([0.9, 6.6, 1.25, 1.25])
                                with pcols[0]:
                                    icon = {"accepted": "\u2705", "rejected": "\u2715", "pending": "\u2022"}[dec]
                                    st.markdown(
                                        f'<span style="font-family:monospace;font-size:11px;'
                                        f'color:#888">{pt["ref"]}</span> {icon}', unsafe_allow_html=True)
                                with pcols[1]:
                                    if dec == "rejected":
                                        st.markdown(f"~~{pt['text']}~~")
                                    else:
                                        st.write(pt["text"])
                                with pcols[2]:
                                    if dec == "accepted":
                                        if st.button("Undo", key=f"rv_ua_{ref}_{pt['key']}", width="stretch"):
                                            atlas.set_review_decision(ref, pt["key"], "pending"); st.rerun()
                                    else:
                                        if st.button("Accept", key=f"rv_a_{ref}_{pt['key']}", width="stretch"):
                                            atlas.set_review_decision(ref, pt["key"], "accepted"); st.rerun()
                                with pcols[3]:
                                    if dec == "rejected":
                                        if st.button("Undo", key=f"rv_ur_{ref}_{pt['key']}", width="stretch"):
                                            atlas.set_review_decision(ref, pt["key"], "pending"); st.rerun()
                                    else:
                                        if st.button("Reject", key=f"rv_r_{ref}_{pt['key']}", width="stretch"):
                                            atlas.set_review_decision(ref, pt["key"], "rejected"); st.rerun()
                            note_ph = ("\U0001F7E2 Strong \u2014 leave blank to keep as is"
                                       if cat["tier"] == "strong"
                                       else f"Optional instruction for '{cat['name']}' (blank = use accepted points as written)")
                            st.text_input(note_ph, key=f"rv_note_{ref}_{ci}",
                                          label_visibility="collapsed", placeholder=note_ph)
                            st.divider()

                        # One instruction box that applies to ALL categories at once \u2014
                        # the red-team equivalent of the Quick-revise box.
                        st.text_area(
                            "Or one instruction for the whole revision (applies to all categories)",
                            key=f"rv_overall_{ref}", height=70,
                            placeholder="e.g. 'cut to 1200 words, sharpen national importance, and "
                                        "address every weak point in one pass'")
                        if st.button("\u270F Apply accepted points \u2192 revise & re-review",
                                     key=f"rv_apply_{ref}", type="primary", width="stretch"):
                            notes = {str(ci): st.session_state.get(f"rv_note_{ref}_{ci}", "").strip()
                                     for ci in range(len(cats))}
                            notes = {k: val for k, val in notes.items() if val}
                            overall = st.session_state.get(f"rv_overall_{ref}", "").strip()
                            with st.spinner("Revising\u2026"):
                                rr = atlas.revise_from_review(ref, notes=notes or None, overall=overall)
                            if rr.result and rr.result.ok:
                                for ci in range(len(cats)):
                                    st.session_state.pop(f"rv_note_{ref}_{ci}", None)
                                st.session_state.pop(f"rv_overall_{ref}", None)
                                lvl = st.session_state.get("rv_level", "standard")
                                with st.spinner("Running a fresh review of the revised draft\u2026"):
                                    from atlas import actions as _ra2
                                    _ra2.execute(atlas._ctx(), "review_section", {"section": ref, "level": lvl})
                                st.success("Revised against your accepted points \u2713 \u2014 fresh review ready below.")
                            else:
                                st.warning(rr.reply)
                            st.rerun()

            if len(v["versions"]) > 1:
                st.markdown('<div class="atlas-label">Versions</div>', unsafe_allow_html=True)
                latest_v = v["versions"][-1]["version"]
                for ver in reversed(v["versions"]):
                    vc = st.columns([4, 1])
                    with vc[0]:
                        st.caption(f"v{ver['version']} · {ver['created_at'][11:19]} · {ver['by']}")
                    with vc[1]:
                        if ver["version"] != latest_v and st.button(
                                "Restore", key=f"dr_rest_{ref}_{ver['version']}"):
                            atlas.restore_section_version(ref, ver["version"]); st.rerun()


def render_claims(atlas, st, pd, io):
    st.markdown("#### Claims → evidence matrix")
    p = atlas.ws.get_active()
    if not p:
        st.info("Open or create a project first.")
    else:
        st.caption("Use this to stop the proposal making unsupported statements. Extract claims from drafts, then link each claim to one or more sources.")
        refs = atlas.section_refs()
        if refs:
            labels = [r["label"] for r in refs]; ids = [r["id"] for r in refs]
            c1, c2 = st.columns([3, 1])
            with c1:
                cpick = st.selectbox("Drafted section to scan for claims", labels, key="claim_pick")
                cref = ids[labels.index(cpick)]
            with c2:
                st.write("")
                if st.button("Extract claims", key="claim_extract_btn", width='stretch'):
                    with st.spinner("Extracting major claims from the draft…"):
                        turn = atlas.extract_claims_from_section(cref)
                    st.info(turn.reply)
                    st.rerun()

        matrix = atlas.evidence_claim_matrix()
        summary = matrix.get("summary", {})
        k1, k2, k3 = st.columns(3)
        k1.metric("Claims", summary.get("total", 0))
        k2.metric("Supported", summary.get("supported", 0))
        k3.metric("Unsupported", summary.get("unsupported", 0))

        # ── Top actions: delete-all / delete-selected / auto-link (two-click) ──
        n_claims = summary.get("total", 0)
        n_unsupported = summary.get("unsupported", 0)
        claim_ids = [r["claim_id"] for r in matrix.get("claims", [])]
        selected_ids = [cid for cid in claim_ids if st.session_state.get(f"claim_sel_{cid}")]
        n_selected = len(selected_ids)

        def _reset_claim_selection():
            for cid in claim_ids:
                st.session_state.pop(f"claim_sel_{cid}", None)

        b1, b2, b3, _bsp = st.columns([1.25, 1.45, 1.55, 0.75])
        with b1:
            if not st.session_state.get("claims_delete_armed"):
                if st.button("🗑 Delete all claims", key="claims_delete_btn",
                             disabled=(n_claims == 0), width="stretch",
                             help="Clears the whole claims matrix (a backup is saved first)"):
                    st.session_state["claims_delete_armed"] = True
                    st.session_state.pop("claims_delsel_armed", None)
                    st.session_state.pop("claims_autolink_armed", None)
                    st.rerun()
            else:
                if st.button("⚠️ Confirm delete all", key="claims_delete_confirm",
                             type="primary", width="stretch"):
                    turn = atlas.clear_all_claims()
                    _reset_claim_selection()
                    st.session_state.pop("claims_delete_armed", None)
                    st.success(turn.reply)
                    st.rerun()
        with b2:
            if not st.session_state.get("claims_delsel_armed"):
                if st.button(f"🗑 Delete selected ({n_selected})", key="claims_delsel_btn",
                             disabled=(n_selected == 0), width="stretch",
                             help="Delete only the ticked claims (a backup is saved first)"):
                    st.session_state["claims_delsel_armed"] = True
                    st.session_state.pop("claims_delete_armed", None)
                    st.session_state.pop("claims_autolink_armed", None)
                    st.rerun()
            else:
                if st.button(f"⚠️ Confirm delete selected ({n_selected})",
                             key="claims_delsel_confirm", type="primary", width="stretch",
                             disabled=(n_selected == 0)):
                    turn = atlas.delete_claims(selected_ids)
                    _reset_claim_selection()
                    st.session_state.pop("claims_delsel_armed", None)
                    st.success(turn.reply)
                    st.rerun()
        with b3:
            if not st.session_state.get("claims_autolink_armed"):
                if st.button("🔗 Link all claims to sources", key="claims_autolink_btn",
                             disabled=(n_unsupported == 0), width="stretch",
                             help="Best-effort: auto-link each unsupported claim to its "
                                  "best-matching source above the confidence threshold"):
                    st.session_state["claims_autolink_armed"] = True
                    st.session_state.pop("claims_delete_armed", None)
                    st.session_state.pop("claims_delsel_armed", None)
                    st.rerun()
            else:
                if st.button("⚠️ Confirm auto-link", key="claims_autolink_confirm",
                             type="primary", width="stretch"):
                    with st.spinner("Matching unsupported claims to sources…"):
                        turn = atlas.auto_link_claims()
                    st.session_state.pop("claims_autolink_armed", None)
                    st.session_state["claims_autolink_msg"] = turn.reply.split("\n")[0]
                    st.session_state["claims_autolink_unlinked"] = (
                        turn.result.data.get("unlinked", []) if turn.result else [])
                    st.rerun()
        # Confirm captions / cancel for whichever action is armed
        if st.session_state.get("claims_delete_armed"):
            if st.button("Cancel", key="claims_delete_cancel"):
                st.session_state.pop("claims_delete_armed", None); st.rerun()
            st.caption("This removes **all** claims. A project backup is saved first; "
                       "sources and sections are untouched.")
        if st.session_state.get("claims_delsel_armed"):
            if st.button("Cancel", key="claims_delsel_cancel"):
                st.session_state.pop("claims_delsel_armed", None); st.rerun()
            st.caption(f"This deletes the **{n_selected}** ticked claim(s) only; the rest are "
                       "kept. A project backup is saved first.")
        if st.session_state.get("claims_autolink_armed"):
            thr = getattr(atlas.settings, "claim_autolink_threshold", 6)
            if st.button("Cancel", key="claims_autolink_cancel"):
                st.session_state.pop("claims_autolink_armed", None); st.rerun()
            st.caption(f"Best-effort: links each unsupported claim to its best-matching "
                       f"source when the match score is ≥ **{thr}** (set in Settings → Models & "
                       "control). A backup is saved first; low-confidence claims are left for review.")
        # Results summary after an auto-link run (persists until dismissed)
        if st.session_state.get("claims_autolink_msg"):
            st.success(st.session_state["claims_autolink_msg"])
            unl = st.session_state.get("claims_autolink_unlinked", [])
            if unl:
                with st.expander(f"⚠️ {len(unl)} claim(s) still need manual review", expanded=True):
                    for t in unl:
                        st.markdown(f"- {t}")
            if st.button("Dismiss", key="claims_autolink_dismiss"):
                st.session_state.pop("claims_autolink_msg", None)
                st.session_state.pop("claims_autolink_unlinked", None)
                st.rerun()

        rows = matrix.get("claims", [])
        if not rows:
            st.info("No claims recorded yet. Draft a section, then click **Extract claims**.")
        else:
            # Selectable matrix: tick rows, then use "Delete selected" above.
            hc1, hc2, hc3 = st.columns([0.7, 0.7, 8.6])
            with hc1:
                if st.button("☑ All", key="claims_sel_all", help="Select all claims"):
                    for cid in claim_ids:
                        st.session_state[f"claim_sel_{cid}"] = True
                    st.rerun()
            with hc2:
                if st.button("☐ None", key="claims_sel_none", help="Deselect all claims"):
                    for cid in claim_ids:
                        st.session_state[f"claim_sel_{cid}"] = False
                    st.rerun()
            with hc3:
                st.caption("Tick claims to delete just those, or use **Delete all** above.")
            for r in rows:
                cid = r["claim_id"]
                rc = st.columns([0.55, 0.5, 2.1, 7.85])
                with rc[0]:
                    st.checkbox(f"select claim {cid}", key=f"claim_sel_{cid}",
                                label_visibility="collapsed")
                with rc[1]:
                    st.markdown("✅" if r["evidence_count"] else "⚠️",
                                help="linked" if r["evidence_count"] else "unsupported")
                with rc[2]:
                    st.caption((r["section"] or "—")[:26])
                with rc[3]:
                    st.write(r["claim"][:160])

            st.markdown('<div class="atlas-label">Details & evidence linking</div>',
                        unsafe_allow_html=True)
            for r in rows:
                title = ("✅" if r["evidence_count"] else "⚠️") + f" {r['section']} — {r['claim'][:90]}"
                with st.expander(title, expanded=(r["evidence_count"] == 0)):
                    st.markdown("**Claim**")
                    st.write(r["claim"])
                    if r.get("note"):
                        st.caption("Note: " + r["note"])
                    if r["evidence"]:
                        st.markdown("**Linked evidence**")
                        for e in r["evidence"]:
                            st.markdown(f"- **{e['title']}** · {e['role']} · {e['strength']}" +
                                        (f" · supports: {', '.join(e['supports'])}" if e.get('supports') else ""))
                    else:
                        st.warning("No linked evidence yet. Link a source before relying on this as a factual claim.")

                    suggestions = r.get("suggestions", [])
                    if suggestions:
                        st.markdown("**Suggested evidence sources**")
                        opts = [f"{s['title']} — score {s['score']} · {s['role']} · {s['strength']}" for s in suggestions]
                        sel = st.selectbox("Choose source to link", opts, key=f"cl_sel_{r['claim_id']}")
                        src_id = suggestions[opts.index(sel)]["source_id"]
                        if suggestions[opts.index(sel)].get("snippet"):
                            st.caption("Why this may help: " + str(suggestions[opts.index(sel)]["snippet"])[:280])
                        if st.button("Link selected source", key=f"cl_link_{r['claim_id']}"):
                            turn = atlas.link_claim_to_source(r["claim_id"], src_id)
                            st.success(turn.reply)
                            st.rerun()
                    elif not p.sources:
                        st.caption("No sources in the project yet. Add sources in the Sources tab.")
                    else:
                        st.caption("No strong automatic suggestion found. Add a better source, or link manually by command: `/link_claim claim_id source_id`.")

        with st.expander("➕ Add a claim manually", expanded=False):
            mclaim = st.text_area("Claim text", key="manual_claim_text", height=90)
            minfo = st.selectbox("Related project information key", [""] + list(INFO_KEYS.keys()), key="manual_claim_key")
            if st.button("Add claim", key="manual_claim_btn"):
                if not mclaim.strip():
                    st.warning("Write the claim first.")
                else:
                    from atlas import actions as _acts_claim
                    res = _acts_claim.execute(atlas._ctx(), "add_claim", {
                        "text": mclaim.strip(), "info_key": minfo or None})
                    st.success(res.summary) if res.ok else st.error(res.summary)
                    st.rerun()
