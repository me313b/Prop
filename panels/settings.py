"""Settings workspace — models/control configuration and guide."""
from __future__ import annotations

import streamlit as st

from panels._shared import _idx


# ── helpers used only by render_models ───────────────────────────────────────

def _set_key_anywhere(name, value):
    """Store an API key in the OS keychain, falling back to a session env var
    when no keychain is available (headless servers, some cloud hosts)."""
    from atlas import config as _cfg
    value = (value or "").strip()
    if not value:
        return False, "nothing entered"
    try:
        _cfg.set_secret(name, value)
        return True, "saved to your OS keychain"
    except Exception:
        import os as _os
        env_var = _cfg._SECRETS.get(name, (name.upper() + "_API_KEY",) * 2)[1]
        _os.environ[env_var] = value
        return True, "stored for this session (keychain unavailable on this machine)"


def _looks_like_api_key(text):
    t = (text or "").strip()
    return t.startswith(("sk-", "sk-ant", "sk-proj")) or len(t) > 60


# ── panel functions ───────────────────────────────────────────────────────────

def render_models(atlas, st, pd, io):
    from atlas import config as _cfg
    st.markdown("#### Models & control")
    ov = atlas.llm_overview()
    st.caption("Available: " + (", ".join(ov["available"]) or "none — add a key below"))

    # ── API keys — all providers in one place ────────────────────────────────
    with st.expander("🔑 API keys — add or update", expanded=not ov["available"]):
        st.caption(
            "Paste your key(s) here. Keys are stored in your OS keychain (or kept for "
            "this session if the keychain is unavailable). Never written to a file. "
            "The model-id boxes further down are for model *names* like `gpt-4.1` — not keys."
        )

        # Row 1: LLM providers
        kc1, kc2 = st.columns(2)
        with kc1:
            st.markdown(f"**OpenAI** — {_cfg.secret_status('openai')}")
            st.caption("Powers drafting, review and chat · openai.com")
            oai_key = st.text_input("OpenAI API key", value="", type="password",
                                    placeholder="sk-…", key="key_openai",
                                    label_visibility="collapsed")
            if st.button("Save OpenAI key", key="save_openai_key"):
                ok, msg = _set_key_anywhere("openai", oai_key)
                (st.success if ok else st.warning)(msg)
                if ok:
                    atlas.router._cache.pop("openai", None)
                    atlas.router._cache.pop("openai:controller", None)
                    st.rerun()
        with kc2:
            st.markdown(f"**Anthropic (Claude)** — {_cfg.secret_status('anthropic')}")
            st.caption("Powers drafting, review, chat and native web search · anthropic.com")
            ant_key = st.text_input("Anthropic API key", value="", type="password",
                                    placeholder="sk-ant-…", key="key_anthropic",
                                    label_visibility="collapsed")
            if st.button("Save Anthropic key", key="save_anthropic_key"):
                ok, msg = _set_key_anywhere("anthropic", ant_key)
                (st.success if ok else st.warning)(msg)
                if ok:
                    atlas.router._cache.pop("anthropic", None)
                    atlas.router._cache.pop("anthropic:controller", None)
                    st.rerun()

        st.divider()

        # Row 2: Web search providers
        st.caption("**Web search** — used by Evidence → 🌐 Web research (Claude native search uses the Anthropic key above)")
        wk1, wk2 = st.columns(2)
        with wk1:
            st.markdown(f"**Tavily** — {_cfg.secret_status('tavily')}")
            st.caption("Deep multi-step research · tavily.com")
            tav_key = st.text_input("Tavily API key", value="", type="password",
                                    placeholder="tvly-…", key="key_tavily",
                                    label_visibility="collapsed")
            if st.button("Save Tavily key", key="save_tavily_key"):
                ok, msg = _set_key_anywhere("tavily", tav_key)
                (st.success if ok else st.warning)(msg)
                if ok:
                    st.rerun()
        with wk2:
            st.markdown(f"**Brave Search** — {_cfg.secret_status('brave')}")
            st.caption("Broad fallback search · brave.com/search/api")
            brave_key = st.text_input("Brave Search API key", value="", type="password",
                                      placeholder="BSA…", key="key_brave",
                                      label_visibility="collapsed")
            if st.button("Save Brave key", key="save_brave_key"):
                ok, msg = _set_key_anywhere("brave", brave_key)
                (st.success if ok else st.warning)(msg)
                if ok:
                    st.rerun()

        st.caption("After saving, use **Test connection** below to confirm LLM providers work.")

    # One-click health check — verifies keys, model ids and extended thinking work.
    if st.button("🩺 Test connection", key="m_conn_test",
                 help="Send a tiny ping to each provider and report what works."):
        if not ov["available"]:
            st.warning("No providers configured yet — add a key in the section above.")
        else:
            with st.spinner("Pinging providers…"):
                results = atlas.connection_test()
            for r in results:
                if r.get("ok"):
                    extra = ""
                    if r["provider"] == "anthropic":
                        extra = (f" · extended thinking: {'on' if r.get('thinking') else 'unavailable'}"
                                 f" · prompt caching: {'on' if r.get('caching') else 'unavailable'}")
                    st.success(f"**{r['provider']}** ({r['model']}) responded ✓{extra}")
                else:
                    st.error(f"**{r['provider']}** ({r['model']}) failed: {r['detail']}")
    st.divider()

    opts = ["openai", "anthropic"]
    m1, m2, m3 = st.columns(3)
    with m1:
        controller = st.selectbox("Controller", opts, index=_idx(opts, ov["controller"]), key="m_ctrl")
    with m2:
        lead = st.selectbox("Lead writer", opts, index=_idx(opts, ov["lead"]), key="m_lead")
    with m3:
        reviewer = st.selectbox("Reviewer", opts, index=_idx(opts, ov["reviewer"]), key="m_rev")
    mm1, mm2 = st.columns(2)
    with mm1:
        oai = st.text_input("OpenAI model id", ov["openai_model"], key="m_oai",
                            placeholder="e.g. gpt-4.1",
                            help="The model NAME, not your API key. Keys go in the 🔑 section above.")
    with mm2:
        ant = st.text_input("Anthropic model id", ov["anthropic_model"], key="m_ant",
                            placeholder="e.g. claude-opus-4-8",
                            help="The model NAME, not your API key. Keys go in the 🔑 section above.")
    dmode = st.radio("Drafting mode", ["lead_reviewer", "single"],
                     index=0 if ov["draft_mode"] == "lead_reviewer" else 1, horizontal=True, key="m_dm")
    MODES = {"auto": "Auto — safe runs, risky confirms", "confirm": "Confirm — ask before each change",
             "advisory": "Advisory — read & advise only"}
    cmode = st.radio("Control mode — what ATLAS may change from chat", list(MODES),
                     index=_idx(list(MODES), ov.get("control_mode", "auto")),
                     format_func=lambda k: MODES[k], key="m_cm",
                     help="Your own buttons & /commands always work.")
    thr = st.number_input("Auto-link confidence threshold", min_value=1, max_value=40,
                          value=int(getattr(atlas.settings, "claim_autolink_threshold", 6)),
                          step=1, key="m_thr",
                          help="Used by Write → Claims → 'Link all claims to sources'. Higher = "
                               "stricter (fewer auto-links, fewer wrong matches). Default 6.")
    SENS = {"strict": "Strict — 4–6 claims (citation-worthy only)",
            "balanced": "Balanced — 8–12 claims",
            "broad": "Broad — 12–20 claims (anything that could need a citation)"}
    sens = st.selectbox("Claim extraction sensitivity", list(SENS),
                        index=_idx(list(SENS), getattr(atlas.settings, "claim_extraction_sensitivity", "strict")),
                        format_func=lambda k: SENS[k], key="m_sens",
                        help="How aggressively 'Extract claims' pulls claims from a section. "
                             "Strict only keeps statements an EPSRC reviewer would expect a "
                             "citation for (excludes methodology, design choices, objectives, hypotheses).")
    if st.button("Apply settings", key="m_apply"):
        if _looks_like_api_key(oai) or _looks_like_api_key(ant):
            st.error("That looks like an API **key** in a model-id box. Model ids are short "
                     "names like `gpt-4.1` or `claude-opus-4-8`. Put your key in the 🔑 "
                     "section at the top instead — settings were not changed.")
        else:
            atlas.update_llm_settings(controller_provider=controller, lead_provider=lead,
                                      reviewer_provider=reviewer, openai_model=oai, anthropic_model=ant,
                                      draft_mode=dmode, control_mode=cmode,
                                      claim_autolink_threshold=int(thr),
                                      claim_extraction_sensitivity=sens)
            st.success("Updated (persists across restarts)."); st.rerun()

    st.markdown('<div class="atlas-label">Usage this session</div>', unsafe_allow_html=True)
    st.caption(f"≈ {ov['session_in']:,} in + {ov['session_out']:,} out tokens across "
               f"{len(atlas.router.calls)} call(s). Estimates — see your provider dashboard for billing.")
    if ov["calls"]:
        st.dataframe(pd.DataFrame(ov["calls"])[["ts", "role", "provider", "model", "in_tok", "out_tok"]],
                     width="stretch", hide_index=True)
    else:
        st.caption("No model calls yet this session.")

    st.divider()
    st.markdown('<div class="atlas-label">User profile (used in all projects)</div>',
                unsafe_allow_html=True)
    st.caption("ATLAS uses this to personalise responses — you don't need to re-introduce "
               "yourself each project. Store here what's stable: your domain, institution, "
               "team, and track-record highlights.")
    prof = atlas.load_user_profile()
    with st.form("prof_form"):
        up1, up2 = st.columns(2)
        with up1:
            p_name = st.text_input("Your name", prof.get("name", ""), key="up_name")
            p_inst = st.text_input("Institution", prof.get("institution", ""), key="up_inst")
            p_domain = st.text_input("Research domain / area", prof.get("domain", ""),
                                     key="up_domain")
        with up2:
            p_role = st.text_input("Role / career stage", prof.get("role", ""), key="up_role")
            p_team = st.text_input("Team members (names & roles)", prof.get("team", ""),
                                   key="up_team")
        p_tr = st.text_area("Key track-record highlights (for capability section)",
                            prof.get("track_record", ""), key="up_tr", height=90)
        if st.form_submit_button("Save profile"):
            atlas.save_user_profile({"name": p_name, "institution": p_inst,
                                     "domain": p_domain, "role": p_role,
                                     "team": p_team, "track_record": p_tr})
            st.success("Profile saved — will be used in all future ATLAS responses.")


def render_guide(atlas, st, pd, io):
    st.markdown("#### ATLAS quick guide")
    st.info("Recommended workflow: create project → ingest sources → profile evidence → fill brief → draft → extract/link claims → red-team review → revise → approve → final readiness → export.")

    with st.expander("1. How to use ATLAS", expanded=True):
        st.markdown("""
    - **Dashboard** shows project progress, next actions, final readiness and exports.
    - **Sources** stores uploaded or folder-ingested documents and turns them into proposal evidence.
    - **Drafts** writes and revises template sections. Keep long review outputs inside expanders.
    - **Claims** links important claims to evidence so the proposal does not rely on unsupported statements.
    - **Chat** is project-aware: ask it to review weaknesses, find missing evidence or rewrite in your style. It can also accept images/files and voice notes in supported Streamlit versions.
    """)

    with st.expander("2. Source ingestion and extraction"):
        st.markdown("""
    Supported file types: PDF, DOCX, PPTX, XLSX, CSV/TSV, TXT/MD and common images.
    PDF text uses `pypdf`; PDF embedded images need `PyMuPDF`; PPTX extraction needs `python-pptx`.
    Use the Sources tab to scan a folder such as `~/Downloads`. ATLAS first shows a selectable file list; tick only the files you want, then import the selected files. Duplicates are marked and skipped using path and SHA256.
    """)

    with st.expander("3. Multimodal chat: images and files"):
        st.markdown("""
    - **Images/files** are saved into the active project as sources and evidence.
    - **Images** are analysed by a vision-capable OpenAI/Claude model when available; otherwise they are stored and you can add a short note.
    - Attach files directly in the chat input box.
    """)

    with st.expander("4. Final readiness gate"):
        st.markdown("""
    Before relying on an export, run **Dashboard - Final readiness check**. It checks drafted/approved sections, placeholders, unsupported claims, reviewer Weak/Medium ratings, word limits and the Worktribe reminder.

    Verdicts mean:
    - **Ready**: no deterministic blockers or warnings found.
    - **Almost ready**: no blockers, but warnings need human judgement.
    - **Not ready**: blockers remain and export should not be treated as final.
    """)

    with st.expander("4. Backup and version safety"):
        st.markdown("""
    ATLAS keeps section draft versions and lets you restore an earlier section version in the Drafts tab.
    It also creates automatic JSON snapshots before major AI edits and approvals.
    Use the sidebar **Backup (.zip)** button for a full project backup including stored files.
    """)

    with st.expander("5. Costing and submission checks"):
        st.markdown("""
    Formal costing is deliberately excluded from ATLAS. Use **UCL Worktribe** for the official costing/budget workflow. ATLAS should only contain the proposal narrative, evidence, partners and non-cost resource/capability text.

    Always check the final call guidance manually before submission. Word limits, upload formats and funder requirements can change.
    """)
