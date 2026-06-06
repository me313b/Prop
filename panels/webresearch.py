"""Web research workspace — query box, provider selector, results, save-to-library."""
from __future__ import annotations

import streamlit as st

from atlas.templates_builtin import INFO_KEYS
from panels._shared import ROLES, UMODES, UMODE_LABELS, _idx


_PROVIDER_OPTIONS = {
    "auto":   "Auto (Claude → Tavily → Brave)",
    "claude": "Claude native search",
    "tavily": "Tavily advanced research",
    "brave":  "Brave broad search",
}

_DEPTH_OPTIONS = {
    "standard": "Standard (fast)",
    "advanced": "Advanced (deeper, more Tavily calls)",
}


def render_webresearch(atlas, st, pd, io):
    st.markdown("#### 🌐 Web research")
    st.caption(
        "Run a web search and review results here. Results are **never** automatically "
        "added to your evidence library or drafting context — click **Save as source** "
        "on any result you want to keep."
    )

    p_active = atlas.ws.get_active()
    if not p_active:
        st.info("Open or create a project before saving web results.")

    # A suggestion chosen on the previous run is applied here, BEFORE the query
    # widget is built (Streamlit ignores value= once a keyed widget exists, so the
    # only reliable way to fill it is to set its key beforehand).
    if "_wr_pending_query" in st.session_state:
        st.session_state["wr_query"] = st.session_state.pop("_wr_pending_query")

    # ── query controls ────────────────────────────────────────────────────────
    qc1, qc2, qc3 = st.columns([5, 2, 2])
    with qc1:
        query = st.text_input(
            "Search query",
            key="wr_query",
            placeholder="e.g. high-voltage machine insulation failure mechanisms",
            label_visibility="collapsed",
        )
    with qc2:
        provider = st.selectbox(
            "Provider",
            options=list(_PROVIDER_OPTIONS.keys()),
            format_func=lambda k: _PROVIDER_OPTIONS[k],
            key="wr_provider",
            label_visibility="collapsed",
        )
    with qc3:
        depth = st.selectbox(
            "Depth",
            options=list(_DEPTH_OPTIONS.keys()),
            format_func=lambda k: _DEPTH_OPTIONS[k],
            key="wr_depth",
            label_visibility="collapsed",
        )

    if st.button("🔍 Search", key="wr_search_btn", type="primary", width="content"):
        if not (query or "").strip():
            st.warning("Enter a query first.")
        else:
            with st.spinner(f"Searching ({_PROVIDER_OPTIONS[provider]})…"):
                turn = atlas.web_research(query.strip(), depth=depth, provider=provider)
            if turn.result and turn.result.ok:
                st.session_state["wr_results"] = turn.result.data
                st.session_state["wr_query_done"] = query.strip()
            else:
                st.session_state.pop("wr_results", None)
                st.warning(turn.reply)

    # ── suggestions from the project (themes + what's already in 📚 Sources) ───
    if p_active:
        with st.expander("💡 Suggest searches from my project (themes + your sources)"):
            st.caption(
                "Reads your project topic/objectives **and** what's already in 📚 Sources, "
                "then proposes web searches that fill gaps — industry reports, standards, "
                "datasets, policy and sector context (not academic papers; that's the "
                "🔎 Literature tab).")
            if st.button("Suggest searches", key="wr_suggest_btn"):
                with st.spinner("Reading your project and sources…"):
                    st.session_state["wr_suggestions"] = atlas.suggest_web_searches()
            sug = st.session_state.get("wr_suggestions")
            if sug:
                if sug.get("error"):
                    st.warning(sug["error"])
                if sug.get("note"):
                    st.caption(sug["note"])
                for j, item in enumerate(sug.get("queries", [])):
                    qcol, bcol = st.columns([6, 1])
                    with qcol:
                        st.markdown(f"**{item['q']}**")
                        if item.get("why"):
                            st.caption(item["why"][:180])
                    with bcol:
                        if st.button("🔍 Use", key=f"wr_use_{j}",
                                     help="Put this in the search box above"):
                            st.session_state["_wr_pending_query"] = item["q"]
                            st.rerun()
                if sug.get("gaps"):
                    st.caption("Gaps your sources don't yet cover: " + " · ".join(sug["gaps"][:6]))

    # ── results display ───────────────────────────────────────────────────────
    data = st.session_state.get("wr_results")
    if not data:
        st.caption("Results appear here after a search.")
        return

    sources = data.get("sources", [])
    provider_used = data.get("provider_used", "?")
    done_query = st.session_state.get("wr_query_done", "")

    if not sources:
        st.info("No results found.")
        return

    has_project = bool(atlas.ws.get_active())
    # URLs already in the library, so we can flag results that are already saved.
    from atlas.orchestrator import _norm_url as _nurl
    lib_urls = atlas.library_urls() if has_project else set()
    n_dupe = sum(1 for r in sources if _nurl(r.get("url", "")) in lib_urls)
    msg = f"{len(sources)} result(s) via **{provider_used}** for: _{done_query}_"
    if n_dupe:
        msg += f"  ·  {n_dupe} already in your library"
    st.success(msg)

    for i, r in enumerate(sources):
        title = r.get("title", "") or r.get("url", f"Result {i+1}")
        url = r.get("url", "")
        snippet = r.get("snippet", "")
        src_provider = r.get("provider", provider_used)
        already_saved = has_project and _nurl(url) in lib_urls

        label = f"{i+1}. {title[:90]}" + ("  ✓ in library" if already_saved else "")
        with st.expander(label, expanded=(i < 3)):
            if url:
                st.markdown(f"🔗 [{url}]({url})")
            if snippet:
                st.markdown(snippet[:600])
            st.caption(f"Source: {src_provider}")

            if has_project and already_saved:
                st.caption("✓ Already in your evidence library — no need to save again.")
            elif has_project:
                save_key = f"wr_save_{i}"
                role_key = f"wr_role_{i}"
                sec_key = f"wr_sec_{i}"

                sc1, sc2, sc3 = st.columns([2, 2, 1])
                with sc1:
                    role_sel = st.selectbox(
                        "Role",
                        options=list(ROLES.keys()),
                        format_func=lambda k: ROLES[k],
                        key=role_key,
                        label_visibility="collapsed",
                        index=_idx(list(ROLES.keys()), "general"),
                    )
                with sc2:
                    sections_sel = st.multiselect(
                        "Sections (empty = whole proposal)",
                        options=list(INFO_KEYS.keys()),
                        key=sec_key,
                        label_visibility="collapsed",
                    )
                with sc3:
                    if st.button("💾 Save as source", key=save_key, width="stretch"):
                        save_turn = atlas.save_web_result(
                            r, info_keys=sections_sel, role=role_sel
                        )
                        st.success(save_turn.reply)
            else:
                st.caption("Open a project to save this result.")

    if st.button("✕ Clear results", key="wr_clear_btn"):
        st.session_state.pop("wr_results", None)
        st.session_state.pop("wr_query_done", None)
        st.rerun()
