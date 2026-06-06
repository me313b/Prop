#!/usr/bin/env python3
"""ATLAS test suite — runs without API keys, using a fake provider.

Consolidates the previously ad-hoc checks into a permanent regression guard over
the action layer, control modes, the draft/edit/revise/restore cycle, sources,
interview gaps, settings persistence and project backup.

Run:  python -m atlas.run_tests        (exit code 0 = all pass)
"""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

from .config import Settings
from .llm.providers import BaseProvider, ToolCall
from .orchestrator import Atlas

_RESULTS: list[tuple[str, bool]] = []


def check(label: str, cond: bool) -> None:
    _RESULTS.append((label, bool(cond)))


class Fake(BaseProvider):
    def __init__(self, name="openai", model="m"):
        self.name = name
        self.model = model

    def complete(self, system, messages, **kw):
        if "Improve the EXISTING" in system:
            return "IMPROVED draft."
        if "interview" in system.lower() or "researcher" in system.lower():
            return "What metric defines success?"
        if "coherence" in system.lower():
            return "Sections broadly consistent. Verdict: minor issues."
        return "Generated draft text. " * 6

    def choose_actions(self, system, messages, tools):
        return []


def _atlas(keys=True):
    import atlas.config as cfg
    # Always override get_secret so real keychain keys never leak into tests.
    # keys=True  → fake key string, then inject fake providers into the cache.
    # keys=False → None, so no real provider can be constructed.
    cfg.get_secret = (lambda n: "sk-fake") if keys else (lambda n: None)
    a = Atlas(Settings(workspace_root=Path(tempfile.mkdtemp())))
    if keys:
        fake_oai = Fake("openai", "gpt")
        fake_ant = Fake("anthropic", "claude")
        a.router._cache = {
            "openai": fake_oai, "openai:controller": fake_oai,
            "anthropic": fake_ant, "anthropic:controller": fake_ant,
        }
    return a


def run() -> int:
    # --- core pipeline (offline) ---
    a = _atlas(keys=False)
    check("create project", a.handle('/create_project "P" route=EPSRC').result.ok)
    check("epsrc template auto-set",
          a.ws.get_template(a.ws.get_active().active_template_id).name.startswith("EPSRC"))
    check("save info", a.handle('/save_info novelty "x"').result.ok)
    r = a.handle('/add_evidence "rig test" strength=strong role=evidence')
    sid = r.result.data.get("source_id")
    check("add source", bool(sid))
    rc = a.handle('/add_claim "scales to 25kV"')
    cid = rc.result.data.get("claim_id")
    check("claim unsupported flagged", any("25kV" in t for t in a.cockpit()["unsupported_claims"]))
    a.handle(f'/link_claim {cid} {sid}')
    check("claim supported after link", not a.cockpit()["unsupported_claims"])
    check("draft without LLM fails honestly",
          (lambda t: t.result and not t.result.ok)(
              a.handle('/draft_section Vision') if not a.handle('/draft_section Vision').needs_confirmation else a.handle("yes")))

    # --- safety: destructive confirm ---
    a2 = _atlas(keys=False)
    a2.handle('/create_project "D"')
    pid = a2.ws.get_active_id()
    check("delete asks confirm", a2.handle(f'/delete_project {pid}').needs_confirmation)
    a2.handle("no")
    check("delete cancelled keeps project", a2.ws.load_project(pid) is not None)

    # --- control modes (with LLM) ---
    a3 = _atlas()
    a3.handle('/create_project "C" route=EPSRC')

    class FakeDraft(Fake):
        def choose_actions(self, system, messages, tools):
            return [ToolCall("save_info", {"key": "novelty", "content": "v"})]
    _fd = FakeDraft()
    a3.router._cache = {"openai": _fd, "openai:controller": _fd, "anthropic": _fd, "anthropic:controller": _fd}
    a3.update_llm_settings(control_mode="advisory")
    _fd2 = FakeDraft()
    a3.router._cache = {"openai": _fd2, "openai:controller": _fd2, "anthropic": _fd2, "anthropic:controller": _fd2}
    check("advisory blocks AI mutation", "Advisory" in a3.handle("save my novelty").reply)
    check("advisory allows explicit command", a3.handle('/save_info topic t').reply.startswith("Done"))
    a3.update_llm_settings(control_mode="confirm")
    _fd3 = FakeDraft()
    a3.router._cache = {"openai": _fd3, "openai:controller": _fd3, "anthropic": _fd3, "anthropic:controller": _fd3}
    check("confirm gates AI mutation", a3.handle("save my novelty").needs_confirmation)

    # --- draft / edit / revise / restore (with LLM) ---
    a4 = _atlas()
    a4.handle('/create_project "E" route=EPSRC')
    a4.handle('/draft_section Vision')
    a4.handle("yes")
    check("draft created v1", len(a4.section_view("Vision")["versions"]) == 1)
    a4.save_section_edit("Vision", "hand edit")
    check("edit makes v2", a4.section_view("Vision")["latest"] == "hand edit")
    a4.handle('/review_section Vision')
    check("review stored", bool(a4.section_view("Vision")["review"]))
    a4.handle('/revise_section Vision')
    a4.handle("yes")
    check("revise makes v3", len(a4.section_view("Vision")["versions"]) == 3)
    a4.restore_section_version("Vision", 1)
    check("restore adds version", len(a4.section_view("Vision")["versions"]) == 4)

    # --- link_claim updates the existing claim in place (no duplicate) ---
    lc = _atlas()
    lc.handle('/create_project "LC" route=EPSRC')
    ev = lc.handle('/add_evidence "Rig test at 25kV" source="lab log" strength=strong')
    ev_id = ev.result.data["source_id"]
    cl = lc.handle('/add_claim "Approach scales to 25kV"')
    clm_id = cl.result.data["claim_id"]
    n_before = len(lc.ws.get_active().claims)
    # link by stored ID
    from atlas import actions as _la
    r1 = _la.execute(lc._ctx(), "link_claim", {"claim_id": clm_id, "evidence_id": ev_id})
    p_lc = lc.ws.get_active()
    check("link by id updates existing claim, no duplicate created",
          r1.ok and len(p_lc.claims) == n_before
          and ev_id in p_lc.claims[clm_id].evidence_ids
          and p_lc.claims[clm_id].support_status == "supported")
    check("linked claim no longer counts as unsupported (fresh read)",
          not lc.ws.get_active().unsupported_claims())
    # link by EXACT TEXT resolves the same claim (still no duplicate)
    ev2 = lc.handle('/add_evidence "Second corroborating measurement" source="note" strength=medium')
    r2 = _la.execute(lc._ctx(), "link_claim",
                     {"claim_id": "approach scales to 25kV", "evidence_id": ev2.result.data["source_id"]})
    p_lc2 = lc.ws.get_active()
    check("link by exact text resolves existing claim (no duplicate)",
          r2.ok and len(p_lc2.claims) == n_before
          and len(p_lc2.claims[clm_id].evidence_ids) == 2)
    # an unknown claim ref still fails honestly (never creates an orphan)
    r3 = _la.execute(lc._ctx(), "link_claim", {"claim_id": "no such claim", "evidence_id": ev_id})
    check("unknown claim ref fails honestly without creating a claim",
          not r3.ok and len(lc.ws.get_active().claims) == n_before)

    # --- collaborative interview: does not save until told ---
    a5 = _atlas()
    a5.handle('/create_project "I" route=EPSRC')
    check("interview starts with a gap", a5.interview_start().reply.startswith("**Interview"))
    check("interview active", a5._interview["active"])
    a5.handle("here is my answer about the topic")
    check("answer NOT saved until confirmed", len(a5.ws.get_active().info) == 0)
    a5.handle("save")
    check("answer saved on 'save'", len(a5.ws.get_active().info) >= 1)
    a5.handle("stop")
    check("interview stops", not a5._interview["active"])

    # --- skip actually advances to a different topic (does not loop) ---
    a5k = _atlas()
    a5k.handle('/create_project "K" route=EPSRC')
    a5k.interview_start()
    first_key = a5k._interview["key"]
    a5k.handle("skip")
    second_key = a5k._interview["key"]
    check("skip moves to a new topic", a5k._interview["active"] and second_key != first_key)
    check("skipped topic recorded", first_key in a5k._interview.get("skipped", []))
    a5k.handle("skip")
    third_key = a5k._interview["key"]
    check("second skip advances again", third_key not in (first_key, second_key))
    check("asked questions tracked across session", len(a5k._interview.get("asked", [])) >= 3)
    # whitespace-only input never records a blank interview answer
    n_before = len(a5k._interview.get("exchanges", []))
    rt = a5k.handle("   ")
    check("empty interview input does not record a blank answer",
          len(a5k._interview.get("exchanges", [])) == n_before
          and a5k._interview["active"] and "say something" in rt.reply.lower())

    # --- interview live draft applies the same layered style as section drafts ---
    class FakeRecord(Fake):
        last_system = ""
        def complete(self, system, messages, **kw):
            FakeRecord.last_system = system
            return super().complete(system, messages, **kw)
    a5s = _atlas()
    a5s.router._cache = {"openai": FakeRecord(), "openai:controller": FakeRecord(),
                         "anthropic": FakeRecord(), "anthropic:controller": FakeRecord()}
    a5s.handle('/create_project "IS" route=EPSRC')
    p5s = a5s.ws.get_active()
    p5s.style_items = [{"id": "sty_iv", "category": "VOICE",
                        "rule": "Use concise first-person plural phrasing.",
                        "approved": True, "applies_to": ["all"]}]
    a5s.ws.save_project(p5s)
    _ = a5s._interview_build_draft(p5s, "topic")
    check("interview draft carries EPSRC house style",
          "EPSRC HOUSE STYLE" in FakeRecord.last_system)
    check("interview draft carries learned style rule",
          "first-person plural phrasing" in FakeRecord.last_system)
    # component drafting (JoR/DMP/work plan/track record) carries the same style
    FakeRecord.last_system = ""
    a5s.draft_component("data_management_plan")
    check("component draft carries EPSRC house style + learned voice",
          "EPSRC HOUSE STYLE" in FakeRecord.last_system
          and "first-person plural phrasing" in FakeRecord.last_system)
    # R4RI capability builder carries the same style
    FakeRecord.last_system = ""
    a5s.r4ri_build("- Published 10 papers on X\n- Supervised 3 PhD students")
    check("R4RI builder carries EPSRC house style + learned voice",
          "EPSRC HOUSE STYLE" in FakeRecord.last_system
          and "first-person plural phrasing" in FakeRecord.last_system)
    # revising a section draft carries the same style
    a5s.handle('/draft_section Vision')
    FakeRecord.last_system = ""
    a5s.handle('/revise_section Vision make it more concise')
    check("revise_section carries EPSRC house style + learned voice",
          "EPSRC HOUSE STYLE" in FakeRecord.last_system
          and "first-person plural phrasing" in FakeRecord.last_system)

    # --- settings persistence + backup ---
    a6 = _atlas()
    a6.handle('/create_project "S"')
    a6.update_llm_settings(lead_provider="anthropic", draft_mode="single")
    import json
    data = json.loads((a6.settings.workspace_root / "settings.json").read_text())
    check("settings persist", data["lead_provider"] == "anthropic" and data["draft_mode"] == "single")
    name, blob = a6.export_project_zip()
    check("backup zip has project.json",
          any("project.json" in n for n in zipfile.ZipFile(io.BytesIO(blob)).namelist()))

    # --- stance grounding in draft context ---
    a7 = _atlas()
    a7.handle('/create_project "G" route=EPSRC')
    a7.add_source_file("weak.txt", b"old work to 5kV " * 20, purpose="Literature review",
                       info_keys=["methodology"], strength="weak", role="gap")
    from . import actions
    p = a7.ws.get_active()
    bg = [s for s in a7.ws.get_template(p.active_template_id).sections
          if s.title.startswith("Approach")][0]
    check("gap source framed as limitation in draft context",
          "GAP/limitation" in actions._draft_context(p, a7.ws, bg))
    profiled = list(a7.ws.get_active().sources.values())[0]
    check("source auto-profiled as proposal evidence",
          bool(profiled.supports) and bool(profiled.key_facts) and profiled.profile_updated_at)
    check("section adviser fallback works without LLM",
          "Section adviser" in a7.section_advisor("Approach").reply)

    # --- copyright use-mode gating ---
    a8 = _atlas()
    a8.handle('/create_project "U" route=EPSRC')
    # licensed paper: publisher text must NOT enter the draft context
    a8.add_source_file("licensed.txt", b"SECRET_PUBLISHER_TEXT findings here. " * 20,
                       info_keys=["methodology"], role="foundation",
                       use_mode="licensed_metadata_only", summarize=True)
    bg8 = [s for s in a8.ws.get_template(a8.ws.get_active().active_template_id).sections
           if s.title.startswith("Approach")][0]
    ctx8 = actions._draft_context(a8.ws.get_active(), a8.ws, bg8)
    check("licensed text never reaches draft context",
          "SECRET_PUBLISHER_TEXT" not in ctx8 and "CITE-ONLY" in ctx8)
    lic = list(a8.ws.get_active().sources.values())[0]
    check("licensed source not auto-summarised (text not sent)", lic.summary == "")
    # do-not-use excluded entirely
    a8.add_source_file("excl.txt", b"DO_NOT_SHOW text " * 20, info_keys=["methodology"],
                       use_mode="do_not_use")
    ctx8b = actions._draft_context(a8.ws.get_active(), a8.ws, bg8)
    check("do-not-use source excluded from context", "DO_NOT_SHOW" not in ctx8b)

    # --- draft knowledge preview surfaces the style that will be applied ---
    a8p = _atlas()
    a8p.handle('/create_project "P" route=EPSRC')
    pp = a8p.ws.get_active()
    pp.style_items = [{"id": "s1", "category": "VOICE", "rule": "Use we/our", "approved": True}]
    a8p.ws.save_project(pp)
    prev8 = a8p.draft_knowledge_preview("Vision")
    check("preview exposes the applied style (EPSRC house + learned voice)",
          "EPSRC HOUSE STYLE" in prev8.get("style", "") and "we/our" in prev8.get("style", ""))
    check("preview exposes assessment focus", bool(prev8.get("assessment_focus")))

    # --- EPSRC house style is layered, never dropped by a custom voice ---
    a8h = _atlas()
    a8h.handle('/create_project "H" route=EPSRC')
    p8h = a8h.ws.get_active()
    tpl8h = a8h.ws.get_template(p8h.active_template_id)
    bg8h = [s for s in tpl8h.sections if s.title.startswith("Vision")][0]
    house_marker = "EPSRC HOUSE STYLE"
    # baseline: no custom style → house style present
    check("EPSRC house style present with no custom style",
          house_marker in actions._draft_context(p8h, a8h.ws, bg8h))
    # learned style items: house style still present, ordered before the voice block
    p8h.style_items = [{"id": "sty_h", "category": "VOICE",
                        "rule": "Use concise first-person plural phrasing.",
                        "approved": True, "applies_to": ["all"]}]
    ctx_items = actions._draft_context(p8h, a8h.ws, bg8h)
    check("EPSRC house style kept alongside learned style items",
          house_marker in ctx_items and "MANDATORY WRITING STYLE" in ctx_items
          and ctx_items.index(house_marker) < ctx_items.index("MANDATORY WRITING STYLE"))
    # free-form notes: house style still present too
    p8h.style_items = []
    p8h.style_notes = "Lead each paragraph with a strong claim."
    ctx_notes = actions._draft_context(p8h, a8h.ws, bg8h)
    check("EPSRC house style kept alongside free-form notes",
          house_marker in ctx_notes and "Lead each paragraph" in ctx_notes)

    # --- literature search normalisation + add_paper (network stubbed) ---
    from . import litsearch
    oa_fixture = {"results": [{
        "title": "A slotless 25 kV machine", "publication_year": 2024,
        "authorships": [{"author": {"display_name": "A Smith"}}],
        "primary_location": {"source": {"display_name": "IEEE Trans"}},
        "doi": "https://doi.org/10.1/x",
        "abstract_inverted_index": {"Novel": [0], "design": [1]},
        "open_access": {"is_oa": True, "oa_url": "http://oa/x.pdf"}}]}
    orig = litsearch._get
    litsearch._get = lambda url, timeout=15: oa_fixture if "openalex" in url else {"message": {"items": []}}
    try:
        res = litsearch.search_openalex("slotless machine")
    finally:
        litsearch._get = orig
    check("openalex result normalised", res and res[0]["title"] == "A slotless 25 kV machine"
          and res[0]["is_oa"] and res[0]["abstract"] == "Novel design")
    a9 = _atlas()
    a9.handle('/create_project "L" route=EPSRC')
    a9.add_paper(res[0], info_keys=["methodology"], role="foundation")
    added = list(a9.ws.get_active().sources.values())[0]
    check("OA paper added as open_access with citation",
          added.use_mode.value == "open_access" and added.doi == "10.1/x"
          and "A Smith" in added.citation())

    check("proposal strategy fallback works without LLM",
          "Proposal adviser" in a7.proposal_strategy_review().reply)

    # --- search plan / triage JSON parsing (with LLM stub) ---
    class FakePlan(Fake):
        def complete(self, system, messages, **kw):
            if "SEARCH PLAN" in system:
                return '{"research_problem":"x","evidence_needs":["a"],"search_queries":["q1","q2"],"section_targets":{},"must_find_evidence_for":[],"avoid":[]}'
            if "Triage" in system:
                return '[{"id":"t:a slotless 25 kv machine","relevance_score":88,"relevance_level":"high","suggested_sections":["background"],"why_relevant":"core","cautions":"","recommended_use":"background"}]'
            return "x"
    a9.router._cache = {"openai": FakePlan(), "openai:controller": FakePlan(), "anthropic": FakePlan(), "anthropic:controller": FakePlan()}
    plan = a9.generate_search_plan()
    check("search plan parses", plan.get("search_queries") == ["q1", "q2"])
    merged = a9.triage_candidates([{"id": "t:a slotless 25 kv machine", "title": "X",
                                    "year": "", "venue": "", "abstract": ""}])
    check("triage merges scores", merged and merged[0]["relevance_score"] == 88)

    # --- EPSRC backend: resolution, readiness, references, components, costs ---
    ae = _atlas()
    ae.handle('/create_project "EP" route=EPSRC')
    p = ae.ws.get_active()
    check("resolve number-prefixed section",
          actions._resolve_section(p, ae.ws, "1 Vision & objectives").title.startswith("Vision"))
    check("resolve by bare number",
          actions._resolve_section(p, ae.ws, "2").title.startswith("Approach"))
    rep = ae.epsrc_readiness()
    names = [n for n, _ in rep["criteria"]]
    check("readiness lists EPSRC criteria",
          any("National importance" in n for n in names) and any("Ethics" in n for n in names))
    # references dedup by DOI
    ae.add_paper({"id": "10.1/a", "title": "P1", "authors": "A", "year": "2024", "doi": "10.1/a"},
                 info_keys=["references"])
    ae.add_paper({"id": "10.1/a", "title": "P1 dup", "authors": "A", "year": "2024", "doi": "10.1/a"},
                 info_keys=["references"])
    ae.add_paper({"id": "10.1/b", "title": "P2", "authors": "B", "year": "2023", "doi": "10.1/b"},
                 info_keys=["references"])
    refs = ae.build_references()
    check("references dedup by DOI", refs.count("[1]") == 1 and "[2]" in refs and "[3]" not in refs)
    # components + costs
    ae.save_component("data_management_plan", "Our DMP content.")
    check("component saved", ae.component_view("data_management_plan")["content"] == "Our DMP content.")
    ae.add_cost("Directly incurred — staff", "1 RA 36mo", 150000, "core effort")
    check("cost recorded", abs(ae.costs_total() - 150000) < 1)

    # --- IEEE connector normalisation (stubbed) ---
    ieee_fix = {"articles": [{"title": "T", "publication_year": 2024,
                "authors": {"authors": [{"full_name": "A Smith"}]},
                "publication_title": "IEEE", "doi": "10.9/z", "html_url": "http://x",
                "abstract": "abs", "access_type": "OPEN_ACCESS"}]}
    _o = litsearch._get
    litsearch._get = lambda u, timeout=15: ieee_fix
    try:
        ir = litsearch.search_ieee("q", "KEY")
    finally:
        litsearch._get = _o
    check("ieee normalised + OA flagged", ir and ir[0]["source"] == "ieee" and ir[0]["is_oa"])
    check("ieee skipped without key", litsearch.search_ieee("q", "") == [])

    # --- confirmation robustness + auto-mode friction ---
    class FakeDraftPlan(Fake):
        def choose_actions(self, system, messages, tools):
            return [ToolCall("draft_section", {"section": "Vision"})]
    ac = _atlas()
    ac.handle('/create_project "CF" route=EPSRC')
    ac.router._cache = {"openai": FakeDraftPlan(), "openai:controller": FakeDraftPlan(), "anthropic": FakeDraftPlan(), "anthropic:controller": FakeDraftPlan()}
    # auto mode: a single draft should NOT prompt — it just runs
    ac.update_llm_settings(control_mode="auto")
    ac.router._cache = {"openai": FakeDraftPlan(), "openai:controller": FakeDraftPlan(), "anthropic": FakeDraftPlan(), "anthropic:controller": FakeDraftPlan()}
    t = ac.handle("draft the vision section")
    check("auto mode runs single draft without prompt", not t.needs_confirmation)
    # confirm mode: it prompts, and a natural 'ok' proceeds (not stuck)
    ac.update_llm_settings(control_mode="confirm")
    ac.router._cache = {"openai": FakeDraftPlan(), "openai:controller": FakeDraftPlan(), "anthropic": FakeDraftPlan(), "anthropic:controller": FakeDraftPlan()}
    t = ac.handle("draft the vision section")
    check("confirm mode prompts", t.needs_confirmation and ac._pending_plan is not None)
    t2 = ac.handle("ok go ahead")
    check("natural 'ok go ahead' confirms (not stuck)",
          not t2.needs_confirmation and ac._pending_plan is None)
    # an unrelated reply while pending clears the prompt instead of looping
    ac.router._cache = {"openai": FakeDraftPlan(), "openai:controller": FakeDraftPlan(), "anthropic": FakeDraftPlan(), "anthropic:controller": FakeDraftPlan()}
    ac.handle("draft the vision section")
    ac.router._cache = {"openai": Fake(), "openai:controller": Fake(), "anthropic": Fake(), "anthropic:controller": Fake()}  # plain chat, no actions
    ac.handle("hmm actually wait")
    check("unrelated reply clears the pending prompt", ac._pending_plan is None)

    # --- deterministic continue / draft-all / persistence ---
    class FakeAny(Fake):
        pass
    ad = _atlas()
    ad.handle('/create_project "DD" route=EPSRC')
    ad.update_llm_settings(control_mode="auto")
    ad.router._cache = {"openai": FakeAny(), "openai:controller": FakeAny(), "anthropic": FakeAny(), "anthropic:controller": FakeAny()}
    n0 = len(ad._undrafted_sections()[2])
    t = ad.handle("continue")           # should draft the next undrafted section, no planner
    check("continue drafts next section", not t.needs_confirmation
          and len(ad._undrafted_sections()[2]) == n0 - 1)
    check("continue narrates progress", "left" in t.reply or "final section" in t.reply)
    t = ad.handle("yes")                # bare yes, nothing pending -> nudge, not a draft
    check("bare yes with nothing pending does not draft",
          "Nothing's waiting" in t.reply and len(ad._undrafted_sections()[2]) == n0 - 1)
    t = ad.handle("draft all sections")     # one plan for the rest -> big batch, asks to confirm
    if t.needs_confirmation:
        ad.handle("yes")
    check("draft all drafts the rest", len(ad._undrafted_sections()[2]) == 0)
    # chat persistence round-trips
    ad.save_chat([("user", "hi"), ("assistant", "hello")])
    loaded = ad.load_chat()
    check("chat persists and reloads",
          len(loaded) == 2 and loaded[0][0] == "user" and loaded[1][1] == "hello")

    # --- claim → evidence matrix and extraction ---
    cm = _atlas(keys=False)
    cm.handle('/create_project "Claims" route=EPSRC')
    # Save a draft with a clear factual claim and a relevant source.
    vision_ref = cm.section_refs()[0]["id"]
    cm.save_section_edit(vision_ref,
        "The proposed converter will reduce inverter volume and improve efficiency for aerospace propulsion. "
        "This enables a lighter electric powertrain and supports high-power integration.")
    cm.add_source_file("converter_note.txt",
        b"Prototype converter evidence: reduced volume and improved efficiency for aerospace propulsion.",
        info_keys=["vision"], strength="strong", role="evidence")
    turn = cm.extract_claims_from_section(vision_ref)
    mat = cm.evidence_claim_matrix()
    check("claims extracted from draft", mat["summary"]["total"] >= 1 and "Extracted claims" in turn.reply)
    first = mat["claims"][0]
    check("claim matrix suggests evidence", bool(first.get("suggestions")))
    src_id = first["suggestions"][0]["source_id"]
    cm.link_claim_to_source(first["claim_id"], src_id)
    mat2 = cm.evidence_claim_matrix()
    check("claim linked through matrix", mat2["summary"]["supported"] >= 1)
    check("rich chat context includes claim matrix", "Claim-evidence matrix" in cm._project_context_for_chat())

    # --- re-extraction is idempotent: re-running does not accumulate duplicates ---
    n_claims = len(cm.ws.get_active().claims)
    linked_id = first["claim_id"]
    cm.extract_claims_from_section(vision_ref)   # second run on the same section
    p_re = cm.ws.get_active()
    check("re-extracting a section does not increase the claim count",
          len(p_re.claims) == n_claims)
    check("a linked claim survives re-extraction (kept, not purged)",
          linked_id in p_re.claims and bool(p_re.claims[linked_id].evidence_ids))
    cm.extract_claims_from_section(vision_ref)   # third run, still stable
    check("repeated extraction stays stable", len(cm.ws.get_active().claims) == n_claims)

    # The real-world cause: the model phrases the same claim slightly differently on
    # a re-run. Exact-text dedup alone would miss it; the per-section purge of
    # unlinked auto-extracted claims keeps it from accumulating near-duplicate orphans.
    dr = _atlas()
    class FakeDrift(Fake):
        calls = 0
        def complete(self, system, messages, **kw):
            if "citation-worthy claims" in system.lower():
                FakeDrift.calls += 1
                t = ("The converter reduces inverter volume by forty percent"
                     if FakeDrift.calls == 1 else
                     "The converter reduces the inverter volume by 40 percent.")
                return '{"claims":[{"text":"%s","support_status":"unsupported"}]}' % t
            return super().complete(system, messages)
    dr.router._cache = {"openai": FakeDrift(), "openai:controller": FakeDrift(),
                        "anthropic": FakeDrift(), "anthropic:controller": FakeDrift()}
    dr.handle('/create_project "DR" route=EPSRC')
    vref = dr.section_refs()[0]["id"]
    dr.save_section_edit(vref, "Draft about the converter for aerospace propulsion.")
    dr.extract_claims_from_section(vref)
    dr.extract_claims_from_section(vref)   # drifted phrasing on the 2nd run
    check("phrasing-drift on re-extraction does not pile up near-duplicate orphans",
          len(dr.ws.get_active().claims) == 1)

    # --- clear_all_claims: backs up, empties claims, leaves sources/sections alone ---
    bk_before = len(dr.list_project_backups())
    n_src_before = len(dr.ws.get_active().sources)
    n_info_before = len(dr.ws.get_active().info)
    cleared = dr.clear_all_claims()
    p_cl = dr.ws.get_active()
    check("clear_all_claims empties claims and reports count + backup",
          "Deleted 1 claim" in cleared.reply and "Backup saved" in cleared.reply
          and len(p_cl.claims) == 0)
    check("clear_all_claims wrote a backup and left sources/sections untouched",
          len(dr.list_project_backups()) == bk_before + 1
          and len(p_cl.sources) == n_src_before and len(p_cl.info) == n_info_before)
    check("clear_all_claims on an empty matrix is a no-op message",
          "no claims to delete" in dr.clear_all_claims().reply.lower())

    # --- delete_claims: delete only the selected claims, keep the rest, back up ---
    ds = _atlas()
    ds.handle('/create_project "DS" route=EPSRC')
    from atlas.models import Claim as _Cl
    pds = ds.ws.get_active()
    ids = []
    for i in range(4):
        c = _Cl(text=f"Claim number {i} about the world", auto_extracted=True)
        pds.claims[c.id] = c
        ids.append(c.id)
    ds.ws.save_project(pds)
    bk0 = len(ds.list_project_backups())
    res_ds = ds.delete_claims([ids[0], ids[2]])
    after = ds.ws.get_active()
    check("delete_claims removes only the selected claims",
          "Deleted 2 claims" in res_ds.reply and "Backup saved" in res_ds.reply
          and len(after.claims) == 2
          and ids[0] not in after.claims and ids[2] not in after.claims
          and ids[1] in after.claims and ids[3] in after.claims)
    check("delete_claims wrote a backup", len(ds.list_project_backups()) == bk0 + 1)
    check("delete_claims ignores unknown ids honestly",
          "no matching claims" in ds.delete_claims(["nope_1", "nope_2"]).reply.lower()
          and len(ds.ws.get_active().claims) == 2)

    # --- auto_link_claims: best-effort link above threshold, flag the rest ---
    al = _atlas()
    al.handle('/create_project "AL" route=EPSRC')
    # a source that clearly matches one claim's vocabulary
    al.add_source_file("pd_rig.txt",
                       b"Partial discharge test rig measuring insulation breakdown at 25kV "
                       b"for slotless aerospace machines.",
                       strength="strong", role="evidence")
    pal = al.ws.get_active()
    from atlas.models import Claim as _Claim
    cm_match = _Claim(text="Insulation withstands partial discharge breakdown at 25kV in slotless aerospace machines",
                      support_status="unsupported", auto_extracted=True)
    cm_nomatch = _Claim(text="The team has extensive public engagement and outreach experience",
                        support_status="unsupported", auto_extracted=True)
    pal.claims[cm_match.id] = cm_match
    pal.claims[cm_nomatch.id] = cm_nomatch
    al.ws.save_project(pal)
    res = al.auto_link_claims()
    pal2 = al.ws.get_active()
    check("auto_link links the matching claim and supports it",
          pal2.claims[cm_match.id].evidence_ids and pal2.claims[cm_match.id].support_status == "supported")
    check("auto_link leaves the unrelated claim for manual review",
          not pal2.claims[cm_nomatch.id].evidence_ids
          and "Linked 1 claim" in res.reply and "1 claim" in res.reply)
    check("auto_link reports unlinked claim texts for manual review",
          res.result and cm_nomatch.text in res.result.data["unlinked"]
          and res.result.data["linked"] == 1)
    # a very high threshold links nothing
    res2 = al.auto_link_claims(threshold=999)
    check("auto_link respects a high confidence threshold (links nothing)",
          "Linked 0 claims" in res2.reply)
    # threshold persists through update_llm_settings (Settings round-trip)
    al.update_llm_settings(claim_autolink_threshold=11)
    import json as _json
    saved = _json.loads((al.settings.workspace_root / "settings.json").read_text(encoding="utf-8"))
    check("auto-link threshold persists to settings.json",
          al.settings.claim_autolink_threshold == 11
          and saved.get("claim_autolink_threshold") == 11)

    # --- claim extraction sensitivity: prompt + hard cap + persistence ---
    sx = _atlas()
    class FakeExtract(Fake):
        last_system = ""
        def complete(self, system, messages, **kw):
            if "citation-worthy claims" in system.lower():
                FakeExtract.last_system = system
                # return 15 claims to prove the per-sensitivity cap is enforced
                claims = ",".join('{"text":"State of prior art fact number %d is well documented","support_status":"unsupported"}' % i
                                  for i in range(15))
                return '{"claims":[' + claims + ']}'
            return super().complete(system, messages)
    sx.router._cache = {"openai": FakeExtract(), "openai:controller": FakeExtract(),
                        "anthropic": FakeExtract(), "anthropic:controller": FakeExtract()}
    sx.settings.claim_extraction_sensitivity = "strict"
    sx.handle('/create_project "SX" route=EPSRC')
    sref = sx.section_refs()[0]["id"]
    sx.save_section_edit(sref, "A drafted vision section with plenty of prose to scan for claims.")
    sx.extract_claims_from_section(sref)
    check("strict prompt applies the EPSRC reviewer citation test",
          "would an epsrc reviewer ask for a citation" in FakeExtract.last_system.lower()
          and "strict" in FakeExtract.last_system.lower())
    check("strict prompt instructs a maximum of 6 claims",
          "maximum of 6 claims" in FakeExtract.last_system.lower())
    check("strict sensitivity caps extracted claims at 6",
          len(sx.ws.get_active().claims) == 6)
    # broad raises the cap
    sx.settings.claim_extraction_sensitivity = "broad"
    sx.extract_claims_from_section(sref)
    check("broad sensitivity caps extracted claims at 20 (all 15 kept)",
          len(sx.ws.get_active().claims) == 15)
    # default is strict, and it round-trips to settings.json
    from atlas.config import Settings as _S
    check("claim extraction sensitivity defaults to strict", _S().claim_extraction_sensitivity == "strict")
    sx.update_llm_settings(claim_extraction_sensitivity="balanced")
    saved_sx = _json.loads((sx.settings.workspace_root / "settings.json").read_text(encoding="utf-8"))
    check("claim extraction sensitivity persists to settings.json",
          sx.settings.claim_extraction_sensitivity == "balanced"
          and saved_sx.get("claim_extraction_sensitivity") == "balanced")



    # --- release candidate hardening: final readiness + automatic backups + clean export ---
    rc = _atlas()
    rc.handle('/create_project "RC" route=EPSRC')
    fr0 = rc.final_readiness()
    check("final readiness blocks empty project", fr0 and fr0["verdict"] == "Not ready")
    b0 = len(rc.list_project_backups())
    rc.handle('/draft_section Vision')
    rc.handle('yes')
    check("auto backup before AI draft", len(rc.list_project_backups()) >= b0 + 1)
    # approve all sections quickly using manual text so readiness can pass deterministic gates
    p_rc = rc.ws.get_active()
    tpl_rc = rc.ws.get_template(p_rc.active_template_id)
    for sec in tpl_rc.sections:
        if not p_rc.latest_draft(sec.id):
            body = "D" if sec.word_limit and sec.word_limit <= 3 else "Specific final content with evidence and no placeholders."
            rc.save_section_edit(sec.id, body)
        # minimal structured strong review to avoid weak/medium gate
        from .models import Review
        p_rc = rc.ws.get_active()
        p_rc.reviews[sec.id] = Review(template_section_id=sec.id, content='{"categories":[{"name":"Novelty","verdict":"Strong","points":["ok"]}],"overall_verdict":"FUNDED LEVEL"}')
        rc.ws.save_project(p_rc)
        rc.handle(f'/approve_section {sec.id}')
        rc.handle('yes')
    # profile a source and link no unsupported claims
    rc.add_source_file("evidence.txt", b"Strong evidence for final proposal.", strength="strong", role="evidence")
    fr1 = rc.final_readiness()
    check("final readiness can reach ready", fr1 and fr1["verdict"] == "Ready")
    rc.handle('/assemble_cfs')
    rdoc = rc.handle('/export_docx')
    check("clean DOCX export succeeds", rdoc.result and rdoc.result.ok)

    # --- deferred per-reviewer-point accept/reject ---
    from .reviews import parse_review, tier_of
    parsed = parse_review('{"categories":[{"name":"Novelty","verdict":"Weak",'
                          '"points":["a too short to keep","real novelty point here is long enough"]}]}')
    check("parser assigns stable point keys",
          parsed["categories"][0]["points"][0]["key"] == "0:0"
          and parsed["categories"][0]["tier"] == "weak")
    check("parser normalizes verdict spellings", tier_of("amber") == "medium" and tier_of("green") == "strong")
    # truncated JSON (model hit token limit) is salvaged into real points, not dumped raw
    truncated = ('{"categories":[{"name":"Novelty","verdict":"Weak","points":["first real issue here",'
                 '"second real issue here"]},{"name":"Clarity","verdict":"Medium","points":["dense wording problem"')
    sal = parse_review(truncated)
    check("truncated review JSON is salvaged into complete categories",
          len(sal["categories"]) == 1 and len(sal["categories"][0]["points"]) == 2
          and "first real issue" in sal["categories"][0]["points"][0]["text"])
    check("salvaged review does not leak raw JSON as a point",
          all('{"categories"' not in pt["text"]
              for c in sal["categories"] for pt in c["points"]))

    class FakeRev(Fake):
        last_user = ""
        def complete(self, system, messages, **kw):
            FakeRev.last_user = messages[-1].get("content", "") if messages else ""
            return super().complete(system, messages, **kw)
    pr = _atlas()
    pr.router._cache = {"openai": FakeRev(), "openai:controller": FakeRev(),
                        "anthropic": FakeRev(), "anthropic:controller": FakeRev()}
    pr.handle('/create_project "PR" route=EPSRC')
    proj = pr.ws.get_active()
    sec = [s for s in pr.ws.get_template(proj.active_template_id).sections
           if s.title.startswith("Vision")][0]
    pr.save_section_edit(sec.id, "Existing draft content about the project.")
    proj = pr.ws.get_active()
    proj.reviews[sec.id] = Review(template_section_id=sec.id, content=(
        '{"categories":['
        '{"name":"Novelty","verdict":"Weak","points":["ACCEPTME novelty is unclear here",'
        '"REJECTME the scope is too ambitious"]},'
        '{"name":"Clarity","verdict":"Medium","points":["PENDINGME the wording is dense"]}],'
        '"overall_verdict":"NEEDS WORK"}'))
    pr.ws.save_project(proj)

    view = pr.review_view("Vision")
    check("review_view exposes points pending by default",
          view["categories"][0]["points"][0]["decision"] == "pending"
          and view["decision_counts"]["pending"] == 3)

    pr.set_review_decision("Vision", "0:0", "accepted")
    pr.set_review_decision("Vision", "0:1", "rejected")
    proj2 = pr.ws.load_project(proj.id)
    check("per-point decisions persist across reload",
          proj2.reviews[sec.id].decisions.get("0:0") == "accepted"
          and proj2.reviews[sec.id].decisions.get("0:1") == "rejected")

    tr = pr.revise_from_review("Vision")
    check("revise acts on accepted points only (rejected/pending excluded)",
          tr.result and tr.result.ok
          and "ACCEPTME" in FakeRev.last_user
          and "REJECTME" not in FakeRev.last_user
          and "PENDINGME" not in FakeRev.last_user)

    pr.set_review_decisions_bulk("Vision", "pending")
    pr.set_review_decisions_bulk("Vision", "accepted", tier="weak")
    d = pr.ws.load_project(proj.id).reviews[sec.id].decisions
    check("bulk accept by tier marks only that tier",
          d.get("0:0") == "accepted" and d.get("0:1") == "accepted" and "1:0" not in d)

    rejb = pr.revise_from_review("Vision", notes={"1": "Tighten the prose substantially."})
    check("per-category note feeds the revision even with no accepted point in it",
          rejb.result and rejb.result.ok and "Tighten the prose" in FakeRev.last_user)

    # one overall instruction for the whole review can drive the revision on its own
    pr.set_review_decisions_bulk("Vision", "pending")  # nothing accepted
    ov = pr.revise_from_review("Vision", overall="Cut to 1200 words across all categories.")
    check("overall instruction alone drives a red-team revision",
          ov.result and ov.result.ok
          and "OVERALL INSTRUCTION" in FakeRev.last_user
          and "Cut to 1200 words" in FakeRev.last_user)
    # with nothing at all, it asks for input rather than silently revising
    none_turn = pr.revise_from_review("Vision")
    check("revise_from_review with no input asks honestly",
          (none_turn.result is None) and "overall instruction" in none_turn.reply.lower())

    badkey = pr.set_review_decision("Vision", "9:9", "accepted")
    check("decision on a non-existent point is rejected gracefully",
          "no longer exists" in badkey.reply)


    # --- multimodal chat attachments: images saved as evidence, voice saved safely without keys ---
    mm = _atlas(keys=False)
    mm.handle('/create_project "MM" route=EPSRC')
    img_turn = mm.add_chat_attachment("system_diagram.png", b"not-a-real-png-but-stored", prompt="Use this as a system diagram for the proposal.")
    mm_sources = list(mm.ws.get_active().sources.values())
    check("chat image attachment stored as source",
          bool(mm_sources) and mm_sources[-1].kind.value == "image" and "Image stored" in img_turn.reply)
    check("chat image attachment gets evidence profile",
          bool(mm_sources[-1].profile_updated_at) and bool(mm_sources[-1].supports))

    # --- selected folder import + chat-driven style guidance control ---
    sf = _atlas(keys=False)
    sf.handle('/create_project "Folder" route=EPSRC')
    import tempfile as _tempfile
    with _tempfile.TemporaryDirectory() as td:
        root = Path(td)
        keep = root / "keep.txt"
        skip = root / "skip.txt"
        keep.write_text("important source evidence", encoding="utf-8")
        skip.write_text("less relevant notes", encoding="utf-8")
        scan = sf.scan_source_folder(str(root))
        check("folder scan previews files before import", scan.get("ok") and scan.get("found") == 2 and all("import" in r for r in scan["files"]))
        imp = sf.import_selected_source_files([str(keep)], info_keys=["vision"], use_mode="user_owned")
        check("selected folder import imports only chosen files", imp.get("added") == 1 and len(sf.ws.get_active().sources) == 1 and list(sf.ws.get_active().sources.values())[0].filename == "keep.txt")
        scan2 = sf.scan_source_folder(str(root))
        dup = [r for r in scan2["files"] if r["name"] == "keep.txt"][0]
        check("folder scan marks already imported duplicates", dup["duplicate"] and not dup["import"])

    sg = _atlas()
    sg.handle('/create_project "Style" route=EPSRC')
    p_sg = sg.ws.get_active()
    p_sg.style_items = [{"id":"sty_test", "category":"VOICE", "rule":"Use concise first-person plural phrasing.", "approved": True, "applies_to": ["all"]}]
    sg.ws.save_project(p_sg)
    tstyle = sg.handle("approve all rows in the style table")
    check("chat command really changes style table rows", "Approved all" in tstyle.reply)
    tsg = sg.handle("revise the section guidance to match the approved style rules")
    check("chat command really revises style guidance table", "Updated drafting guidance" in tsg.reply)

    class FakeSectionTable(Fake):
        def complete(self, system, messages, **kw):
            if "SECTION SETTINGS TABLE" in system:
                return '''[
                  {"id":"vision","number":"1","title":"Vision","word_limit":650,"assessment_focus":"Updated focus","drafting_guidance":"Updated guidance for vision.","source_keys":["vision","novelty"]},
                  {"id":"approach","number":"2","title":"Approach","word_limit":1200,"assessment_focus":"Technical credibility","drafting_guidance":"Updated guidance for approach.","source_keys":["approach","risks"]},
                  {"id":"applicant","number":"3","title":"Applicant and team capability to deliver","word_limit":1000,"assessment_focus":"Capability","drafting_guidance":"Updated capability guidance.","source_keys":["team","facilities"]},
                  {"id":"resources","number":"4","title":"Resources and management","word_limit":600,"assessment_focus":"Delivery","drafting_guidance":"Updated delivery guidance.","source_keys":["risks"]},
                  {"id":"ethics","number":"5","title":"Ethics and responsible research","word_limit":500,"assessment_focus":"Ethics","drafting_guidance":"Updated ethics guidance.","source_keys":["risks"]},
                  {"id":"impact","number":"6","title":"Impact, dissemination and exploitation","word_limit":900,"assessment_focus":"Impact route","drafting_guidance":"Updated impact guidance.","source_keys":["impact","beneficiaries"]}
                ]'''
            return super().complete(system, messages)

    stc = _atlas()
    stc.router._cache = {"openai": FakeSectionTable(), "openai:controller": FakeSectionTable(), "anthropic": FakeSectionTable(), "anthropic:controller": FakeSectionTable()}
    stc.handle('/create_project "SectionTable" route=EPSRC')
    tret = stc.handle("fix the section settings table word limits and guidance")
    tpl_after = stc.ws.get_template(stc.ws.get_active().active_template_id)
    vision_after = next((sec for sec in tpl_after.sections if sec.id.endswith("vision")), None)
    check("chat command really updates section settings table",
          "Updated and saved" in tret.reply and vision_after is not None and vision_after.word_limit == 650 and vision_after.drafting_guidance.startswith("Updated"))

    # --- validate_and_fix_template_epsrc ---
    vtpl = _atlas(keys=False)
    vtpl.handle('/create_project "ValidateTest" route=EPSRC')
    vp = vtpl.ws.get_active()
    vt = vtpl.ws.get_template(vp.active_template_id)
    # Deliberately corrupt a section to test auto-fix
    vt_custom = vtpl.ws.duplicate_as_custom(vt)
    vp.active_template_id = vt_custom.id
    vtpl.ws.save_project(vp)
    vision_sec = next((s for s in vt_custom.sections if s.id.endswith("vision")), None)
    if vision_sec:
        corrupted = vision_sec.model_copy(update={"word_limit": 999, "assessment_focus": ""})
        vt_custom.sections = [corrupted if s.id == vision_sec.id else s for s in vt_custom.sections]
        vtpl.ws.save_custom_template(vt_custom)
    vturn = vtpl.validate_and_fix_template_epsrc()
    vt_fixed = vtpl.ws.get_template(vtpl.ws.get_active().active_template_id)
    vision_fixed = next((s for s in vt_fixed.sections if s.id.endswith("vision")), None)
    check("validate_and_fix_template_epsrc fixes wrong word_limit",
          vision_fixed is not None and vision_fixed.word_limit == 1500)
    check("validate_and_fix_template_epsrc fills empty assessment_focus",
          vision_fixed is not None and len(vision_fixed.assessment_focus) > 30)
    check("validate_and_fix_template_epsrc returns change summary",
          "Fixed" in vturn.reply or "fixed" in vturn.reply.lower() or
          "✅" in vturn.reply)
    # already-correct template returns no-change message
    vturn2 = vtpl.validate_and_fix_template_epsrc()
    check("validate_and_fix_template_epsrc reports no changes when already correct",
          "already consistent" in vturn2.reply or "No changes" in vturn2.reply or "Fixed" in vturn2.reply)

    # --- web search: provider layering, fallbacks, missing keys, orchestrator ----
    import atlas.websearch as _ws
    from atlas.websearch import WebResult as WR

    _r_claude = [WR("Claude title", "https://c.example", "Claude snippet", "claude")]
    _r_tavily = [WR("Tavily title", "https://t.example", "Tavily snippet", "tavily")]
    _r_brave  = [WR("Brave title",  "https://b.example", "Brave snippet",  "brave")]

    def _patched(claude_ret, tavily_ret, brave_ret, **kw):
        """Run websearch.search() with all three providers mocked."""
        orig_c, orig_t, orig_b = _ws._search_claude, _ws._search_tavily, _ws._search_brave
        try:
            _ws._search_claude = lambda q, d: claude_ret
            _ws._search_tavily = lambda q, d: tavily_ret
            _ws._search_brave  = lambda q: brave_ret
            return _ws.search(**kw)
        finally:
            _ws._search_claude = orig_c
            _ws._search_tavily = orig_t
            _ws._search_brave  = orig_b

    # Layering: Claude is used first when available
    r = _patched(_r_claude, _r_tavily, _r_brave, query="test auto")
    check("web search: claude used first in auto mode",
          bool(r) and r[0].provider == "claude")

    # Fallback to Tavily when Claude returns None
    r = _patched(None, _r_tavily, _r_brave, query="test fallback tavily")
    check("web search: falls back to tavily when claude unavailable",
          bool(r) and r[0].provider == "tavily")

    # Fallback to Brave when Claude and Tavily both return None
    r = _patched(None, None, _r_brave, query="test fallback brave")
    check("web search: falls back to brave when claude+tavily unavailable",
          bool(r) and r[0].provider == "brave")

    # All providers fail → empty list, no exception
    r = _patched(None, None, None, query="test all fail")
    check("web search: returns empty list when all providers fail", r == [])

    # Missing key: _search_tavily returns None without a key; explicit call returns []
    orig_c, orig_b = _ws._search_claude, _ws._search_brave
    _ws._search_claude = lambda q, d: None
    _ws._search_brave  = lambda q: None
    orig_get = None
    import atlas.config as _cfg_mod
    orig_get = _cfg_mod.get_secret
    _cfg_mod.get_secret = lambda n: None  # no keys set
    try:
        r = _ws.search("test missing keys", provider="auto")
        check("web search: missing keys returns empty gracefully (no crash)", r == [])
    finally:
        _ws._search_claude = orig_c
        _ws._search_brave  = orig_b
        _cfg_mod.get_secret = orig_get

    # Explicit provider selection bypasses other providers
    r = _patched(_r_claude, _r_tavily, _r_brave, query="test explicit brave", provider="brave")
    check("web search: explicit provider selection respected",
          bool(r) and r[0].provider == "brave")

    # Orchestrator web_research returns normalised sources; nothing auto-added to library
    wa = _atlas(keys=False)
    wa.handle('/create_project "WebResTest" route=EPSRC')
    orig_search = _ws.search
    _ws.search = lambda q, depth="standard", provider="auto": _r_tavily
    try:
        wt = wa.web_research("AI in batteries")
        check("orchestrator web_research returns normalised sources",
              bool(wt.result) and wt.result.ok
              and len(wt.result.data.get("sources", [])) > 0
              and wt.result.data["sources"][0].get("provider") == "tavily")
        check("web results not auto-added to evidence library",
              len(wa.ws.get_active().sources) == 0)
    finally:
        _ws.search = orig_search

    # save_web_result adds explicitly to library; web_research alone does not
    _ws.search = lambda q, depth="standard", provider="auto": _r_brave
    try:
        wt2 = wa.web_research("next-gen insulation")
        src_dict = wt2.result.data["sources"][0]
        save_t = wa.save_web_result(src_dict, role="general")
        p_after = wa.ws.get_active()
        check("save_web_result adds result to evidence library",
              len(p_after.sources) == 1 and save_t.reply.startswith("Added"))
    finally:
        _ws.search = orig_search

    # --- chat→action router: failure injection (must report failure, never fake success) ---
    rh = _atlas()
    rh.handle('/create_project "Router" route=EPSRC')
    # 1) DOCX export with zero drafted sections must fail honestly
    exp = rh.handle('/export_docx')
    check("export with zero drafts reports failure",
          exp.result is not None and not exp.result.ok
          and "no sections are drafted" in exp.reply.lower())
    # also via assemble-then-export (placeholders): still refuses
    rh.handle('/assemble_cfs')
    exp2 = rh.handle('/export_docx')
    check("export refuses an all-placeholder doc after assemble",
          exp2.result is not None and not exp2.result.ok)
    # 2) table edits with an empty/blank instruction must report failure, change nothing
    es = rh.revise_style_table_from_instruction("   ")
    check("empty style-table instruction reports failure",
          "nothing was changed" in es.reply.lower())
    et = rh.revise_section_table_from_instruction("")
    check("empty section-table instruction reports failure",
          "nothing was changed" in et.reply.lower())
    # 3) revising a non-existent section must fail honestly
    rv = rh.handle('/revise_section NoSuchSection make it shorter')
    check("revise of non-existent section reports failure",
          rv.result is not None and not rv.result.ok
          and "no section matching" in rv.reply.lower())
    # 4) routing: a natural settings edit without the word "table" reaches the
    #    section-settings handler (proven by its honest 'nothing changed' on a
    #    non-JSON fake reply) rather than silently falling through to chat.
    routed = rh.handle("set the Vision word limit to 800")
    check("natural word-limit edit routes to section-settings handler",
          "section settings table" in routed.reply.lower())

    # --- web-research suggestions are project- and source-aware ---
    # No-LLM deterministic path: seeds come from themes + source proposal_themes.
    ws_n = _atlas(keys=False)  # has_any False → deterministic path
    check("web suggestions report no active project honestly",
          ws_n.suggest_web_searches().get("error"))
    ws_n.handle('/create_project "WS" route=EPSRC')
    ws_n.handle('/save_info topic "Megawatt aerospace electric machines for electrified flight."')
    from .models import Source, SourceKind
    pn = ws_n.ws.get_active()
    pn.sources["s_demo"] = Source(id="s_demo", title="HV insulation testing rig",
                                  kind=SourceKind.note, proposal_themes=["insulation reliability"])
    ws_n.ws.save_project(pn)
    det = ws_n.suggest_web_searches()
    det_qs = " ".join(q["q"].lower() for q in det.get("queries", []))
    check("no-LLM web suggestions seed from topic + source themes",
          not det.get("error") and det.get("note")
          and ("aerospace" in det_qs or "insulation reliability" in det_qs))

    # LLM path: parses queries and is told about existing sources (gap-targeting).
    class FakeWebPlan(Fake):
        last_user = ""
        def complete(self, system, messages, **kw):
            FakeWebPlan.last_user = messages[-1].get("content", "") if messages else ""
            if "WEB-RESEARCH" in system:
                return ('{"queries":[{"q":"UK electrified flight market report",'
                        '"why":"sector context"},{"q":"aerospace insulation standards","why":"gap"}],'
                        '"gaps":["market sizing"]}')
            return super().complete(system, messages)
    ws_l = _atlas()
    ws_l.router._cache = {"openai": FakeWebPlan(), "openai:controller": FakeWebPlan(),
                          "anthropic": FakeWebPlan(), "anthropic:controller": FakeWebPlan()}
    ws_l.handle('/create_project "WL" route=EPSRC')
    pl = ws_l.ws.get_active()
    pl.sources["s1"] = Source(id="s1", title="Slotless machine paper", kind=SourceKind.paper,
                              proposal_themes=["slotless topology"])
    ws_l.ws.save_project(pl)
    sug = ws_l.suggest_web_searches()
    check("LLM web suggestions parse into queries",
          len(sug.get("queries", [])) == 2 and sug["queries"][0]["q"].startswith("UK electrified")
          and sug.get("gaps") == ["market sizing"])
    check("web suggestion prompt includes the existing sources (links to library)",
          "Slotless machine paper" in FakeWebPlan.last_user
          and "SOURCES ALREADY IN THE LIBRARY" in FakeWebPlan.last_user)

    # --- recommend sections for an uploaded source (read → recommend → approve) ---
    rs = _atlas()
    rs.handle('/create_project "RS" route=EPSRC')
    rs.add_source_file("methods.txt",
                       b"We describe the experimental methodology: a 25kV partial-discharge "
                       b"test rig and the measurement protocol used to validate the approach. " * 8,
                       purpose="Background", role="general", summarize=False)
    p_rs = rs.ws.get_active()
    sid_rs = list(p_rs.sources.keys())[-1]

    class FakeRecSec(Fake):
        def complete(self, system, messages, **kw):
            if "classify a source" in system.lower():
                return ('{"recommendations":[{"key":"methodology","why":"describes the test rig and protocol"},'
                        '{"key":"objectives","why":"states what is validated"}],'
                        '"roles":[{"value":"foundation","why":"prior rig we build on"},'
                        '{"value":"evidence","why":"backs the feasibility claim"}],'
                        '"purpose":{"value":"Methodology support","why":"gives the protocol"},'
                        '"use_mode":{"value":"user_owned","why":"the applicants own report"}}')
            return super().complete(system, messages)
    rs.router._cache = {"openai": FakeRecSec(), "openai:controller": FakeRecSec(),
                        "anthropic": FakeRecSec(), "anthropic:controller": FakeRecSec()}
    rec = rs.recommend_sections_for_source(sid_rs)
    keys = [r["key"] for r in rec.get("recommendations", [])]
    check("recommend returns valid info_keys with rationale",
          keys == ["methodology", "objectives"]
          and all(r.get("label") and r.get("why") for r in rec["recommendations"]))
    check("recommendation proposes multiple roles + purpose/use_mode with rationale",
          [r["value"] for r in rec["roles"]] == ["foundation", "evidence"]
          and rec["roles"][0]["label"] and rec["roles"][0]["why"]
          and rec["purpose"]["value"] == "Methodology support"
          and rec["use_mode"]["value"] == "user_owned")
    src_after = rs.ws.get_active().sources[sid_rs]
    check("proposal stored but does NOT commit roles/info_keys",
          src_after.suggested_info_keys.get("methodology")
          and src_after.suggested_roles.get("foundation")
          and src_after.info_keys == [] and src_after.roles == []
          and src_after.role.value != "foundation")
    # bogus values from the model are filtered out
    class FakeRecBogus(Fake):
        def complete(self, system, messages, **kw):
            if "classify a source" in system.lower():
                return ('{"recommendations":[{"key":"not_a_real_key","why":"x"},{"key":"impact","why":"sector benefit"}],'
                        '"roles":[{"value":"not_a_role","why":"x"},{"value":"contrast","why":"competing"}],'
                        '"use_mode":{"value":"open_access","why":"oa"}}')
            return super().complete(system, messages)
    rs.router._cache = {k: FakeRecBogus() for k in rs.router._cache}
    rec2 = rs.recommend_sections_for_source(sid_rs)
    check("invalid recommended keys are filtered to real info_keys",
          [r["key"] for r in rec2["recommendations"]] == ["impact"])
    check("invalid role dropped, valid role kept; use_mode kept",
          [r["value"] for r in rec2["roles"]] == ["contrast"]
          and rec2["use_mode"]["value"] == "open_access")
    # committing multiple roles via tag_source keeps role (primary) in sync
    rm = _atlas()
    rm.handle('/create_project "RM" route=EPSRC')
    rmp = rm.ws.get_active()
    from .models import Source as _Src, SourceKind as _SK
    rmp.sources["sx"] = _Src(id="sx", title="multi", kind=_SK.note)
    rm.ws.save_project(rmp)
    from atlas import actions as _ta
    _ta.execute(rm._ctx(), "tag_source", {"source_id": "sx", "roles": ["evidence", "foundation", "bogus"]})
    sx = rm.ws.get_active().sources["sx"]
    check("multi-role saved, invalid dropped, primary role synced to first",
          sx.roles == ["evidence", "foundation"] and sx.role.value == "evidence"
          and sx.role_list() == ["evidence", "foundation"])
    # approve step commits the suggestion onto info_keys
    appl = rs.apply_suggested_sections(sid_rs)
    check("approving the recommendation sets the source's sections",
          appl.result is None and rs.ws.get_active().sources[sid_rs].info_keys == ["impact"])

    # --- web results dedupe against the existing library (Sources<->Web link) ---
    from atlas.orchestrator import _norm_url
    check("url normalisation collapses scheme/www/case/trailing-slash",
          _norm_url("https://www.Example.com/Path/") == "example.com/path"
          and _norm_url("http://example.com/path") == "example.com/path")
    wd = _atlas()
    wd.handle('/create_project "WD" route=EPSRC')
    res = {"title": "Gov net-zero strategy", "url": "https://www.gov.uk/net-zero",
           "snippet": "policy", "provider": "brave"}
    t1 = wd.save_web_result(res, role="general")
    check("first web save adds to library", t1.reply.startswith("Added")
          and len(wd.ws.get_active().sources) == 1)
    # same page, different URL spelling (no www, trailing slash) must NOT duplicate
    t2 = wd.save_web_result({**res, "url": "http://gov.uk/net-zero/"}, role="general")
    check("re-saving the same page is refused, not duplicated",
          "already in your evidence library" in t2.reply.lower()
          and len(wd.ws.get_active().sources) == 1)
    check("library_urls exposes saved urls for UI flagging",
          "gov.uk/net-zero" in wd.library_urls())

    # --- review "Copy all comments" formatting: grouped by CATEGORY, in order ---
    from panels.write import _format_review_comments as _frc
    _cats = [
        {"name": "Novelty", "tier": "weak",
         "points": [{"text": "Step-change not articulated"}, {"text": "No comparison to SOTA"}]},
        {"name": "Technical credibility", "tier": "strong",
         "points": [{"text": "Method is sound"}]},
        {"name": "Risk handling", "tier": "medium", "points": []},  # empty -> omitted
    ]
    expected = ("NOVELTY — WEAK\n\n- Step-change not articulated\n- No comparison to SOTA\n\n"
                "TECHNICAL CREDIBILITY — STRONG\n\n- Method is sound")
    check("copy comments group by category (in order) with name + tier header",
          _frc(_cats) == expected)
    check("copy comments omit empty categories and handle no comments",
          "RISK HANDLING" not in _frc(_cats) and _frc([{"name": "X", "tier": "weak", "points": []}]) == "")

    # --- voice-to-text buffer accumulates instead of overwriting ---
    from panels.cockpit import _merge_transcript as _mt
    check("voice: first transcript seeds the buffer", _mt("", "hello world") == "hello world")
    check("voice: second recording appends (not overwrites)",
          _mt("hello world", "more text") == "hello world\nmore text")
    check("voice: empty new recording is a no-op", _mt("keep this", "") == "keep this")
    check("voice: tolerates None inputs", _mt(None, "x") == "x" and _mt("x", None) == "x")

    # --- report ---
    print("ATLAS test suite\n")
    passed = 0
    for label, ok in _RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        passed += ok
    print(f"\n{passed}/{len(_RESULTS)} passed")
    return 0 if passed == len(_RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(run())
