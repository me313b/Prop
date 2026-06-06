"""
Actions: the contract between intent and effect.

Every effect ATLAS can have on the system is exactly one action here. Each action
declares:

* a strict pydantic argument schema (the controller's tool signature),
* `destructive` -> must be confirmed before it runs (e.g. archiving a project,
  the exact class of the original "archived the wrong project" bug),
* `requires_llm` -> cannot succeed without a model; if none is available it
  fails honestly rather than pretending,
* `cost` -> "high" when it may fan out to multiple models, so the UI can warn.

A handler returns an ActionResult and NEVER raises for an expected failure: it
returns ok=False with a reason. The orchestrator narrates from the real result,
so the chat can only ever report what actually happened.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Optional, Type

from pydantic import BaseModel, Field

from .llm import Router, ProviderUnavailable
from .models import Claim, Project, SectionStatus, Source, SourceKind, TemplateSection
from .templates_builtin import INFO_KEYS
from .workspace import Workspace


# ---- result / context ----

@dataclass
class ActionResult:
    ok: bool
    summary: str
    changed: bool = False
    data: dict = field(default_factory=dict)


@dataclass
class Ctx:
    ws: Workspace
    project: Optional[Project]
    router: Router
    mode: str = "auto"   # control mode, so handlers can adapt (e.g. advisory)


# ---- argument schemas ----

class CreateProjectArgs(BaseModel):
    title: str
    route: str = ""
    scheme: str = ""
    deadline: str = ""

class SetTemplateArgs(BaseModel):
    template_name: str = Field(description="Name (or part) of the template to use")

class SaveInfoArgs(BaseModel):
    key: str = Field(description="Information key, e.g. 'novelty', 'impact'")
    content: str
    title: str = ""

class AddEvidenceArgs(BaseModel):
    description: str
    source: str = ""
    strength: str = "medium"
    purpose: str = ""
    role: str = "general"

class TagSourceArgs(BaseModel):
    source_id: str
    purpose: Optional[str] = None
    strength: Optional[str] = None
    role: Optional[str] = None
    roles: Optional[list[str]] = None
    use_mode: Optional[str] = None
    note: Optional[str] = None
    info_keys: Optional[list[str]] = None

class UpdateProjectArgs(BaseModel):
    title: Optional[str] = None
    route: Optional[str] = None
    scheme: Optional[str] = None
    deadline: Optional[str] = None

class ReviseArgs(BaseModel):
    section: str = Field(description="Template section id, number, or title")
    instructions: str = Field(default="", description="What to change; blank = use the review")

class DeleteSourceArgs(BaseModel):
    source_id: str

class AddClaimArgs(BaseModel):
    text: str
    info_key: Optional[str] = None
    section_id: Optional[str] = None
    evidence_ids: list[str] = Field(default_factory=list)
    support_status: str = "unsupported"
    evidence_note: str = ""

class LinkClaimArgs(BaseModel):
    claim_id: str
    evidence_id: str = Field(description="A source id to cite as evidence")

class DeleteProjectArgs(BaseModel):
    project_id: str

class SectionRefArgs(BaseModel):
    section: str = Field(description="Template section id, number, or title")


class ReviewArgs(BaseModel):
    section: str = Field(description="Template section id, number, or title")
    level: str = Field(default="standard",
                       description="standard|supportive|harsh|expert|panel_chair")

class Empty(BaseModel):
    pass

class ArchiveArgs(BaseModel):
    project_id: str

class DescribeTemplateArgs(BaseModel):
    template_name: str = Field(description="Name (or part) of a template to describe")

class OpenProjectArgs(BaseModel):
    project: str = Field(description="Title (or id) of the project to open / resume")

class RenameTemplateArgs(BaseModel):
    template_name: str = Field(description="Current template name (or part)")
    new_name: str

class TemplateNoteArgs(BaseModel):
    template_name: str = Field(description="Template to add guidance to")
    note: str = Field(description="A reusable lesson / style guidance to remember")


# ---- helpers ----

def _resolve_section(project: Project, ws: Workspace, ref: str) -> Optional[TemplateSection]:
    tpl = ws.get_template(project.active_template_id) if project.active_template_id else None
    if not tpl:
        return None
    import re
    ref_raw = (ref or "").strip()
    ref_l = ref_raw.lower()
    # ref with any leading "1", "1.", "1 -", "section 1:" style numbering stripped
    ref_stripped = re.sub(r"^\s*(section\s*)?\d+[\.\):\-\s]*", "", ref_l).strip()

    def norm(s):
        return re.sub(r"[^a-z0-9]+", "", s.lower())
    nref, nstrip = norm(ref_l), norm(ref_stripped)

    # 1) exact id / number / title
    for s in tpl.sections:
        if s.id == ref_raw or s.number == ref_raw or s.title.lower() == ref_l:
            return s
    # 2) title matches the number-stripped ref, or normalized equality
    for s in tpl.sections:
        if s.title.lower() == ref_stripped or norm(s.title) in (nref, nstrip):
            return s
    # 3) leading number token matches, e.g. "1 Vision & objectives" -> section number 1
    m = re.match(r"\s*(\d+)", ref_raw)
    if m:
        for s in tpl.sections:
            if s.number == m.group(1):
                return s
    # 4) containment either direction (handles "Vision & objectives" ~ "Vision")
    for s in tpl.sections:
        t = s.title.lower()
        if t and (t in ref_l or ref_stripped in t or t in ref_stripped):
            return s
    # 5) loose normalized containment
    for s in tpl.sections:
        nt = norm(s.title)
        if nt and (nt in nref or nstrip in nt):
            return s
    return None


def _rank_sources(ts: TemplateSection, candidates: list, n: int = 5) -> list:
    """Rank wired sources by term overlap with the section, return the top n.
    Keeps the prompt focused once a library grows large (lightweight, no embeddings)."""
    import re
    sec_terms = set(re.findall(r"[a-z]{4,}",
                               (ts.title + " " + ts.purpose + " " + ts.drafting_guidance
                                + " " + ts.assessment_focus).lower()))

    def score(s):
        evidence_profile = " ".join(
            list(getattr(s, "key_facts", []) or [])
            + list(getattr(s, "proposal_themes", []) or [])
            + list(getattr(s, "evidence_snippets", []) or [])
            + list(getattr(s, "supports", []) or [])
        )
        txt = (s.title + " " + s.summary + " " + s.text_excerpt + " " +
               s.user_note + " " + evidence_profile).lower()
        terms = set(re.findall(r"[a-z]{4,}", txt))
        overlap = len(sec_terms & terms)
        strong = {"strong": 2, "medium": 1, "weak": 0}.get(s.strength, 1)
        profiled = 1 if (getattr(s, "key_facts", None) or getattr(s, "supports", None)) else 0
        return overlap * 2 + strong + profiled
    return sorted(candidates, key=score, reverse=True)[:n]


def build_style_block(project: Project, tpl) -> str:
    """Assemble the layered writing-style guidance shared by every drafting path
    (section drafts AND the interview live draft), so the EPSRC house style and
    the user's learned voice are applied consistently everywhere.

    Two layers, always in this order:
      1. EPSRC house style from the active template (funder requirements) —
         ALWAYS included so drafts follow EPSRC style even when the user has
         taught ATLAS a personal voice from a past proposal.
      2. The project's own voice (learned style rules, or free-form notes),
         layered on top of the EPSRC baseline.
    """
    style_layers: list[str] = []

    # Layer 1 — EPSRC house style (the template's style_notes). Non-negotiable
    # funder formatting/conventions; never dropped just because a custom voice exists.
    epsrc_house = (tpl.style_notes if tpl else "").strip()
    if epsrc_house:
        style_layers.append(
            "EPSRC HOUSE STYLE (funder requirements — always apply, even alongside "
            "any personal style below):\n" + epsrc_house)

    # Layer 2 — the project's own voice.
    if project.style_items:
        approved = [i for i in project.style_items
                    if i.get("approved", True) and i.get("rule","").strip()]
        if approved:
            # Group by category
            by_cat: dict = {}
            for item in approved:
                cat = item.get("category", "General")
                by_cat.setdefault(cat, []).append(item.get("rule",""))
            lines = [
                "╔══════════════════════════════════════════════════════════════╗",
                "║  MANDATORY WRITING STYLE — NON-NEGOTIABLE HARD CONSTRAINTS  ║",
                "╚══════════════════════════════════════════════════════════════╝",
                "",
                "These rules come from an approved reference proposal. You MUST follow every one,",
                "in addition to the EPSRC house style above (the two do not conflict — apply both).",
                "This proposal must sound as though it was written by the SAME PERSON as the",
                "reference proposal. A skilled reader should not be able to tell they are separate.",
                "",
                "FAILURE TO FOLLOW THESE RULES INVALIDATES THE DRAFT. Before completing, ",
                "re-read every sentence and verify it complies with the rules below.",
                "Do NOT make assumptions. Do NOT fall back to your own default style.",
                "",
            ]
            for cat, rules in by_cat.items():
                lines.append(f"▶ {cat.upper()}:")
                for r in rules:
                    lines.append(f"  • {r}")
                lines.append("")
            lines.append("END OF MANDATORY STYLE CONSTRAINTS — EVERYTHING ABOVE IS REQUIRED.")
            lines.append("═" * 62)
            style_layers.append("\n".join(lines))
    elif project.style_notes:
        style_layers.append(f"ADDITIONAL STYLE (follow this too):\n{project.style_notes}")

    return "\n\n".join(style_layers)


def _draft_context(project: Project, ws: Workspace, ts: TemplateSection) -> str:
    """Projection: assemble drafting context from the source-of-truth info
    sections at draft time. No separate stored copy to drift."""
    tpl = ws.get_template(project.active_template_id)
    style_block = build_style_block(project, tpl)

    parts = []
    if style_block:
        parts.append(style_block)
        parts.append("")   # blank line after the style block
    parts += [f"PROJECT: {project.title}", f"FUNDER/ROUTE: {project.route or 'n/a'}",
              f"SECTION: {ts.number} {ts.title}", f"PURPOSE: {ts.purpose}",
              f"GUIDANCE: {ts.drafting_guidance}"]
    parts += ["", "PRE-DRAFT REASONING CHECKLIST (use internally before writing; do not output as a checklist):",
              "- What does this section have to prove to the funder/reviewer?",
              "- Which claims are essential, and which source or project fact supports each claim?",
              "- Where information is missing, use a precise [PLACEHOLDER: ...] rather than inventing.",
              "- Make novelty, need, feasibility, impact, team capability, risk reduction and route to delivery explicit where relevant.",
              "- Avoid generic grant language; write in the approved template/style and keep the argument tight."]
    if ts.assessment_focus:
        parts.append(f"ASSESSED ON: {ts.assessment_focus} — make sure the draft addresses this.")
    if ts.word_limit:
        parts.append(f"WORD LIMIT: keep within about {ts.word_limit} words.")
    parts += ["CITATIONS: reference sources inline as (Author, Year). Never include web links. "
              "Never reproduce or closely paraphrase source text.", "", "SOURCE INFORMATION:"]
    for k in ts.source_keys:
        sec = project.info.get(k)
        parts.append(f"- [{k}] {sec.content.strip() if sec and sec.content else '(missing)'}")
    # unsupported claims caution
    unsup = [c.text for c in project.unsupported_claims()]
    if unsup:
        parts += ["", "CAUTION — these claims have NO linked evidence; do not state "
                  "them as established fact:"] + [f"- {t}" for t in unsup]
    # supporting sources: wired to this section, use-mode filtered, then ranked to top few
    from .models import UseMode
    wired = [s for s in project.sources.values()
             if (not s.info_keys or set(s.info_keys) & set(ts.source_keys))
             and s.use_mode != UseMode.do_not_use]
    relevant = _rank_sources(ts, wired, n=5)
    if relevant:
        parts += ["", "SUPPORTING MATERIAL — cite appropriately; NEVER reproduce or closely "
                  "paraphrase source text. Weak prior art is a limitation that motivates the "
                  "work, not support. Items marked CITE-ONLY may be referenced by citation "
                  "only — do not use their content."]
        role_label = {
            "gap": "GAP/limitation", "foundation": "FOUNDATION (build on)",
            "justification": "JUSTIFICATION", "evidence": "EVIDENCE (backs a claim)",
            "contrast": "CONTRAST (outperform)", "general": "background",
        }
        for s in relevant:
            cite = s.citation()
            roles_txt = " + ".join(role_label.get(r, r) for r in s.role_list())
            if s.cite_only:
                note = s.user_note or "(licensed — cite only)"
                parts.append(f"- [CITE-ONLY · {roles_txt}] {cite}: {note}")
            else:
                body = s.ai_context_text()
                prof = []
                if getattr(s, "supports", None):
                    prof.append("supports=" + ", ".join(s.supports[:6]))
                if getattr(s, "key_facts", None):
                    prof.append("key facts=" + "; ".join(s.key_facts[:4]))
                if getattr(s, "evidence_snippets", None):
                    prof.append("evidence snippets=" + "; ".join(s.evidence_snippets[:3]))
                prof_txt = (" | " + " | ".join(prof)) if prof else ""
                parts.append(f"- [{roles_txt} · "
                             f"{s.strength} · confidence={getattr(s, 'confidence', 'medium')}] "
                             f"{cite or s.title}{prof_txt}: {body}")
    return "\n".join(parts)




def _backup_before_change(ctx: Ctx, reason: str) -> None:
    if ctx.project:
        try:
            ctx.ws.create_project_backup(ctx.project, reason)
        except Exception:
            pass


def _strip_markdown_marks(text: str) -> str:
    import re
    text = re.sub(r"_\((.*?)\)_", r"\1", text)
    text = text.replace("**", "").replace("__", "")
    return text.strip()


def _review_flags(content: str) -> dict:
    """Parse the JSON section review where possible and return weak/medium flags."""
    import json, re
    flags = {"weak": [], "medium": [], "strong": []}
    if not content:
        return flags
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        # legacy text reviews: treat as a warning needing human decision
        flags["medium"].append("Unstructured review present — read before approval")
        return flags
    try:
        data = json.loads(m.group(0))
    except Exception:
        flags["medium"].append("Review could not be parsed — read manually")
        return flags
    for cat in data.get("categories", []) or []:
        name = str(cat.get("name", "Review category"))
        verdict = str(cat.get("verdict", "")).strip().lower()
        if verdict == "weak":
            flags["weak"].append(name)
        elif verdict == "medium":
            flags["medium"].append(name)
        elif verdict == "strong":
            flags["strong"].append(name)
    return flags

# ---- handlers ----

def _h_create_project(ctx: Ctx, a: CreateProjectArgs) -> ActionResult:
    p = ctx.ws.create_project(a.title, a.route, a.scheme, a.deadline)
    # EPSRC standard application is the default (and only) structure
    builtins = ctx.ws.list_templates()
    if builtins:
        p.active_template_id = builtins[0].id
        ctx.ws.save_project(p)
    return ActionResult(True, f"Created project '{p.title}' on the EPSRC standard "
                        "application structure (6 parts).", changed=True,
                        data={"project_id": p.id})

def _h_set_template(ctx: Ctx, a: SetTemplateArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project to set a template on.")
    tpl = ctx.ws.find_template_by_name(a.template_name)
    if not tpl:
        names = ", ".join(t.name for t in ctx.ws.list_templates())
        return ActionResult(False, f"No template matching '{a.template_name}'. Available: {names}")
    ctx.project.active_template_id = tpl.id
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "set_template", {"template": tpl.name})
    return ActionResult(True, f"Template set to '{tpl.name}' ({len(tpl.sections)} sections).",
                        changed=True)

def _h_save_info(ctx: Ctx, a: SaveInfoArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    sec = ctx.project.set_info(a.key, a.title or a.key.replace("_", " ").title(), a.content)
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "save_info", {"key": a.key, "chars": len(a.content)})
    return ActionResult(True, f"Saved information under '{sec.key}'.", changed=True)

def _h_add_evidence(ctx: Ctx, a: AddEvidenceArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    from .models import SourceRole
    try:
        role = SourceRole(a.role)
    except Exception:
        role = SourceRole.general
    s = Source(title=a.description[:80], kind=SourceKind.note, purpose=a.purpose,
               role=role, strength=a.strength, user_note=a.description,
               summary=a.description, filename="", path="")
    if a.source:
        s.user_note = f"{a.description} (source: {a.source})"
    ctx.project.sources[s.id] = s
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "add_source", {"id": s.id, "kind": "note"})
    return ActionResult(True, f"Added source {s.id}.", changed=True,
                        data={"evidence_id": s.id, "source_id": s.id})

def _h_tag_source(ctx: Ctx, a: TagSourceArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    s = ctx.project.sources.get(a.source_id)
    if not s:
        return ActionResult(False, f"No source {a.source_id}.")
    if a.purpose is not None:
        s.purpose = a.purpose
    if a.strength:
        s.strength = a.strength
    if a.roles is not None:
        from .models import SourceRole
        valid = [r for r in a.roles if r in {e.value for e in SourceRole}]
        s.roles = valid
        if valid:
            s.role = SourceRole(valid[0])   # keep the primary role in sync
    elif a.role:
        from .models import SourceRole
        try:
            s.role = SourceRole(a.role)
            s.roles = [a.role]
        except Exception:
            pass
    if a.use_mode:
        from .models import UseMode
        try:
            s.use_mode = UseMode(a.use_mode)
        except Exception:
            pass
    if a.note is not None:
        s.user_note = a.note
    if a.info_keys is not None:
        s.info_keys = [k for k in a.info_keys if k in set(INFO_KEYS)]
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "tag_source", {"id": s.id})
    return ActionResult(True, f"Updated source '{s.title}'.", changed=True)

def _h_list_sources(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project or not ctx.project.sources:
        return ActionResult(True, "No sources yet. Add notes, or upload papers/data/"
                            "images in the Source library.")
    lines = ["Source library:"]
    for s in ctx.project.sources.values():
        keys = ("  → feeds: " + ", ".join(s.info_keys)) if s.info_keys else ""
        lines.append(f"- [{s.kind.value}] {s.title} — {s.purpose or 'no purpose set'} "
                     f"({s.strength}){keys}  (id {s.id})")
    return ActionResult(True, "\n".join(lines))

def _h_delete_source(ctx: Ctx, a: DeleteSourceArgs) -> ActionResult:
    if not ctx.project or a.source_id not in ctx.project.sources:
        return ActionResult(False, "No such source.")
    s = ctx.project.sources.pop(a.source_id)
    for c in ctx.project.claims.values():
        if a.source_id in c.evidence_ids:
            c.evidence_ids.remove(a.source_id)
    try:
        if s.path and os.path.exists(s.path):
            os.remove(s.path)
    except Exception:
        pass
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "delete_source", {"id": a.source_id})
    return ActionResult(True, f"Deleted source '{s.title}'.", changed=True)

def _h_add_claim(ctx: Ctx, a: AddClaimArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    bad = [e for e in a.evidence_ids if e not in ctx.project.sources]
    if bad:
        return ActionResult(False, f"Unknown source ids: {bad}")
    status = a.support_status if a.support_status in {"unsupported", "weak", "supported", "not_needed"} else "unsupported"
    if a.evidence_ids and status == "unsupported":
        status = "supported"
    c = Claim(text=a.text, info_key=a.info_key, section_id=a.section_id,
              evidence_ids=a.evidence_ids, support_status=status, evidence_note=a.evidence_note)
    ctx.project.claims[c.id] = c
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "add_claim", {"id": c.id, "supported": c.supported})
    note = "" if c.supported else " (UNSUPPORTED — no source linked)"
    return ActionResult(True, f"Added claim {c.id}{note}.", changed=True, data={"claim_id": c.id})

def _h_link_claim(ctx: Ctx, a: LinkClaimArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    # Resolve the EXISTING claim: by stored ID first, then by exact text match —
    # so a caller that passes the claim's text (not its opaque ID) still updates
    # the existing claim. This handler never creates a new claim.
    c = ctx.project.claims.get(a.claim_id)
    if not c:
        key = (a.claim_id or "").strip().lower()
        matches = [cl for cl in ctx.project.claims.values()
                   if cl.text.strip().lower() == key]
        if len(matches) == 1:
            c = matches[0]
        elif len(matches) > 1:
            ids = ", ".join(m.id for m in matches)
            return ActionResult(False, f"Several claims have that exact text — link by "
                                       f"claim id instead: {ids}.")
    if not c:
        return ActionResult(False, f"Unknown claim {a.claim_id}.")
    if a.evidence_id not in ctx.project.sources:
        return ActionResult(False, f"Unknown source {a.evidence_id}.")
    if a.evidence_id not in c.evidence_ids:
        c.evidence_ids.append(a.evidence_id)
    c.support_status = "supported"
    from .models import _now
    c.updated_at = _now()
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "link_claim", {"claim": c.id, "source": a.evidence_id})
    return ActionResult(True, f"Cited source {a.evidence_id} for claim {c.id}.", changed=True)

def _h_delete_project(ctx: Ctx, a: DeleteProjectArgs) -> ActionResult:
    import shutil
    d = ctx.ws._proj_dir(a.project_id)
    if not d.exists():
        return ActionResult(False, "No such project.")
    if ctx.ws.get_active_id() == a.project_id:
        ctx.ws.set_active(None)
    shutil.rmtree(d, ignore_errors=True)
    return ActionResult(True, "Project permanently deleted.", changed=True)

def _h_draft_section(ctx: Ctx, a: SectionRefArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    _backup_before_change(ctx, "before_draft_section")
    ts = _resolve_section(ctx.project, ctx.ws, a.section)
    if not ts:
        return ActionResult(False, f"No template section matching '{a.section}'. "
                                   "Is a template set?")
    has_style = bool(ctx.project.style_items and
                     any(i.get("approved", True) and i.get("rule","")
                         for i in ctx.project.style_items))
    system = (
        "You are drafting a section of an EPSRC research proposal.\n\n"
        "The context opens with an EPSRC HOUSE STYLE block — these are funder "
        "requirements (citation convention, formatting, R4RI headings, page limits) "
        "and must always be honoured.\n\n"
        + ("CRITICAL: The context also contains MANDATORY WRITING STYLE constraints enclosed "
           "in ╔═╗ borders. You MUST follow every rule. They are not suggestions. "
           "They come from an approved reference proposal and the output MUST match "
           "that style, on top of the EPSRC house style. Check every sentence before "
           "completing the draft.\n\n"
           if has_style else "")
        + "CONTENT RULES:\n"
          "• Use ONLY the supplied source information — never invent facts.\n"
          "• Where key information is genuinely missing, write [PLACEHOLDER: needs ...].\n"
          "• Follow the section GUIDANCE and PURPOSE exactly.\n"
          "• Respect the word limit — within ±10% is acceptable.\n"
          "• Citations: (Author, Year) inline; all references go in the References section.\n"
          "• Never reproduce source text verbatim."
    )
    try:
        ctxt = _draft_context(ctx.project, ctx.ws, ts)
        res = ctx.router.generate(system=system,
            messages=[{"role": "user", "content": ctxt}], role="draft")
    except ProviderUnavailable:
        return ActionResult(False, "Drafting needs an LLM, but no provider is configured.")
    dv = ctx.project.add_draft(ts.id, res.text, res.provenance)
    ctx.project.reviews.pop(ts.id, None)
    if ts.id in ctx.project.approved:
        ctx.project.approved.remove(ts.id)
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "draft_section",
                     {"section": ts.id, "version": dv.version, "via": res.provenance})
    return ActionResult(True, f"Drafted '{ts.title}' (v{dv.version}, via {res.provenance}).",
                        changed=True, data={"section_id": ts.id})

_REVIEW_LEVEL_PROMPTS = {
    "standard": (
        "You are a balanced EPSRC peer reviewer conducting a rigorous but fair assessment."),
    "supportive": (
        "You are a constructive mentor helping improve this proposal. Acknowledge what is "
        "genuinely working well, but be honest about specific gaps and give concrete suggestions. "
        "Frame weaknesses as opportunities to strengthen the submission."),
    "harsh": (
        "You are a highly critical, skeptical EPSRC reviewer actively looking for weaknesses, "
        "gaps, and reasons to recommend rejection. Do not credit the obvious. "
        "Challenge every claim that lacks specific quantified evidence. Be direct."),
    "expert": (
        "You are a world-leading technical expert in the domain of this research. "
        "Focus on methodological rigour, technical depth, whether the approach is truly "
        "novel or merely incremental, and whether the team has the specific technical "
        "capability to deliver."),
    "panel_chair": (
        "You are an EPSRC prioritisation panel chair. Assess strategic fundability, "
        "EPSRC portfolio fit, whether ambition is commensurate with the proposed resources, "
        "and how this proposal would rank in head-to-head competition at panel. "
        "Think: 'Would I prioritise this over 20 other strong applications?'"),
}


def _h_review_section(ctx: Ctx, a: ReviewArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    ts = _resolve_section(ctx.project, ctx.ws, a.section)
    if not ts:
        return ActionResult(False, f"No section matching '{a.section}'.")
    draft = ctx.project.latest_draft(ts.id)
    if not draft:
        return ActionResult(False, f"'{ts.title}' has no draft to review yet.")
    level = (a.level or "standard").lower().strip()
    persona = _REVIEW_LEVEL_PROMPTS.get(level, _REVIEW_LEVEL_PROMPTS["standard"])
    level_label = {"standard": "Standard", "supportive": "Supportive",
                   "harsh": "Harsh", "expert": "Expert",
                   "panel_chair": "Panel chair"}.get(level, "Standard")
    try:
        res = ctx.router.generate(
            system=(
                f"{persona}\n\n"
                f"Assess the '{ts.title}' section. "
                f"Assessment focus: {ts.assessment_focus or 'EPSRC criteria'}.\n\n"
                "Use reviewer-style ratings: 'Weak', 'Medium', or 'Strong'.\n"
                "Weak = would materially harm fundability; Medium = useful but not decisive improvement; "
                "Strong = genuinely solid and should not be over-edited.\n\n"
                "Return ONLY valid JSON, no text outside it:\n"
                '{"categories":['
                '{"name":"Novelty","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Technical credibility","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Evidence strength","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Funder fit","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Risk handling","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Impact route","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Team capability","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Route to delivery/exploitation","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]},'
                '{"name":"Clarity and persuasiveness","verdict":"Weak|Medium|Strong","points":["specific issue or strength",...]}],'
                '"overall_verdict":"FUNDED LEVEL|NEARLY THERE|NEEDS WORK|NOT YET",'
                '"overall_summary":"2-3 sentence summary",'
                '"stop_signal":"ready_to_approve|fix_critical_then_stop|significant_work_needed",'
                '"recommendation":"One sentence: exactly what to fix next or whether to approve"}\n\n'
                "For every Weak or Medium category, include points in this pattern: "
                "Issue: ... Why it matters: ... Fix: ... . "
                "Only mark Strong when the section genuinely gives specific evidence and convincing logic."),
            messages=[{"role": "user",
                       "content": (f"Section: {ts.title} | Level: {level_label}\n"
                                   f"Word limit: {ts.word_limit or 'see guidance'} | "
                                   f"Words: {len(draft.content.split())}\n\n"
                                   f"DRAFT:\n{draft.content}")}],
            mode="single", role="review")
    except ProviderUnavailable:
        return ActionResult(False, "Review needs an LLM, but no provider is configured.")
    from .models import Review
    import json, re
    content = res.text.strip()
    m = re.search(r'\{.*\}', content, re.S)
    if m:
        try:
            json.loads(m.group(0))
            content = m.group(0)
        except Exception:
            pass
    ctx.project.reviews[ts.id] = Review(template_section_id=ts.id, content=content,
                                        provider_info=res.provenance)
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "review_section",
                     {"section": ts.id, "level": level})
    return ActionResult(True, f"Red-team review ready for '{ts.title}' [{level_label}].",
                        changed=True, data={"section_id": ts.id})

def _h_approve_section(ctx: Ctx, a: SectionRefArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    _backup_before_change(ctx, "before_approve_section")
    ts = _resolve_section(ctx.project, ctx.ws, a.section)
    if not ts:
        return ActionResult(False, f"No section matching '{a.section}'.")
    if not ctx.project.latest_draft(ts.id):
        return ActionResult(False, f"'{ts.title}' has no draft to approve.")
    if ts.id not in ctx.project.approved:
        ctx.project.approved.append(ts.id)
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "approve_section", {"section": ts.id})
    return ActionResult(True, f"Approved '{ts.title}'.", changed=True)

def _h_assemble(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    tpl = ctx.ws.get_template(ctx.project.active_template_id) if ctx.project.active_template_id else None
    if not tpl:
        return ActionResult(False, "No template set; cannot assemble.")
    lines = [f"# Case for Support — {ctx.project.title}", ""]
    missing = []
    for s in tpl.sections:
        head = f"## {s.number} {s.title}"
        d = ctx.project.latest_draft(s.id)
        if d and s.word_limit:
            wc = len(d.content.split())
            head += f"  _(±{wc}/{s.word_limit} words"
            head += "; OVER LIMIT)_" if wc > s.word_limit * 1.02 else ")_"
        lines.append(head)
        if d and s.id in ctx.project.approved:
            lines.append(d.content)
        elif d:
            lines.append(f"_(drafted, NOT YET APPROVED)_\n\n{d.content}")
            missing.append(f"{s.title} (unapproved)")
        else:
            lines.append(f"[PLACEHOLDER — {s.title} not drafted]")
            missing.append(f"{s.title} (no draft)")
        lines.append("")
    # auto-build references from paper sources if the section is otherwise empty
    refs = build_references(ctx.project)
    if refs and not ctx.project.latest_draft(
            next((s.id for s in tpl.sections if "reference" in s.title.lower()), "")):
        lines += ["## References", refs, ""]
    # non-narrative submission components
    comp_titles = {"justification_of_resources": "Justification of Resources",
                   "data_management_plan": "Data Management Plan",
                   "workplan_gantt": "Work plan & milestones",
                   "track_record": "Applicant & team capability"}
    appended = [(k, t) for k, t in comp_titles.items()
                if ctx.project.components.get(k) and ctx.project.components[k].content.strip()]
    if appended:
        lines += ["", "---", "# Supporting components", ""]
        for k, t in appended:
            lines += [f"## {t}", ctx.project.components[k].content, ""]
    from .storage import atomic_write_text
    out = ctx.ws._proj_dir(ctx.project.id) / "full_case_for_support.md"
    atomic_write_text(out, "\n".join(lines))
    ctx.ws.log_event(ctx.project.id, "assemble_cfs", {"missing": missing})
    msg = f"Assembled Case for Support to {out.name}."
    if missing:
        msg += f" {len(missing)} section(s) incomplete: {', '.join(missing)}."
    return ActionResult(True, msg, changed=True, data={"path": str(out), "missing": missing})

def _h_export_docx(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    # Refuse to export an all-placeholder document. Exporting with zero drafted
    # sections is never a real success — fail honestly instead of writing a DOCX
    # full of [PLACEHOLDER] markers and reporting it as done.
    tpl = ctx.ws.get_template(ctx.project.active_template_id) if ctx.project.active_template_id else None
    if tpl and not any(ctx.project.latest_draft(s.id) for s in tpl.sections):
        return ActionResult(False, "Nothing to export yet — no sections are drafted. "
                                   "Draft at least one section, then assemble and export.")
    md_path = ctx.ws._proj_dir(ctx.project.id) / "full_case_for_support.md"
    if not md_path.exists():
        return ActionResult(False, "Assemble the Case for Support first, then export.")
    try:
        from docx import Document  # type: ignore
        from docx.shared import Cm, Pt
        from docx.enum.text import WD_LINE_SPACING
    except Exception:
        return ActionResult(False, "python-docx not installed; run: python -m pip install python-docx")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)

    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(11)
    styles["Heading 1"].font.name = "Arial"
    styles["Heading 2"].font.name = "Arial"

    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip() == "---":
            continue
        if line.startswith("# "):
            title = _strip_markdown_marks(line[2:])
            doc.add_heading(title, level=0)
        elif line.startswith("## "):
            # Remove internal word-count notes from headings for a cleaner export.
            import re
            title = re.sub(r"\s+_\(.*?words.*?\)_", "", line[3:]).strip()
            doc.add_heading(_strip_markdown_marks(title), level=1)
        elif line.startswith("- ") or line.startswith("• "):
            par = doc.add_paragraph(_strip_markdown_marks(line[2:]), style="List Bullet")
            par.paragraph_format.space_after = Pt(3)
        else:
            par = doc.add_paragraph(_strip_markdown_marks(line))
            pf = par.paragraph_format
            pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
            pf.space_after = Pt(6)

    out = ctx.ws._proj_dir(ctx.project.id) / "full_case_for_support.docx"
    doc.save(str(out))
    ctx.ws.log_event(ctx.project.id, "export_docx", {"path": str(out)})
    return ActionResult(True, f"Exported clean DOCX: {out.name}.", changed=True, data={"path": str(out)})

def _h_archive(ctx: Ctx, a: ArchiveArgs) -> ActionResult:
    # destructive -> only reached after confirmation
    p = ctx.ws.load_project(a.project_id)
    if not p:
        return ActionResult(False, f"No project {a.project_id}.")
    p.archived = True
    ctx.ws.save_project(p)
    ctx.ws.log_event(p.id, "archive_project", {})
    if ctx.ws.get_active_id() == p.id:
        ctx.ws.set_active(None)
    return ActionResult(True, f"Archived project '{p.title}'.", changed=True)

def _h_list_templates(ctx: Ctx, a: Empty) -> ActionResult:
    tpls = ctx.ws.list_templates()
    lines = ["Available templates:"]
    for t in tpls:
        tag = "built-in" if t.builtin else "custom"
        lines.append(f"- {t.name}  ({tag}, {len(t.sections)} sections)")
    lines.append("Set one with e.g. 'use the RAPID template', or import one from a "
                 "successful proposal in the Templates panel.")
    return ActionResult(True, "\n".join(lines), data={"templates": [t.name for t in tpls]})

def _h_describe_template(ctx: Ctx, a: DescribeTemplateArgs) -> ActionResult:
    t = ctx.ws.find_template_by_name(a.template_name)
    if not t:
        names = ", ".join(x.name for x in ctx.ws.list_templates())
        return ActionResult(False, f"No template matching '{a.template_name}'. Have: {names}")
    lines = [f"{t.name} — {t.description or '(no description)'}",
             f"Style: {t.style_notes or '(none)'}", "Sections:"]
    for s in t.sections:
        src = ", ".join(s.source_keys) or "none"
        lines.append(f"  {s.number} {s.title} — {s.purpose} [draws on: {src}]")
    return ActionResult(True, "\n".join(lines))

def progress_report(ws: Workspace, project: Project) -> dict:
    """Deterministic 'where are we / what's next' — no LLM. This is what makes
    resuming days later coherent: status is computed from saved state, not memory."""
    tpl = ws.get_template(project.active_template_id) if project.active_template_id else None
    counts = {s.value: 0 for s in SectionStatus}
    rows, nexts = [], []
    total = 0
    if tpl:
        total = len(tpl.sections)
        for s in tpl.sections:
            stt = project.status_of(s)
            counts[stt.value] += 1
            missing = [k for k in s.source_keys
                       if not (project.info.get(k) and project.info[k].content.strip())]
            rows.append({"number": s.number, "title": s.title,
                         "status": stt.value, "missing": missing})
        for r in rows:
            if r["status"] == "ready_to_draft":
                nexts.append(f"Draft '{r['title']}'")
        for r in rows:
            if r["status"] == "drafted_needs_review":
                nexts.append(f"Review '{r['title']}'")
        for r in rows:
            if r["status"] == "reviewed_needs_decision":
                nexts.append(f"Approve or revise '{r['title']}'")
        for r in rows:
            if r["status"] == "needs_information" and r["missing"]:
                nexts.append(f"Add info for '{r['title']}' (needs: {', '.join(r['missing'])})")
    else:
        nexts.append("Choose a template (e.g. 'use the RAPID template')")
    unsupported = [c.text for c in project.unsupported_claims()]
    for t in unsupported:
        nexts.append(f"Link evidence to claim: {t}")
    pct = round(100 * counts["approved"] / total) if total else 0
    if tpl and total and counts["approved"] == total:
        nexts = ["Assemble & export the Case for Support"]

    lines = [f"{project.title} — {pct}% complete "
             f"({counts['approved']}/{total} sections approved)."]
    if tpl:
        lines.append(f"Drafted awaiting review: {counts['drafted_needs_review']} · "
                     f"reviewed awaiting decision: {counts['reviewed_needs_decision']} · "
                     f"still need information: {counts['needs_information']}.")
    if unsupported:
        lines.append(f"{len(unsupported)} unsupported claim(s).")
    if nexts:
        lines.append("Next:")
        lines += [f"  • {n}" for n in nexts[:6]]
    else:
        lines.append("Nothing outstanding — ready to assemble.")
    return {"title": project.title, "pct": pct, "total": total, "counts": counts,
            "rows": rows, "next_actions": nexts, "unsupported": unsupported,
            "summary": "\n".join(lines)}


def _h_list_projects(ctx: Ctx, a: Empty) -> ActionResult:
    projs = ctx.ws.list_projects()
    if not projs:
        return ActionResult(True, "No projects yet. Create one to begin.")
    active = ctx.ws.get_active_id()
    lines = ["Your projects:"]
    for p in projs:
        mark = "  (active)" if p["id"] == active else ""
        arch = " [archived]" if p.get("archived") else ""
        lines.append(f"- {p['title']}{mark}{arch}")
    return ActionResult(True, "\n".join(lines), data={"projects": projs})

def _h_open_project(ctx: Ctx, a: OpenProjectArgs) -> ActionResult:
    target = None
    for p in ctx.ws.list_projects():
        if p["id"] == a.project or a.project.strip().lower() in p["title"].lower():
            target = p
            break
    if not target:
        names = ", ".join(p["title"] for p in ctx.ws.list_projects()) or "none"
        return ActionResult(False, f"No project matching '{a.project}'. You have: {names}")
    ctx.ws.set_active(target["id"])
    proj = ctx.ws.load_project(target["id"])
    rep = progress_report(ctx.ws, proj)
    return ActionResult(True, f"Opened '{proj.title}'. Here's where we are:\n\n" + rep["summary"],
                        changed=True, data=rep)

def _h_progress(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(True, "No active project.")
    return ActionResult(True, progress_report(ctx.ws, ctx.project)["summary"],
                        data=progress_report(ctx.ws, ctx.project))

def _h_check_alignment(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    tpl = ctx.ws.get_template(ctx.project.active_template_id) if ctx.project.active_template_id else None
    if not tpl:
        return ActionResult(False, "No template set.")
    have = [(s, ctx.project.latest_draft(s.id)) for s in tpl.sections]
    have = [(s, d) for s, d in have if d]
    if len(have) < 2:
        return ActionResult(False, "Need at least two drafted sections to check alignment.")
    blob = "\n\n".join(f"## {s.number} {s.title}\n{d.content}" for s, d in have)
    try:
        res = ctx.router.generate(
            system="You are a proposal coherence reviewer. Check whether these sections are "
                   "mutually consistent: do objectives, methodology, work programme and impact "
                   "line up? Is terminology and naming consistent? Do any numbers or claims "
                   "conflict? Are promises in one section unsupported by the others? Are there "
                   "gaps or overlaps? List specific misalignments naming the sections, then a "
                   "one-line overall verdict (aligned / minor issues / significant issues).",
            messages=[{"role": "user", "content": blob}], mode="single", role="align")
    except ProviderUnavailable:
        return ActionResult(False, "Alignment check needs an LLM; none configured.")
    if ctx.mode == "advisory":
        ctx.ws.log_event(ctx.project.id, "check_alignment", {"sections": len(have), "saved": False})
        return ActionResult(True, "Cross-section alignment check (advisory mode — not saved):"
                            "\n\n" + res.text)
    from .storage import atomic_write_text
    out = ctx.ws._proj_dir(ctx.project.id) / "alignment_report.md"
    atomic_write_text(out, res.text)
    ctx.ws.log_event(ctx.project.id, "check_alignment", {"sections": len(have)})
    return ActionResult(True, "Cross-section alignment check (saved to alignment_report.md):\n\n"
                        + res.text, data={"path": str(out)})

def _editable(ctx: Ctx, t):
    """Return an editable (custom) version of t, duplicating a built-in and
    repointing the active project to the copy so edits take effect."""
    if not t.builtin:
        return t
    copy = ctx.ws.duplicate_as_custom(t)
    if ctx.project and ctx.project.active_template_id == t.id:
        ctx.project.active_template_id = copy.id
        ctx.ws.save_project(ctx.project)
    return copy

def _h_rename_template(ctx: Ctx, a: RenameTemplateArgs) -> ActionResult:
    t = ctx.ws.find_template_by_name(a.template_name)
    if not t:
        return ActionResult(False, f"No template matching '{a.template_name}'.")
    if t.builtin:
        copy = ctx.ws.duplicate_as_custom(t, a.new_name)
        if ctx.project and ctx.project.active_template_id == t.id:
            ctx.project.active_template_id = copy.id
            ctx.ws.save_project(ctx.project)
        return ActionResult(True, f"Built-in templates can't be renamed in place, so I made "
                            f"an editable copy named '{copy.name}'.", changed=True)
    old = t.name
    t.name = a.new_name
    ctx.ws.save_custom_template(t)
    return ActionResult(True, f"Renamed '{old}' to '{t.name}'.", changed=True)

def _h_add_template_note(ctx: Ctx, a: TemplateNoteArgs) -> ActionResult:
    t = ctx.ws.find_template_by_name(a.template_name)
    if not t:
        return ActionResult(False, f"No template matching '{a.template_name}'.")
    t = _editable(ctx, t)
    t.style_notes = (t.style_notes + "\n- " + a.note).strip() if t.style_notes else "- " + a.note
    ctx.ws.save_custom_template(t)
    return ActionResult(True, f"Added guidance to '{t.name}'. It will inform future drafts.",
                        changed=True)

def _h_revise_section(ctx: Ctx, a: ReviseArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    _backup_before_change(ctx, "before_revise_section")
    ts = _resolve_section(ctx.project, ctx.ws, a.section)
    if not ts:
        return ActionResult(False, f"No section matching '{a.section}'.")
    draft = ctx.project.latest_draft(ts.id)
    if not draft:
        return ActionResult(False, f"'{ts.title}' has no draft to revise yet.")
    guide = a.instructions.strip()
    if not guide:
        rev = ctx.project.reviews.get(ts.id)
        if not rev:
            return ActionResult(False, "Nothing to revise against — run a review first, or "
                                "tell me what to change.")
        guide = "Address these review points:\n" + rev.content
    _tpl = ctx.ws.get_template(ctx.project.active_template_id) if ctx.project.active_template_id else None
    _style = build_style_block(ctx.project, _tpl)
    try:
        res = ctx.router.generate(
            system=(_style + "\n\n" if _style else "")
                   + "Improve the EXISTING draft below. Keep what works and preserve its "
                   "content and length; change only what the guidance requires. Do NOT "
                   "regenerate from scratch and do not drop material. "
                   "The revision must still obey every style rule above.",
            messages=[{"role": "user",
                       "content": f"DRAFT:\n{draft.content}\n\nGUIDANCE:\n{guide}"}],
            role="revise")
    except ProviderUnavailable:
        return ActionResult(False, "Revising needs an LLM; none configured.")
    dv = ctx.project.add_draft(ts.id, res.text, res.provenance + " (revision)")
    if ts.id in ctx.project.approved:
        ctx.project.approved.remove(ts.id)
    ctx.ws.save_project(ctx.project)
    ctx.ws.log_event(ctx.project.id, "revise_section", {"section": ts.id, "version": dv.version})
    return ActionResult(True, f"Revised '{ts.title}' (now v{dv.version}, via {res.provenance}).",
                        changed=True, data={"section_id": ts.id})

def _h_update_project(ctx: Ctx, a: UpdateProjectArgs) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    p = ctx.project
    if a.title:
        p.title = a.title
    if a.route is not None:
        p.route = a.route
    if a.scheme is not None:
        p.scheme = a.scheme
    if a.deadline is not None:
        p.deadline = a.deadline
    ctx.ws.save_project(p)
    ctx.ws.log_event(p.id, "update_project", {})
    return ActionResult(True, f"Updated project details for '{p.title}'.", changed=True)

def build_references(project: Project) -> str:
    """A references list from paper sources, deduped by DOI/title."""
    seen, lines = set(), []
    for s in project.sources.values():
        if s.kind.value != "paper":
            continue
        key = (s.doi or s.title).lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(s.citation())
    return "\n".join(f"[{i+1}] {c}" for i, c in enumerate(sorted(lines)))


def epsrc_readiness(ws: Workspace, project: Project) -> dict:
    """Deterministic EPSRC coverage + submission checklist (no LLM)."""
    from .epsrc import ELIGIBILITY_REMINDERS
    tpl = ws.get_template(project.active_template_id) if project.active_template_id else None

    def has_info(k):
        s = project.info.get(k)
        return bool(s and s.content.strip())

    crit = []
    crit.append(("Vision: importance & ambition", has_info("topic") or has_info("objectives")))
    crit.append(("Impact embedded", has_info("impact")))
    crit.append(("National importance", has_info("national_importance")))
    crit.append(("Approach / methodology", has_info("methodology")))
    crit.append(("Capability to deliver", has_info("track_record")
                 or bool(project.components.get("track_record"))))
    crit.append(("Resources / Justification of Resources",
                 bool(project.components.get("justification_of_resources"))))
    crit.append(("Ethics & responsible innovation", has_info("ethics_rri")))
    crit.append(("Data management plan", bool(project.components.get("data_management_plan"))))
    crit.append(("Work plan & milestones", has_info("workplan")
                 or bool(project.components.get("workplan_gantt"))))
    crit.append(("References present", any(s.kind.value == "paper" for s in project.sources.values())
                 or has_info("references")))
    crit.append(("All claims evidence-backed", not project.unsupported_claims()))

    over = []
    if tpl:
        for s in tpl.sections:
            d = project.latest_draft(s.id)
            if d and s.word_limit and len(d.content.split()) > s.word_limit * 1.02:
                over.append(f"{s.title} ({len(d.content.split())}/{s.word_limit}w)")
    crit.append(("Within word limits", not over))

    return {"criteria": crit, "over_limit": over, "eligibility": ELIGIBILITY_REMINDERS}




def final_readiness_report(ws: Workspace, project: Project) -> dict:
    """Final pre-export gate: deterministic, conservative, no LLM required."""
    import re
    tpl = ws.get_template(project.active_template_id) if project.active_template_id else None
    checks = []
    warnings = []
    blockers = []
    rows = []

    def add(name: str, ok: bool, detail: str = "", severity: str = "blocker"):
        item = {"name": name, "ok": bool(ok), "detail": detail, "severity": severity}
        checks.append(item)
        if ok:
            return
        (warnings if severity == "warning" else blockers).append(item)

    add("Template selected", bool(tpl), "Choose a proposal template before final export.")
    if tpl:
        no_draft, unapproved, over_limit, placeholders = [], [], [], []
        for s in tpl.sections:
            d = project.latest_draft(s.id)
            text = d.content if d else ""
            wc = len(text.split()) if text else 0
            st = project.status_of(s).value
            row = {"section": s.title, "status": st, "words": wc, "limit": s.word_limit}
            rows.append(row)
            if not d:
                no_draft.append(s.title)
            elif s.id not in project.approved:
                unapproved.append(s.title)
            if d and s.word_limit and wc > s.word_limit * 1.02:
                over_limit.append(f"{s.title} ({wc}/{s.word_limit} words)")
            if text and re.search(r"\[PLACEHOLDER|TODO|TBC|XXX|NEEDS:", text, re.I):
                placeholders.append(s.title)
        add("All sections drafted", not no_draft, "; ".join(no_draft))
        add("All sections approved by user", not unapproved, "; ".join(unapproved))
        add("Within word limits", not over_limit, "; ".join(over_limit), severity="warning")
        add("No placeholders/TODO markers", not placeholders, "; ".join(placeholders))

    unsupported = [c.text for c in project.unsupported_claims()]
    add("No unsupported factual claims", not unsupported, "; ".join(unsupported[:8]))

    profiled = [s for s in project.sources.values() if s.key_facts or s.supports or s.evidence_snippets]
    add("Evidence library contains profiled sources", bool(profiled) or not project.sources,
        "Profile at least the key uploaded sources in the Sources tab.", severity="warning")

    weak, medium = [], []
    if tpl:
        for s in tpl.sections:
            rev = project.reviews.get(s.id)
            if not rev:
                if project.latest_draft(s.id):
                    medium.append(f"{s.title}: not reviewed")
                continue
            flags = _review_flags(rev.content)
            if flags["weak"]:
                weak.append(f"{s.title}: {', '.join(flags['weak'])}")
            if flags["medium"]:
                medium.append(f"{s.title}: {', '.join(flags['medium'])}")
    add("No Weak reviewer quality-gate ratings", not weak, "; ".join(weak))
    add("Reviewed sections have no unresolved Medium warnings", not medium, "; ".join(medium[:10]), severity="warning")

    add("Formal costing kept outside ATLAS", True,
        "ATLAS deliberately excludes formal costing. Confirm the budget separately in UCL Worktribe.")
    add("Human submission review still required", True,
        "AI output must be checked by the PI before submission.")

    if blockers:
        verdict = "Not ready"
    elif warnings:
        verdict = "Almost ready"
    else:
        verdict = "Ready"
    return {"verdict": verdict, "checks": checks, "blockers": blockers, "warnings": warnings, "sections": rows}


def _h_final_readiness(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    rep = final_readiness_report(ctx.ws, ctx.project)
    lines = [f"Final readiness: {rep['verdict']}"]
    for ch in rep["checks"]:
        mark = "✓" if ch["ok"] else ("⚠" if ch["severity"] == "warning" else "✗")
        detail = f" — {ch['detail']}" if ch.get("detail") else ""
        lines.append(f"  {mark} {ch['name']}{detail}")
    return ActionResult(True, "\n".join(lines), data=rep)

def _h_revise_style_guidance(ctx: Ctx, a: Empty) -> ActionResult:
    """Apply approved project style rules to the active template section guidance.

    This mirrors the Style-tab button but exposes it to chat/controller actions,
    so a request like "revise the style table" produces a real saved change.
    """
    if not ctx.project or not ctx.project.active_template_id:
        return ActionResult(False, "No active project/template. Open a project and choose a template first.")
    if not ctx.project.style_items:
        return ActionResult(False, "No approved style rules found. Extract and approve style rules in the Style tab first.")
    if not ctx.router.has_any:
        return ActionResult(False, "Revising style guidance needs an LLM provider.")
    tpl = ctx.ws.get_template(ctx.project.active_template_id)
    if not tpl:
        return ActionResult(False, "No active template found.")
    approved = [i for i in ctx.project.style_items if i.get("approved", True) and i.get("rule")]
    if not approved:
        return ActionResult(False, "No approved style rules to apply.")
    if tpl.builtin:
        tpl = ctx.ws.duplicate_as_custom(tpl)
        ctx.project.active_template_id = tpl.id
        ctx.ws.save_project(ctx.project)

    updated_sections = []
    changed = 0
    for ts in tpl.sections:
        section_key = ts.title.lower()
        relevant = [i for i in approved
                    if "all" in i.get("applies_to", ["all"])
                    or any(str(k).lower() in section_key for k in i.get("applies_to", []))]
        if not relevant:
            relevant = approved
        rel_style = "\n".join(f"[{i.get('category','')}] {i.get('rule','')}" for i in relevant)
        try:
            res = ctx.router.generate(
                system=(
                    "You are revising the drafting guidance/style table for one proposal section. "
                    "Keep all funder/template content requirements intact. Add concrete writing "
                    "instructions at the start so future drafts follow the approved style rules. "
                    "Do not remove technical requirements. Return only the revised guidance, max 250 words."),
                messages=[{"role": "user",
                           "content": (f"SECTION: {ts.title}\n\n"
                                       f"CURRENT GUIDANCE:\n{ts.drafting_guidance}\n\n"
                                       f"APPROVED STYLE RULES:\n{rel_style}")}],
                mode="single", role="revise_guidance")
            new_guidance = res.text.strip() or ts.drafting_guidance
        except Exception:
            new_guidance = ts.drafting_guidance
        if new_guidance != ts.drafting_guidance:
            changed += 1
        updated_sections.append(ts.model_copy(update={"drafting_guidance": new_guidance}))

    tpl.sections = updated_sections
    ctx.ws.save_custom_template(tpl)
    ctx.ws.log_event(ctx.project.id, "revise_guidance_for_style", {"sections": len(updated_sections), "from_chat": True})
    return ActionResult(True,
                        f"Updated the template/style guidance table for {len(updated_sections)} section(s) using the approved style rules. Changed {changed} section(s).",
                        changed=True, data={"sections": len(updated_sections), "changed": changed})

def _h_check_coverage(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    rep = epsrc_readiness(ctx.ws, ctx.project)
    lines = ["EPSRC readiness check:"]
    for name, ok in rep["criteria"]:
        lines.append(f"  {'✓' if ok else '✗'} {name}")
    if rep["over_limit"]:
        lines.append("Over word limit: " + ", ".join(rep["over_limit"]))
    lines.append("\nReminders (verify against your specific opportunity):")
    lines += [f"  • {r}" for r in rep["eligibility"]]
    return ActionResult(True, "\n".join(lines), data=rep)


def _h_review_epsrc(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    tpl = ctx.ws.get_template(ctx.project.active_template_id) if ctx.project.active_template_id else None
    if not tpl:
        return ActionResult(False, "No template set.")
    have = [(s, ctx.project.latest_draft(s.id)) for s in tpl.sections]
    have = [(s, d) for s, d in have if d]
    if not have:
        return ActionResult(False, "No drafted sections to review yet.")
    blob = "\n\n".join(f"## {s.number} {s.title}\n{d.content}" for s, d in have)
    try:
        res = ctx.router.generate(
            system="You are an EPSRC peer reviewer. Assess this application against EPSRC's "
                   "criteria: Vision (importance, ambition, national importance, impact); "
                   "Approach (feasibility, methodology, data management, ethics/RRI); Applicant "
                   "and team capability to deliver; Resources justification. For EACH "
                   "criterion give a score 1-6 (6 = outstanding) and 2-3 specific comments. End "
                   "with an overall recommendation (fund / fundable with changes / not yet).",
            messages=[{"role": "user", "content": blob}], mode="single", role="epsrc_review")
    except ProviderUnavailable:
        return ActionResult(False, "EPSRC review needs an LLM; none configured.")
    from .storage import atomic_write_text
    out = ctx.ws._proj_dir(ctx.project.id) / "epsrc_review.md"
    if ctx.mode != "advisory":
        atomic_write_text(out, res.text)
    ctx.ws.log_event(ctx.project.id, "review_epsrc", {"sections": len(have)})
    return ActionResult(True, "EPSRC-style review (scored against the criteria):\n\n" + res.text)


def _h_interview_questions(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(False, "No active project.")
    try:
        res = ctx.router.generate(
            system="Generate 8 challenging questions an EPSRC interview/prioritisation panel "
                   "would likely ask about this proposal, grouped by theme (vision & importance, "
                   "approach & feasibility, capability, resources and deliverability). Be specific "
                   "to the project.",
            messages=[{"role": "user", "content": ctx.router and
                       (lambda p: f"Title: {p.title}\nNovelty: "
                        f"{(p.info.get('novelty').content if p.info.get('novelty') else '')}\n"
                        f"Objectives: {(p.info.get('objectives').content if p.info.get('objectives') else '')}")(ctx.project)}],
            mode="single", role="interview_qs")
    except ProviderUnavailable:
        return ActionResult(False, "Needs an LLM; none configured.")
    return ActionResult(True, "Likely panel questions to rehearse:\n\n" + res.text)


def _h_status(ctx: Ctx, a: Empty) -> ActionResult:
    if not ctx.project:
        return ActionResult(True, "No active project.", data={})
    return ActionResult(True, "Status compiled.", data=project_status(ctx.ws, ctx.project))


# ---- registry ----

@dataclass
class ActionSpec:
    name: str
    description: str
    args_model: Type[BaseModel]
    handler: Callable[[Ctx, BaseModel], ActionResult]
    destructive: bool = False
    requires_llm: bool = False
    cost: str = "none"   # none | low | high
    readonly: bool = False   # true = never mutates the user's proposal/state


REGISTRY: dict[str, ActionSpec] = {s.name: s for s in [
    ActionSpec("create_project", "Create a new proposal project and make it active.",
               CreateProjectArgs, _h_create_project),
    ActionSpec("list_projects", "List the user's saved proposal projects.",
               Empty, _h_list_projects, readonly=True),
    ActionSpec("open_project", "Open/resume a saved project and report where it stands.",
               OpenProjectArgs, _h_open_project, readonly=True),
    ActionSpec("update_project", "Edit the active project's title/route/scheme/deadline.",
               UpdateProjectArgs, _h_update_project),
    ActionSpec("progress", "Report progress: what's done, what's next, what's blocked.",
               Empty, _h_progress, readonly=True),
    ActionSpec("check_alignment", "Check whether drafted sections are mutually consistent.",
               Empty, _h_check_alignment, requires_llm=True, cost="high", readonly=True),
    ActionSpec("set_template", "Choose the Case-for-Support template for the active project.",
               SetTemplateArgs, _h_set_template),
    ActionSpec("list_templates", "List the available Case-for-Support templates.",
               Empty, _h_list_templates, readonly=True),
    ActionSpec("describe_template", "Show the sections and style of a named template.",
               DescribeTemplateArgs, _h_describe_template, readonly=True),
    ActionSpec("rename_template", "Rename a template (built-ins become an editable copy).",
               RenameTemplateArgs, _h_rename_template),
    ActionSpec("add_template_note", "Add a reusable style/guidance lesson to a template.",
               TemplateNoteArgs, _h_add_template_note),
    ActionSpec("save_info", "Save/update a piece of project information (source of truth).",
               SaveInfoArgs, _h_save_info),
    ActionSpec("add_evidence", "Record a quick evidence note (a source).",
               AddEvidenceArgs, _h_add_evidence),
    ActionSpec("list_sources", "List the project's source library (papers, data, notes).",
               Empty, _h_list_sources, readonly=True),
    ActionSpec("tag_source", "Set a source's purpose, strength, or which sections it feeds.",
               TagSourceArgs, _h_tag_source),
    ActionSpec("delete_source", "Remove a source from the library.",
               DeleteSourceArgs, _h_delete_source),
    ActionSpec("add_claim", "Record a claim, optionally linked to sources as evidence.",
               AddClaimArgs, _h_add_claim),
    ActionSpec("link_claim", "Cite a source as evidence for a claim.", LinkClaimArgs, _h_link_claim),
    ActionSpec("delete_project", "Permanently delete a project (destructive).",
               DeleteProjectArgs, _h_delete_project, destructive=True),
    ActionSpec("draft_section", "Draft a final-template section from source information.",
               SectionRefArgs, _h_draft_section, requires_llm=True, cost="high"),
    ActionSpec("review_section", "Red-team review a drafted section. Level options: "
               "standard|supportive|harsh|expert|panel_chair.",
               ReviewArgs, _h_review_section, requires_llm=True, cost="low"),
    ActionSpec("revise_section", "Revise an existing draft against its review or your "
               "instructions (improves, does not regenerate).",
               ReviseArgs, _h_revise_section, requires_llm=True, cost="high"),
    ActionSpec("approve_section", "Approve a drafted section.", SectionRefArgs, _h_approve_section),
    ActionSpec("assemble_cfs", "Assemble approved sections into the Case for Support.",
               Empty, _h_assemble),
    ActionSpec("export_docx", "Export the assembled Case for Support to DOCX.",
               Empty, _h_export_docx),
    ActionSpec("check_coverage", "EPSRC readiness check: coverage of the assessment criteria, "
               "submission checklist and eligibility reminders.",
               Empty, _h_check_coverage, readonly=True),
    ActionSpec("final_readiness", "Final pre-export gate: approved sections, placeholders, unsupported claims, reviewer ratings, word limits and Worktribe reminder.",
               Empty, _h_final_readiness, readonly=True),
    ActionSpec("revise_style_guidance", "Apply approved project style rules to the active template section guidance/style table. Use this when the user asks to revise, align, update or apply the style table/guidance.",
               Empty, _h_revise_style_guidance, requires_llm=True, cost="high"),
    ActionSpec("review_epsrc", "Review the drafted application as an EPSRC peer reviewer, "
               "scoring each criterion 1-6.", Empty, _h_review_epsrc, requires_llm=True, cost="high"),
    ActionSpec("interview_questions", "Generate likely EPSRC panel/interview questions to "
               "rehearse.", Empty, _h_interview_questions, requires_llm=True, cost="low"),
    ActionSpec("archive_project", "Archive a project (destructive).",
               ArchiveArgs, _h_archive, destructive=True),
    ActionSpec("status", "Report the current project state.", Empty, _h_status, readonly=True),
]}


def controller_tools() -> list[dict]:
    """Tool schemas for the controller LLM, generated from the registry."""
    tools = []
    for spec in REGISTRY.values():
        schema = spec.args_model.model_json_schema()
        schema.pop("title", None)
        tools.append({"name": spec.name, "description": spec.description,
                      "input_schema": schema})
    return tools


def execute(ctx: Ctx, name: str, raw_args: dict) -> ActionResult:
    """Validate args against the schema, then run. Validation failure is a real,
    reported failure -- never a silent no-op."""
    spec = REGISTRY.get(name)
    if not spec:
        return ActionResult(False, f"Unknown action '{name}'.")
    try:
        args = spec.args_model.model_validate(raw_args or {})
    except Exception as e:
        return ActionResult(False, f"Invalid arguments for '{name}': {e}")
    if spec.requires_llm and not ctx.router.has_any:
        return ActionResult(False, f"'{name}' needs an LLM provider, none configured.")
    try:
        return spec.handler(ctx, args)
    except Exception as e:
        # never crash the app on a provider/runtime error — report it
        msg = str(e)
        low = msg.lower()
        if "rate" in low:
            hint = " (rate limit — wait and retry)"
        elif "model" in low and "not" in low:
            hint = " (check the model id in Models & control)"
        elif "no module named" in low:
            hint = " (install missing package with: python -m pip install -r requirements.txt)"
        elif "permission" in low:
            hint = " (permission problem — check the folder is writable)"
        else:
            hint = ""
        return ActionResult(False, f"'{name}' failed: {type(e).__name__}: {msg[:160]}{hint}")


def project_status(ws: Workspace, project: Project) -> dict:
    tpl = ws.get_template(project.active_template_id) if project.active_template_id else None
    sections = []
    if tpl:
        for s in tpl.sections:
            sections.append({"id": s.id, "number": s.number, "title": s.title,
                             "status": project.status_of(s).value})
    return {
        "title": project.title,
        "route": project.route,
        "template": tpl.name if tpl else None,
        "info_keys": sorted(project.info.keys()),
        "sources": len(project.sources),
        "claims": len(project.claims),
        "unsupported_claims": [c.text for c in project.unsupported_claims()],
        "source_profiles": sum(1 for s in project.sources.values()
                                if getattr(s, "supports", None) or getattr(s, "key_facts", None)),
        "strong_sources": sum(1 for s in project.sources.values()
                              if getattr(s, "strength", "") == "strong"),
        "sections": sections,
    }
