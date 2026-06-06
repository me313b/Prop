"""
Data model.

Key decisions carried over from the review:

1. Stable opaque IDs. Every section/evidence/claim gets a UUID-derived id at
   creation. IDs are NEVER derived from titles or numbers, because those are
   user-editable; deriving ids from them would orphan drafts/reviews on rename.

2. Single source of truth for content. The project's `info` sections hold the
   actual gathered knowledge. Templates only *map onto* that content via
   `source_keys`. There is no second, independently-editable copy of the text
   to drift out of sync -- "template-specific notes" are produced as a projection
   at draft time, never stored as a rival source.

3. Versioned drafts. Approving or redrafting never destroys a prior draft; we
   append a new version. That, not a confirmation prompt, is the real protection
   against silently overwriting approved content.

4. Claims are structurally linked to evidence. `Claim.evidence_ids` is the link;
   "unsupported" is a structural fact (zero links), not an LLM opinion.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class SectionStatus(str, Enum):
    needs_information = "needs_information"
    ready_to_draft = "ready_to_draft"
    drafted_needs_review = "drafted_needs_review"
    reviewed_needs_decision = "reviewed_needs_decision"
    approved = "approved"


# --- the single source of truth: gathered information ---------------------


class InfoSection(BaseModel):
    """A unit of gathered knowledge about the project (funder-agnostic)."""
    id: str = Field(default_factory=lambda: _new_id("info"))
    key: str                      # stable human key, e.g. "novelty", "impact"
    title: str
    content: str = ""
    updated_at: str = Field(default_factory=_now)


# --- templates: structure that maps onto the information ------------------


class TemplateSection(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("ts"))
    number: str = ""              # display only, editable
    title: str                    # display only, editable
    purpose: str = ""
    drafting_guidance: str = ""
    source_keys: list[str] = Field(default_factory=list)  # -> InfoSection.key
    word_limit: int = 0           # 0 = no limit; verify against the specific call
    assessment_focus: str = ""    # what this section is assessed on


class ComponentDoc(BaseModel):
    """A non-narrative submission component (JoR, DMP, work plan, track record)."""
    key: str
    title: str
    content: str = ""
    updated_at: str = Field(default_factory=_now)


class CostItem(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("cost"))
    category: str                 # full economic cost category
    description: str = ""
    amount: float = 0.0           # full economic cost, GBP
    justification: str = ""


class Partner(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("ptn"))
    name: str
    role: str = ""
    contribution: str = ""
    letter: bool = False          # letter of support received?


class Template(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("tpl"))
    name: str
    builtin: bool = False
    description: str = ""
    style_notes: str = ""
    sections: list[TemplateSection] = Field(default_factory=list)


# --- evidence & claims (structurally linked) ------------------------------


# --- sources (unified: a typed note OR an ingested file) ------------------


class SourceKind(str, Enum):
    note = "note"
    paper = "paper"
    document = "document"
    data = "data"
    image = "image"


class SourceRole(str, Enum):
    """How a source functions in the argument — drives how drafting cites it."""
    gap = "gap"                  # weak/dated prior art cited to motivate the work
    foundation = "foundation"    # strong work we build on / extend
    justification = "justification"  # why the research is necessary
    evidence = "evidence"        # backs a specific claim (often the user's own data)
    contrast = "contrast"        # competing approach we outperform
    general = "general"


class UseMode(str, Enum):
    """Copyright/use policy for a source — governs what may reach an LLM."""
    open_access = "open_access"                  # abstract + OA text usable as context
    metadata_abstract = "metadata_abstract"      # metadata + abstract; cite, don't copy
    licensed_metadata_only = "licensed_metadata_only"  # citation + user notes ONLY
    user_owned = "user_owned"                    # the user's own material; full use
    internal_doc = "internal_doc"                # previous proposal/internal; full use
    do_not_use = "do_not_use"                    # excluded from all AI context


# use-modes whose extracted/abstract text may be sent to an LLM as drafting context
_AI_TEXT_MODES = {UseMode.open_access, UseMode.metadata_abstract,
                  UseMode.user_owned, UseMode.internal_doc}


class Source(BaseModel):
    """Any supporting material: a quick typed note, an uploaded file, or a paper
    found via literature search. `purpose` records intended use; `role` its function
    in the argument; `use_mode` the copyright policy; `info_keys` wire it to sections."""
    id: str = Field(default_factory=lambda: _new_id("src"))
    title: str
    kind: SourceKind = SourceKind.note
    purpose: str = ""
    role: SourceRole = SourceRole.general    # primary role (drives drafting/ranking)
    # A source can play more than one role in the argument. `roles` holds the full
    # set; `role` above stays as the primary (= roles[0]) for all existing logic.
    roles: list[str] = Field(default_factory=list)
    use_mode: UseMode = UseMode.user_owned
    info_keys: list[str] = Field(default_factory=list)
    # Non-committal recommendation of which EPSRC sections this source suits, with
    # a short rationale per key. Surfaced for the user to approve/edit; only when
    # they approve does it become info_keys above. {info_key: "why"}.
    suggested_info_keys: dict[str, str] = Field(default_factory=dict)
    # Non-committal proposal of role(s) for this source. {role_value: "why"}.
    suggested_roles: dict[str, str] = Field(default_factory=dict)
    # Non-committal proposal for purpose/use_mode (and their rationale), shown
    # pre-filled for the user to confirm or change. Keys: purpose, use_mode,
    # purpose_why, use_mode_why. Cleared once the user saves tags.
    suggested_meta: dict[str, str] = Field(default_factory=dict)
    strength: str = "medium"
    user_note: str = ""
    summary: str = ""
    text_excerpt: str = ""
    filename: str = ""
    path: str = ""              # project-local stored copy
    original_path: str = ""     # original local path, if imported from a folder
    file_sha256: str = ""       # used to skip duplicates during auto-ingest
    extracted_assets: list[str] = Field(default_factory=list)  # PDF/PPTX images saved locally

    # Proposal-focused evidence profile. These lightweight fields make each source usable
    # as evidence rather than just as stored text. They are optional/backwards-compatible
    # with older projects and can be filled automatically by deterministic heuristics or
    # by the LLM-based “Profile as evidence” action in the Sources tab.
    key_facts: list[str] = Field(default_factory=list)
    proposal_themes: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    supports: list[str] = Field(default_factory=list)  # novelty, need, feasibility, impact, capability, risk, exploitation
    confidence: str = "medium"
    source_quality_note: str = ""
    profile_updated_at: str = ""

    # bibliographic (for literature-search items)
    authors: str = ""
    year: str = ""
    venue: str = ""
    doi: str = ""
    url: str = ""

    def role_list(self) -> list[str]:
        """All roles this source plays, primary first. Falls back to the single
        `role` for sources saved before multi-role existed."""
        seen, out = set(), []
        for r in ([self.role.value] + list(self.roles or [])):
            if r and r not in seen:
                seen.add(r); out.append(r)
        return out

    def citation(self) -> str:
        bits = []
        if self.authors:
            bits.append(self.authors)
        if self.year:
            bits.append(f"({self.year})")
        bits.append(self.title)
        if self.venue:
            bits.append(self.venue)
        if self.doi:
            bits.append(f"doi:{self.doi}")
        return ". ".join(b for b in bits if b)

    def ai_context_text(self) -> str:
        """Text this source may contribute to an LLM drafting prompt (after gating).
        Licensed/do-not-use never expose publisher text — only the user's own note.
        A structured summary (if present) is used IN FULL with no truncation."""
        if self.use_mode == UseMode.do_not_use:
            return ""
        if self.use_mode == UseMode.licensed_metadata_only:
            return self.user_note  # citation handled separately; never publisher text
        if self.summary:
            return self.summary           # full structured summary, no limit
        if self.user_note:
            return self.user_note
        return self.text_excerpt[:600]    # last-resort fallback only

    @property
    def cite_only(self) -> bool:
        return self.use_mode in (UseMode.licensed_metadata_only,)


class Claim(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("clm"))
    text: str
    info_key: Optional[str] = None       # which info section it belongs to
    section_id: Optional[str] = None     # template section where the claim appears
    evidence_ids: list[str] = Field(default_factory=list)  # -> Source ids
    support_status: str = "unsupported"  # unsupported|weak|supported|not_needed
    evidence_note: str = ""             # why the evidence is/is not enough
    auto_extracted: bool = False        # created by extract_claims_from_section (vs manual)
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)

    @property
    def supported(self) -> bool:
        return len(self.evidence_ids) > 0 or self.support_status == "not_needed"


# --- drafts (versioned, never overwritten) --------------------------------


class DraftVersion(BaseModel):
    version: int
    content: str
    created_at: str = Field(default_factory=_now)
    provider_info: str = ""       # which model(s) produced it


class Review(BaseModel):
    template_section_id: str
    content: str
    created_at: str = Field(default_factory=_now)
    provider_info: str = ""
    # Deferred per-point triage: maps a stable point key ("ci:pi") to the user's
    # decision — "accepted" (act on it in the next revision) or "rejected"
    # (consciously dismissed). Absent = undecided. Persisted, so triage survives
    # reloads and a revision only acts on points the user accepted.
    decisions: dict[str, str] = Field(default_factory=dict)


# --- the project: one transactional JSON document -------------------------


class Project(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("proj"))
    title: str
    route: str = ""               # funder / call
    scheme: str = ""
    deadline: str = ""
    style_notes: str = ""         # free-form style notes (legacy)
    style_items: list[dict] = Field(default_factory=list)  # approved structured style rules
    created_at: str = Field(default_factory=_now)
    archived: bool = False

    active_template_id: Optional[str] = None

    # source of truth
    info: dict[str, InfoSection] = Field(default_factory=dict)   # key -> section

    # drafting / review state, keyed by stable template-section id
    drafts: dict[str, list[DraftVersion]] = Field(default_factory=dict)
    reviews: dict[str, Review] = Field(default_factory=dict)
    approved: list[str] = Field(default_factory=list)

    # sources (evidence + uploaded material, unified)
    sources: dict[str, Source] = Field(default_factory=dict)
    claims: dict[str, Claim] = Field(default_factory=dict)

    # EPSRC submission components, costing and partners
    components: dict[str, ComponentDoc] = Field(default_factory=dict)
    costs: list[CostItem] = Field(default_factory=list)
    partners: list[Partner] = Field(default_factory=list)

    # ---- convenience accessors ----

    def set_info(self, key: str, title: str, content: str) -> InfoSection:
        sec = self.info.get(key)
        if sec is None:
            sec = InfoSection(key=key, title=title, content=content)
            self.info[key] = sec
        else:
            sec.title = title or sec.title
            sec.content = content
            sec.updated_at = _now()
        return sec

    def latest_draft(self, ts_id: str) -> Optional[DraftVersion]:
        versions = self.drafts.get(ts_id) or []
        return versions[-1] if versions else None

    def add_draft(self, ts_id: str, content: str, provider_info: str = "") -> DraftVersion:
        versions = self.drafts.setdefault(ts_id, [])
        dv = DraftVersion(version=len(versions) + 1, content=content,
                          provider_info=provider_info)
        versions.append(dv)
        return dv

    def status_of(self, ts: TemplateSection) -> SectionStatus:
        if ts.id in self.approved:
            return SectionStatus.approved
        if ts.id in self.reviews:
            return SectionStatus.reviewed_needs_decision
        if self.latest_draft(ts.id):
            return SectionStatus.drafted_needs_review
        # enough information to draft?
        if ts.source_keys and all(
            (self.info.get(k) and self.info[k].content.strip()) for k in ts.source_keys
        ):
            return SectionStatus.ready_to_draft
        return SectionStatus.needs_information

    def unsupported_claims(self) -> list[Claim]:
        return [c for c in self.claims.values() if not c.supported]
