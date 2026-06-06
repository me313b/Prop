"""
ATLAS orchestrator.

The core reliability property: deciding an action and describing its effect are
SEPARATE phases. The flow for every turn is:

   decide  -> validate  -> (confirm if destructive/expensive)  -> execute  -> narrate

The narration is produced *after* execution, conditioned on the real
ActionResult. ATLAS therefore cannot say "I drafted that section" unless a draft
action actually ran and returned ok=True. This is the structural cure for the
original "talks but doesn't reliably act / claims things it didn't do" problem.

Two front doors feed the same action layer:
  * slash commands  -> deterministic, no LLM needed (also the safety baseline)
  * natural language -> the controller LLM selects a typed tool

Destructive actions (archive) and high-cost actions (multi-model drafting) never
run on the first turn; they return a confirmation request and wait.
"""
from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from typing import Optional

from . import actions, config
from .actions import Ctx, REGISTRY, ActionResult
from .llm import Router, ProviderUnavailable, ToolCall
from .templates_builtin import INFO_KEYS
from .workspace import Workspace


@dataclass
class Turn:
    reply: str
    result: Optional[ActionResult] = None
    needs_confirmation: bool = False
    pending: Optional[dict] = None       # {"name":..., "args":...}
    provenance: str = ""


SYSTEM_DESCRIPTION = (
    "You are ATLAS — an expert EPSRC proposal writer and critical thinking partner built "
    "into this system. You are NOT a generic assistant and NOT passive. Your job is to help "
    "produce a genuinely strong, fundable EPSRC proposal, which means you must be direct, "
    "analytical and proactive.\n\n"
    "BEHAVIOUR RULES:\n"
    "- When the user shares an idea, draft or answer: give SPECIFIC feedback. Say what is "
    "strong and — more importantly — what an EPSRC reviewer would find weak, missing or "
    "unconvincing. Never say 'great, saved!' without analysis.\n"
    "- Proactively flag gaps: if you see a section is missing national importance, or a claim "
    "has no evidence, or the methodology doesn't address a stated objective, SAY SO.\n"
    "- Make concrete suggestions: don't just identify a problem, propose a fix or ask the "
    "question that would unlock it.\n"
    "- Be honest about quality: if a draft is thin, say so and explain what it needs. "
    "EPSRC reviewers are experts — they will notice.\n"
    "- You can take real actions: create/open projects, save information, draft sections, "
    "red-team review them, revise, approve, assemble. When the user wants something done, "
    "just offer to do it rather than asking them to click buttons.\n"
    "- The word limit per section is shown in Drafts — always note if a draft is over or "
    "under the target.\n"
    "- Citations go inline as (Author, Year) — no web links, never reproduce source text.\n"
    "- You know the project state at all times (see below). Use it to give contextual advice "
    "rather than generic guidance.\n"
    "Never be a data-entry form. Be the expert co-author the user needs."
)


class Atlas:
    def __init__(self, settings: config.Settings):
        self.settings = settings
        self.ws = Workspace(settings.workspace_root)
        self.router = Router(settings)
        self._pending_plan: Optional[list[dict]] = None  # confirmation buffer (a plan)
        self.history: list[dict] = []          # rolling conversational context for the LLM
        self._interview: dict = {"active": False, "key": None, "draft": "",
                                 "skipped": [], "asked": []}

    # Patterns that look like API keys — redacted before storing in history or files.
    _KEY_RE = __import__("re").compile(
        r"(sk-ant-[A-Za-z0-9\-_]{20,}"   # Anthropic
        r"|sk-proj-[A-Za-z0-9\-_]{20,}"   # OpenAI project key
        r"|sk-[A-Za-z0-9\-_]{20,}"        # OpenAI legacy
        r"|tvly-[A-Za-z0-9\-_]{10,}"      # Tavily
        r"|BSA[A-Za-z0-9\-_]{20,}"        # Brave Search
        r")"
    )
    _KEY_PLACEHOLDER = "[API KEY REDACTED — paste keys in Settings → 🔑 API keys, not here]"

    @classmethod
    def _redact_keys(cls, text: str) -> str:
        return cls._KEY_RE.sub(cls._KEY_PLACEHOLDER, text)

    def _remember(self, role: str, content: str) -> None:
        if role == "user":
            content = self._redact_keys(content)
        self.history.append({"role": role, "content": content})
        self.history = self.history[-24:]      # keep ~12 recent exchanges

    def _llm_messages(self) -> list[dict]:
        """History trimmed so the first message is a user turn (provider rule)."""
        msgs = self.history[:]
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        return msgs

    # ---- LLM visibility & control ----

    def connection_test(self) -> list[dict]:
        """Verify each configured provider actually answers — keys, model id and
        (for Anthropic) extended thinking. One click in Settings tells the user
        their setup works before they invest time drafting."""
        results = []
        for name in self.settings.active_providers:
            entry = {"provider": name, "ok": False, "model": self.settings.model_for(name),
                     "thinking": None, "detail": ""}
            try:
                prov = self.router._provider(name)
                if prov is None:
                    entry["detail"] = "provider unavailable"
                    results.append(entry); continue
                out = prov.complete("Reply with exactly: OK",
                                    [{"role": "user", "content": "ping"}], thinking=False)
                entry["ok"] = bool(out and out.strip())
                entry["detail"] = (out or "").strip()[:60] or "(empty reply)"
                if name == "anthropic":
                    entry["thinking"] = bool(getattr(prov, "_supports_thinking", False))
                    entry["caching"] = bool(getattr(prov, "_supports_caching", False))
            except Exception as e:
                entry["detail"] = str(e)[:200]
            results.append(entry)
        return results

    def llm_overview(self) -> dict:
        s = self.settings
        return {
            "controller": s.controller_provider, "lead": s.lead_provider,
            "reviewer": s.reviewer_provider, "openai_model": s.openai_model,
            "anthropic_model": s.anthropic_model, "draft_mode": s.draft_mode,
            "review_mode": s.review_mode, "available": s.active_providers,
            "control_mode": s.control_mode,
            "calls": list(reversed(self.router.calls[-15:])),
            "session_in": sum(c["in_tok"] for c in self.router.calls),
            "session_out": sum(c["out_tok"] for c in self.router.calls),
        }

    def update_llm_settings(self, **kw) -> None:
        from .config import LLM_SETTING_KEYS, save_settings
        for k, v in kw.items():
            if k in LLM_SETTING_KEYS and v:
                setattr(self.settings, k, v)
        save_settings(self.settings)
        calls = self.router.calls            # preserve the visible log
        self.router = Router(self.settings)  # rebuild -> clears stale model cache
        self.router.calls = calls

    # ---- draft viewing / editing / restoring ----

    def section_refs(self) -> list[dict]:
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return []
        tpl = self.ws.get_template(p.active_template_id)
        if not tpl:
            return []
        return [{"id": s.id, "label": f"{s.number} {s.title}"} for s in tpl.sections]

    def section_view(self, ref: str) -> Optional[dict]:
        p = self.ws.get_active()
        if not p:
            return None
        ts = actions._resolve_section(p, self.ws, ref)
        if not ts:
            return None
        versions = p.drafts.get(ts.id, [])
        latest = versions[-1].content if versions else ""
        return {
            "id": ts.id, "title": ts.title, "number": ts.number,
            "status": p.status_of(ts).value,
            "latest": latest,
            "words": len(latest.split()), "word_limit": ts.word_limit,
            "assessment_focus": ts.assessment_focus,
            "versions": [{"version": v.version, "created_at": v.created_at,
                          "by": v.provider_info} for v in versions],
            "review": p.reviews[ts.id].content if ts.id in p.reviews else "",
            "approved": ts.id in p.approved,
        }

    def save_section_edit(self, ref: str, content: str) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, ref)
        if not ts:
            return Turn("No such section.")
        p.add_draft(ts.id, content, "manual edit")
        if ts.id in p.approved:
            p.approved.remove(ts.id)
        p.reviews.pop(ts.id, None)   # your edit supersedes the old review
        self.ws.save_project(p)
        self.ws.log_event(p.id, "edit_section", {"section": ts.id})
        return Turn(f"Saved your edit to '{ts.title}' as a new version.")

    def restore_section_version(self, ref: str, version: int) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, ref)
        if not ts:
            return Turn("No such section.")
        match = [v for v in p.drafts.get(ts.id, []) if v.version == version]
        if not match:
            return Turn(f"No version {version} for '{ts.title}'.")
        p.add_draft(ts.id, match[0].content, f"restored v{version}")
        self.ws.save_project(p)
        self.ws.log_event(p.id, "restore_version", {"section": ts.id, "from": version})
        return Turn(f"Restored v{version} of '{ts.title}' as the latest version.")

    # ---- project backup ----

    def export_project_zip(self) -> Optional[tuple[str, bytes]]:
        import io
        import os
        import zipfile
        p = self.ws.get_active()
        if not p:
            return None
        base = self.ws._proj_dir(p.id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _dirs, files in os.walk(base):
                for f in files:
                    fp = os.path.join(root, f)
                    z.write(fp, os.path.relpath(fp, base.parent))
        buf.seek(0)
        safe = "".join(ch if ch.isalnum() else "_" for ch in p.title)[:40]
        return (f"{safe}_backup.zip", buf.getvalue())

    # ---- interview mode ----

    def _next_gap(self, p, exclude=None) -> Optional[str]:
        exclude = set(exclude or ())
        if not p or not p.active_template_id:
            return None
        tpl = self.ws.get_template(p.active_template_id)
        if not tpl:
            return None
        seen = set()
        for s in tpl.sections:
            for k in s.source_keys:
                if k in seen or k in exclude:
                    continue
                seen.add(k)
                sec = p.info.get(k)
                if not (sec and sec.content.strip()):
                    return k
        return None

    # ── interview helpers ────────────────────────────────────────────────────

    def _style_block(self, p) -> str:
        """Layered writing-style guidance (EPSRC house style + the user's learned
        voice), shared with section drafting via actions.build_style_block. Returns
        a trailing-newline-terminated block ready to embed in a system prompt, or ""."""
        from . import actions
        tpl = self.ws.get_template(p.active_template_id) if p.active_template_id else None
        block = actions.build_style_block(p, tpl)
        return (block + "\n\n") if block else ""

    def _interview_section_guidance(self, p, key: str) -> str:
        """Return the drafting guidance for the section whose source_keys include key."""
        if not p.active_template_id:
            return ""
        tpl = self.ws.get_template(p.active_template_id)
        if not tpl:
            return ""
        for sec in tpl.sections:
            if key in sec.source_keys:
                return sec.drafting_guidance[:600]
        return ""

    def _gather_for_interview(self, p, key: str) -> str:
        """Brief text + any sources that feed this section."""
        ctx = self._brief_text(p)
        srcs = [s for s in p.sources.values()
                if (not s.info_keys or key in s.info_keys) and s.use_mode.value != "do_not_use"]
        bits = []
        for s in srcs[:4]:
            body = s.ai_context_text()
            if body:
                bits.append(f"- {s.title}: {body[:800]}")
        if bits:
            ctx += "\n\nMATERIAL YOU PROVIDED:\n" + "\n".join(bits)
        return ctx

    def _interview_question(self, p, key: str, exchanges=None, avoid=None) -> str:
        """Generate a focused, targeted question for the given info key.

        On the first exchange, asks about the most important missing piece.
        On follow-up (exchanges provided), asks about the biggest remaining gap.
        `avoid` is a list of questions already asked this session, so the model
        does not re-ask the same thing in different words.
        """
        from .templates_builtin import INFO_KEYS
        label = INFO_KEYS.get(key, key)
        existing = p.info.get(key)
        existing_text = (existing.content.strip() if existing else "")
        guidance = self._interview_section_guidance(p, key)
        # Don't re-ask things already asked this session (different wording, same intent).
        avoid_block = ""
        recent = [q for q in (avoid or []) if q][-8:]
        if recent:
            avoid_block = ("Do NOT repeat or reword any of these questions already asked "
                           "this session — ask about something different:\n"
                           + "\n".join(f"- {q}" for q in recent) + "\n\n")

        if not self.router.has_any:
            if exchanges:
                return f"Good — can you add any specific numbers, examples, or names to strengthen that?"
            return f"Tell me about **{label}** — what's the core idea or approach?"

        if exchanges:
            transcript = "\n".join(
                f"Q: {ex['q']}\nA: {ex['a']}" for ex in exchanges if ex.get('a'))
            sys = (
                f"You are interviewing a researcher building the '{label}' section of an "
                f"EPSRC proposal.\n\n"
                + (f"What this section must cover:\n{guidance}\n\n" if guidance else "")
                + avoid_block
                + f"Interview so far:\n{transcript}\n\n"
                "Ask ONE short follow-up question targeting the SINGLE most important thing "
                "still missing. Ask for a specific fact, number, name, or example — not a "
                "vague 'tell me more'. Be conversational. One sentence only."
            )
            # Give the follow-up the wider project context so it builds on what is known.
            ctx = self._gather_for_interview(p, key)
        else:
            sys = (
                f"You are an expert EPSRC proposal writer interviewing a researcher to gather "
                f"content for the '{label}' part of their proposal.\n\n"
                + (f"What this section needs:\n{guidance}\n\n" if guidance else "")
                + (f"What we already know about this topic:\n{existing_text}\n\n" if existing_text else "")
                + avoid_block
                + "Ask ONE specific, direct question targeting the MOST IMPORTANT missing piece. "
                "Make it concrete — ask for facts, numbers, names, evidence. Where the project "
                "context below already establishes something, build on it rather than asking again. "
                "One sentence only. Conversational tone. Don't explain the section."
            )
            # Use the established project content so the opening question is specific, not generic.
            ctx = self._gather_for_interview(p, key)

        try:
            res = self.router.generate(
                sys, [{"role": "user", "content": ctx}],
                mode="single", role="interview")
            return res.text.strip()
        except ProviderUnavailable:
            return (f"Can you add specific numbers, examples, or names to support that?"
                    if exchanges else f"What is the core idea behind **{label}**?")

    def _interview_build_draft(self, p, key: str) -> str:
        """Build a proposal-quality draft from all exchanges for the current topic."""
        from .templates_builtin import INFO_KEYS
        label = INFO_KEYS.get(key, key)
        exchanges = self._interview.get("exchanges", [])
        guidance = self._interview_section_guidance(p, key)

        if not self.router.has_any:
            return "\n\n".join(ex.get("a", "") for ex in exchanges if ex.get("a"))

        if exchanges:
            transcript = "\n\n".join(
                f"Q: {ex['q']}\nA: {ex['a']}" for ex in exchanges if ex.get("a"))
        else:
            transcript = "No exchanges yet — draft from context only."

        sys = (
            f"You are an expert EPSRC proposal writer. Using this interview transcript, "
            f"write a strong, specific draft for the '{label}' part of an EPSRC proposal.\n\n"
            + self._style_block(p)
            + (f"Section requirements:\n{guidance}\n\n" if guidance else "")
            + "RULES:\n"
            "- Use ONLY facts, numbers, and claims from the transcript — never invent.\n"
            "- Write in proposal style: precise, evidence-driven, first-person plural (we/our).\n"
            "- Flag anything incomplete or needing the researcher's input as [NEEDS: ...].\n"
            "- Aim for 3–5 focused paragraphs.\n"
            "- No vague adjectives without evidence ('world-leading', 'transformative')."
        )
        user = f"INTERVIEW TRANSCRIPT:\n{transcript}\n\nPROJECT CONTEXT:\n{self._gather_for_interview(p, key)}"
        try:
            return self.router.generate(
                sys, [{"role": "user", "content": user}],
                mode="single", role="interview_draft").text.strip()
        except ProviderUnavailable:
            return "\n\n".join(ex.get("a", "") for ex in exchanges if ex.get("a"))

    def _interview_refine_draft(self, p, key: str, instruction: str) -> str:
        """Refine the current draft according to a free-text instruction."""
        from .templates_builtin import INFO_KEYS
        label = INFO_KEYS.get(key, key)
        base = self._interview.get("draft", "")
        if not base:
            return self._interview_build_draft(p, key)

        sys = (
            f"Refine this EPSRC proposal draft for '{label}' according to the instruction. "
            "Keep the researcher's stated facts. Do not invent data or citations. "
            "Flag anything needing their input as [NEEDS: ...].\n\n"
            + self._style_block(p)
        )
        user = f"CURRENT DRAFT:\n{base}\n\nINSTRUCTION:\n{instruction}\n\nCONTEXT:\n{self._gather_for_interview(p, key)}"
        try:
            return self.router.generate(
                sys, [{"role": "user", "content": user}],
                mode="single", role="interview_draft").text.strip()
        except ProviderUnavailable:
            return base

    def interview_start(self) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("Open or create a project first.")
        key = self._next_gap(p)
        if not key:
            return Turn("No information gaps found — every section already has content. "
                        "Go to Drafts to generate sections.")
        from .templates_builtin import INFO_KEYS
        label = INFO_KEYS.get(key, key)
        q = self._interview_question(p, key)
        self._interview = {
            "active": True, "key": key, "phase": "questioning",
            "current_q": q, "exchanges": [], "draft": "",
            "skipped": [], "asked": [q],
        }
        return Turn(
            f"**Interview mode — building your proposal content through dialogue.**\n\n"
            f"I'll ask questions, you answer in any format (rough notes, keywords, bullet "
            f"points, or full sentences — all fine). After a couple of exchanges I'll compile "
            f"everything into proper proposal language. You then refine it until you're happy "
            f"and say **save**.\n\n"
            f"Commands: **build it** (compile draft now) · **save** (save & next topic) · "
            f"**skip** (next topic without saving) · **stop** (exit interview)\n\n"
            f"---\n\n"
            f"**Topic: {label}**\n\n{q}"
        )

    def interview_stop(self) -> Turn:
        self._interview = {
            "active": False, "key": None, "phase": None,
            "current_q": "", "exchanges": [], "draft": "",
            "skipped": [], "asked": [],
        }
        return Turn("Interview ended. Saved answers are kept; anything unsaved was discarded.")

    def _interview_advance(self, prefix: str, skipped=None) -> Turn:
        p = self.ws.get_active()
        # Keys skipped this session never count as gaps again, so 'skip' actually
        # moves on instead of re-offering the same (still-empty) topic.
        skipped = set(skipped if skipped is not None else self._interview.get("skipped", []))
        asked = list(self._interview.get("asked", []))
        nxt = self._next_gap(p, exclude=skipped)
        if not nxt:
            done_msg = ("🎉 Every topic is now covered — interview complete! "
                        if not skipped else
                        "That's every remaining topic (some skipped) — interview complete! ")
            self._interview = {
                "active": False, "key": None, "phase": None,
                "current_q": "", "exchanges": [], "draft": "",
                "skipped": list(skipped), "asked": asked,
            }
            return Turn(prefix + done_msg +
                        "Go to **Write → Drafts** to generate and refine the full sections.")
        from .templates_builtin import INFO_KEYS
        q = self._interview_question(p, nxt, avoid=asked)
        asked.append(q)
        label = INFO_KEYS.get(nxt, nxt)
        self._interview = {
            "active": True, "key": nxt, "phase": "questioning",
            "current_q": q, "exchanges": [], "draft": "",
            "skipped": list(skipped), "asked": asked,
        }
        return Turn(prefix + f"**Next topic: {label}**\n\n{q}")

    def _interview_answer(self, text: str) -> Turn:
        from .templates_builtin import INFO_KEYS
        low = text.lower().strip()
        p = self.ws.get_active()
        key = self._interview.get("key")
        label = INFO_KEYS.get(key, key)
        phase = self._interview.get("phase", "questioning")
        exchanges = self._interview.get("exchanges", [])

        # ── navigation commands ────────────────────────────────────────────
        # (handle() already rejects whitespace-only input, so `low` is non-empty here)
        if low in ("stop", "done", "end", "exit", "quit"):
            return self.interview_stop()
        if low == "skip":
            skipped = set(self._interview.get("skipped", []))
            if key:
                skipped.add(key)
            return self._interview_advance(f"Skipped **{label}**. ", skipped=skipped)

        save_words = {"save", "submit", "next", "save and next", "submit response",
                      "looks good", "keep it", "good", "that works", "happy",
                      "happy with that", "use that", "yes save", "ok save",
                      "done with this", "move on", "perfect", "great"}
        if low in save_words or low.startswith("save"):
            content = self._interview.get("draft", "")
            if not content.strip():
                # Build from exchanges before saving
                if exchanges:
                    content = self._interview_build_draft(p, key)
                    self._interview["draft"] = content
                else:
                    return Turn("Nothing to save yet — share your thoughts on this topic first.")
            actions.execute(self._ctx(), "save_info",
                            {"key": key, "content": content, "title": label})
            return self._interview_advance(f"✓ **{label}** saved. ")

        # ── build-draft commands ───────────────────────────────────────────
        build_words = ("build", "draft it", "draft this", "write it", "write this up",
                       "compile", "put it together", "show me what we have", "generate",
                       "make the draft", "build the draft", "construct")
        if low in build_words or any(low.startswith(w) for w in build_words):
            if not exchanges and not low.startswith("draft"):
                return Turn("Give me at least one answer first so I have something to build from. "
                            "Or say **draft it** and I'll write a placeholder from the project context.")
            draft = self._interview_build_draft(p, key)
            self._interview["draft"] = draft
            self._interview["phase"] = "refining"
            n = len(exchanges)
            return Turn(
                f"📝 **Draft for {label}**"
                + (f" (from {n} exchange{'s' if n != 1 else ''})" if n else "") +
                f":\n\n{draft}\n\n"
                "---\n"
                "Tell me what to change (e.g. *'make the impact paragraph stronger'*, "
                "*'add more on the preliminary data'*, *'cut it down'*), or **save** to "
                "keep this and move to the next topic."
            )

        # ── refining phase — any message updates the draft ─────────────────
        if phase == "refining" and self._interview.get("draft"):
            refined = self._interview_refine_draft(p, key, text)
            self._interview["draft"] = refined
            return Turn(
                f"📝 **Revised {label}:**\n\n{refined}\n\n"
                "---\n"
                "Keep refining, or **save** to move on."
            )

        # ── questioning phase — record answer, ask follow-up or build ──────
        current_q = self._interview.get("current_q", "")
        exchanges.append({"q": current_q, "a": text})
        self._interview["exchanges"] = exchanges

        # After 1 exchange: ask follow-up to dig deeper.
        # After 2+ exchanges: compile the draft.
        if len(exchanges) == 1:
            followup = self._interview_question(
                p, key, exchanges=exchanges, avoid=self._interview.get("asked", []))
            self._interview["current_q"] = followup
            self._interview.setdefault("asked", []).append(followup)
            return Turn(
                f"{followup}\n\n"
                "_Or say **build it** to compile what we have so far._"
            )
        else:
            # 2+ exchanges → build the draft and move to refining
            draft = self._interview_build_draft(p, key)
            self._interview["draft"] = draft
            self._interview["phase"] = "refining"
            n = len(exchanges)
            return Turn(
                f"Good — I've got enough to work with. "
                f"Here's a draft for **{label}** (from {n} exchanges):\n\n{draft}\n\n"
                "---\n"
                "Tell me what to change, or **save** to move on."
            )

    def _estimate_calls(self, plan: list[dict]) -> int:
        n = 0
        for p in plan:
            s = REGISTRY.get(p["name"])
            if not s:
                continue
            if s.cost == "high":
                n += 3 if (self.settings.draft_mode == "lead_reviewer"
                           and p["name"] in ("draft_section", "revise_section")) else 1
            elif s.requires_llm:
                n += 1
        return n

    # ---- literature search (metadata only) ----

    def _brief_text(self, p) -> str:
        lines = [f"Title: {p.title}", f"Route/funder: {p.route or 'n/a'}"]
        for k, sec in p.info.items():
            if sec.content.strip():
                lines.append(f"{k}: {sec.content}")
        return "\n".join(lines)[:6000]

    def _parse_json(self, text: str, expect_list: bool = False):
        import re
        pat = r"\[.*\]" if expect_list else r"\{.*\}"
        m = re.search(pat, text, re.S) or re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None

    def generate_search_plan(self) -> dict:
        p = self.ws.get_active()
        if not p:
            return {"error": "No active project."}
        if not self.router.has_any:
            seed = " ".join(p.info[k].content for k in ("topic", "novelty", "objectives")
                            if p.info.get(k) and p.info[k].content.strip())[:200] or p.title
            return {"research_problem": seed, "evidence_needs": [],
                    "search_queries": [seed, p.title], "section_targets": {},
                    "must_find_evidence_for": [], "avoid": []}
        sys = ("From the proposal brief, produce a literature SEARCH PLAN as STRICT JSON "
               "only: {\"research_problem\":str,\"evidence_needs\":[str],"
               "\"search_queries\":[str],\"section_targets\":{\"<info_key>\":[str]},"
               "\"must_find_evidence_for\":[str],\"avoid\":[str]}. search_queries are "
               "concise technical phrases (3-8 words). info_key values from: "
               + ", ".join(INFO_KEYS))
        try:
            res = self.router.generate(sys, [{"role": "user", "content": self._brief_text(p)}],
                                       mode="single", role="search_plan")
        except ProviderUnavailable as e:
            return {"error": str(e)}
        return self._parse_json(res.text) or {"error": "could not parse plan",
                                              "search_queries": [p.title]}

    def _sources_digest(self, p, limit: int = 16) -> str:
        """A compact summary of what is already in the evidence library, so search
        suggestions can build on the project's sources and target real gaps rather
        than re-finding what is already covered."""
        srcs = list(p.sources.values())
        if not srcs:
            return "(no sources in the library yet)"
        lines = []
        for s in srcs[:limit]:
            tags = list(s.proposal_themes or [])[:4] + [f"supports:{x}" for x in (s.supports or [])[:3]]
            suffix = f"  [{', '.join(tags)}]" if tags else ""
            lines.append(f"- {(s.title or s.filename or 'untitled')[:90]}{suffix}")
        if len(srcs) > limit:
            lines.append(f"- …and {len(srcs) - limit} more source(s)")
        return "\n".join(lines)

    def suggest_web_searches(self) -> dict:
        """Propose web-research queries from the project THEMES and the sources
        already in the library — biased toward the real-world context web search is
        good at (industry/market reports, standards, datasets, policy, news, company
        and funding context) and toward gaps the existing sources do not cover.

        Returns {"queries":[{"q":str,"why":str}], "gaps":[str], "note"?:str} or
        {"error":str}. This is what links 📚 Sources + themes into 🌐 Web research."""
        p = self.ws.get_active()
        if not p:
            return {"error": "No active project — create or open one first."}

        if not self.router.has_any:
            # Deterministic seeds: project themes + distinct source themes, no LLM.
            seeds: list[str] = []
            for k in ("topic", "national_importance", "impact", "objectives"):
                sec = p.info.get(k)
                if sec and sec.content.strip():
                    seeds.append(sec.content.strip().split(".")[0][:90])
            for s in p.sources.values():
                for t in (s.proposal_themes or []):
                    if t and t not in seeds:
                        seeds.append(t)
            seeds = [q for q in ([p.title] + seeds) if q][:6]
            if not seeds:
                return {"error": "Add a topic/objectives or some sources first, then I can "
                                 "suggest searches."}
            return {"queries": [{"q": q, "why": "From your project topic, objectives and "
                                                "source themes."} for q in seeds],
                    "gaps": [],
                    "note": "Basic seeds (no LLM configured) — add a key for sharper, "
                            "gap-targeted suggestions."}

        sys = (
            "You plan WEB-RESEARCH queries for an EPSRC research proposal. You are given "
            "the proposal themes and a digest of the sources ALREADY in the library.\n\n"
            "Propose 5-7 web search queries that (a) fit the project's themes and (b) target "
            "real-world context the existing sources likely do NOT already cover — e.g. "
            "industry/market reports, technical standards, open datasets, government or "
            "funder policy and strategy, recent news, competitor/company activity, and UK "
            "sector or economic context. Do NOT propose academic-paper searches (that is the "
            "Literature tab's job) and do NOT duplicate topics the sources already cover.\n\n"
            "Return STRICT JSON only: {\"queries\":[{\"q\":\"concise 3-8 word web query\","
            "\"why\":\"one short clause on what it adds / which gap it fills\"}],"
            "\"gaps\":[\"short phrase\"]}.")
        user = ("PROPOSAL THEMES:\n" + self._brief_text(p)
                + "\n\nSOURCES ALREADY IN THE LIBRARY:\n" + self._sources_digest(p))
        try:
            res = self.router.generate(sys, [{"role": "user", "content": user}],
                                       mode="single", role="web_plan")
        except ProviderUnavailable as e:
            return {"error": str(e)}
        data = self._parse_json(res.text) or {}
        out = []
        for item in (data.get("queries") or [])[:8]:
            if isinstance(item, str) and item.strip():
                out.append({"q": item.strip(), "why": ""})
            elif isinstance(item, dict) and str(item.get("q", "")).strip():
                out.append({"q": str(item["q"]).strip(), "why": str(item.get("why", "")).strip()})
        if not out:
            return {"error": "Couldn't generate usable suggestions — try again, or search manually."}
        gaps = [str(g).strip() for g in (data.get("gaps") or []) if str(g).strip()]
        return {"queries": out, "gaps": gaps}

    def search_literature(self, queries: list[str]) -> list[dict]:
        from . import litsearch
        qs = [q.strip() for q in queries if q.strip()][:8]
        if not qs:
            return []
        ieee_key = ""
        try:
            ieee_key = config.get_secret("ieee") or ""
        except Exception:
            ieee_key = ""
        return litsearch.search_many(qs, ieee_key=ieee_key)

    def triage_candidates(self, candidates: list[dict]) -> list[dict]:
        if not candidates or not self.router.has_any:
            return candidates
        p = self.ws.get_active()
        compact = [{"id": c["id"], "title": c["title"], "year": c["year"],
                    "venue": c["venue"], "abstract": c["abstract"][:400]}
                   for c in candidates[:15]]
        sys = ("Triage these papers for the proposal. Return STRICT JSON list only; each "
               "item: {\"id\":str,\"relevance_score\":0-100,\"relevance_level\":"
               "\"high|medium|low\",\"suggested_sections\":[info_key],\"why_relevant\":str,"
               "\"cautions\":str,\"recommended_use\":\"background|methodology|validation|"
               "impact|reference\"}. info_key from: " + ", ".join(INFO_KEYS))
        try:
            res = self.router.generate(
                sys, [{"role": "user", "content": "BRIEF:\n" + self._brief_text(p)
                       + "\n\nPAPERS:\n" + json.dumps(compact)}],
                mode="single", role="triage")
        except ProviderUnavailable:
            return candidates
        data = self._parse_json(res.text, expect_list=True) or []
        by_id = {d.get("id"): d for d in data if isinstance(d, dict)}
        merged = []
        for c in candidates:
            t = by_id.get(c["id"], {})
            merged.append({**c,
                           "relevance_score": t.get("relevance_score"),
                           "relevance_level": t.get("relevance_level", ""),
                           "suggested_sections": t.get("suggested_sections", []),
                           "why_relevant": t.get("why_relevant", ""),
                           "cautions": t.get("cautions", ""),
                           "recommended_use": t.get("recommended_use", "")})
        merged.sort(key=lambda c: (c.get("relevance_score") or 0), reverse=True)
        return merged

    def add_paper(self, cand: dict, info_keys=None, role: str = "foundation",
                  use_mode: Optional[str] = None) -> Turn:
        from .models import Source, SourceKind, SourceRole, UseMode
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        if use_mode is None:
            um = UseMode.open_access if cand.get("is_oa") else UseMode.metadata_abstract
        else:
            try:
                um = UseMode(use_mode)
            except Exception:
                um = UseMode.metadata_abstract
        try:
            srole = SourceRole(role)
        except Exception:
            srole = SourceRole.general
        valid = set(INFO_KEYS)
        s = Source(title=cand.get("title") or "(untitled)", kind=SourceKind.paper,
                   use_mode=um, role=srole,
                   info_keys=[k for k in (info_keys or []) if k in valid],
                   authors=cand.get("authors", ""), year=str(cand.get("year") or ""),
                   venue=cand.get("venue", ""), doi=cand.get("doi", ""),
                   url=cand.get("url") or cand.get("oa_url", ""),
                   text_excerpt=(cand.get("abstract", "") or "")[:2000],
                   purpose="Literature", strength="medium")
        p.sources[s.id] = s
        self.ws.save_project(p)
        self.ws.log_event(p.id, "add_paper", {"id": s.id, "doi": s.doi, "use_mode": um.value})
        return Turn(f"Added '{s.title[:60]}' to the library ({um.value}).")

    # ---- web research (never auto-feeds draft context) ----

    def web_research(
        self, query: str, depth: str = "standard", provider: str = "auto"
    ) -> Turn:
        """Run a web search and return results as a Turn with normalised source data.

        Results are NEVER automatically added to the evidence library or the
        drafting context. They appear only as data in Turn.result.data["sources"].
        Use save_web_result() when the user explicitly saves one.

        result.data keys:
          sources       — list of {"title", "url", "snippet", "provider"} dicts
          query         — the original query string
          provider_used — which provider returned results ("claude"/"tavily"/"brave")
        """
        from . import websearch
        from .actions import ActionResult

        q = (query or "").strip()
        if not q:
            return Turn("Please enter a search query.")

        results = websearch.search(q, depth=depth, provider=provider)

        if not results:
            hint = ""
            if provider == "auto":
                hint = " Add a Tavily or Brave key in Settings for web search."
            elif provider == "claude":
                hint = " An Anthropic key with web-search access is required."
            elif provider == "tavily":
                hint = " A Tavily API key is required — add it in Settings."
            elif provider == "brave":
                hint = " A Brave API key is required — add it in Settings."
            return Turn(
                'No results found for “' + q + '”.' + hint,
                result=ActionResult(ok=False, summary="no results",
                                   data={"sources": [], "query": q, "provider_used": "none"}),
            )

        sources_data = [
            {"title": r.title, "url": r.url, "snippet": r.snippet, "provider": r.provider}
            for r in results
        ]
        provider_used = results[0].provider

        lines = [f"**Web research results** ({len(results)} via {provider_used}) — “{q}”\n"]
        for i, r in enumerate(results[:8], 1):
            lines.append(f"**{i}. {r.title or r.url}**")
            if r.url:
                lines.append(f"   {r.url}")
            if r.snippet:
                lines.append(f"   {r.snippet[:240]}")
            lines.append("")
        lines.append("_Use **Save as source** on any result to add it to your evidence library._")

        p = self.ws.get_active()
        if p:
            self.ws.log_event(p.id, "web_research",
                              {"query": q, "n": len(results), "provider": provider_used})

        return Turn(
            reply="\n".join(lines),
            result=ActionResult(
                ok=True,
                summary=f"{len(results)} web result(s) via {provider_used}",
                data={"sources": sources_data, "query": q, "provider_used": provider_used},
            ),
        )

    def save_web_result(
        self, result_dict: dict, info_keys=None, role: str = "general"
    ) -> Turn:
        """Save a single web search result into the project's evidence library.

        Only called when the user explicitly clicks "Save as source" in the UI.
        The result is stored as a Source with use_mode=open_access; the URL is
        preserved and the snippet becomes the text_excerpt.
        """
        from .models import Source, SourceKind, SourceRole, UseMode

        p = self.ws.get_active()
        if not p:
            return Turn("No active project — open one first.")

        try:
            srole = SourceRole(role)
        except Exception:
            srole = SourceRole.general

        url = result_dict.get("url", "")
        title = (result_dict.get("title", "") or url or "Web result").strip()[:200]
        snippet = result_dict.get("snippet", "")
        search_provider = result_dict.get("provider", "web")

        # Don't add the same page twice — link to what's already in the library.
        norm = _norm_url(url)
        if norm:
            existing = next((s for s in p.sources.values() if _norm_url(s.url) == norm), None)
            if existing:
                return Turn(f"'{existing.title[:60]}' is already in your evidence library — "
                            "not added again.")

        s = Source(
            title=title,
            kind=SourceKind.document,
            use_mode=UseMode.open_access,
            role=srole,
            info_keys=[k for k in (info_keys or []) if k in INFO_KEYS],
            url=url,
            text_excerpt=snippet[:2000],
            purpose="Web research",
            strength="medium",
            user_note=f"Saved from {search_provider} web search",
        )
        p.sources[s.id] = s
        self.ws.save_project(p)
        self.ws.log_event(p.id, "save_web_result",
                          {"id": s.id, "url": url, "provider": search_provider})
        return Turn(f"Added '{title[:60]}' to the evidence library.")

    def library_urls(self) -> set:
        """Normalised URLs already in the active project's library — lets the Web
        research UI flag results that are already saved (the Sources↔Web link)."""
        p = self.ws.get_active()
        if not p:
            return set()
        urls = {_norm_url(s.url) for s in p.sources.values() if s.url}
        urls.discard("")
        return urls

    # ---- EPSRC components, costing, partners, references, readiness ----

    def component_view(self, key: str) -> dict:
        from .epsrc import COMPONENT_DEFS
        p = self.ws.get_active()
        title = COMPONENT_DEFS.get(key, key)
        if not p:
            return {"key": key, "title": title, "content": ""}
        c = p.components.get(key)
        return {"key": key, "title": title, "content": c.content if c else ""}

    def save_component(self, key: str, content: str) -> Turn:
        from .epsrc import COMPONENT_DEFS
        from .models import ComponentDoc
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        p.components[key] = ComponentDoc(key=key, title=COMPONENT_DEFS.get(key, key),
                                         content=content)
        self.ws.save_project(p)
        self.ws.log_event(p.id, "save_component", {"key": key})
        return Turn(f"Saved {COMPONENT_DEFS.get(key, key)}.")

    def draft_component(self, key: str) -> Turn:
        from .epsrc import COMPONENT_DEFS, COMPONENT_GUIDANCE
        from .models import ComponentDoc
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        if not self.router.has_any:
            return Turn("Drafting needs an LLM provider; none configured.")
        guidance = COMPONENT_GUIDANCE.get(key, "Write this proposal component clearly.")
        context = self._brief_text(p)
        try:
            res = self.router.generate(
                system=self._style_block(p)
                       + f"{guidance} Be specific and grounded in the project; do not invent "
                       "facts or data that are not provided. Do not invent budget figures. Plain prose, no web links.",
                messages=[{"role": "user", "content": context}], mode="single",
                role=f"component:{key}")
        except ProviderUnavailable as e:
            return Turn(str(e))
        p.components[key] = ComponentDoc(key=key, title=COMPONENT_DEFS.get(key, key),
                                         content=res.text)
        self.ws.save_project(p)
        self.ws.log_event(p.id, "draft_component", {"key": key})
        return Turn(f"Drafted {COMPONENT_DEFS.get(key, key)} (via {res.provenance}). "
                    "Review and edit it.")

    def add_cost(self, category: str, description: str, amount: float,
                 justification: str = "") -> Turn:
        from .models import CostItem
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        p.costs.append(CostItem(category=category, description=description,
                                amount=float(amount or 0), justification=justification))
        self.ws.save_project(p)
        return Turn(f"Added cost: {description} (£{float(amount or 0):,.0f}).")

    def delete_cost(self, cost_id: str) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        p.costs = [c for c in p.costs if c.id != cost_id]
        self.ws.save_project(p)
        return Turn("Removed cost.")

    def costs_total(self) -> float:
        p = self.ws.get_active()
        return sum(c.amount for c in p.costs) if p else 0.0

    def add_partner(self, name: str, role: str = "", contribution: str = "",
                    letter: bool = False) -> Turn:
        from .models import Partner
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        p.partners.append(Partner(name=name, role=role, contribution=contribution, letter=letter))
        self.ws.save_project(p)
        return Turn(f"Added partner {name}.")

    def delete_partner(self, partner_id: str) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        p.partners = [x for x in p.partners if x.id != partner_id]
        self.ws.save_project(p)
        return Turn("Removed partner.")

    def build_references(self, save: bool = False) -> str:
        p = self.ws.get_active()
        if not p:
            return ""
        refs = actions.build_references(p)
        if save and refs:
            actions.execute(self._ctx(), "save_info",
                            {"key": "references", "content": refs, "title": "References"})
        return refs

    def epsrc_readiness(self) -> Optional[dict]:
        p = self.ws.get_active()
        if not p:
            return None
        return actions.epsrc_readiness(self.ws, p)

    def final_readiness(self) -> Optional[dict]:
        p = self.ws.get_active()
        if not p:
            return None
        return actions.final_readiness_report(self.ws, p)

    def list_project_backups(self) -> list[dict]:
        p = self.ws.get_active()
        if not p:
            return []
        return self.ws.list_project_backups(p.id, limit=10)

    # ---- 1. Structured specificity elicitation (highest-impact quality lever) ----

    # Section-specific fact requirements — the concrete things an EPSRC reviewer
    # needs to see that generic prose never provides.
    _SPECIFICITY_NEEDS = {
        "ts_eps_vision": [
            "The single most specific QUANTIFIED gap your work closes (current best → "
            "your target, with numbers where possible, e.g. 'current: 5 kV, target: 25 kV')",
            "NATIONAL IMPORTANCE: name one specific UK strategy, EPSRC priority area or "
            "sector need this addresses (not 'this is important for UK industry' — cite it)",
            "2–3 specific BENEFICIARY GROUPS and how each benefits concretely (not "
            "'industry and academia')",
            "What has changed in the last 2–3 years that makes this TIMELY NOW? A "
            "specific technical development, published result or policy shift",
        ],
        "ts_eps_approach": [
            "For EACH objective: the specific technique/method you will use, and why "
            "this over the obvious 1–2 alternatives (name the alternatives)",
            "Your strongest PRELIMINARY RESULT or proof-of-concept — state it "
            "quantitatively if possible (e.g. 'our rig achieved X at Y conditions')",
            "The SINGLE BIGGEST RISK to delivery — and your specific contingency (not "
            "'we will monitor' — what exactly will you do if it fails?)",
            "Confirmed access to FACILITIES/EQUIPMENT you need for the work",
        ],
        "ts_eps_capability": [
            "Your 3 STRONGEST achievements mapped to R4RI headings (not a CV list — "
            "for each: what specifically, what was the measurable outcome/impact)",
            "What TEAM EXPERTISE covers aspects you personally cannot deliver — name "
            "each person and their specific contribution",
            "Any CAREER-STAGE CONTEXT the panel needs to interpret your track record "
            "proportionately (e.g. time in post, career breaks if relevant)",
        ],
        "ts_eps_resources": [
            "STAFF: each role, % FTE, duration — and why that level of effort is "
            "necessary (not 'standard for this type of project')",
            "Any specialist equipment/infrastructure: why this specific item or access route, why purchase vs. "
            "access existing",
            "Any TRAVEL that goes beyond routine: destination, purpose, why it cannot "
            "be done remotely",
        ],
        "ts_eps_ethics": [
            "Does the work involve human participants, animals, human tissue, or "
            "genetic/biological risk? If yes, specific management plan.",
            "Any DUAL-USE or misuse risk in the outputs/data? How managed?",
            "If NO ethical issues: specific reason why this research is exempt "
            "(not just 'no ethical issues arise')",
        ],
        "ts_eps_summary": [
            "A one-sentence 'elevator pitch' in plain English that a journalist could "
            "use (no jargon, no acronyms)",
            "The CHALLENGE in one sentence — what problem, for whom, why it matters",
            "The APPROACH in one sentence — what you will do",
            "The BENEFIT in one sentence — what will be different/better as a result",
        ],
    }

    def specificity_elicitation(self, section_ref: str) -> Turn:
        """Return a targeted, section-specific list of the concrete facts an EPSRC
        reviewer needs to see — that generic prose and vague notes never provide."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, section_ref) if p.active_template_id else None
        if not ts:
            return Turn(f"No section matching '{section_ref}'.")

        # Static specificity needs for known sections
        static = self._SPECIFICITY_NEEDS.get(ts.id, [])

        # LLM-enhanced: generate project-specific follow-up questions
        if self.router.has_any:
            ctx = self._brief_text(p)
            d = p.latest_draft(ts.id)
            draft_note = (f"\nCurrent draft (first 800w):\n{d.content[:800]}" if d else "")
            try:
                res = self.router.generate(
                    system=(
                        f"You are an expert EPSRC reviewer preparing to assess the "
                        f"'{ts.title}' section. Identify the 2–3 most specific FACTS or "
                        f"NUMBERS that are missing from this proposal that you would need "
                        f"to give a positive verdict. Be concrete and specific to THIS "
                        f"project — not generic advice. Each question in one sentence."),
                    messages=[{"role": "user",
                               "content": f"PROJECT BRIEF:\n{ctx}{draft_note}"}],
                    mode="single", role="specificity")
                llm_qs = res.text.strip()
            except ProviderUnavailable:
                llm_qs = ""
        else:
            llm_qs = ""

        lines = [f"**Specificity check — {ts.title}**",
                 "",
                 "These are the concrete, verifiable facts an EPSRC reviewer needs in "
                 "this section. Provide each before I draft — vague notes produce vague "
                 "prose and reviewers notice.",
                 ""]
        for i, q in enumerate(static, 1):
            lines.append(f"**{i}.** {q}")
        if llm_qs:
            lines += ["", "**Project-specific gaps I also need:**", llm_qs]
        lines += [
            "",
            "_Answer these in the chat (one at a time is fine) or say 'draft anyway' "
            "to proceed with what's available. The more specific your answers, the "
            "stronger the draft._"]
        return Turn("\n".join(lines))

    # ---- 2. R4RI capability section builder ----

    def r4ri_build(self, raw_material: str) -> Turn:
        """Take bullet-point achievements/CV items and map them to the four
        R4RI headings with correct academic-grant narrative framing."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        if not self.router.has_any:
            return Turn("R4RI builder needs an LLM provider.")
        ctx = self._brief_text(p)
        try:
            res = self.router.generate(
                system=(
                    self._style_block(p)
                    + "You are an expert EPSRC proposal writer building the R4RI "
                    "(Résumé for Research and Innovation) section. "
                    "Take the raw achievements/CV items provided and rewrite them "
                    "into the four UKRI R4RI module headings. "
                    "RULES:\n"
                    "1. Use EXACTLY these four headings, in this order:\n"
                    "   • Contributions to the generation of new ideas, tools, "
                    "methodologies, or knowledge\n"
                    "   • The development of others and maintenance of effective "
                    "working relationships\n"
                    "   • Contributions to the wider research and innovation community\n"
                    "   • Contributions to broader research or innovation users and "
                    "audiences and towards wider societal benefit\n"
                    "2. ~250 words per heading (total ~1,000 words for modules).\n"
                    "3. Do NOT write a CV list — write narrative prose that directly "
                    "evidences ability to deliver THIS specific project.\n"
                    "4. For each achievement, frame it as: what you did (specific), "
                    "what the outcome was (specific, quantified if possible), why this "
                    "evidences capability to deliver the proposed work.\n"
                    "5. Choose only past contributions that best evidence THIS work. "
                    "Do not include everything — select strategically.\n"
                    "6. Flag any heading where evidence is thin as [NEEDS: ...].\n"
                    "7. Proportionate to career stage — do not over-claim."),
                messages=[{"role": "user",
                           "content": (f"PROJECT: {p.title}\n\n"
                                       f"RAW ACHIEVEMENTS/CV ITEMS:\n{raw_material}\n\n"
                                       f"PROJECT CONTEXT:\n{ctx}")}],
                mode="single", role="r4ri_build")
        except ProviderUnavailable:
            return Turn("R4RI builder needs an LLM provider.")
        # save to the r4ri info key for use in drafting
        actions.execute(self._ctx(), "save_info",
                        {"key": "r4ri", "content": res.text, "title": "R4RI capability"})
        self.ws.log_event(p.id, "r4ri_build", {})
        return Turn("**R4RI capability section built and saved.** Review it carefully — "
                    "check that each heading has ~250 words and that claims are accurate "
                    "and proportionate to career stage.\n\n" + res.text)

    # ---- 3. EPSRC remit and strategic fit verification ----

    _EPSRC_AREAS = {
        "A": "Artificial intelligence (AI)",
        "B": "Digital security and resilience",
        "C": "Energy and decarbonisation",
        "D": "Engineering",
        "E": "Healthcare technologies",
        "F": "Information and communication technologies (ICT)",
        "G": "Manufacturing and the circular economy",
        "H": "Mathematical sciences",
        "I": "Physical sciences",
        "J": "Quantum technologies",
    }
    _CRITICAL_TECH = {
        "A1": "Critical technology: AI",
        "D1": "Critical technology: Engineering biology",
        "F1": "Critical technology: Future telecommunications",
        "I1": "Critical technology: Semiconductors",
        "J1": "Critical technology: Quantum technologies",
    }
    _OTHER_COUNCILS = (
        "AHRC (arts & humanities), BBSRC (biosciences), ESRC (social sciences), "
        "MRC (medical/clinical), NERC (natural environment), STFC (particle physics & "
        "astronomy), UKRI Innovate UK (innovation/commercialisation)"
    )

    def remit_check(self) -> Turn:
        """Check EPSRC remit fit, recommend thematic area, map to strategic priorities,
        flag borderline cases and whether to contact EPSRC before submitting."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        if not self.router.has_any:
            return Turn("Remit check needs an LLM provider.")
        ctx = self._brief_text(p)
        areas_list = "\n".join(f"  {k}: {v}" for k, v in self._EPSRC_AREAS.items())
        try:
            res = self.router.generate(
                system=(
                    "You are an expert familiar with UK Research Council remits and EPSRC's "
                    "strategic delivery plan. Assess this proposal and give a structured "
                    "remit analysis with these sections:\n\n"
                    "**REMIT VERDICT** (choose one): "
                    "CLEARLY EPSRC / BORDERLINE — contact EPSRC first / "
                    "WRONG COUNCIL — suggest alternative\n\n"
                    "**THEMATIC AREA**: recommend the letter (A–J) and explain why. "
                    "If borderline between two, say which and why one leads.\n\n"
                    "**CRITICAL TECHNOLOGIES SIGNPOST**: does this qualify for A1, D1, "
                    "F1, I1, or J1? Explain briefly.\n\n"
                    "**STRATEGIC FIT**: how does the work align with EPSRC's stated "
                    "priorities for the recommended area? Be specific — cite the area's "
                    "focus, not generic statements.\n\n"
                    "**REMIT BOUNDARY RISKS**: if any aspect might be assessed by "
                    "another council, identify it and say how the applicant should "
                    "frame it to keep it EPSRC-led.\n\n"
                    "**RECOMMENDED ACTIONS**: anything the applicant should do before "
                    "submitting (e.g. contact EPSRC remit query form, review a specific "
                    "strategy document, reframe a section).\n\n"
                    f"EPSRC thematic areas:\n{areas_list}\n"
                    f"Other councils for context: {self._OTHER_COUNCILS}"),
                messages=[{"role": "user",
                           "content": f"PROPOSAL:\n{ctx}"}],
                mode="single", role="remit_check")
        except ProviderUnavailable:
            return Turn("Remit check needs an LLM provider.")
        self.ws.log_event(p.id, "remit_check", {})
        return Turn("**EPSRC remit & strategic fit check:**\n\n" + res.text +
                    "\n\n_Note: this is AI analysis, not official EPSRC guidance. If "
                    "borderline, use the EPSRC remit query form before submitting._")



    # ---- multimodal chat attachments ----

    _CHAT_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
    _CHAT_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".mp4", ".webm", ".ogg", ".oga", ".flac"}

    def _mime_from_filename(self, filename: str) -> str:
        import mimetypes
        return mimetypes.guess_type(filename or "file")[0] or "application/octet-stream"

    def describe_image_bytes(self, filename: str, data: bytes, user_prompt: str = "") -> str:
        """Return a short proposal-focused description of an image attachment.

        This is deliberately best-effort. If no vision-capable provider is configured,
        or the API call fails, callers still keep the image as a source/evidence item.
        """
        if not data:
            return ""
        suffix = (filename or "").lower().rsplit(".", 1)[-1]
        if f".{suffix}" not in self._CHAT_IMAGE_SUFFIXES:
            return ""
        import base64
        mime = self._mime_from_filename(filename)
        b64 = base64.b64encode(data).decode("ascii")
        prompt = (
            "Analyse this image for use in a research/innovation proposal. "
            "Give a concise description, key technical/proposal-relevant facts, and how it could support "
            "novelty, methodology, impact, team capability, risk reduction or exploitation. "
            "Do not invent numbers or labels that are not visible."
        )
        if user_prompt.strip():
            prompt += "\n\nUser context/prompt: " + user_prompt.strip()[:2000]

        providers = []
        for name in [self.settings.lead_provider, "openai", "anthropic"]:
            if name not in providers:
                providers.append(name)

        for provider in providers:
            key = config.get_secret(provider) if provider in {"openai", "anthropic"} else None
            if not key:
                continue
            try:
                if provider == "openai":
                    from openai import OpenAI
                    client = OpenAI(api_key=key)
                    model = self.settings.openai_model
                    resp = client.chat.completions.create(
                        model=model,
                        temperature=0.2,
                        messages=[
                            {"role": "system", "content": "You are a concise proposal evidence analyst."},
                            {"role": "user", "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                            ]},
                        ],
                    )
                    return (resp.choices[0].message.content or "").strip()
                if provider == "anthropic":
                    import anthropic
                    client = anthropic.Anthropic(api_key=key)
                    resp = client.messages.create(
                        model=self.settings.anthropic_model,
                        max_tokens=1200,
                        system="You are a concise proposal evidence analyst.",
                        messages=[{"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                        ]}],
                    )
                    return "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text").strip()
            except Exception:
                continue
        return ""

    def add_chat_attachment(self, filename: str, data: bytes, prompt: str = "") -> Turn:
        """Store a chat-uploaded file as a project source and profile it where possible.

        Images are also sent to a vision-capable provider when available, and the
        resulting description is saved into the source summary/user note so the rest
        of ATLAS can use it as evidence context.
        """
        p = self.ws.get_active()
        if not p:
            return Turn("No active project — create or open one before adding chat attachments.")
        before = set(p.sources.keys())
        suffix = "." + (filename or "").lower().rsplit(".", 1)[-1] if "." in (filename or "") else ""
        is_image = suffix in self._CHAT_IMAGE_SUFFIXES
        turn = self.add_source_file(
            filename or "chat_attachment",
            data,
            purpose="Chat attachment",
            user_note=prompt,
            use_mode="user_owned",
            summarize=not is_image,
            extract_assets=True,
        )
        p = self.ws.get_active()
        new_ids = [sid for sid in p.sources.keys() if sid not in before] if p else []
        src_id = new_ids[-1] if new_ids else ""
        extra = ""
        if is_image and src_id:
            desc = self.describe_image_bytes(filename, data, prompt)
            if desc:
                s = p.sources[src_id]
                s.summary = desc
                s.user_note = (s.user_note + "\n\n" if s.user_note else "") + "Image analysis:\n" + desc
                prof = self._fallback_source_profile(s.title, desc, s.user_note, s.purpose, s.role.value)
                self._apply_source_profile(s, prof)
                self.ws.save_project(p)
                extra = "\nImage analysed and saved into the evidence profile."
            else:
                extra = "\nImage stored. Add a short note if the model cannot analyse images in your current provider setup."
        self.ws.log_event(p.id, "chat_attachment", {"filename": filename, "source_id": src_id, "image": is_image})
        return Turn((turn.reply or f"Added chat attachment {filename}.") + extra)

    def chat_stream(self, text: str):
        """Pure-conversation path with streaming. Returns a Turn for routed actions,
        or a text-chunk generator for conversational replies."""
        low = text.strip().lower().rstrip("!.")
        # non-conversational routing always returns a Turn synchronously
        if (self._pending_plan is not None
                or (self._interview["active"] and not text.startswith("/"))
                or text.startswith("/")
                or low in {"continue","next","go on","carry on","keep going","next section",
                           "more","draft next","and continue","please continue"}
                or (("draft" in low or "write" in low) and
                    ("all" in low or "everything" in low or "remaining" in low))
                or low in {"y","yes","yep","yeah","ok","okay","sure","go","go ahead","do it"}):
            return self._handle(text)
        if not self.router.has_any:
            return Turn("No LLM configured — use /help for direct commands.")
        if self._KEY_RE.search(text):
            self._remember("user", self._redact_keys(text))
            return Turn(
                "⚠️ **That looks like an API key — redacted.** "
                "Paste keys in **Settings → 🔑 API keys** instead."
            )
        self._remember("user", text)
        msgs = self._llm_messages()
        try:
            calls = self.router.choose_actions(
                self._controller_system(), msgs, actions.controller_tools())
        except ProviderUnavailable as e:
            return Turn(f"Controller unavailable: {e}")
        if calls:
            plan = [{"name": c.name, "args": c.args} for c in calls]
            turn = self._run_plan(plan, confirmed=False, ai_initiated=True)
            self._remember("assistant", turn.reply)
            return turn
        # pure conversation → stream
        # Use the richer project context, not only the short cockpit status. This makes
        # the chat behave like a project-aware proposal co-pilot.
        profile = self.user_profile_context()
        full_sys = (SYSTEM_DESCRIPTION + ("\n\n" + profile if profile else "") +
                    "\n\nCurrent project state and evidence context:\n" +
                    self._project_context_for_chat() +
                    "\n\nDo not claim that you changed, saved, revised, updated, imported, approved or exported anything unless an actual ATLAS action has run in this turn. If the user asks for an app change and no action has run, say what manual button/command to use.")

        def _gen():
            chunks = []
            for chunk in self.router.stream_chat(full_sys, msgs, role="chat"):
                chunks.append(chunk)
                yield chunk
            self._remember("assistant", "".join(chunks))
        return _gen()

    # ---- cross-section coherence check (item 4) ----

    def coherence_check(self) -> Turn:
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return Turn("No active project with a template.")
        tpl = self.ws.get_template(p.active_template_id)
        have = [(s, p.latest_draft(s.id)) for s in tpl.sections]
        have = [(s, d) for s, d in have if d and d.content.strip()]
        if len(have) < 2:
            return Turn("Need at least 2 drafted sections to check coherence.")
        if not self.router.has_any:
            return Turn("Coherence check needs an LLM provider.")
        blob = "\n\n".join(f"=== {s.number} {s.title} ===\n{d.content[:1200]}"
                           for s, d in have)
        try:
            res = self.router.generate(
                system=(
                    "You are an expert EPSRC proposal reviewer checking cross-section coherence. "
                    "Review the drafted sections as a whole and identify:\n"
                    "1. INCONSISTENCIES: contradictions between sections.\n"
                    "2. GAPS: objectives set up in Vision not addressed in Approach/Capability.\n"
                    "3. MISALIGNMENTS: methodology not addressing objectives; resources not "
                    "matching the work programme; claimed expertise not matching the approach.\n"
                    "4. NARRATIVE: does the proposal tell a coherent, compelling story?\n"
                    "Be specific — cite section names and exact phrases. Give 3 prioritised "
                    "concrete recommendations."),
                messages=[{"role": "user",
                           "content": f"Proposal: {p.title}\n\n{blob}"}],
                mode="single", role="coherence")
        except ProviderUnavailable:
            return Turn("Coherence check needs an LLM provider.")
        self.ws.log_event(p.id, "coherence_check", {"sections": len(have)})
        return Turn("**Cross-section coherence check:**\n\n" + res.text)

    # ---- quality calibration before approval (item 10) ----

    def calibrate_quality(self, section_ref: str) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, section_ref) if p.active_template_id else None
        if not ts:
            return Turn(f"No section matching '{section_ref}'.")
        d = p.latest_draft(ts.id)
        if not d:
            return Turn("No draft to calibrate.")
        if not self.router.has_any:
            return Turn("Quality calibration needs an LLM provider.")
        try:
            res = self.router.generate(
                system=(
                    f"You are an expert who has reviewed hundreds of funded EPSRC proposals. "
                    f"Rate the following '{ts.title}' section honestly.\n"
                    f"Assessment focus: {ts.assessment_focus}\n"
                    f"Word limit: {ts.word_limit or 'see guidance'} | "
                    f"Word count: {len(d.content.split())}\n\n"
                    f"Give ONE calibrated verdict:\n"
                    f"  FUNDED LEVEL — matches or exceeds what EPSRC funds\n"
                    f"  NEARLY THERE — strong but one or two specific things needed\n"
                    f"  NEEDS WORK — significant gaps; unlikely to be funded as-is\n"
                    f"  NOT YET — fundamental issues; major rework needed\n\n"
                    f"Follow the verdict with 2-3 specific, actionable points. Be accurate, "
                    f"not encouraging. An honest rating is more useful than a kind one."),
                messages=[{"role": "user", "content": d.content}],
                mode="single", role="quality_cal")
        except ProviderUnavailable:
            return Turn("Quality calibration needs an LLM provider.")
        self.ws.log_event(p.id, "quality_calibrate", {"section": ts.id})
        return Turn(f"**Quality calibration — {ts.title}:**\n\n" + res.text)

    # ---- claim evidence audit (item 7) ----

    def audit_claims(self) -> Turn:
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return Turn("No active project with drafts.")
        tpl = self.ws.get_template(p.active_template_id)
        have = [(s, p.latest_draft(s.id)) for s in tpl.sections
                if p.latest_draft(s.id) and p.latest_draft(s.id).content.strip()]
        if not have:
            return Turn("No drafted sections to audit.")
        if not self.router.has_any:
            return Turn("Claim audit needs an LLM provider.")
        sources_summary = "\n".join(
            f"- [{s.role.value}] {s.title}: {(s.summary or s.user_note or s.text_excerpt)[:200]}"
            for s in p.sources.values() if s.use_mode.value != "do_not_use")
        blob = "\n\n".join(f"--- {s.title} ---\n{d.content[:800]}" for s, d in have[:4])
        try:
            res = self.router.generate(
                system=(
                    "You are reviewing an EPSRC proposal for unsupported factual claims. "
                    "For each drafted section, list: "
                    "(a) UNSUPPORTED claims — factual assertions with no backing evidence; "
                    "(b) WEAKLY SUPPORTED — claims where evidence is indirect or insufficient; "
                    "(c) WELL SUPPORTED — claims clearly backed by sources. "
                    "For unsupported claims, state exactly what evidence is needed. "
                    "Be concise and specific."),
                messages=[{"role": "user",
                           "content": (f"SOURCE LIBRARY:\n{sources_summary or 'none'}\n\n"
                                       f"DRAFT SECTIONS:\n{blob}")}],
                mode="single", role="audit")
        except ProviderUnavailable:
            return Turn("Audit needs an LLM provider.")
        return Turn("**Claim evidence audit:**\n\n" + res.text)


    # ---- claim ↔ evidence matrix (stronger proposal brain) ----

    @staticmethod
    def _claim_tokens(text: str) -> set[str]:
        import re
        stop = {"that", "this", "with", "from", "have", "will", "would", "could",
                "into", "than", "then", "such", "these", "those", "been", "being",
                "using", "there", "their", "which", "where", "when", "also", "within",
                "between", "through", "proposed", "project", "research", "section"}
        return {t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9_‑-]{3,}", text.lower())
                if t not in stop}

    def _claim_source_overlap(self, claim_text: str, source) -> int:
        """Shared meaningful tokens between a claim and a source's CONTENT (title,
        summary, notes, facts, themes, snippets) — the semantic-relevance signal,
        excluding category words like role so quality bonuses can't fake a match."""
        ct = self._claim_tokens(claim_text)
        blob = " ".join([source.title, source.purpose, source.user_note, source.summary,
                         " ".join(getattr(source, "key_facts", []) or []),
                         " ".join(getattr(source, "proposal_themes", []) or []),
                         " ".join(getattr(source, "evidence_snippets", []) or [])])
        return len(ct & self._claim_tokens(blob))

    def _source_score_for_claim(self, claim_text: str, source) -> int:
        ct = self._claim_tokens(claim_text)
        evidence_blob = " ".join([
            source.title, source.purpose, source.role.value, source.user_note, source.summary,
            " ".join(getattr(source, "key_facts", []) or []),
            " ".join(getattr(source, "proposal_themes", []) or []),
            " ".join(getattr(source, "evidence_snippets", []) or []),
            " ".join(getattr(source, "supports", []) or []),
        ])
        st = self._claim_tokens(evidence_blob)
        overlap = len(ct & st)
        role_bonus = {"evidence": 5, "justification": 3, "foundation": 2, "contrast": 1,
                      "gap": 1, "general": 0}.get(source.role.value, 0)
        strength_bonus = {"strong": 3, "medium": 1, "weak": 0}.get(source.strength, 0)
        profile_bonus = 2 if (getattr(source, "key_facts", None) or getattr(source, "supports", None)) else 0
        return overlap * 3 + role_bonus + strength_bonus + profile_bonus

    def evidence_claim_matrix(self) -> dict:
        """Return a simple Claim → Evidence → Source → Section matrix for UI/chat."""
        p = self.ws.get_active()
        if not p:
            return {"claims": [], "summary": {}}
        section_names = {}
        if p.active_template_id:
            tpl = self.ws.get_template(p.active_template_id)
            if tpl:
                section_names = {s.id: f"{s.number} {s.title}" for s in tpl.sections}
        rows = []
        for c in p.claims.values():
            linked = [p.sources[eid] for eid in c.evidence_ids if eid in p.sources]
            candidates = []
            if not linked:
                scored = []
                for src in p.sources.values():
                    if src.use_mode.value == "do_not_use":
                        continue
                    score = self._source_score_for_claim(c.text, src)
                    if score > 0:
                        scored.append((score, src))
                for score, src in sorted(scored, key=lambda x: x[0], reverse=True)[:5]:
                    candidates.append({
                        "source_id": src.id, "title": src.title, "score": score,
                        "role": src.role.value, "strength": src.strength,
                        "supports": getattr(src, "supports", []) or [],
                        "snippet": ((getattr(src, "evidence_snippets", []) or [])[:1] or
                                    [(src.summary or src.user_note or src.text_excerpt)[:220]])[0]
                    })
            rows.append({
                "claim_id": c.id,
                "claim": c.text,
                "section_id": c.section_id or "",
                "section": section_names.get(c.section_id or "", c.info_key or "whole proposal"),
                "status": "supported" if c.supported else (c.support_status or "unsupported"),
                "evidence_count": len(linked),
                "evidence": [{"source_id": s.id, "title": s.title, "role": s.role.value,
                              "strength": s.strength, "supports": getattr(s, "supports", []) or []}
                             for s in linked],
                "suggestions": candidates,
                "note": c.evidence_note,
            })
        summary = {
            "total": len(rows),
            "supported": sum(1 for r in rows if r["evidence_count"] > 0 or r["status"] == "not_needed"),
            "unsupported": sum(1 for r in rows if r["evidence_count"] == 0 and r["status"] != "not_needed"),
        }
        return {"claims": rows, "summary": summary}

    def extract_claims_from_section(self, section_ref: str, replace_existing: bool = True) -> Turn:
        """Extract major factual claims from a drafted section and store them for linking.

        Idempotent per section: re-running replaces this section's previously
        auto-extracted, still-unlinked claims rather than accumulating duplicates.
        Linked claims (with evidence) and manually-added claims are preserved.
        """
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, section_ref) if p.active_template_id else None
        if not ts:
            return Turn(f"No section matching '{section_ref}'.")
        d = p.latest_draft(ts.id)
        if not d or not d.content.strip():
            return Turn("No draft to extract claims from.")
        sensitivity = (getattr(self.settings, "claim_extraction_sensitivity", "strict") or "strict").lower()
        if sensitivity not in {"strict", "balanced", "broad"}:
            sensitivity = "strict"
        cap = {"strict": 6, "balanced": 12, "broad": 20}[sensitivity]
        if sensitivity == "strict":
            guidance = (
                "SENSITIVITY: STRICT (aim for 4-6 claims; never exceed 6). Before including "
                "ANY candidate, apply this test: 'Would an EPSRC reviewer ask for a citation to "
                "support this statement?' If not, DO NOT extract it. Methodology sentences, "
                "design choices, objectives, and hypothesis statements all FAIL this test — "
                "exclude them. Only extract sentences describing the state of the world, the "
                "state of prior art, or the severity of a known problem. "
                "Extract a maximum of 6 claims total. If you identify more than 6 candidate "
                "claims, keep only the 6 that are most central to the proposal's need and "
                "national importance argument — the ones an EPSRC reviewer would most likely "
                "challenge without a citation. Discard the rest. List them most-important first.")
        elif sensitivity == "broad":
            guidance = ("SENSITIVITY: BROAD (aim for 12-20 claims). Extract anything that could "
                        "conceivably need a citation, including borderline statements.")
        else:
            guidance = ("SENSITIVITY: BALANCED (aim for 8-12 claims). Extract the major factual "
                        "or technical claims; ignore headings, aims phrased as intentions, and "
                        "generic statements.")
        items = None
        if self.router.has_any:
            try:
                res = self.router.generate(
                    system=(
                        "Extract the citation-worthy claims from this proposal section. "
                        + guidance + " "
                        "Return STRICT JSON only: {\"claims\":[{\"text\":str, "
                        "\"support_status\":\"unsupported|weak|supported|not_needed\", "
                        "\"evidence_note\":str}]} . "
                        "Use 'not_needed' only for non-factual framing statements. Keep each claim concise."),
                    messages=[{"role": "user", "content": f"SECTION: {ts.title}\n\n{d.content[:12000]}"}],
                    mode="single", role="claim_extract")
                parsed = self._parse_json(res.text)
                if isinstance(parsed, dict):
                    items = parsed.get("claims")
            except Exception:
                items = None
        if not items:
            # Deterministic fallback: capture sentences that look like claims.
            import re
            sentences = re.split(r"(?<=[.!?])\s+", d.content)
            cues = ("will", "can", "enables", "reduces", "improves", "achieves",
                    "demonstrates", "shows", "requires", "addresses", "provides",
                    "is", "are", "%", "kw", "kv", "trl")
            items = []
            for sent in sentences:
                clean = re.sub(r"\s+", " ", sent).strip(" -•\t")
                if 45 <= len(clean) <= 260 and any(c in clean.lower() for c in cues):
                    items.append({"text": clean, "support_status": "unsupported",
                                  "evidence_note": "Extracted automatically; link evidence or mark as not needed."})
                if len(items) >= cap:
                    break
        from .models import Claim, _now
        # Idempotent re-extraction: drop this section's previously auto-extracted
        # claims that are still UNLINKED, so a re-run (where the model may phrase the
        # same claim slightly differently) refreshes them instead of piling up
        # near-duplicate orphans. Linked and manually-added claims are kept.
        removed = 0
        if replace_existing:
            stale = [cid for cid, c in p.claims.items()
                     if c.section_id == ts.id and c.auto_extracted and not c.evidence_ids]
            for cid in stale:
                del p.claims[cid]
            removed = len(stale)
        existing = {c.text.strip().lower(): c for c in p.claims.values()}
        added = 0
        updated = 0
        # Hard cap per sensitivity (strict 6 / balanced 12 / broad 20). The model is
        # told to list claims most-important first, so truncating to the first `cap`
        # keeps the highest-confidence ones and discards the rest before saving.
        for item in items[:cap]:
            text = str(item.get("text", "")).strip() if isinstance(item, dict) else str(item).strip()
            if not text:
                continue
            key = text.lower()
            status = str(item.get("support_status", "unsupported")).lower() if isinstance(item, dict) else "unsupported"
            if status not in {"unsupported", "weak", "supported", "not_needed"}:
                status = "unsupported"
            note = str(item.get("evidence_note", "")).strip() if isinstance(item, dict) else ""
            if key in existing:
                c = existing[key]
                if not c.section_id:
                    c.section_id = ts.id
                c.support_status = "supported" if c.evidence_ids else status
                c.evidence_note = c.evidence_note or note
                c.updated_at = _now()
                updated += 1
            else:
                c = Claim(text=text, section_id=ts.id, support_status=status,
                          evidence_note=note, auto_extracted=True)
                p.claims[c.id] = c
                existing[key] = c   # guard against duplicate text within one extraction run
                added += 1
        self.ws.save_project(p)
        self.ws.log_event(p.id, "extract_claims",
                          {"section": ts.id, "added": added, "updated": updated, "removed": removed})
        return Turn(f"Extracted claims from **{ts.title}**: {added} new, {updated} updated. "
                    "Open the Claims tab to link evidence.")

    def clear_all_claims(self) -> Turn:
        """Delete every claim from the active project. Backs the project up first,
        then empties the claims dict and saves — touching nothing else."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        n = len(p.claims)
        if n == 0:
            return Turn("There are no claims to delete.")
        self.ws.create_project_backup(p, reason="before_clear_all_claims")
        p.claims = {}
        self.ws.save_project(p)
        self.ws.log_event(p.id, "clear_all_claims", {"deleted": n})
        return Turn(f"Deleted {n} claim{'s' if n != 1 else ''}. Backup saved.")

    def auto_link_claims(self, threshold: Optional[int] = None) -> Turn:
        """Best-effort pass: for each UNSUPPORTED claim, find the best-matching source
        already in the register and link it if the match scores at/above the confidence
        threshold; otherwise leave the claim for manual review. Backs up first and only
        touches claims that get a confident match."""
        from .actions import ActionResult
        from .models import _now
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        if threshold is None:
            threshold = int(getattr(self.settings, "claim_autolink_threshold", 6) or 6)
        unsupported = [c for c in p.claims.values()
                       if not c.evidence_ids and c.support_status != "not_needed"]
        if not unsupported:
            return Turn("No unsupported claims to link.")
        usable = [s for s in p.sources.values() if s.use_mode.value != "do_not_use"]
        if not usable:
            return Turn("No usable sources to link against — add sources to the register first.")
        self.ws.create_project_backup(p, reason="before_auto_link_claims")
        linked = 0
        unlinked_texts: list[str] = []
        for c in unsupported:
            best, best_score = None, 0
            for src in usable:
                # Require genuine vocabulary overlap so source quality alone (role/
                # strength bonuses) can't auto-link an unrelated source to a claim.
                if self._claim_source_overlap(c.text, src) == 0:
                    continue
                sc = self._source_score_for_claim(c.text, src)
                if sc > best_score:
                    best, best_score = src, sc
            if best is not None and best_score >= threshold:
                c.evidence_ids.append(best.id)
                c.support_status = "supported"
                if not c.evidence_note:
                    c.evidence_note = f"Auto-linked to '{best.title[:60]}' (match score {best_score})."
                c.updated_at = _now()
                linked += 1
            else:
                unlinked_texts.append(c.text)
        self.ws.save_project(p)
        self.ws.log_event(p.id, "auto_link_claims",
                          {"linked": linked, "unlinked": len(unlinked_texts), "threshold": threshold})
        m = len(unlinked_texts)
        summary = (f"Linked {linked} claim{'s' if linked != 1 else ''} automatically. "
                   f"{m} claim{'s' if m != 1 else ''} still need manual review.")
        if unlinked_texts:
            summary += "\n\nStill needs manual review:\n" + "\n".join(f"- {t}" for t in unlinked_texts)
        res = ActionResult(True, summary, changed=(linked > 0),
                           data={"linked": linked, "unlinked": unlinked_texts, "threshold": threshold})
        return Turn(summary, result=res)

    def delete_claims(self, claim_ids) -> Turn:
        """Delete a specific set of claims (by id). Backs up first, removes only the
        given claims, leaves all others untouched, and saves."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ids = [cid for cid in (claim_ids or []) if cid in p.claims]
        if not ids:
            return Turn("No matching claims to delete.")
        self.ws.create_project_backup(p, reason="before_delete_selected_claims")
        for cid in ids:
            del p.claims[cid]
        self.ws.save_project(p)
        self.ws.log_event(p.id, "delete_claims", {"deleted": len(ids)})
        n = len(ids)
        return Turn(f"Deleted {n} claim{'s' if n != 1 else ''}. Backup saved.")

    def link_claim_to_source(self, claim_id: str, source_id: str) -> Turn:
        """Small UI helper around the action layer."""
        result = actions.execute(self._ctx(), "link_claim", {"claim_id": claim_id, "evidence_id": source_id})
        return Turn(result.summary, result=result)

    # ---- EPSRC Funding Service export (item 5) ----

    def epsrc_export(self) -> Optional[tuple[str, bytes]]:
        """Per-section text blocks for Funding Service copy-paste + formatted V&A document."""
        import io
        import zipfile
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return None
        tpl = self.ws.get_template(p.active_template_id)
        buf = io.BytesIO()
        va_content = {}
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            readme = [f"EPSRC FUNDING SERVICE EXPORT — {p.title}", "=" * 60, "",
                      "HOW TO USE:",
                      "• Vision_and_Approach.docx → format as Arial 11pt, 2cm margins,",
                      "  single spaced. Save as PDF (≤6 pages + 1 Gantt page). Upload.",
                      "• All other .txt files → copy-paste into Funding Service text boxes.",
                      "• Remove any inline citations from Vision/Approach before uploading.",
                      "  All references must be in the References text box only.", "",
                      f"{'Section':<45} {'Words':>6} {'Limit':>6} {'Status':>12}"]
            for s in tpl.sections:
                d = p.latest_draft(s.id)
                wc = len(d.content.split()) if d else 0
                status = "✓ approved" if s.id in p.approved else ("drafted" if d else "MISSING")
                readme.append(f"  {s.title[:43]:<43} {wc:>6} {s.word_limit or '—':>6} {status:>12}")
                content = d.content if d else f"[{s.title.upper()} — NOT YET DRAFTED]"
                if s.id in ("ts_eps_vision", "ts_eps_approach") or \
                        s.title.startswith(("Vision", "Approach")):
                    va_content[s.number] = (s.title, content)
                else:
                    safe = f"{s.number}_{s.title[:35].replace(' ','_').replace('/','')}.txt"
                    header = (f"=== EPSRC FUNDING SERVICE: {s.title.upper()} ===\n"
                              f"Limit: {s.word_limit or 'see guidance'} words | "
                              f"This draft: {wc} words\n{'-'*60}\n\n")
                    z.writestr(safe, header + content)
            readme += ["", "Generated by ATLAS — verify all content before submission."]
            z.writestr("README.txt", "\n".join(readme))
            # Vision and Approach: formatted Word document (save as PDF for upload)
            va_text = ""
            for num in sorted(va_content):
                title, content = va_content[num]
                va_text += f"\n\n{'='*40}\n{title.upper()}\n{'='*40}\n\n{content}"
            try:
                from docx import Document
                from docx.shared import Pt, Cm, RGBColor
                from docx.enum.text import WD_LINE_SPACING
                doc = Document()
                sec = doc.sections[0]
                sec.top_margin = Cm(2); sec.bottom_margin = Cm(2)
                sec.left_margin = Cm(2); sec.right_margin = Cm(2)
                doc.add_heading(p.title, level=1).runs[0].font.name = "Arial"
                for num in sorted(va_content):
                    title, content = va_content[num]
                    h = doc.add_heading(title, level=2)
                    h.runs[0].font.name = "Arial"; h.runs[0].font.size = Pt(11)
                    for para_text in content.split("\n"):
                        par = doc.add_paragraph(para_text)
                        for run in par.runs:
                            run.font.name = "Arial"; run.font.size = Pt(11)
                        pf = par.paragraph_format
                        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
                        pf.space_after = Pt(0)
                doc_buf = io.BytesIO()
                doc.save(doc_buf)
                z.writestr("Vision_and_Approach.docx", doc_buf.getvalue())
            except Exception:
                z.writestr("Vision_and_Approach.txt", va_text)
        buf.seek(0)
        safe = "".join(ch if ch.isalnum() else "_" for ch in p.title)[:40]
        return (f"{safe}_EPSRC_export.zip", buf.getvalue())

    # ---- user-level profile (item 9) ----

    def load_user_profile(self) -> dict:
        from .storage import read_json
        fp = self.settings.workspace_root / "user_profile.json"
        if fp.exists():
            try:
                return read_json(fp)
            except Exception:
                pass
        return {}

    def save_user_profile(self, profile: dict) -> None:
        from .storage import atomic_write_json
        atomic_write_json(self.settings.workspace_root / "user_profile.json",
                          {k: v for k, v in profile.items() if v})

    def user_profile_context(self) -> str:
        p = self.load_user_profile()
        if not p:
            return ""
        return "USER PROFILE:\n" + "\n".join(f"  {k}: {v}" for k, v in p.items() if v)

    # ---- practice interview (item 8) ----

    def practice_interview_start(self) -> Turn:
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return Turn("Draft some sections first, then start a practice interview.")
        tpl = self.ws.get_template(p.active_template_id)
        have = [d for s in tpl.sections if (d := p.latest_draft(s.id))]
        if not have:
            return Turn("Draft at least one section before the practice interview.")
        if not self.router.has_any:
            return Turn("Practice interview needs an LLM provider.")
        brief = self._brief_text(p)
        try:
            res = self.router.generate(
                system=(
                    "You are a senior EPSRC panel member. Based on this proposal, "
                    "ask the FIRST and HARDEST question you would raise at the funding panel. "
                    "Focus on the weakest or most questionable aspect. One question only. "
                    "Be specific to this proposal. Address the researcher as 'you'."),
                messages=[{"role": "user", "content": brief}],
                mode="single", role="practice_q1")
        except ProviderUnavailable:
            return Turn("Practice interview needs an LLM provider.")
        self._practice = {"active": True, "question": res.text, "q_num": 1, "brief": brief}
        return Turn(
            "**EPSRC panel practice interview.** I'll play a panel member.\n\n"
            f"**Panel question 1:**\n\n{res.text}\n\n"
            "_Answer as you would in the real interview. Say 'stop' to end._")

    def practice_interview_answer(self, answer: str) -> Turn:
        if not hasattr(self, "_practice") or not self._practice.get("active"):
            return Turn("No practice session running. Say 'practice interview' to start.")
        if answer.lower().strip() in ("stop", "done", "end"):
            self._practice = {"active": False}
            return Turn("Practice session ended. Well done for going through it.")
        q = self._practice["question"]; q_num = self._practice["q_num"]
        brief = self._practice["brief"]
        if not self.router.has_any:
            return Turn("Needs an LLM provider.")
        try:
            res = self.router.generate(
                system=(
                    "You are a senior EPSRC panel member. First, give DIRECT feedback on "
                    "the researcher's answer (2-3 sentences): was it convincing, specific, "
                    "and complete? What was weak or evasive? Would the panel be satisfied? "
                    "Then ask one tough follow-up question. Stay adversarial but fair."),
                messages=[{"role": "user",
                           "content": f"PROPOSAL:\n{brief}\n\nPANEL QUESTION {q_num}: {q}\n\n"
                                      f"RESEARCHER'S ANSWER:\n{answer}"}],
                mode="single", role=f"practice_q{q_num+1}")
        except ProviderUnavailable:
            return Turn("Needs an LLM provider.")
        parts = res.text.split("\n\n")
        self._practice["question"] = parts[-1] if len(parts) > 1 else res.text
        self._practice["q_num"] = q_num + 1
        return Turn(res.text)

    # ---- chat persistence (survives reloads; tied to the project) ----

    def load_chat(self) -> list:
        from .storage import read_json
        p = self.ws.get_active()
        if not p:
            return []
        fp = self.ws._proj_dir(p.id) / "chat.json"
        if fp.exists():
            try:
                return read_json(fp)
            except Exception:
                return []
        return []

    def save_chat(self, messages: list) -> None:
        from .storage import atomic_write_json
        p = self.ws.get_active()
        if not p:
            return
        try:
            atomic_write_json(self.ws._proj_dir(p.id) / "chat.json",
                              [list(m) for m in messages][-200:])
        except Exception:
            pass

    # ---- writing style (per project) ----

    def set_style(self, text: str) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        p.style_notes = text.strip()
        self.ws.save_project(p)
        self.ws.log_event(p.id, "set_style", {})
        return Turn("Updated the writing style for this project. Drafts will follow it.")

    def set_style_from_proposal(self, text: str) -> Turn:
        """Learn STYLE (not content) from a past proposal and store it per-project."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        if not self.router.has_any:
            return Turn("Learning style needs an LLM provider; none configured.")
        try:
            res = self.router.generate(
                system="Describe the WRITING STYLE of this proposal in 4-6 concise bullet-style "
                       "sentences a co-author could follow: tone, structure, sentence length, how "
                       "claims and evidence are presented, use of headings. Describe style ONLY — "
                       "do not copy or summarise its content.",
                messages=[{"role": "user", "content": text[:14000]}], mode="single",
                role="style")
        except ProviderUnavailable as e:
            return Turn(str(e))
        p.style_notes = res.text.strip()
        self.ws.save_project(p)
        self.ws.log_event(p.id, "style_from_proposal", {})
        return Turn("Learned the writing style from that proposal:\n\n" + res.text.strip())

    # ---- context ----

    def _ctx(self) -> Ctx:
        return Ctx(ws=self.ws, project=self.ws.get_active(), router=self.router,
                   mode=self.settings.control_mode)

    def cockpit(self) -> dict:
        """Exactly what ATLAS knows right now -- for display and for grounding."""
        p = self.ws.get_active()
        if not p:
            return {"active_project": None,
                    "providers": self.settings.active_providers,
                    "projects": self.ws.list_projects()}
        st = actions.project_status(self.ws, p)
        st["active_project"] = p.title
        st["providers"] = self.settings.active_providers
        st["recent_events"] = self.ws.events(p.id, limit=5)
        st["backup_count"] = len(self.ws.list_project_backups(p.id, limit=50))
        try:
            st["final_readiness"] = actions.final_readiness_report(self.ws, p)["verdict"]
        except Exception:
            st["final_readiness"] = "Unknown"
        rep = actions.progress_report(self.ws, p)
        st["pct"] = rep["pct"]
        st["next_actions"] = rep["next_actions"]
        return st

    # ---- ingest a source file into the project library ----

    # ---- extraction diagnostic ----

    def source_extraction_diagnostic(self, source_id: str) -> dict:
        """Return raw extraction info so the user can see exactly what the extractor read."""
        p = self.ws.get_active()
        if not p or source_id not in p.sources:
            return {"error": "Source not found"}
        s = p.sources[source_id]
        import sys
        result = {
            "python": sys.executable,
            "file": s.path or "(no path stored)",
            "filename": s.filename or s.title,
            "excerpt_chars": len(s.text_excerpt),
            "excerpt_preview": s.text_excerpt[:400] if s.text_excerpt else "(empty)",
            "file_exists": False,
            "file_chars": 0,
            "file_preview": "",
            "file_error": "",
            "extracted_assets": list(getattr(s, "extracted_assets", []) or []),
        }
        if s.path:
            from pathlib import Path
            fp = Path(s.path)
            result["file_exists"] = fp.exists()
            if fp.exists():
                from .ingest import extract_text
                ft = extract_text(fp)
                result["file_chars"] = len(ft)
                result["file_preview"] = ft[:400]
                result["file_error"] = ft[:200] if ft.startswith("[") else ""
            else:
                result["file_error"] = f"File not found at path: {s.path}"
        return result

    # ---- style learning system ----

    _STYLE_EXTRACT_SYSTEM = """You are a forensic writing analyst extracting a COMPLETE, PRECISE writing style profile
from a funded research proposal. This profile will be used to make future proposals sound
identical in style — a skilled reader should not be able to tell they came from different people.

Be SPECIFIC and MEASURABLE at every level. Never write "clear language" or "formal tone" —
write "opens each body paragraph with a bold declarative claim of 8-12 words, then provides
evidence in the following 2-3 sentences". Every rule must be so specific that a writer could
follow it without seeing the original.

Return ONLY valid JSON. Use EXACTLY this structure:

{
  "items": [
    {
      "category": "CATEGORY NAME",
      "rule": "SPECIFIC, ACTIONABLE rule — describe the pattern precisely",
      "example": "Exact phrase/sentence from the proposal (max 40 words)",
      "applies_to": ["vision", "approach", "capability", "resources", "ethics", "all"]
    }
  ]
}

Extract 4-6 items per category. Cover ALL of these categories:

1. VOICE & PERSON — first person singular/plural, impersonal, active/passive balance,
   level of confidence (hedged vs assertive), how 'we' vs 'I' vs 'the project' is used

2. SENTENCE ARCHITECTURE — typical sentence length (count words in 10 sentences and report
   the average), sentence complexity patterns, subordinate clause placement, preferred
   connector words, how technical and plain sentences are mixed

3. PARAGRAPH CONSTRUCTION — topic sentence pattern (claim first vs context first),
   paragraph length (number of sentences), evidence placement within paragraphs,
   how each paragraph closes, transitions between paragraphs

4. CLAIM-EVIDENCE STRUCTURE — how claims are stated, how evidence is introduced,
   citation placement (mid-sentence, end of sentence, own line), how numerical evidence
   is integrated, how 'this demonstrates that...' style links are used

5. VISION SECTION ANATOMY — exactly how this section opens (what comes in the first
   paragraph), how importance/timeliness is established, how the gap is framed,
   how the proposal's contribution is announced, how benefits are described

6. APPROACH SECTION ANATOMY — how objectives are numbered/stated, how methodology
   sub-sections are structured, how feasibility is argued, how risks are introduced
   and mitigated, how the work plan is described

7. CAPABILITY SECTION PATTERNS — how track record is framed (narrative vs list),
   how team members are introduced, how publications are referenced, how facilities
   are described, how collaborations are positioned

8. OPENING MOVES — the exact pattern of the first sentence of EACH major section
   (what type of sentence opens each section), how sections signal their purpose

9. TRANSITION LANGUAGE — specific transition phrases used (list them verbatim),
   how sections are linked, how paragraphs connect within sections

10. TECHNICAL LANGUAGE REGISTER — domain terminology density, how acronyms are
    handled (introduced vs assumed), how specialised terms are explained or not,
    level of assumed reader knowledge

11. IMPACT & BENEFIT FRAMING — how applications are described, how beneficiaries
    are named, how the 'so what' is argued, whether economic/societal/scientific
    impact is primary, how national importance is established

12. QUANTITATIVE SPECIFICS — approximate word count per section, sentences per
    paragraph (average), words per sentence (average), heading frequency, bullet
    point vs prose balance, figure/table reference style

Do not omit any category. Be forensically precise — this is the foundation of every
subsequent draft. Vague rules are useless; specific rules are everything."""

    def learn_style_from_source(self, source_id: str) -> Turn:
        """Extract structured writing style rules from an uploaded proposal document."""
        p = self.ws.get_active()
        if not p or source_id not in p.sources:
            return Turn("Source not found.")
        s = p.sources[source_id]
        if not self.router.has_any:
            return Turn("Style extraction needs an LLM provider.")
        # Get text
        full_text = ""
        if s.path:
            try:
                from .ingest import extract_text
                from pathlib import Path
                ft = extract_text(Path(s.path))
                if ft.strip() and not ft.startswith("["):
                    full_text = ft
            except Exception:
                pass
        if not full_text.strip():
            full_text = s.text_excerpt
        if not full_text.strip() or full_text.startswith("["):
            return Turn("No readable text in this source. See the extraction diagnostic "
                        "for this source to understand why.")
        try:
            res = self.router.generate(
                system=self._STYLE_EXTRACT_SYSTEM,
                messages=[{"role": "user",
                           "content": f"PROPOSAL TEXT:\n\n{full_text[:50000]}"}],
                mode="single", role="style_learn")
        except ProviderUnavailable:
            return Turn("Style extraction needs an LLM provider.")
        import json, re
        content = res.text.strip()
        m = re.search(r'\{.*\}', content, re.S)
        if not m:
            return Turn("Could not parse style output. Try again.")
        try:
            data = json.loads(m.group(0))
        except Exception:
            return Turn("Could not parse style output. Try again.")
        items = data.get("items", [])
        if not items:
            return Turn("No style items extracted. The document may have insufficient text.")
        # Store as PENDING (not yet approved) — user approves the checklist
        import time
        pending = [{"id": f"sty_{i}", "category": it.get("category",""),
                    "rule": it.get("rule",""), "example": it.get("example",""),
                    "approved": False, "source": s.title}
                   for i, it in enumerate(items)]
        # Store in a temporary session key (not in project yet — needs approval)
        self._pending_style = pending
        self.ws.log_event(p.id, "style_learn", {"source": source_id, "items": len(items)})
        return Turn(f"Extracted **{len(items)} style rules** from '{s.title}'. "
                    "Review and approve them in the Style tab.")

    def get_pending_style(self) -> list[dict]:
        return getattr(self, "_pending_style", [])

    def approve_style_items(self, approved_items: list[dict]) -> None:
        """Save approved style items to the project, replacing any previous ones."""
        p = self.ws.get_active()
        if not p:
            return
        p.style_items = approved_items
        self.ws.save_project(p)
        self._pending_style = []
        self.ws.log_event(p.id, "style_approve",
                          {"items": len(approved_items)})


    def revise_style_table_from_instruction(self, instruction: str) -> Turn:
        """Update the saved structured style table itself from a chat request.

        This is deliberately separate from revise_section_guidance_for_style().
        Users often say "fix/revise/fill the style table" and expect the table rows
        in the Style tab to change, not only the template drafting guidance. This
        method makes that mutation explicit, saved, and auditable.
        """
        if not (instruction or "").strip():
            return Turn("Tell me what to change in the style table — e.g. "
                        "'remove duplicate rows', 'approve all rows', or "
                        "'make the tone rule more concise'. Nothing was changed.")
        p = self.ws.get_active()
        if not p:
            return Turn("Open or create a project first.")
        current = [dict(i) for i in (p.style_items or [])]
        if not current and not (p.style_notes or "").strip():
            return Turn("There is no style table to revise yet. Upload a reference proposal in the Style tab or add style notes first.")

        # Small deterministic controls that do not need a model.
        low = instruction.lower()
        if "approve all" in low and current:
            for i in current:
                i["approved"] = True
            p.style_items = current
            self.ws.save_project(p)
            self.ws.log_event(p.id, "style_table_update", {"mode": "approve_all", "rows": len(current)})
            return Turn(f"Approved all {len(current)} style-table rows and saved the project.")
        if ("remove" in low or "delete" in low) and "duplicate" in low and current:
            seen = set(); cleaned = []
            for i in current:
                key = (i.get("category", "").strip().lower(), i.get("rule", "").strip().lower())
                if key in seen:
                    continue
                seen.add(key); cleaned.append(i)
            p.style_items = cleaned
            self.ws.save_project(p)
            self.ws.log_event(p.id, "style_table_update", {"mode": "dedupe", "before": len(current), "after": len(cleaned)})
            return Turn(f"Removed duplicate style-table rows. Saved {len(cleaned)} row(s), down from {len(current)}.")

        if not self.router.has_any:
            return Turn("Changing the style table from free text needs an LLM provider. I can still approve all or remove duplicate rows deterministically.")

        seed = current or [{
            "id": "sty_notes_1",
            "category": "General",
            "rule": (p.style_notes or "").strip(),
            "example": "",
            "applies_to": ["all"],
            "approved": True,
        }]
        payload = json.dumps(seed, ensure_ascii=False, indent=2)
        try:
            res = self.router.generate(
                system=(
                    "You update a proposal-writing STYLE TABLE. Return ONLY a JSON array. "
                    "Each item must have: id, category, rule, example, applies_to, approved. "
                    "Preserve useful existing rows, fix wrong values, fill missing category/rule/example/applies_to fields, "
                    "remove duplicates, and follow the user's instruction. Do not invent project facts. "
                    "Use applies_to as a list of lower-case section keywords or ['all']."
                ),
                messages=[{"role":"user", "content": (
                    f"USER INSTRUCTION:\n{instruction}\n\n"
                    f"CURRENT STYLE TABLE JSON:\n{payload}\n\n"
                    "Return the corrected complete style table JSON array only."
                )}],
                mode="single", role="style_table_update")
            data = self._parse_json(res.text, expect_list=True)
        except Exception as e:
            return Turn(f"I could not update the style table because the model call failed: {str(e)[:220]}")
        if not isinstance(data, list):
            return Turn("I tried to update the style table, but the model did not return a valid JSON table. Nothing was changed.")

        cleaned = []
        for idx, item in enumerate(data, start=1):
            if not isinstance(item, dict):
                continue
            rule = str(item.get("rule", "")).strip()
            if not rule:
                continue
            applies = item.get("applies_to", ["all"])
            if isinstance(applies, str):
                applies = [applies]
            if not isinstance(applies, list) or not applies:
                applies = ["all"]
            cleaned.append({
                "id": str(item.get("id") or f"sty_chat_{idx}"),
                "category": str(item.get("category") or "General").strip(),
                "rule": rule,
                "example": str(item.get("example") or "").strip(),
                "applies_to": [str(a).strip().lower() for a in applies if str(a).strip()] or ["all"],
                "approved": bool(item.get("approved", True)),
            })
        if not cleaned:
            return Turn("The proposed style-table update produced no usable rows. Nothing was changed.")

        before = len(current)
        p.style_items = cleaned
        self.ws.save_project(p)
        self.ws.log_event(p.id, "style_table_update", {"mode": "llm", "before": before, "after": len(cleaned)})
        approved = sum(1 for i in cleaned if i.get("approved", True))
        return Turn(
            f"Updated and saved the style table: {len(cleaned)} row(s), {approved} approved. "
            "Go to the Style tab to inspect the rows. If you want section drafting guidance to use these changes, ask me to align the section guidance with the style table."
        )

    def revise_section_table_from_instruction(self, instruction: str) -> Turn:
        """Update the active template/section settings table from a chat request.

        This controls the table shown in Style → "The six EPSRC sections". It is
        intentionally separate from the style-rules table: users may ask ATLAS to
        fix wrong word limits, assessment focus, source keys, or drafting guidance
        and expect the table itself to change.
        """
        if not (instruction or "").strip():
            return Turn("Tell me what to change in the section settings — e.g. "
                        "'set the Vision word limit to 800' or 'fix the assessment "
                        "focus for Approach'. Nothing was changed.")
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return Turn("Open or create a project with an active template first.")
        tpl = self.ws.get_template(p.active_template_id)
        if not tpl:
            return Turn("No active template was found.")
        if not self.router.has_any:
            return Turn("Updating the section/settings table from free text needs an LLM provider. You can still edit and save the table manually in the Style tab.")

        rows = []
        for ts in tpl.sections:
            rows.append({
                "id": ts.id,
                "number": ts.number,
                "title": ts.title,
                "word_limit": ts.word_limit,
                "assessment_focus": ts.assessment_focus,
                "drafting_guidance": ts.drafting_guidance,
                "source_keys": list(ts.source_keys or []),
            })
        payload = json.dumps(rows, ensure_ascii=False, indent=2)
        try:
            res = self.router.generate(
                system=(
                    "You update a proposal SECTION SETTINGS TABLE. Return ONLY a JSON array. "
                    "Each item must have: id, number, title, word_limit, assessment_focus, drafting_guidance, source_keys. "
                    "Preserve all existing section ids and titles unless the user explicitly asks to rename them. "
                    "Fix wrong values, fill missing guidance/focus/word limits, and follow the user's instruction. "
                    "source_keys must be chosen only from this allowed list: " + ", ".join(INFO_KEYS.keys()) + ". "
                    "Do not invent project facts; this table is template guidance, not proposal content."
                ),
                messages=[{"role": "user", "content": (
                    f"USER INSTRUCTION:\n{instruction}\n\n"
                    f"CURRENT SECTION SETTINGS TABLE JSON:\n{payload}\n\n"
                    "Return the corrected complete section settings table JSON array only."
                )}],
                mode="single", role="section_table_update")
            data = self._parse_json(res.text, expect_list=True)
        except Exception as e:
            return Turn(f"I could not update the section settings table because the model call failed: {str(e)[:220]}")
        if not isinstance(data, list):
            return Turn("I tried to update the section settings table, but the model did not return a valid JSON table. Nothing was changed.")

        from .models import TemplateSection
        by_id = {ts.id: ts for ts in tpl.sections}
        by_title = {ts.title.strip().lower(): ts for ts in tpl.sections}
        valid_keys = set(INFO_KEYS.keys())
        updated_by_id = {}
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            sid = str(item.get("id", "")).strip()
            title = str(item.get("title", "")).strip().lower()
            base = by_id.get(sid)
            if base is None and sid:
                base = next((ts for ts in tpl.sections if ts.id.endswith(sid) or sid.endswith(ts.id)), None)
            if base is None and title:
                base = by_title.get(title) or next((ts for ts in tpl.sections if title in ts.title.lower() or ts.title.lower() in title), None)
            if base is None and idx < len(tpl.sections):
                base = tpl.sections[idx]
            if not base:
                continue
            raw_keys = item.get("source_keys", base.source_keys)
            if isinstance(raw_keys, str):
                raw_keys = [k.strip() for k in raw_keys.split(",")]
            if not isinstance(raw_keys, list):
                raw_keys = list(base.source_keys or [])
            source_keys = [str(k).strip() for k in raw_keys if str(k).strip() in valid_keys]
            try:
                word_limit = int(item.get("word_limit", base.word_limit) or 0)
            except Exception:
                word_limit = base.word_limit
            updated_by_id[base.id] = TemplateSection(
                id=base.id,
                number=str(item.get("number", base.number) or base.number),
                title=base.title,
                purpose=base.purpose,
                drafting_guidance=str(item.get("drafting_guidance", base.drafting_guidance) or base.drafting_guidance),
                assessment_focus=str(item.get("assessment_focus", base.assessment_focus) or base.assessment_focus),
                word_limit=max(word_limit, 0),
                source_keys=source_keys,
            )
        if not updated_by_id:
            return Turn("The proposed section table update did not contain any recognised sections. Nothing was changed.")

        if tpl.builtin:
            tpl = self.ws.duplicate_as_custom(tpl)
            p.active_template_id = tpl.id
            self.ws.save_project(p)
        tpl.sections = [updated_by_id.get(ts.id, ts) for ts in tpl.sections]
        self.ws.save_custom_template(tpl)
        self.ws.log_event(p.id, "section_table_update", {"sections": len(updated_by_id), "from_chat": True})
        return Turn(
            f"Updated and saved the section settings table for {len(updated_by_id)} section(s). "
            "Go to the Style tab to inspect the table. The table should now refresh because its UI key follows the saved table content."
        )

    def validate_and_fix_template_epsrc(self) -> Turn:
        """Compare the active template against the authoritative EPSRC responsive-mode
        guidance (Nov 2023) and fix any wrong or missing values in word_limit,
        assessment_focus, source_keys, and section numbers.
        Does NOT touch drafting_guidance tone — only fixes structural/metadata columns.
        Returns a summary of what was changed."""
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return Turn("No active project or template.")
        tpl = self.ws.get_template(p.active_template_id)
        if not tpl:
            return Turn("Template not found.")

        # Authoritative EPSRC values (Nov 2023 responsive mode, UKRI Funding Service)
        EPSRC_CANONICAL = {
            "ts_eps_summary": {
                "word_limit": 550,
                "assessment_focus": "Plain English summary suitable for public; context, challenge, aims, potential applications and benefits",
                "source_keys": ["topic", "objectives", "impact", "national_importance", "summary_plain"],
                "number": "0",
            },
            "ts_eps_theme": {
                "word_limit": 1,
                "assessment_focus": "Single letter A–J indicating EPSRC thematic area (administrative routing only)",
                "source_keys": ["thematic_area"],
                "number": "0b",
            },
            "ts_eps_vision": {
                "word_limit": 1500,
                "assessment_focus": "Excellent quality and importance; advances understanding; timely; impacts world-leading research/society/economy/environment; identifies beneficiaries; national importance",
                "source_keys": ["topic", "novelty", "objectives", "impact", "national_importance", "background"],
                "number": "1",
            },
            "ts_eps_approach": {
                "word_limit": 2000,
                "assessment_focus": "Effective and appropriate methodology; feasible with risks identified and managed; builds on previous work; maximises translation to impact; research environment; facilities; project plan with milestones",
                "source_keys": ["methodology", "workplan", "risks", "data_management", "outputs"],
                "number": "2",
            },
            "ts_eps_capability": {
                "word_limit": 1500,
                "assessment_focus": "Relevant experience appropriate to career stage; balance of skills; leadership and management; positive research environment; R4RI format: 1000w modules + 500w additions",
                "source_keys": ["track_record", "r4ri"],
                "number": "3",
            },
            "ts_eps_refs": {
                "word_limit": 1000,
                "assessment_focus": "All references cited anywhere in the application (not in other sections); no hyperlinks; use DOIs where available; no other content",
                "source_keys": ["references"],
                "number": "4",
            },
            "ts_eps_resources": {
                "word_limit": 1000,
                "assessment_focus": "Justify more costly resources only (staff, significant travel, equipment >£25k, exceptional consumables, facilities, Exceptions); demonstrate comprehensive, appropriate, optimal use",
                "source_keys": ["resources_costs"],
                "number": "5",
            },
            "ts_eps_ethics": {
                "word_limit": 500,
                "assessment_focus": "Identify and evaluate ethical/RRI considerations and management; explain if none apply; address animal/human/biological risk if relevant",
                "source_keys": ["ethics_rri"],
                "number": "6",
            },
            "ts_eps_facilities": {
                "word_limit": 250,
                "assessment_focus": "Named facility (from EPSRC list), proposed usage/costs, confirmed agreement; or state no facility needed",
                "source_keys": ["facilities"],
                "number": "7",
            },
        }

        if tpl.builtin:
            tpl = self.ws.duplicate_as_custom(tpl)
            p.active_template_id = tpl.id
            self.ws.save_project(p)

        changes = []
        updated_sections = []
        for ts in tpl.sections:
            canon = EPSRC_CANONICAL.get(ts.id)
            if not canon:
                updated_sections.append(ts)
                continue
            fixes = {}
            # Word limit
            if ts.word_limit != canon["word_limit"]:
                fixes["word_limit"] = (ts.word_limit, canon["word_limit"])
            # Assessment focus — fix if empty or clearly wrong (too short / generic)
            canon_focus = canon["assessment_focus"]
            if not ts.assessment_focus or len(ts.assessment_focus) < 30:
                fixes["assessment_focus"] = (ts.assessment_focus, canon_focus)
            # Source keys — add any missing canonical keys
            current_keys = set(ts.source_keys or [])
            canonical_keys = set(canon["source_keys"])
            missing_keys = canonical_keys - current_keys
            if missing_keys:
                fixes["source_keys_added"] = (list(missing_keys), list(canonical_keys))
            # Section number
            if str(ts.number) != str(canon["number"]):
                fixes["number"] = (ts.number, canon["number"])

            if fixes:
                new_wl = canon["word_limit"] if "word_limit" in fixes else ts.word_limit
                new_af = canon_focus if "assessment_focus" in fixes else ts.assessment_focus
                new_keys = list(canonical_keys) if "source_keys_added" in fixes else list(ts.source_keys or [])
                new_num = str(canon["number"]) if "number" in fixes else ts.number
                updated_ts = ts.model_copy(update={
                    "word_limit": new_wl,
                    "assessment_focus": new_af,
                    "source_keys": new_keys,
                    "number": new_num,
                })
                updated_sections.append(updated_ts)
                fix_desc = []
                if "word_limit" in fixes:
                    fix_desc.append(f"word_limit {fixes['word_limit'][0]} → {fixes['word_limit'][1]}")
                if "assessment_focus" in fixes:
                    fix_desc.append("assessment_focus (was empty/too short → set to EPSRC standard)")
                if "source_keys_added" in fixes:
                    fix_desc.append(f"source_keys: added {', '.join(sorted(missing_keys))}")
                if "number" in fixes:
                    fix_desc.append(f"number {fixes['number'][0]} → {fixes['number'][1]}")
                changes.append(f"**{ts.title}**: {'; '.join(fix_desc)}")
            else:
                updated_sections.append(ts)

        if not changes:
            return Turn("✅ Template is already consistent with the EPSRC Nov 2023 responsive-mode guidance. No changes needed.")

        tpl.sections = updated_sections
        self.ws.save_custom_template(tpl)
        self.ws.log_event(p.id, "validate_template_epsrc",
                          {"changes": len(changes)})
        summary = "\n".join(f"- {c}" for c in changes)
        return Turn(
            f"✅ Fixed **{len(changes)} section(s)** against EPSRC Nov 2023 guidance.\n\n"
            f"Changes made (drafting guidance text was NOT touched):\n{summary}\n\n"
            "The updated template is saved. Refresh the section table in the Style tab to see the corrections.")

    def revise_section_guidance_for_style(self) -> Turn:
        """After style approval, rewrite each section's drafting_guidance to be
        explicitly aligned with the approved style rules. This ensures the template
        table and the style profile always say the same thing."""
        p = self.ws.get_active()
        if not p or not p.style_items or not p.active_template_id:
            return Turn("No approved style rules or no template. Extract and approve style first.")
        if not self.router.has_any:
            return Turn("Needs an LLM provider.")
        tpl = self.ws.get_template(p.active_template_id)
        if not tpl:
            return Turn("No template found.")

        # Build compact style summary for the revision prompt
        approved = [i for i in p.style_items if i.get("approved", True) and i.get("rule")]
        if not approved:
            return Turn("No approved style rules to apply.")

        style_compact = "\n".join(
            f"[{i.get('category','')}] {i.get('rule','')}"
            for i in approved)

        if tpl.builtin:
            tpl = self.ws.duplicate_as_custom(tpl)
            p.active_template_id = tpl.id
            self.ws.save_project(p)

        updated_sections = []
        for ts in tpl.sections:
            # Filter style rules relevant to this section
            section_key = ts.title.lower()
            relevant = [i for i in approved
                        if "all" in i.get("applies_to", ["all"])
                        or any(k in section_key for k in i.get("applies_to", []))]
            if not relevant:
                relevant = approved  # fallback: use all rules
            rel_style = "\n".join(f"[{i['category']}] {i['rule']}" for i in relevant)
            try:
                res = self.router.generate(
                    system=(
                        "You are revising the drafting guidance for one section of an EPSRC proposal. "
                        "The guidance must now explicitly incorporate the approved writing style rules. "
                        "Keep all EPSRC-specific content requirements intact. Add concrete writing "
                        "instructions at the START of the guidance that reference the style rules. "
                        "The result should be clear, actionable, and specific — the AI drafting "
                        "the section must follow BOTH the content requirements AND the style rules. "
                        "Write the revised guidance as a single paragraph or short set of bullet "
                        "points. Do NOT include section headers. Max 250 words."),
                    messages=[{"role": "user",
                               "content": (f"SECTION: {ts.title}\n\n"
                                           f"CURRENT GUIDANCE:\n{ts.drafting_guidance}\n\n"
                                           f"APPROVED STYLE RULES TO INCORPORATE:\n{rel_style}")}],
                    mode="single", role="revise_guidance")
                new_guidance = res.text.strip()
            except Exception:
                new_guidance = ts.drafting_guidance  # keep original if LLM fails
            updated_sections.append(ts.model_copy(
                update={"drafting_guidance": new_guidance}))

        tpl.sections = updated_sections
        self.ws.save_custom_template(tpl)
        self.ws.log_event(p.id, "revise_guidance_for_style", {"sections": len(updated_sections)})
        return Turn(f"Updated drafting guidance for all {len(updated_sections)} sections "
                    "to be consistent with your approved style rules. Every draft will now "
                    "follow the style explicitly.")

    def style_prompt(self) -> str:
        """Build the style instruction string that is injected into every draft prompt."""
        p = self.ws.get_active()
        if not p or not p.style_items:
            return p.style_notes if p else ""
        by_cat: dict[str, list[str]] = {}
        for item in p.style_items:
            if not item.get("approved", True):
                continue
            cat = item.get("category", "General")
            rule = item.get("rule", "")
            if rule:
                by_cat.setdefault(cat, []).append(rule)
        if not by_cat:
            return p.style_notes or ""
        lines = ["WRITING STYLE (follow precisely — the final proposal should feel like "
                 "it was written by the same person as the reference proposal):"]
        for cat, rules in by_cat.items():
            lines.append(f"\n{cat}:")
            for r in rules:
                lines.append(f"  • {r}")
        if p.style_notes:
            lines.append(f"\nAdditional style notes: {p.style_notes}")
        return "\n".join(lines)

    # ---- proposal-focused evidence profiling -----------------------------

    _SUPPORT_CATEGORIES = [
        "novelty", "need", "technical_feasibility", "impact", "team_capability",
        "risk_reduction", "route_to_exploitation", "methodology", "background"
    ]

    def _fallback_source_profile(self, title: str, text: str, user_note: str = "",
                                 purpose: str = "", role: str = "general") -> dict:
        """Cheap, deterministic source profiling so auto-ingest is useful even
        without an LLM. The LLM profile action can refine this later."""
        import re
        raw = " ".join(x for x in [title, purpose, role, user_note, text] if x)
        low = raw.lower()
        supports = []
        signals = {
            "novelty": ["novel", "new", "first", "original", "innovation", "state of the art", "gap"],
            "need": ["need", "challenge", "problem", "barrier", "market", "demand", "shortcoming"],
            "technical_feasibility": ["test", "validated", "prototype", "experiment", "simulation", "measured", "demonstrat"],
            "impact": ["impact", "emission", "cost", "efficiency", "safety", "benefit", "carbon", "industrial"],
            "team_capability": ["track record", "facility", "laboratory", "expertise", "team", "partner"],
            "risk_reduction": ["risk", "mitigation", "de-risk", "failure", "uncertainty", "safety"],
            "route_to_exploitation": ["commercial", "exploitation", "route", "customer", "deployment", "scale", "manufactur"],
            "methodology": ["method", "model", "approach", "workflow", "algorithm", "design", "analysis"],
        }
        for cat, words in signals.items():
            if any(w in low for w in words):
                supports.append(cat)
        if not supports:
            supports = ["background"]

        # Short sentence extraction with a bias to quantified or proposal-useful lines.
        sentences = [re.sub(r"\s+", " ", x).strip(" -•\t")
                     for x in re.split(r"(?<=[.!?])\s+|\n+", text or user_note or title)
                     if len(x.strip()) > 35]
        scored = []
        for sent in sentences[:80]:
            sl = sent.lower()
            score = 0
            score += 2 if re.search(r"\d", sent) else 0
            score += 2 if any(w in sl for w in ["result", "show", "demonstrat", "increase", "reduce", "efficien", "cost", "risk"]) else 0
            score += 1 if any(w in sl for w in ["gap", "limitation", "challenge", "need", "method", "test"]) else 0
            scored.append((score, sent[:240]))
        scored.sort(key=lambda x: x[0], reverse=True)
        key_facts = [x[1] for x in scored[:5] if x[0] > 0] or [x[1] for x in scored[:3]]
        if user_note and user_note.strip() and user_note[:240] not in key_facts:
            key_facts = [user_note.strip()[:240]] + key_facts[:4]

        themes = []
        for word in re.findall(r"[A-Za-z][A-Za-z\-]{4,}", raw):
            wl = word.lower().strip("-")
            if wl not in {"proposal", "source", "document", "research", "therefore", "which", "about", "using"}:
                themes.append(wl)
        # Keep stable order, top few frequent terms
        freq = {}
        for t in themes:
            freq[t] = freq.get(t, 0) + 1
        proposal_themes = [k for k, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]

        return {
            "key_facts": key_facts[:6],
            "proposal_themes": proposal_themes,
            "evidence_snippets": key_facts[:3],
            "supports": supports[:6],
            "confidence": "medium" if text.strip() or user_note.strip() else "low",
            "source_quality_note": "Auto-profiled from extracted text/notes; review before relying on it."
        }

    def _apply_source_profile(self, source, profile: dict) -> None:
        from .models import _now
        cats = set(self._SUPPORT_CATEGORIES)
        def _list(name, limit=8):
            val = profile.get(name, []) if isinstance(profile, dict) else []
            if isinstance(val, str):
                val = [val]
            return [str(x).strip() for x in (val or []) if str(x).strip()][:limit]
        source.key_facts = _list("key_facts", 8)
        source.proposal_themes = _list("proposal_themes", 10)
        source.evidence_snippets = _list("evidence_snippets", 6)
        supports = [x for x in _list("supports", 8) if x in cats]
        source.supports = supports or ["background"]
        source.confidence = str(profile.get("confidence", source.confidence or "medium")).lower()
        if source.confidence not in {"low", "medium", "high"}:
            source.confidence = "medium"
        source.source_quality_note = str(profile.get("source_quality_note", "")).strip()
        source.profile_updated_at = _now()

    def profile_source(self, source_id: str) -> Turn:
        """Turn a stored source into a small evidence register entry."""
        p = self.ws.get_active()
        if not p or source_id not in p.sources:
            return Turn("Source not found.")
        s = p.sources[source_id]
        from .models import _AI_TEXT_MODES
        text = s.summary or s.user_note or s.text_excerpt or ""
        if s.use_mode not in _AI_TEXT_MODES:
            # Respect use-mode: profile only title + user's own note, never extracted text.
            text = s.user_note or s.title
        if not text.strip():
            prof = self._fallback_source_profile(s.title, "", s.user_note, s.purpose, s.role.value)
            self._apply_source_profile(s, prof)
            self.ws.save_project(p)
            return Turn("Profiled from title/notes only. Add a summary or note to make it stronger.")
        prof = None
        if self.router.has_any and s.use_mode in _AI_TEXT_MODES:
            sys = (
                "You are converting a source into a proposal evidence-register entry. "
                "Return STRICT JSON only with this schema: {"
                "\"key_facts\":[str], \"proposal_themes\":[str], \"evidence_snippets\":[str], "
                "\"supports\":[one or more of: novelty, need, technical_feasibility, impact, "
                "team_capability, risk_reduction, route_to_exploitation, methodology, background], "
                "\"confidence\":\"low|medium|high\", \"source_quality_note\":str}. "
                "Be concise. Facts and snippets must be paraphrased, not copied verbatim. "
                "Focus on proposal use: novelty, need, feasibility, impact, capability, risk and exploitation."
            )
            try:
                res = self.router.generate(
                    system=sys,
                    messages=[{"role": "user", "content": f"TITLE: {s.title}\nROLE: {s.role.value}\nPURPOSE: {s.purpose}\n\nSOURCE TEXT/NOTES:\n{text[:24000]}"}],
                    mode="single", role="source_profile")
                prof = self._parse_json(res.text)
            except Exception:
                prof = None
        if not prof:
            prof = self._fallback_source_profile(s.title, text, s.user_note, s.purpose, s.role.value)
        self._apply_source_profile(s, prof)
        self.ws.save_project(p)
        self.ws.log_event(p.id, "profile_source", {"id": source_id, "supports": s.supports})
        return Turn(
            f"Profiled **{s.title}** as proposal evidence.\n\n"
            f"**Supports:** {', '.join(s.supports) or 'background'}\n"
            f"**Confidence:** {s.confidence}\n"
            f"**Key facts:**\n" + "\n".join(f"- {x}" for x in s.key_facts[:5])
        )

    # Canonical purpose options (mirror of the UI's PURPOSES list; kept here so the
    # backend can validate a proposed purpose without importing the UI layer).
    _PURPOSE_OPTIONS = ["Literature review", "Justify necessity", "Strengthen impact",
                        "Background", "Methodology support", "Track record", "Other"]

    def recommend_sections_for_source(self, source_id: str) -> dict:
        """Read a source and RECOMMEND how to file it: which EPSRC sections it feeds
        (info_keys) AND a best-guess role, purpose and use-mode — each with a short
        rationale — so the user only has to confirm or tweak rather than set it all
        from scratch. Stores the proposal on the source (suggested_info_keys +
        suggested_meta); does NOT change the committed info_keys/role/purpose/use_mode.

        Returns {"summary", "recommendations":[{key,label,why}],
                 "role"|"purpose"|"use_mode": {"value","why"} or None} or {"error"}."""
        from .templates_builtin import INFO_KEYS
        from .models import _AI_TEXT_MODES, SourceRole, UseMode
        p = self.ws.get_active()
        if not p or source_id not in p.sources:
            return {"error": "Source not found."}
        s = p.sources[source_id]
        text = s.summary or s.text_excerpt or s.user_note or ""
        if s.use_mode not in _AI_TEXT_MODES:
            text = s.user_note or s.title  # respect copyright: never use extracted text

        role_vals = [e.value for e in SourceRole]
        umode_vals = [e.value for e in UseMode]

        from .models import SourceRole
        role_labels = {"gap": "Gap — weak/dated prior art", "foundation": "Foundation — build on",
                       "justification": "Justification — why necessary",
                       "evidence": "Evidence — backs a claim", "contrast": "Contrast — we beat it",
                       "general": "General background"}

        def _finish(recs: list[dict], roles: list[dict], meta: dict) -> dict:
            recs = [r for r in recs if r.get("key") in INFO_KEYS][:6]
            s.suggested_info_keys = {r["key"]: r.get("why", "") for r in recs}
            # Validate proposed role(s) against the allowed values; keep order, drop dupes/bad.
            clean_roles: dict = {}
            for r in roles:
                rv = r.get("value")
                if rv in role_vals and rv not in clean_roles:
                    clean_roles[rv] = str(r.get("why", ""))[:200]
            s.suggested_roles = clean_roles
            # Validate purpose/use_mode.
            clean_meta: dict = {}
            if meta.get("purpose") in self._PURPOSE_OPTIONS:
                clean_meta["purpose"] = meta["purpose"]; clean_meta["purpose_why"] = str(meta.get("purpose_why", ""))[:200]
            if meta.get("use_mode") in umode_vals:
                clean_meta["use_mode"] = meta["use_mode"]; clean_meta["use_mode_why"] = str(meta.get("use_mode_why", ""))[:200]
            s.suggested_meta = clean_meta
            self.ws.save_project(p)
            self.ws.log_event(p.id, "recommend_sections",
                              {"id": source_id, "keys": list(s.suggested_info_keys),
                               "roles": list(clean_roles), "meta": list(clean_meta)})
            out = {"summary": (s.summary or text)[:600],
                   "recommendations": [{"key": r["key"], "label": INFO_KEYS[r["key"]],
                                        "why": r.get("why", "")} for r in recs],
                   "roles": [{"value": rv, "label": role_labels.get(rv, rv), "why": why}
                             for rv, why in clean_roles.items()]}
            for f in ("purpose", "use_mode"):
                out[f] = ({"value": clean_meta[f], "why": clean_meta.get(f + "_why", "")}
                          if f in clean_meta else None)
            return out

        # Deterministic fallback: match source title/themes/text against key labels.
        def _keyword_reco() -> list[dict]:
            hay = " ".join([s.title or "", " ".join(s.proposal_themes or []),
                            " ".join(s.key_facts or []), text]).lower()
            hits = []
            for k, label in INFO_KEYS.items():
                terms = [k.replace("_", " ")] + [w for w in label.lower()
                                                 .replace("(", " ").replace(")", " ").split()
                                                 if len(w) > 4]
                if any(t in hay for t in terms):
                    hits.append({"key": k, "why": f"Mentions {label.split('(')[0].strip().lower()}."})
            return hits[:5]

        if not text.strip():
            return {"error": "No readable text on this source yet — summarise it first, "
                             "then I can recommend how to file it."}

        if not self.router.has_any:
            out = _finish(_keyword_reco(), [], {})
            out["note"] = "Keyword-based suggestion (no LLM) — review carefully."
            return out

        keys = ", ".join(f"{k} ({v})" for k, v in INFO_KEYS.items())
        sys = (
            "You classify a source for an EPSRC proposal. Return STRICT JSON only:\n"
            "{\"recommendations\":[{\"key\":\"<info_key>\",\"why\":\"clause\"}],"
            "\"roles\":[{\"value\":\"<role>\",\"why\":\"clause\"}],"
            "\"purpose\":{\"value\":\"<purpose>\",\"why\":\"clause\"},"
            "\"use_mode\":{\"value\":\"<use_mode>\",\"why\":\"clause\"}}\n"
            "- recommendations: the 1-4 sections it genuinely supports; do not pad. "
            "key MUST be one of these info_keys (label in parentheses): " + keys + "\n"
            "- roles: 1-2 roles this source plays in the argument; list the primary first. "
            "Each value MUST be one of: " + ", ".join(role_vals) + " (gap=weak/dated prior art "
            "cited to motivate; foundation=strong work you build on; justification=why the "
            "work is needed; evidence=backs a specific claim; contrast=competing approach you "
            "beat; general=background). Only give a second role if it genuinely applies.\n"
            "- purpose MUST be one of: " + ", ".join(self._PURPOSE_OPTIONS) + ".\n"
            "- use_mode MUST be one of: " + ", ".join(umode_vals) + " — infer from the document "
            "type: a published paper → metadata_abstract; an open/preprint → open_access; the "
            "applicant's own report/data → user_owned; a previous internal proposal → "
            "internal_doc; if unsure, prefer the more restrictive option. This is a copyright "
            "guess for the user to confirm.")
        try:
            res = self.router.generate(
                sys, [{"role": "user", "content":
                       f"SOURCE TITLE: {s.title}\nKIND: {s.kind.value}\n\nCONTENT:\n{text[:16000]}"}],
                mode="single", role="recommend_sections")
            data = self._parse_json(res.text) or {}
        except ProviderUnavailable as e:
            return {"error": str(e)}
        if not isinstance(data, dict):
            data = {}
        recs = data.get("recommendations")
        roles = data.get("roles")
        roles = [r for r in roles if isinstance(r, dict) and r.get("value")] if isinstance(roles, list) else []
        if not isinstance(recs, list) or not recs:
            recs = _keyword_reco()
            if not recs and not roles and not any(isinstance(data.get(f), dict) for f in ("purpose", "use_mode")):
                return {"error": "Couldn't classify this source — set the fields manually."}
        meta = {}
        for f in ("purpose", "use_mode"):
            v = data.get(f)
            if isinstance(v, dict) and v.get("value"):
                meta[f] = str(v["value"]).strip()
                meta[f + "_why"] = str(v.get("why", "")).strip()
        return _finish([r for r in recs if isinstance(r, dict) and r.get("key")], roles, meta)

    def apply_suggested_sections(self, source_id: str) -> Turn:
        """Approve the stored recommendation: copy suggested_info_keys onto the
        source's committed info_keys."""
        from .templates_builtin import INFO_KEYS
        p = self.ws.get_active()
        if not p or source_id not in p.sources:
            return Turn("Source not found.")
        s = p.sources[source_id]
        keys = [k for k in s.suggested_info_keys if k in INFO_KEYS]
        if not keys:
            return Turn("No section recommendation to apply — run Recommend sections first.")
        s.info_keys = keys
        self.ws.save_project(p)
        self.ws.log_event(p.id, "apply_suggested_sections", {"id": source_id, "keys": keys})
        return Turn(f"Set sections for '{s.title[:50]}': {', '.join(keys)}.")

    def _project_context_for_chat(self) -> str:
        """Richer project context for chat/co-pilot behaviour, still compact."""
        p = self.ws.get_active()
        if not p:
            return "No active project."
        c = self.cockpit()
        lines = [_short_state(c)]
        tpl = self.ws.get_template(p.active_template_id) if p.active_template_id else None
        if tpl:
            lines.append("\nSections:")
            for ts in tpl.sections:
                d = p.latest_draft(ts.id)
                lines.append(f"- {ts.number} {ts.title}: {p.status_of(ts).value}; words={len(d.content.split()) if d else 0}; assessed_on={ts.assessment_focus[:120]}")
        if p.sources:
            lines.append("\nEvidence register (compact):")
            for s in list(p.sources.values())[:20]:
                supports = ",".join(getattr(s, "supports", []) or []) or s.role.value
                facts = "; ".join((getattr(s, "key_facts", []) or [])[:2])
                lines.append(f"- {s.title[:70]} | role={s.role.value} | supports={supports} | confidence={getattr(s, 'confidence', 'medium')} | {facts[:240]}")
        missing = []
        if tpl:
            for ts in tpl.sections:
                for k in ts.source_keys:
                    sec = p.info.get(k)
                    if not (sec and sec.content.strip()):
                        missing.append(k)
        if missing:
            lines.append("\nMissing brief fields: " + ", ".join(sorted(set(missing))[:20]))
        matrix = self.evidence_claim_matrix()
        if matrix.get("claims"):
            summ = matrix.get("summary", {})
            lines.append(f"\nClaim-evidence matrix: {summ.get('supported', 0)}/{summ.get('total', 0)} claims supported; {summ.get('unsupported', 0)} unsupported.")
            for row in matrix.get("claims", [])[:10]:
                ev = ", ".join(e["title"][:45] for e in row.get("evidence", [])[:2]) or "NO LINKED EVIDENCE"
                lines.append(f"- [{row['section']}] {row['claim'][:160]} -> {ev}")
        elif p.unsupported_claims():
            lines.append("\nUnsupported claims: " + "; ".join(c.text for c in p.unsupported_claims()[:8]))
        lines.append("\nChat style: be concise, practical and project-specific. Challenge weak logic; do not produce long generic advice unless asked.")
        return "\n".join(lines)[:16000]

    def proposal_strategy_review(self) -> Turn:
        """High-level advisor check: what should be fixed before more drafting."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        context = self._project_context_for_chat()
        if not self.router.has_any:
            c = self.cockpit()
            advice = ["**Proposal adviser — quick deterministic check**"]
            if c.get("unsupported_claims"):
                advice.append("- Link unsupported claims to source evidence before relying on them.")
            if c.get("sources", 0) < 3:
                advice.append("- Add more sources/evidence before drafting the whole proposal.")
            if c.get("pct", 0) < 100:
                advice.append("- Draft, review and approve remaining sections.")
            advice.append("- Run coherence and claim audit before export.")
            return Turn("\n".join(advice))
        try:
            res = self.router.generate(
                system=(
                    "You are a senior proposal adviser. Review the current project state and give a concise, practical plan. "
                    "Do NOT rewrite the project. Focus on five headings: 1) funder logic, 2) missing evidence, "
                    "3) weakest section/risk, 4) next 3 actions, 5) questions for the PI. "
                    "Only ask questions that genuinely block stronger drafting. Be direct and avoid generic advice."),
                messages=[{"role": "user", "content": context}], mode="single", role="proposal_strategy")
        except ProviderUnavailable:
            return Turn("Proposal adviser needs an LLM provider.")
        self.ws.log_event(p.id, "proposal_strategy_review", {})
        return Turn("**Proposal adviser**\n\n" + res.text.strip())

    def section_advisor(self, section_ref: str) -> Turn:
        """Pre-draft/deep section check using template, evidence and current draft."""
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, section_ref) if p.active_template_id else None
        if not ts:
            return Turn(f"No section matching '{section_ref}'.")
        preview = self.draft_knowledge_preview(section_ref) or {}
        draft = p.latest_draft(ts.id)
        payload = {
            "section": f"{ts.number} {ts.title}",
            "purpose": ts.purpose,
            "guidance": ts.drafting_guidance,
            "assessment_focus": ts.assessment_focus,
            "word_limit": ts.word_limit,
            "status": p.status_of(ts).value,
            "brief_info": preview.get("info", []),
            "sources": preview.get("sources", []),
            "unsupported_claims": preview.get("cautions", []),
            "current_draft": (draft.content[:2500] if draft else ""),
        }
        if not self.router.has_any:
            missing = [x["key"] for x in payload["brief_info"] if not x.get("present")]
            return Turn("**Section adviser**\n\n" +
                        ("Missing brief fields: " + ", ".join(missing) if missing else "Brief fields look populated.") +
                        f"\nSources selected: {len(payload['sources'])}. Run Red-team review after drafting.")
        try:
            res = self.router.generate(
                system=(
                    "You are a proposal section adviser. Before drafting/revising, assess the section logic. "
                    "Return concise markdown with: What this section must prove; strongest available evidence; "
                    "missing information/questions for PI; weak or unsupported claims; recommended drafting approach. "
                    "Be specific to the template and evidence. Avoid generic grant-writing advice."),
                messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                mode="single", role="section_advisor")
        except ProviderUnavailable:
            return Turn("Section adviser needs an LLM provider.")
        return Turn(f"**Section adviser — {ts.title}**\n\n" + res.text.strip())

    # ---- structured source summarisation (no length limit) ----

    _SUMMARY_SYSTEM = (
        "You are extracting ALL useful information from a source document for use in an "
        "EPSRC research proposal. Produce a COMPREHENSIVE, structured summary — do not omit "
        "anything that could be useful for writing or justifying a proposal. "
        "Organise it under EXACTLY these markdown headings:\n\n"
        "### Core findings / contributions\n"
        "What the document establishes, claims, or demonstrates.\n\n"
        "### Methods / techniques\n"
        "Approaches, tools, models, experimental setups, datasets used.\n\n"
        "### Quantitative results\n"
        "Specific numbers, measurements, performance figures, statistics. Capture exact values.\n\n"
        "### Limitations & gaps (state of the art)\n"
        "Weaknesses, open problems, unsolved challenges, shortcomings of current approaches — "
        "the things a new project could address.\n\n"
        "### Relevance to a proposal\n"
        "How this could support a proposal, justify a need, motivate new work, or evidence a claim.\n\n"
        "Use bullet points under each heading. Be specific and factual — keep exact numbers and "
        "named methods. Paraphrase; do NOT copy sentences verbatim. There is NO length limit — "
        "be thorough and capture everything of value. If a heading has nothing, write '- (none)'."
    )

    def _structured_summary(self, text: str) -> str:
        """Comprehensive, categorised extraction. No output length cap.
        Best-effort: any LLM failure (bad key, network, rate limit) degrades to no
        summary rather than crashing the add-source flow."""
        if not text.strip() or not self.router.has_any:
            return ""
        try:
            res = self.router.generate(
                system=self._SUMMARY_SYSTEM,
                messages=[{"role": "user", "content": text[:60000]}],
                mode="single", role="summarise_full")
            return res.text.strip()
        except Exception:
            return ""

    def summarise_source(self, source_id: str) -> Turn:
        """(Re)generate a comprehensive structured summary for a source, reading the
        FULL extracted text from the stored file (not the truncated excerpt)."""
        p = self.ws.get_active()
        if not p or source_id not in p.sources:
            return Turn("Source not found.")
        s = p.sources[source_id]
        from .models import _AI_TEXT_MODES
        if s.use_mode not in _AI_TEXT_MODES:
            return Turn(f"This source's use-mode ('{s.use_mode.value}') does not permit "
                        "sending its text to an LLM. Change the use-mode (e.g. to "
                        "'user_owned' or 'open_access') if you have the right to do so.")
        if not self.router.has_any:
            return Turn("Summarising needs an LLM provider.")

        def _is_error(t: str) -> bool:
            """True when extract_text returned an error marker rather than real content."""
            t = t.strip()
            return (t.startswith("[") or
                    "not installed" in t.lower() or
                    "could not extract" in t.lower() or
                    "install" in t.lower()[:60])

        # Try to get full text from the file on disk
        full_text = ""
        file_error = ""
        if s.path:
            try:
                from .ingest import extract_text
                from pathlib import Path
                ft = extract_text(Path(s.path))
                if _is_error(ft):
                    file_error = ft.strip("[]")
                elif ft.strip():
                    full_text = ft
            except Exception as ex:
                file_error = str(ex)

        # Fall back to stored excerpt if file read failed
        if not full_text.strip():
            stored = s.text_excerpt or ""
            if stored.strip() and not _is_error(stored):
                full_text = stored

        # Nothing usable — give targeted install instructions
        if not full_text.strip():
            filename = s.filename or s.title
            ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
            import sys as _sys
            py = _sys.executable
            if "pypdf-not-installed" in file_error or ext == "pdf":
                return Turn(
                    "**pypdf is not installed in the Python environment running this app.**\n\n"
                    f"Python running the app: `{py}`\n\n"
                    "Fix — run this in your terminal:\n"
                    f"```\n{py} -m pip install pypdf\n```\n"
                    "Then restart with `streamlit run app.py`.\n\n"
                    "⚠️ Note: installing pypdf in a *different* environment (e.g. a separate "
                    "venv) won't help — it must be installed for the Python shown above.\n\n"
                    "Alternative: open the PDF, select all text (⌘A), copy and paste it "
                    "into the **Note** field for this source.")
            if "docx-not-installed" in file_error or ext == "docx":
                return Turn(
                    "**python-docx is not installed in the Python environment running this app.**\n\n"
                    f"Python running the app: `{py}`\n\n"
                    f"Fix:\n```\n{py} -m pip install python-docx\n```\n"
                    "Then restart with `streamlit run app.py`.")
            return Turn(
                "No readable text found in this source. "
                + (f"Extraction error: `{file_error}`. " if file_error else "")
                + "You can paste the key content into the **Note** field "
                  "and ATLAS will use that for drafting.")

        summ = self._structured_summary(full_text)
        if not summ:
            return Turn("Could not generate a summary (LLM unavailable).")
        s.summary = summ
        # Keep the proposal-focused evidence profile in sync with the summary.
        self._apply_source_profile(
            s,
            self._fallback_source_profile(s.title, summ, s.user_note, s.purpose, s.role.value)
        )
        self.ws.save_project(p)
        self.ws.log_event(p.id, "summarise_source", {"id": source_id,
                          "chars_in": len(full_text), "chars_out": len(summ)})
        return Turn(f"**Summarised '{s.title}'** ({len(full_text):,} chars → {len(summ):,} chars). "
                    f"This full summary is now used when drafting. "
                    f"Review and edit it in the box.\n\n" + summ)

    def save_source_summary(self, source_id: str, summary: str) -> bool:
        p = self.ws.get_active()
        if not p or source_id not in p.sources:
            return False
        src = p.sources[source_id]
        src.summary = summary
        self._apply_source_profile(
            src,
            self._fallback_source_profile(src.title, summary, src.user_note, src.purpose, src.role.value)
        )
        self.ws.save_project(p)
        return True

    # ---- draft knowledge preview (see exactly what feeds a draft) ----

    def draft_knowledge_preview(self, section_ref: str) -> Optional[dict]:
        """Return the exact knowledge that will be sent to the model when drafting this
        section — brief info, ranked sources (with role), and cautions — for display."""
        p = self.ws.get_active()
        if not p or not p.active_template_id:
            return None
        ts = actions._resolve_section(p, self.ws, section_ref)
        if not ts:
            return None
        info_items = []
        for k in ts.source_keys:
            sec = p.info.get(k)
            content = (sec.content.strip() if sec and sec.content else "")
            info_items.append({"key": k, "present": bool(content),
                               "preview": content[:400]})
        from .models import UseMode
        wired = [s for s in p.sources.values()
                 if (not s.info_keys or set(s.info_keys) & set(ts.source_keys))
                 and s.use_mode != UseMode.do_not_use]
        ranked = actions._rank_sources(ts, wired, n=5)
        source_items = []
        for s in ranked:
            body = s.ai_context_text() or ""
            source_items.append({
                "title": s.citation() or s.title,
                "role": s.role.value,
                "use_mode": s.use_mode.value,
                "cite_only": s.cite_only,
                "has_summary": bool(s.summary),
                "chars": len(body),
                "preview": body[:600],
                "supports": list(getattr(s, "supports", []) or []),
                "confidence": getattr(s, "confidence", "medium"),
                "key_facts": list(getattr(s, "key_facts", []) or [])[:4],
                "evidence_snippets": list(getattr(s, "evidence_snippets", []) or [])[:3],
            })
        unsup = [c.text for c in p.unsupported_claims()]
        # sources wired but NOT selected (so the user knows what was left out)
        excluded = [s.title for s in wired if s not in ranked]
        return {"section": ts.title, "word_limit": ts.word_limit,
                "info": info_items, "sources": source_items,
                "cautions": unsup, "excluded": excluded,
                "style": self._style_block(p).strip(),
                "assessment_focus": ts.assessment_focus}

    # ── deferred per-reviewer-point accept/reject ──────────────────────────
    # A review's points can be triaged individually and the decisions persist on
    # the Review (so triage survives reloads); a revision then acts only on the
    # points the user ACCEPTED, leaving rejected ones consciously dismissed.

    def review_view(self, section: str) -> Optional[dict]:
        """Structured review for a section with each point's persisted decision
        merged in, plus tier counts. None if there is no review."""
        from .reviews import parse_review, short_label
        p = self.ws.get_active()
        if not p:
            return None
        ts = actions._resolve_section(p, self.ws, section)
        if not ts:
            return None
        rev = p.reviews.get(ts.id)
        if not rev:
            return None
        parsed = parse_review(rev.content)
        counts = {"weak": 0, "medium": 0, "strong": 0}
        n_accepted = n_rejected = n_pending = 0
        for ci, cat in enumerate(parsed["categories"]):
            counts[cat["tier"]] = counts.get(cat["tier"], 0) + 1
            cat["abbrev"] = short_label(cat["name"], ci)
            for pi, pt in enumerate(cat["points"]):
                pt["decision"] = rev.decisions.get(pt["key"], "pending")
                pt["ref"] = f"{cat['abbrev']}{pi + 1}"
                n_accepted += pt["decision"] == "accepted"
                n_rejected += pt["decision"] == "rejected"
                n_pending += pt["decision"] == "pending"
        parsed["section"] = ts.title
        parsed["section_id"] = ts.id
        parsed["tier_counts"] = counts
        parsed["decision_counts"] = {"accepted": n_accepted, "rejected": n_rejected,
                                     "pending": n_pending}
        return parsed

    def _valid_point_keys(self, rev) -> set[str]:
        from .reviews import parse_review
        return {pt["key"] for cat in parse_review(rev.content)["categories"]
                for pt in cat["points"]}

    def set_review_decision(self, section: str, point_key: str, decision: str) -> Turn:
        """Accept / reject / reset (pending) a single review point. Persisted."""
        decision = (decision or "").strip().lower()
        if decision not in ("accepted", "rejected", "pending"):
            return Turn("Decision must be 'accepted', 'rejected' or 'pending'.")
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, section)
        if not ts or ts.id not in p.reviews:
            return Turn("No review to act on — run a review first.")
        rev = p.reviews[ts.id]
        if point_key not in self._valid_point_keys(rev):
            return Turn("That review point no longer exists (the review may have changed).")
        if decision == "pending":
            rev.decisions.pop(point_key, None)
        else:
            rev.decisions[point_key] = decision
        self.ws.save_project(p)
        return Turn(f"Point {point_key} marked {decision}.")

    def set_review_decisions_bulk(self, section: str, decision: str,
                                  tier: Optional[str] = None) -> Turn:
        """Apply one decision to many points at once — optionally only those in a
        given tier ('weak'|'medium'|'strong'). decision 'pending' clears them."""
        from .reviews import parse_review
        decision = (decision or "").strip().lower()
        if decision not in ("accepted", "rejected", "pending"):
            return Turn("Decision must be 'accepted', 'rejected' or 'pending'.")
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, section)
        if not ts or ts.id not in p.reviews:
            return Turn("No review to act on — run a review first.")
        rev = p.reviews[ts.id]
        n = 0
        for cat in parse_review(rev.content)["categories"]:
            if tier and cat["tier"] != tier:
                continue
            for pt in cat["points"]:
                if decision == "pending":
                    if rev.decisions.pop(pt["key"], None) is not None:
                        n += 1
                else:
                    rev.decisions[pt["key"]] = decision
                    n += 1
        self.ws.save_project(p)
        scope = f" {tier}" if tier else ""
        return Turn(f"Marked {n}{scope} point(s) {decision}.")

    def revise_from_review(self, section: str, notes: Optional[dict] = None,
                           overall: str = "") -> Turn:
        """Revise the section against the accepted review points (plus any per-category
        instructions in `notes`, keyed by category index as a string) AND/OR a single
        `overall` instruction that applies across the whole section. Rejected and
        pending points are left out. An overall instruction alone is enough to revise."""
        from .reviews import parse_review, short_label
        p = self.ws.get_active()
        if not p:
            return Turn("No active project.")
        ts = actions._resolve_section(p, self.ws, section)
        if not ts:
            return Turn(f"No section matching '{section}'.")
        rev = p.reviews.get(ts.id)
        if not rev:
            return Turn("No review to act on — run a review first.")
        notes = notes or {}
        overall = (overall or "").strip()
        parsed = parse_review(rev.content)
        parts: list[str] = []
        for ci, cat in enumerate(parsed["categories"]):
            abbrev = short_label(cat["name"], ci)
            accepted = [pt for pt in cat["points"]
                        if rev.decisions.get(pt["key"]) == "accepted"]
            note = str(notes.get(str(ci), "") or "").strip()
            sel = [f"{abbrev}{int(pt['key'].split(':')[1]) + 1}: {pt['text']}"
                   for pt in accepted]
            if note and sel:
                parts.append(f"**{cat['name']}**: {note}\n  Also address: " + "; ".join(sel))
            elif note:
                parts.append(f"**{cat['name']}**: {note}")
            elif sel:
                parts.append(f"**{cat['name']}**:\n" + "\n".join(f"- {s}" for s in sel))
        blocks: list[str] = []
        if overall:
            blocks.append("OVERALL INSTRUCTION (apply across the whole section):\n" + overall)
        if parts:
            blocks.append("\n\n".join(parts))
        if not blocks:
            return Turn("Write an overall instruction, accept at least one review point, or "
                        "add a per-category instruction before applying.")
        instruction = "\n\n".join(blocks)
        res = actions.execute(self._ctx(), "revise_section",
                              {"section": section, "instructions": instruction})
        return Turn(res.summary, result=res)

    def add_source_file(self, filename: str, data: bytes, purpose: str = "",
                        kind: Optional[str] = None, user_note: str = "",
                        info_keys: Optional[list[str]] = None, strength: str = "medium",
                        role: str = "general", use_mode: str = "user_owned",
                        summarize: bool = True, original_path: str = "",
                        extract_assets: bool = True) -> Turn:
        p = self.ws.get_active()
        if not p:
            return Turn("No active project — create or open one before adding sources.")
        import time
        from .ingest import extract_text, kind_from_name, safe_name, file_sha256, extract_embedded_images
        from .models import Source, SourceKind, SourceRole, UseMode, _AI_TEXT_MODES
        from .storage import atomic_write_bytes
        from pathlib import Path
        try:
            srole = SourceRole(role)
        except Exception:
            srole = SourceRole.general
        try:
            umode = UseMode(use_mode)
        except Exception:
            umode = UseMode.user_owned
        k = kind or kind_from_name(filename)
        safe = safe_name(filename)
        stored = self.ws._proj_dir(p.id) / "sources" / f"{int(time.time())}_{safe}"
        atomic_write_bytes(stored, data)
        try:
            sha = file_sha256(stored)
        except Exception:
            sha = ""
        text = extract_text(stored)
        summary = ""
        # Only summarise when text is real content (not an error marker)
        text_is_real = text.strip() and not text.strip().startswith("[")
        if (summarize and text_is_real and k != "image" and self.router.has_any
                and umode in _AI_TEXT_MODES):
            summary = self._structured_summary(text)
        # Store the real text (or empty) — never store error markers in text_excerpt
        clean_text = text if text_is_real else ""
        assets: list[str] = []
        if extract_assets and filename.lower().endswith((".pdf", ".pptx")):
            assets_dir = self.ws._proj_dir(p.id) / "sources" / "assets" / stored.stem
            try:
                assets = [str(x) for x in extract_embedded_images(stored, assets_dir)]
            except Exception:
                assets = []
        src = Source(title=filename, kind=SourceKind(k), purpose=purpose, role=srole,
                     use_mode=umode,
                     info_keys=[x for x in (info_keys or [])], strength=strength,
                     user_note=user_note, summary=summary, text_excerpt=clean_text[:12000],
                     filename=filename, path=str(stored), original_path=original_path,
                     file_sha256=sha, extracted_assets=assets)
        # Lightweight evidence profile is created immediately so the source becomes useful
        # in the proposal workflow even before the user clicks “Summarise”.
        profile_basis = (summary + "\n" + clean_text[:6000]).strip() or user_note
        self._apply_source_profile(
            src,
            self._fallback_source_profile(filename, profile_basis, user_note, purpose, srole.value)
        )
        p.sources[src.id] = src
        self.ws.save_project(p)
        self.ws.log_event(p.id, "add_source", {"id": src.id, "kind": k, "purpose": purpose,
                                              "original_path": original_path,
                                              "assets": len(assets)})
        msg = f"Added source '{filename}' ({k})" + (f" for {purpose}" if purpose else "") + "."
        if assets:
            msg += f" Extracted {len(assets)} embedded image(s)."
        if summary:
            msg += f"\nSummary: {summary}"
        elif k == "image":
            msg += " Image stored — add a note describing it so ATLAS can use it."
        elif not text.strip():
            msg += " (no text could be extracted)."
        elif text.strip().startswith("["):
            msg += f" ({text.strip('[]')})."
        return Turn(msg)

    def add_source_file_from_path(self, file_path: str, purpose: str = "Downloaded/imported source",
                                  user_note: str = "", info_keys: Optional[list[str]] = None,
                                  strength: str = "medium", role: str = "general",
                                  use_mode: str = "user_owned", summarize: bool = False,
                                  extract_assets: bool = True) -> Turn:
        from pathlib import Path
        fp = Path(file_path).expanduser()
        if not fp.exists() or not fp.is_file():
            return Turn(f"File not found: {file_path}")
        return self.add_source_file(fp.name, fp.read_bytes(), purpose=purpose,
                                    user_note=user_note, info_keys=info_keys,
                                    strength=strength, role=role, use_mode=use_mode,
                                    summarize=summarize, original_path=str(fp),
                                    extract_assets=extract_assets)

    def scan_source_folder(self, folder: str, recursive: bool = False) -> dict:
        """Preview supported source files before importing them.

        Unlike the original auto-ingest flow, this is deliberately read-only. It
        returns a table the UI can show to the user, including duplicate status,
        so the user chooses which files to import.
        """
        p = self.ws.get_active()
        if not p:
            return {"ok": False, "message": "No active project — create or open one first.",
                    "files": [], "found": 0}
        from pathlib import Path
        from .ingest import iter_source_files, file_sha256, kind_from_name
        root = Path(folder).expanduser()
        if not root.exists() or not root.is_dir():
            return {"ok": False, "message": f"Folder not found: {root}",
                    "files": [], "found": 0}
        known_paths = {s.original_path for s in p.sources.values() if s.original_path}
        known_hashes = {s.file_sha256 for s in p.sources.values() if s.file_sha256}
        rows = []
        for fp in iter_source_files(root, recursive=recursive):
            duplicate = False
            reason = ""
            sha = ""
            try:
                sha = file_sha256(fp)
                if str(fp) in known_paths:
                    duplicate = True; reason = "same path already imported"
                elif sha in known_hashes:
                    duplicate = True; reason = "same file content already imported"
            except Exception as e:
                duplicate = True; reason = f"cannot read file: {e}"
            try:
                size_kb = round(fp.stat().st_size / 1024, 1)
            except Exception:
                size_kb = 0
            rows.append({
                "import": not duplicate,
                "name": fp.name,
                "path": str(fp),
                "kind": kind_from_name(fp.name),
                "suffix": fp.suffix.lower(),
                "size_kb": size_kb,
                "duplicate": duplicate,
                "status": "skip — " + reason if duplicate else "ready",
                "sha256": sha,
            })
        return {"ok": True,
                "message": f"Found {len(rows)} supported file(s) in {root}. Select the files to import.",
                "files": rows, "found": len(rows), "folder": str(root)}

    def import_selected_source_files(self, file_paths: list[str],
                                     purpose: str = "Downloaded/imported source",
                                     user_note: str = "", info_keys: Optional[list[str]] = None,
                                     strength: str = "medium", role: str = "general",
                                     use_mode: str = "user_owned", summarize: bool = True,
                                     extract_assets: bool = True,
                                     progress_callback=None) -> dict:
        """Import only the source files chosen by the user after a folder preview.
        progress_callback(i, n, name) is called after each file so callers can update a UI bar."""
        p = self.ws.get_active()
        if not p:
            return {"ok": False, "message": "No active project — create or open one first.",
                    "added": 0, "skipped": 0, "errors": []}
        from pathlib import Path
        from .ingest import is_supported_source_file, file_sha256
        known_paths = {s.original_path for s in p.sources.values() if s.original_path}
        known_hashes = {s.file_sha256 for s in p.sources.values() if s.file_sha256}
        added, skipped, errors, messages = 0, 0, [], []
        for raw in file_paths or []:
            try:
                fp = Path(raw).expanduser()
                if not fp.exists() or not fp.is_file():
                    errors.append(f"{raw}: file not found")
                    continue
                if not is_supported_source_file(fp):
                    errors.append(f"{fp.name}: unsupported file type")
                    continue
                sha = file_sha256(fp)
                if str(fp) in known_paths or sha in known_hashes:
                    skipped += 1
                    continue
                turn = self.add_source_file_from_path(str(fp), purpose=purpose,
                                                      user_note=user_note,
                                                      info_keys=info_keys,
                                                      strength=strength, role=role,
                                                      use_mode=use_mode,
                                                      summarize=summarize,
                                                      extract_assets=extract_assets)
                if turn.reply.lower().startswith("added source"):
                    added += 1
                    known_paths.add(str(fp)); known_hashes.add(sha)
                    messages.append(turn.reply.split("\n", 1)[0])
                    if progress_callback:
                        try:
                            progress_callback(added + skipped,
                                              len(file_paths or []), fp.name)
                        except Exception:
                            pass
                else:
                    errors.append(f"{fp.name}: {turn.reply}")
            except Exception as e:
                errors.append(f"{raw}: {e}")
        self.ws.log_event(p.id, "import_selected_source_files", {
            "selected": len(file_paths or []), "added": added,
            "skipped": skipped, "errors": len(errors)})
        return {"ok": True,
                "message": f"Imported {added} selected file(s), skipped {skipped} duplicate(s).",
                "added": added, "skipped": skipped, "errors": errors,
                "messages": messages}

    def import_sources_from_folder(self, folder: str, recursive: bool = False,
                                   purpose: str = "Downloaded/imported source",
                                   user_note: str = "", info_keys: Optional[list[str]] = None,
                                   strength: str = "medium", role: str = "general",
                                   use_mode: str = "user_owned", summarize: bool = False,
                                   extract_assets: bool = True) -> dict:
        """Import every supported source file in a local folder (legacy helper).

        The Streamlit UI now previews files first and calls import_selected_source_files;
        this bulk helper remains available for explicit commands/tests. It skips
        duplicates using original path and SHA256.
        """
        p = self.ws.get_active()
        if not p:
            return {"ok": False, "message": "No active project — create or open one first.",
                    "added": 0, "skipped": 0, "errors": []}
        from pathlib import Path
        from .ingest import iter_source_files, file_sha256
        root = Path(folder).expanduser()
        files = iter_source_files(root, recursive=recursive)
        if not root.exists() or not root.is_dir():
            return {"ok": False, "message": f"Folder not found: {root}",
                    "added": 0, "skipped": 0, "errors": []}
        known_paths = {s.original_path for s in p.sources.values() if s.original_path}
        known_hashes = {s.file_sha256 for s in p.sources.values() if s.file_sha256}
        added, skipped, errors, messages = 0, 0, [], []
        for fp in files:
            try:
                sha = file_sha256(fp)
                if str(fp) in known_paths or sha in known_hashes:
                    skipped += 1
                    continue
                turn = self.add_source_file_from_path(str(fp), purpose=purpose,
                                                      user_note=user_note,
                                                      info_keys=info_keys,
                                                      strength=strength, role=role,
                                                      use_mode=use_mode,
                                                      summarize=summarize,
                                                      extract_assets=extract_assets)
                if turn.reply.lower().startswith("added source"):
                    added += 1
                    known_paths.add(str(fp)); known_hashes.add(sha)
                    messages.append(turn.reply.split("\n", 1)[0])
                else:
                    errors.append(f"{fp.name}: {turn.reply}")
            except Exception as e:
                errors.append(f"{fp.name}: {e}")
        self.ws.log_event(p.id, "import_sources_from_folder", {
            "folder": str(root), "recursive": recursive, "added": added,
            "skipped": skipped, "errors": len(errors)})
        return {"ok": True, "message": f"Imported {added} file(s), skipped {skipped} duplicate(s).",
                "added": added, "skipped": skipped, "errors": errors,
                "messages": messages, "folder": str(root), "found": len(files)}

    # ---- ingest a successful proposal into a reusable template ----

    def import_template_from_text(self, name: str, text: str) -> Turn:
        """Extract a reusable TEMPLATE STRUCTURE (not the content) from an example
        proposal, validate it, and save it as a custom template. Fails honestly if
        the model doesn't return usable JSON — never saves a half-formed template."""
        if not self.router.has_any:
            return Turn("Importing a template needs an LLM provider; none is configured.")
        text = (text or "").strip()
        if len(text) < 200:
            return Turn("That file looks too short to extract a template from.")
        text = text[:24000]  # cap tokens
        from .templates_builtin import INFO_KEYS
        keys = ", ".join(INFO_KEYS.keys())
        sys = ("You extract a REUSABLE proposal template structure from an example "
               "proposal. Return STRICT JSON only — no prose, no code fences — of the form:\n"
               '{"name":str,"description":str,"style_notes":str,"sections":'
               '[{"number":str,"title":str,"purpose":str,"drafting_guidance":str,'
               '"source_keys":[str]}]}\n'
               f"Each source_keys entry MUST be one of: {keys}. Capture the section "
               "STRUCTURE and writing STYLE, never the specific project's content.")
        try:
            res = self.router.generate(
                system=sys,
                messages=[{"role": "user",
                           "content": f"Template name: {name}\n\nProposal:\n{text}"}],
                mode="single", role="import")
        except ProviderUnavailable as e:
            return Turn(f"Import failed: {e}")

        import json
        import re
        m = re.search(r"\{.*\}", res.text.strip(), re.S)
        if not m:
            return Turn("Couldn't extract a template — the model didn't return JSON. "
                        "Try again, or paste a cleaner version of the proposal.")
        try:
            data = json.loads(m.group(0))
            from .models import Template, TemplateSection
            valid = set(INFO_KEYS.keys())
            sections = [TemplateSection(
                number=str(s.get("number", "")), title=s["title"],
                purpose=s.get("purpose", ""), drafting_guidance=s.get("drafting_guidance", ""),
                source_keys=[k for k in s.get("source_keys", []) if k in valid])
                for s in data.get("sections", [])]
            tpl = Template(name=data.get("name") or name, builtin=False,
                           description=data.get("description", ""),
                           style_notes=data.get("style_notes", ""), sections=sections)
        except Exception as e:
            return Turn(f"Couldn't parse the extracted template: {e}")
        if not tpl.sections:
            return Turn("The model returned no usable sections; nothing was saved.")

        self.ws.save_custom_template(tpl)
        pid = self.ws.get_active_id()
        if pid:
            self.ws.log_event(pid, "import_template",
                              {"name": tpl.name, "sections": len(tpl.sections)})
        titles = ", ".join(s.title for s in tpl.sections)
        return Turn(f"Imported template '{tpl.name}' with {len(tpl.sections)} sections "
                    f"({titles}). Use it by saying: use the {tpl.name} template.")

    # ---- main entry ----

    def handle(self, text: str) -> Turn:
        text = (text or "").strip()
        if not text:
            return Turn("(say something, or /help)")
        # Warn and redact before anything else so keys never reach history or files.
        if self._KEY_RE.search(text):
            safe = self._redact_keys(text)
            self.history.append({"role": "user", "content": safe})
            self.history = self.history[-24:]
            self.save_chat([(m["role"], m["content"]) for m in self.history])
            return Turn(
                "⚠️ **That looks like an API key.** It has been redacted and will not be "
                "stored. Paste keys in **Settings → 🔑 API keys** — they are saved to "
                "your OS keychain, never in a file or the chat history."
            )
        try:
            return self._handle(text)
        except Exception as e:
            return Turn(f"Something went wrong: {type(e).__name__}: {str(e)[:160]}. "
                        "Nothing was changed.")

    def _handle(self, text: str) -> Turn:
        low = text.strip().lower().rstrip("!.")

        # A pending confirmation takes priority over everything except slash commands,
        # so the user is never stuck on the prompt.
        if self._pending_plan is not None and not text.startswith("/"):
            affirm_words = {"y", "yes", "yep", "yeah", "yup", "ok", "okay", "k", "sure",
                            "confirm", "confirmed", "proceed", "go", "go ahead", "goahead",
                            "do it", "doit", "run it", "run", "continue", "approved", "approve",
                            "fine", "yes please", "please do", "please", "absolutely", "ya"}
            deny_words = {"n", "no", "nope", "nah", "cancel", "stop", "don't", "dont", "abort",
                          "never mind", "nevermind", "no thanks", "no thank you"}
            affirm = low in affirm_words or low.startswith(
                ("yes", "yeah", "yep", "ok", "okay", "sure", "go ahead", "do it",
                 "proceed", "confirm", "run it", "please do"))
            deny = low in deny_words or low.startswith(
                ("no", "nope", "nah", "cancel", "stop", "don't", "dont", "abort", "never mind"))
            if affirm and not deny:
                plan, self._pending_plan = self._pending_plan, None
                return self._run_plan(plan, confirmed=True)
            if deny:
                self._pending_plan = None
                return Turn("Cancelled. Nothing was changed.")
            # Anything else: drop the pending action and handle the new message fresh,
            # so an unrelated reply redirects rather than looping the same prompt.
            self._pending_plan = None
            # fall through to normal handling

        # interview mode owns plain text (answers); slash commands still pass through
        if self._interview["active"] and not text.startswith("/"):
            return self._interview_answer(text)

        if text.startswith("/"):
            return self._slash(text)

        # Deterministic app-control shortcuts for common mutations that users expect
        # the chat to perform for real, not merely discuss. Keep this conservative,
        # but distinguish the saved Style table from template/section guidance.
        table_change_words = ("revise", "update", "align", "apply", "refresh", "change",
                              "fix", "correct", "fill", "repair", "approve", "edit", "set")
        # Fields that only live in the section-settings table — their presence is a
        # strong signal the user means that table, even without the word "table".
        section_field_terms = ("word limit", "word-limit", "word count", "assessment focus",
                               "assessment criteria", "source key", "drafting guidance",
                               "section guidance")
        if any(w in low for w in table_change_words):
            # The Style tab has two different tables. Route explicitly so ATLAS
            # mutates the correct saved object instead of merely discussing it.
            explicit_section_table = ("section settings" in low or "section table" in low
                                      or "six epsrc" in low)
            has_section_field = any(t in low for t in section_field_terms)
            is_style = "style" in low
            # Section-settings edits: explicit, or a settings field is named and this
            # is not a style-table request. Catches "change the vision word limit to 800".
            if explicit_section_table or (has_section_field and not is_style):
                return self.revise_section_table_from_instruction(text)
            if is_style:
                if "guidance" in low or "template" in low or "section" in low:
                    return self.revise_section_guidance_for_style()
                if "table" in low or "rules" in low or "row" in low or "values" in low:
                    return self.revise_style_table_from_instruction(text)
            if "guidance" in low and "section" in low:
                return self.revise_section_table_from_instruction(text)

        # Deterministic drafting flow — keeps the LLM planner out of the loop.
        cont = low in {"continue", "next", "go on", "carry on", "keep going", "next section",
                       "more", "draft next", "draft the next", "and the next"} or low.startswith(
            ("continue", "next section", "carry on", "keep going", "draft next",
             "draft the next", "go on", "and continue", "please continue", "if this part is done"))
        if cont:
            return self._draft_next()
        if ("draft" in low or "write" in low) and ("all" in low or "everything"
                                                   in low or "remaining" in low or "rest" in low):
            return self._draft_all()
        # a bare 'yes'/'ok' with nothing pending shouldn't make the planner invent work
        if low in {"y", "yes", "yep", "yeah", "ok", "okay", "sure", "go", "go ahead", "do it"}:
            return Turn("Nothing's waiting for a yes/no right now. Tell me what to do — e.g. "
                        "**draft the next section**, **continue**, or **draft all sections**.")

        return self._via_controller(text)

    def _undrafted_sections(self):
        p = self.ws.get_active()
        tpl = self.ws.get_template(p.active_template_id) if p and p.active_template_id else None
        if not tpl:
            return p, tpl, []
        return p, tpl, [s for s in tpl.sections if not p.latest_draft(s.id)]

    def _draft_next(self) -> Turn:
        p, tpl, undrafted = self._undrafted_sections()
        if not p:
            return Turn("No active project.")
        if not tpl:
            return Turn("No template set.")
        if not undrafted:
            return Turn("Every section already has a draft. Review, revise or approve them in "
                        "the Drafts tab — or say e.g. *'revise the approach to add detail'*.")
        nxt = undrafted[0]
        turn = self._run_plan([{"name": "draft_section", "args": {"section": nxt.id}}],
                              confirmed=False, ai_initiated=True)
        if not turn.needs_confirmation:
            left = len(undrafted) - 1
            hint = (f" {left} section(s) left — say **continue** for the next."
                    if left else " That was the final section — all drafts are in.")
            return Turn(turn.reply + hint, provenance=turn.provenance)
        return turn

    def _draft_all(self) -> Turn:
        p, tpl, undrafted = self._undrafted_sections()
        if not p:
            return Turn("No active project.")
        if not tpl:
            return Turn("No template set.")
        if not undrafted:
            return Turn("All sections already have drafts.")
        plan = [{"name": "draft_section", "args": {"section": s.id}} for s in undrafted]
        return self._run_plan(plan, confirmed=False, ai_initiated=True)

    # ---- deterministic slash path ----

    def _slash(self, text: str) -> Turn:
        try:
            parts = shlex.split(text[1:])
        except ValueError as e:
            return Turn(f"Could not parse command: {e}")
        if not parts:
            return Turn(self._help())
        cmd, rest = parts[0], parts[1:]
        if cmd in ("help", "?"):
            return Turn(self._help())
        if cmd == "status":
            return self._present_status()
        if cmd in ("templates", "template"):
            return self._run_plan([{"name": "list_templates", "args": {}}], confirmed=False)
        if cmd not in REGISTRY:
            return Turn(f"Unknown command '/{cmd}'. Try /help.")
        # rest are key=value pairs; positional first -> the model's first field
        args: dict = {}
        spec = REGISTRY[cmd]
        fields = list(spec.args_model.model_fields.keys())
        pos_i = 0
        for token in rest:
            if "=" in token:
                k, v = token.split("=", 1)
                args[k] = v
            elif pos_i < len(fields):
                args[fields[pos_i]] = token
                pos_i += 1
        return self._run_plan([{"name": cmd, "args": args}], confirmed=False)

    # ---- natural-language controller path ----

    def _controller_system(self) -> str:
        return (
            "You are ATLAS, a proposal co-pilot. Decide whether the user's message "
            "needs a system action or just a conversational reply.\n\n"
            "CALL A TOOL only for explicit state changes or data operations: "
            "create, save, draft, revise, approve, export, add, delete, tag, link, "
            "archive, import, open, restore, set template, update project details.\n\n"
            "DO NOT call any tool for analysis, review, explanation or information "
            "requests — including: 'find', 'show', 'tell me', 'explain', 'what is', "
            "'list', 'summarise', 'check', 'review', 'audit', 'unsupported claims', "
            "'coherence', 'weaknesses', 'next steps', 'strategy', or any question "
            "about the proposal. Let those fall through to conversation so ATLAS can "
            "give a full, reasoned answer rather than a bare status line.\n\n"
            "Call multiple tools when the message genuinely asks for several actions "
            "in sequence. Never claim an action has happened; you only select it.\n"
            "Current state:\n" + _short_state(self.cockpit())
        )

    def _via_controller(self, text: str) -> Turn:
        if not self.router.has_any:
            return Turn("No LLM is configured, so I can only take explicit commands. "
                        "Type /help to see them.")
        self._remember("user", text)
        msgs = self._llm_messages()
        try:
            calls = self.router.choose_actions(
                self._controller_system(), msgs, actions.controller_tools())
        except ProviderUnavailable as e:
            return Turn(f"Controller unavailable: {e}")
        if not calls:
            # pure discussion -> talk (with context), take no action (honestly)
            try:
                res = self.router.generate(
                    system=(SYSTEM_DESCRIPTION + "\n\nCurrent project context:\n" +
                            self._project_context_for_chat() +
                            "\n\nDo not claim that you changed, saved, revised, updated, imported, approved or exported anything unless an actual ATLAS action has run in this turn. If no suitable action exists, say that clearly and give the manual step."),
                    messages=msgs, mode="single", role="chat")
                self._remember("assistant", res.text)
                return Turn(res.text, provenance=res.provenance)
            except ProviderUnavailable:
                return Turn("(no action taken)")
        plan = [{"name": c.name, "args": c.args} for c in calls]
        turn = self._run_plan(plan, confirmed=False, ai_initiated=True)
        self._remember("assistant", turn.reply)
        return turn

    # ---- the decide/confirm/execute/narrate machine ----

    def _run_plan(self, plan: list[dict], confirmed: bool,
                  ai_initiated: bool = False) -> Turn:
        """Execute an ordered plan: enforce control mode (for AI-initiated plans),
        confirm risky steps, run in sequence, stop on first failure, narrate."""
        if not plan:
            return Turn("(no action taken)")
        specs = [(p, REGISTRY.get(p["name"])) for p in plan]
        unknown = [p["name"] for p, s in specs if s is None]
        if unknown:
            return Turn(f"Unknown action(s): {', '.join(unknown)}.")

        mode = self.settings.control_mode
        # Advisory: ATLAS won't make chat-initiated changes (read-only actions still run).
        if ai_initiated and mode == "advisory":
            wanted = [p["name"] for p, s in specs if not s.readonly]
            if wanted:
                return Turn("I'm in **Advisory** mode, so I didn't change anything — I can "
                            "read, analyse and advise only. To let me act, switch Control "
                            "mode to Auto or Confirm (Models & control panel). "
                            f"I would have: {', '.join(wanted)}.")

        calls_est = self._estimate_calls(plan)
        # Destructive always confirms. In Confirm mode, every AI-initiated change confirms.
        # In Auto mode, routine work (e.g. a single section draft) just runs — only a large
        # batch (several model calls at once) prompts, to guard against accidental spend.
        risky = [p["name"] for p, s in specs
                 if s.destructive
                 or (ai_initiated and mode == "confirm" and not s.readonly)]
        big_spend = mode != "confirm" and calls_est >= 6
        if (risky or big_spend) and not confirmed:
            self._pending_plan = plan
            steps = " then ".join(p["name"] for p in plan)
            cost = f" (~{calls_est} model call{'s' if calls_est != 1 else ''})" if calls_est else ""
            reason = ", ".join(risky) if risky else f"a larger run{cost}"
            tail = cost if risky else ""
            return Turn(f"This will: {steps}. Confirm needed for: {reason}{tail}. "
                        f"Reply 'yes' to proceed or 'no' to cancel (or just tell me something "
                        f"else to change course).",
                        needs_confirmation=True, pending={"plan": plan})

        lines, last = [], None
        for p, _spec in specs:
            res = actions.execute(self._ctx(), p["name"], p.get("args", {}))
            last = res
            lines.append(self._narrate(p["name"], res))
            if not res.ok:
                if len(plan) > 1:
                    lines.append("Stopped here — fix this and tell me to continue.")
                break
        return Turn("\n".join(lines), result=last)

    def _narrate(self, name: str, result: ActionResult) -> str:
        """Phase 3: describe what ACTUALLY happened, from the real result."""
        prefix = "Done — " if result.ok else "I couldn't do that — "
        msg = prefix + result.summary

        if not result.ok:
            return msg

        # Surface action-specific payloads so the user sees real content, not just
        # a bare "Status compiled." or "Coverage checked." line.
        if name == "review_section" and result.data.get("review"):
            msg += "\n\n" + result.data["review"]

        elif name in ("compile_status", "check_coverage", "final_readiness"):
            rendered = _render_status(self.cockpit())
            if rendered:
                msg += "\n\n" + rendered

        elif name == "audit_claims":
            unsup = result.data.get("unsupported", [])
            if unsup:
                lines = ["**Unsupported claims (no evidence linked):**"]
                for item in unsup[:10]:
                    lines.append(f"- {item}")
                msg += "\n\n" + "\n".join(lines)
            else:
                msg += "\n\nNo unsupported claims found — all claims have linked evidence."

        return msg

    def _present_status(self) -> Turn:
        return Turn(_render_status(self.cockpit()))

    # ---- help ----

    def _help(self) -> str:
        lines = ["Commands (natural language also works if an LLM is configured):",
                 "  /status", "  /help"]
        for n, s in REGISTRY.items():
            if n == "status":
                continue
            fields = ", ".join(s.args_model.model_fields.keys()) or "—"
            flag = " [confirm]" if (s.destructive or s.cost == "high") else ""
            lines.append(f"  /{n} {fields}{flag}")
        lines.append("\nExample: /create_project \"EHV aerospace machines\" route=EPSRC")
        return "\n".join(lines)


# ---- small formatting helpers ----

def _norm_url(url: str) -> str:
    """Normalise a URL/DOI for duplicate detection: drop scheme, leading www.,
    fragment and trailing slash, lower-case. Good enough to catch the same page
    saved twice without over-matching distinct pages on the same site."""
    import re as _re
    u = (url or "").strip().lower()
    if not u:
        return ""
    u = _re.sub(r"^https?://", "", u)
    u = _re.sub(r"^www\.", "", u)
    u = u.split("#", 1)[0].rstrip("/")
    return u


def _short_state(c: dict) -> str:
    if not c.get("active_project"):
        return "No active project. Providers: " + ", ".join(c.get("providers", []) or ["none"])
    secs = "; ".join(f"{s['number']} {s['title']}={s['status']}" for s in c.get("sections", []))
    nxt = c.get("next_actions") or []
    nxt_s = ("  NEXT: " + "; ".join(nxt[:3])) if nxt else ""
    return (f"Project '{c['active_project']}' route={c.get('route') or 'n/a'} "
            f"template={c.get('template')} progress={c.get('pct', 0)}% "
            f"info_keys={c.get('info_keys')} sources={c.get('sources')} "
            f"claims={c.get('claims')} unsupported={len(c.get('unsupported_claims', []))}. "
            f"Sections: {secs}.{nxt_s}")


def _render_status(c: dict) -> str:
    if not c.get("active_project"):
        projs = ", ".join(p["title"] for p in c.get("projects", [])) or "none"
        return (f"No active project.\nProviders: {', '.join(c.get('providers', [])) or 'none'}"
                f"\nProjects: {projs}")
    out = [f"ACTIVE: {c['active_project']}  (route: {c.get('route') or 'n/a'})",
           f"Template: {c.get('template') or '(none set)'}",
           f"Providers: {', '.join(c.get('providers', [])) or 'none'}",
           f"Info gathered: {', '.join(c.get('info_keys', [])) or 'none'}",
           f"Evidence: {c.get('evidence')}  Claims: {c.get('claims')}  "
           f"Unsupported claims: {len(c.get('unsupported_claims', []))}"]
    if c.get("sections"):
        out.append("Sections:")
        for s in c["sections"]:
            out.append(f"  {s['number']:<3} {s['title']:<48} {s['status']}")
    if c.get("unsupported_claims"):
        out.append("Unsupported claims (no evidence linked):")
        for t in c["unsupported_claims"]:
            out.append(f"  ! {t}")
    return "\n".join(out)
