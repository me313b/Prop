"""
Router — upgraded for ATLAS v2.

Changes vs v1:
  * Extended thinking engaged automatically for draft and review roles
    (the two calls where reasoning depth matters most).
  * Lead+reviewer cycle runs the reviewer critique concurrently with nothing
    (inherently sequential because reviewer reads lead's draft), but the
    reviewer now uses a far richer EPSRC-specific prompt instead of the
    generic "list weaknesses" instruction.
  * History window widened from 12 to 20 messages (10 exchanges).
  * stream_chat passes thinking=False so quick replies stay fast.
  * generate() accepts an optional `use_thinking` override so callers can
    force thinking on or off independently of the role heuristic.

Architecture (unchanged):
  Two text modes only — single and lead_reviewer. The controller always uses
  exactly one provider. Degrades gracefully if a provider is unavailable.
"""
from __future__ import annotations

import concurrent.futures
import datetime
from dataclasses import dataclass, field
from typing import Optional

from .. import config
from .providers import BaseProvider, ProviderUnavailable, ToolCall, make_provider

# Roles where extended thinking is switched on by default.
_THINKING_ROLES = {"draft", "draft/lead", "draft/revise", "review", "analyse",
                   "alignment", "proposal_adviser", "section_adviser"}

# Roles where thinking is always off (latency-sensitive).
_NO_THINKING_ROLES = {"chat", "narrate", "controller"}

# Default thinking budget in tokens for thinking-eligible roles.
_DEFAULT_BUDGET = 10_000


# ── EPSRC-aware reviewer ──────────────────────────────────────────────────────

_REVIEWER_SYSTEM = """\
You are an experienced EPSRC peer reviewer with deep technical expertise \
in the field under review. You are acting as the critical second voice in \
a lead+reviewer drafting cycle: the lead writer has produced a draft; your \
job is to identify the specific weaknesses that would cause a real EPSRC \
reviewer to mark the section down, so the lead can revise and produce a \
stronger final version.

YOUR ROLE AND CONSTRAINTS:
- Be specific. Every point must refer to something concrete in this draft, \
not a generic grant-writing platitude.
- Be honest about severity. Use "CRITICAL" (would likely lead to rejection \
or significant downgrade), "IMPORTANT" (materially weakens the case), or \
"MINOR" (polish-level issue).
- Do NOT soften strong, specific claims — EPSRC rewards precision and confidence.
- Do NOT rewrite — identify the problem and what information or argument \
would fix it.
- Do NOT list more than 6 issues. Prioritise ruthlessly.

FOCUS AREAS (in order of weight for EPSRC):
1. Unsupported or vague claims — any assertion that lacks a specific figure, \
   citation, or concrete example that an expert reviewer could verify.
2. Novelty framing — does the section clearly establish why this work has \
   not been done before and what the genuine intellectual step forward is?
3. National importance / strategic alignment — EPSRC expects proposals to \
   articulate why the UK specifically benefits. Flag if this is absent or weak.
4. Feasibility signals — does the draft give a reviewer enough to believe \
   the team can deliver? Flag missing milestones, missing risk mitigations, \
   or over-promising.
5. Impact pathway — is there a credible route from research outputs to \
   real-world uptake? Flag if it reads as aspirational rather than planned.
6. Clarity and logical flow — a proposal that is hard to follow loses marks \
   even if the science is strong. Flag structural gaps or buried key points.

Return your critique as a numbered list. Each item: severity label, the \
specific issue, and the minimum fix needed. Nothing else.\
"""


@dataclass
class TextResult:
    text: str
    provenance: str
    contributors: list[str] = field(default_factory=list)


class Router:
    def __init__(self, settings: config.Settings):
        self.settings = settings
        self._cache: dict[str, BaseProvider] = {}
        self.calls: list[dict] = []   # transparency log

    # ── internal ─────────────────────────────────────────────────────────

    def _record(self, role: str, provider: BaseProvider,
                system: str, messages: list[dict], out: str) -> None:
        inp = len(system) + sum(len(m.get("content", "")) for m in messages)
        self.calls.append({
            "ts": datetime.datetime.now().strftime("%H:%M:%S"),
            "role": role, "provider": provider.name,
            "model": getattr(provider, "model", "?"),
            "in_tok": inp // 4, "out_tok": len(out) // 4,
        })
        self.calls[:] = self.calls[-60:]

    def _provider(self, name: str, controller: bool = False) -> Optional[BaseProvider]:
        cache_key = f"{name}:controller" if controller else name
        if cache_key in self._cache:
            return self._cache[cache_key]
        try:
            if controller and name == "anthropic" and hasattr(self.settings, "anthropic_controller_model"):
                from .providers import AnthropicProvider
                p = AnthropicProvider(self.settings.anthropic_controller_model)
            else:
                p = make_provider(name, self.settings)
            self._cache[cache_key] = p
            return p
        except ProviderUnavailable:
            return None

    def _first_available_controller(self, *names: str) -> Optional[BaseProvider]:
        """Like _first_available but uses the faster controller model."""
        for n in names:
            p = self._provider(n, controller=True)
            if p:
                return p
        return None

    def _first_available(self, *names: str) -> Optional[BaseProvider]:
        for n in names:
            p = self._provider(n)
            if p:
                return p
        return None

    def _should_think(self, role: str, override: Optional[bool]) -> bool:
        """Determine whether to use extended thinking for this call."""
        if override is not None:
            return override
        if role in _NO_THINKING_ROLES:
            return False
        return role in _THINKING_ROLES

    def _complete_provider(
        self, provider: BaseProvider, system: str,
        messages: list[dict], role: str,
        use_thinking: Optional[bool] = None,
        budget_tokens: int = _DEFAULT_BUDGET,
    ) -> str:
        thinking = self._should_think(role, use_thinking)
        # Only Anthropic supports extended thinking; fall back silently for OpenAI.
        if thinking and provider.name != "anthropic":
            thinking = False
        out = provider.complete(
            system, messages,
            thinking=thinking,
            budget_tokens=budget_tokens,
        )
        self._record(role, provider, system, messages, out)
        return out

    # ── public: controller ────────────────────────────────────────────────

    @property
    def has_any(self) -> bool:
        return bool(self.settings.active_providers)

    def choose_actions(
        self, system: str, messages: list[dict], tools: list[dict]
    ) -> list[ToolCall]:
        s = self.settings
        prov = self._first_available_controller(s.controller_provider, "openai", "anthropic")
        if not prov:
            raise ProviderUnavailable("no controller provider available")
        calls = prov.choose_actions(system, messages, tools)
        self._record("controller", prov, system, messages,
                     "; ".join(c.name for c in calls))
        return calls

    # ── public: streaming chat ────────────────────────────────────────────

    def stream_chat(self, system: str, messages: list[dict], role: str = "chat"):
        """Stream a conversational reply. Thinking is disabled for speed."""
        s = self.settings
        lead = self._first_available(s.lead_provider, "openai", "anthropic")
        if not lead:
            raise ProviderUnavailable("no lead provider available")
        full: list[str] = []
        for chunk in lead.stream_complete(system, messages, thinking=False):
            full.append(chunk)
            yield chunk
        self._record(role, lead, system, messages, "".join(full))

    # ── public: generation ────────────────────────────────────────────────

    def generate(
        self,
        system: str,
        messages: list[dict],
        mode: Optional[str] = None,
        role: str = "generate",
        use_thinking: Optional[bool] = None,
        budget_tokens: int = _DEFAULT_BUDGET,
    ) -> TextResult:
        """
        Generate text in single or lead_reviewer mode.

        Extended thinking is enabled automatically when role is in
        _THINKING_ROLES (draft, review, analyse …). Pass use_thinking=False
        to suppress it, or use_thinking=True to force it for any role.

        Lead+reviewer:
          1. Lead writes the draft (thinking on if role qualifies).
          2. Reviewer critiques using the EPSRC-aware prompt (always single,
             always thinking=False — reviewer should be fast and focused).
          3. Lead revises, addressing the critique (thinking on again).

        The reviewer call is intentionally NOT run in parallel with the lead
        because it reads the lead draft. However, steps 1 and 3 each benefit
        from extended thinking independently.
        """
        s = self.settings
        mode = mode or s.draft_mode
        lead = self._first_available(s.lead_provider, "openai", "anthropic")
        if not lead:
            raise ProviderUnavailable("no lead provider available")

        # ── single mode ───────────────────────────────────────────────────
        if mode == "single":
            text = self._complete_provider(
                lead, system, messages, role, use_thinking, budget_tokens
            )
            return TextResult(
                text,
                provenance=f"single:{lead.name}",
                contributors=[lead.name],
            )

        # ── lead_reviewer mode ────────────────────────────────────────────
        reviewer = self._provider(s.reviewer_provider)

        # Step 1: lead draft (with thinking)
        draft = self._complete_provider(
            lead, system, messages, f"{role}/lead", use_thinking, budget_tokens
        )

        # If no distinct reviewer, return draft as-is
        if not reviewer or reviewer.name == lead.name:
            return TextResult(
                draft,
                provenance=f"single:{lead.name} (no distinct reviewer)",
                contributors=[lead.name],
            )

        # Step 2: reviewer critique — EPSRC-aware, fast (no thinking)
        critique = self._complete_provider(
            reviewer,
            _REVIEWER_SYSTEM,
            [{"role": "user", "content": (
                f"Lead draft to critique:\n\n{draft}\n\n"
                "List only the issues that genuinely need fixing before submission. "
                "Be specific. Prioritise by severity."
            )}],
            f"{role}/review",
            use_thinking=False,   # reviewer should be fast and sharp
        )

        # Step 3: lead revision — incorporate critique (with thinking)
        revised = self._complete_provider(
            lead,
            system,
            messages + [
                {"role": "assistant", "content": draft},
                {"role": "user", "content": (
                    "An EPSRC peer reviewer raised the following specific issues with your draft. "
                    "Address each one that is valid. Keep your voice and specific evidence — "
                    "do not average down to generic language.\n\n"
                    f"REVIEWER CRITIQUE:\n{critique}"
                )},
            ],
            f"{role}/revise",
            use_thinking,
            budget_tokens,
        )

        return TextResult(
            revised,
            provenance=f"lead:{lead.name}+reviewer:{reviewer.name}",
            contributors=[lead.name, reviewer.name],
        )

    # ── public: history management ────────────────────────────────────────

    @staticmethod
    def trim_history(history: list[dict], max_exchanges: int = 10) -> list[dict]:
        """
        Keep the most recent max_exchanges (user+assistant pairs).
        Always ensures the first message is a user turn (provider requirement).
        Previously capped at 6 exchanges; widened to 10 to retain more project context.
        """
        max_msg = max_exchanges * 2
        msgs = history[-max_msg:]
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        return msgs
