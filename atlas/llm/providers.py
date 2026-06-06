"""
Provider adapters — upgraded for ATLAS v2.

Changes vs v1:
  * AnthropicProvider: extended thinking (budget configurable), prompt caching,
    max_tokens raised to 16 000 (drafts can run long).
  * OpenAIProvider: max_tokens raised to 16 000, reasoning effort for o-series models.
  * Both: kwargs pass-through so callers can opt into thinking/caching per-call.
  * Streaming paths preserve chunk fidelity; thinking blocks are silently skipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Optional

from .. import config


class ProviderUnavailable(RuntimeError):
    pass


def _as_provider_unavailable(exc: Exception):
    """
    Convert a real API failure (bad key, rate limit, network) into a clean,
    catchable ProviderUnavailable with a human message. Returns None if the
    exception isn't one of these (so callers re-raise the original).

    This matters because every best-effort LLM call in the orchestrator already
    handles ProviderUnavailable gracefully — routing auth/network failures through
    the same channel means a bad key degrades features instead of crashing, while
    foreground handlers that surface the message tell the user exactly what to fix.
    """
    name = type(exc).__name__.lower()
    blob = (name + " " + str(exc)).lower()
    if ("authentication" in blob or "invalid x-api-key" in blob or "401" in blob
            or "permission" in name or "api key" in blob or "api-key" in blob):
        return ProviderUnavailable(
            "The API key was rejected (401). Update it in Settings → 🔑 API keys "
            "(or re-run with a valid key).")
    if "ratelimit" in name or "429" in blob or ("rate" in blob and "limit" in blob):
        return ProviderUnavailable("Provider rate limit hit (429). Wait a moment and retry.")
    if ("connection" in name or "timeout" in name or "apiconnection" in name
            or "could not connect" in blob or "network" in blob):
        return ProviderUnavailable("Could not reach the provider (network/timeout).")
    return None


@dataclass
class ToolCall:
    name: str
    args: dict


# ── helpers ──────────────────────────────────────────────────────────────────

def _text_from_anthropic_content(blocks) -> str:
    """Extract plain text from an Anthropic content block list, skipping thinking."""
    return "".join(
        b.text for b in blocks
        if getattr(b, "type", "") == "text" and hasattr(b, "text")
    )


# ── base ─────────────────────────────────────────────────────────────────────

class BaseProvider:
    name = "base"

    def complete(self, system: str, messages: list[dict], **kw) -> str:
        raise NotImplementedError

    def stream_complete(self, system: str, messages: list[dict], **kw) -> Generator[str, None, None]:
        yield self.complete(system, messages, **kw)

    def choose_actions(self, system: str, messages: list[dict], tools: list[dict]) -> list[ToolCall]:
        raise NotImplementedError


# ── OpenAI ───────────────────────────────────────────────────────────────────

class OpenAIProvider(BaseProvider):
    name = "openai"

    def __init__(self, model: str):
        self.model = model
        key = config.get_secret("openai")
        if not key:
            raise ProviderUnavailable("no OpenAI key set")
        try:
            from openai import OpenAI
        except Exception as e:
            raise ProviderUnavailable(f"openai SDK not installed: {e}")
        self._client = OpenAI(api_key=key)

    def _is_reasoning_model(self) -> bool:
        return self.model.startswith(("o1", "o3", "o4"))

    def complete(self, system: str, messages: list[dict], **kw) -> str:
        msgs = [{"role": "system", "content": system}] + messages
        for cap in (16_000, 8_192, 4_096):
            kwargs: dict = dict(model=self.model, messages=msgs, max_tokens=cap)
            if not self._is_reasoning_model():
                kwargs["temperature"] = 0.4
            try:
                resp = self._client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except Exception as e:
                m = str(e).lower()
                if ("max_tokens" in m or "max tokens" in m) and cap > 4_096:
                    continue
                raise (_as_provider_unavailable(e) or e)
        return ""

    def stream_complete(self, system: str, messages: list[dict], **kw) -> Generator[str, None, None]:
        if self._is_reasoning_model():
            yield self.complete(system, messages, **kw)
            return
        msgs = [{"role": "system", "content": system}] + messages
        with self._client.chat.completions.create(
            model=self.model, messages=msgs, max_tokens=16_000,
            temperature=0.4, stream=True
        ) as s:
            for chunk in s:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta

    def choose_actions(self, system: str, messages: list[dict], tools: list[dict]) -> list[ToolCall]:
        import json
        msgs = [{"role": "system", "content": system}] + messages
        fns = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"],
            "parameters": t["input_schema"]
        }} for t in tools]
        kwargs: dict = dict(
            model=self.model, messages=msgs, tools=fns,
            tool_choice="auto", max_tokens=2_048
        )
        if not self._is_reasoning_model():
            kwargs["temperature"] = 0
        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return []
        return [
            ToolCall(name=tc.function.name, args=json.loads(tc.function.arguments or "{}"))
            for tc in msg.tool_calls
        ]


# ── Anthropic ─────────────────────────────────────────────────────────────────

class AnthropicProvider(BaseProvider):
    """
    Anthropic adapter with two power features:

    Extended thinking (opt-in per call via thinking=True / budget_tokens=N):
        Gives Claude significant reasoning time before it writes. Dramatically
        improves analytical depth on draft and review calls. Adds latency (~30-90 s
        for 10 k-token budgets) but the quality lift is worth it for high-stakes
        sections. Disable for quick chat replies where speed matters more.

    Prompt caching (always on for system prompt):
        The system prompt + project context are the biggest token cost. Anthropic
        caches blocks marked cache_control="ephemeral" for 5 minutes; subsequent
        calls in that window cost 10 % of normal input-token price and arrive
        faster. For a long drafting session this cuts cost by 60-80 %.
    """
    name = "anthropic"

    def __init__(self, model: str):
        self.model = model
        key = config.get_secret("anthropic")
        if not key:
            raise ProviderUnavailable("no Anthropic key set")
        try:
            import anthropic as _ant
        except Exception as e:
            raise ProviderUnavailable(f"anthropic SDK not installed: {e}")
        self._client = _ant.Anthropic(api_key=key)
        # Capability flags. Start optimistic; downgrade permanently on the first
        # failure so the app keeps working on older SDKs / accounts without
        # extended-thinking or prompt-caching access. The user never sees a crash —
        # they just lose the (optional) speed/quality extra, transparently.
        self._supports_thinking = True
        self._supports_caching = True
        self._max_tokens_cap = 16_000
        self._supports_web_search = True  # permanent downgrade on first rejection
        self._supports_temperature = True  # claude-opus-4+ deprecated temperature

    @staticmethod
    def _is_capability_error(msg: str) -> tuple[bool, bool, bool]:
        """Return (thinking?, caching?, max_tokens?) — which feature the error blames."""
        m = msg.lower()
        thinking = "thinking" in m or "budget_tokens" in m
        caching = "cache_control" in m or ("cache" in m and "control" in m)
        toolong = "max_tokens" in m or "max tokens" in m or "too many tokens" in m
        return thinking, caching, toolong

    def _downgrade(self, msg: str) -> bool:
        """Disable whatever the error blames; return True if anything changed."""
        thinking, caching, toolong = self._is_capability_error(msg)
        changed = False
        if thinking and self._supports_thinking:
            self._supports_thinking = False; changed = True
        if caching and self._supports_caching:
            self._supports_caching = False; changed = True
        if toolong and self._max_tokens_cap > 4_096:
            self._max_tokens_cap = 8_192 if self._max_tokens_cap > 8_192 else 4_096
            changed = True
        m = msg.lower()
        if ("temperature" in m and ("deprecated" in m or "not supported" in m)
                and self._supports_temperature):
            self._supports_temperature = False
            changed = True
        return changed

    # ── internal helpers ──────────────────────────────────────────────────

    @staticmethod
    def _make_system_cached(system: str) -> list[dict]:
        """
        Wrap the system string as a cached content block.
        Anthropic holds the cache for 5 minutes; callers that reuse the same
        system string within a session save 80-90 % on repeated input tokens.
        """
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

    @staticmethod
    def _thinking_params(budget_tokens: int) -> dict:
        return {"type": "enabled", "budget_tokens": budget_tokens}

    # ── internal builders ─────────────────────────────────────────────────

    def _system_value(self):
        """Cached content block list if caching is supported, else plain string."""
        # set by callers via _build_kwargs; kept for clarity
        return None

    def _build_kwargs(self, system, messages, *, thinking, budget_tokens, tools=None):
        want_think = thinking and self._supports_thinking
        cap = self._max_tokens_cap
        # Thinking needs headroom: budget + room for the answer must fit under the cap.
        # If the cap is too small to hold a useful budget, skip thinking this call.
        if want_think:
            budget = min(budget_tokens, max(1_024, cap - 4_000))
            if budget < 2_048:
                want_think = False
                max_tok = cap
            else:
                budget_tokens = budget
                max_tok = cap  # cap already >= budget + 4000 by construction
        else:
            max_tok = cap
        kwargs: dict = dict(
            model=self.model,
            max_tokens=max_tok,
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
        )
        kwargs["system"] = (self._make_system_cached(system)
                            if self._supports_caching else system)
        if want_think:
            kwargs["thinking"] = self._thinking_params(budget_tokens)
        elif self._supports_temperature:
            kwargs["temperature"] = 0.4
        if tools is not None:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = {"type": "auto"}
            kwargs["max_tokens"] = min(kwargs["max_tokens"], 2_048)
            kwargs.pop("thinking", None)
            if self._supports_temperature:
                kwargs["temperature"] = 0
        return kwargs

    def _create_resilient(self, system, messages, *, thinking, budget_tokens, tools=None):
        """
        Call messages.create with advanced features, transparently retrying
        without whatever feature the API/SDK rejects. At most 3 attempts.
        """
        last_exc = None
        for _ in range(6):
            kwargs = self._build_kwargs(system, messages, thinking=thinking,
                                        budget_tokens=budget_tokens, tools=tools)
            try:
                return self._client.messages.create(**kwargs)
            except TypeError as e:
                # SDK signature rejects a kwarg (e.g. 'thinking' on an old SDK).
                last_exc = e
                if not self._downgrade(str(e)):
                    # Unknown TypeError: strip both advanced features and try once more.
                    if self._supports_thinking or self._supports_caching:
                        self._supports_thinking = False
                        self._supports_caching = False
                        continue
                    raise
            except Exception as e:
                last_exc = e
                if not self._downgrade(str(e)):
                    raise (_as_provider_unavailable(e) or e)
        if last_exc:
            raise (_as_provider_unavailable(last_exc) or last_exc)

    # ── public interface ──────────────────────────────────────────────────

    def complete(self, system, messages, *, thinking=False, budget_tokens=10_000, **kw) -> str:
        resp = self._create_resilient(system, messages,
                                      thinking=thinking, budget_tokens=budget_tokens)
        return _text_from_anthropic_content(resp.content)

    def stream_complete(self, system, messages, *, thinking=False,
                        budget_tokens=10_000, **kw):
        """
        Stream text chunks, downgrading features on failure. Because streaming
        cannot be retried mid-flight, we validate the kwargs by opening the stream;
        if opening fails on a capability error we downgrade and re-open (up to 3x).
        Thinking deltas are consumed silently — the caller sees only text.
        """
        last_exc = None
        for _ in range(6):
            kwargs = self._build_kwargs(system, messages, thinking=thinking,
                                        budget_tokens=budget_tokens)
            try:
                with self._client.messages.stream(**kwargs) as s:
                    for event in s:
                        if getattr(event, "type", "") == "content_block_delta":
                            delta = getattr(event, "delta", None)
                            if delta and getattr(delta, "type", "") == "text_delta":
                                yield delta.text
                return
            except TypeError as e:
                last_exc = e
                if not self._downgrade(str(e)):
                    self._supports_thinking = False
                    self._supports_caching = False
            except Exception as e:
                last_exc = e
                if not self._downgrade(str(e)):
                    raise (_as_provider_unavailable(e) or e)
        if last_exc:
            raise (_as_provider_unavailable(last_exc) or last_exc)

    def web_search_native(
        self, query: str, depth: str = "standard"
    ) -> Optional[tuple[str, list[dict]]]:
        """Use Anthropic's built-in web_search_20250305 server-side tool.

        Returns (synthesis_text, [{"title":str, "url":str, "snippet":str}]) on
        success, or None if the tool is unsupported / the account is not enabled.
        Permanently disables itself on the first failure so reruns are fast.

        Follows the same resilient-downgrade pattern as thinking/caching: the
        first rejection sets _supports_web_search=False for the session so all
        subsequent calls return None immediately without hitting the API.
        """
        if not self._supports_web_search:
            return None

        tool_def: dict = {"type": "web_search_20250305", "name": "web_search"}
        if depth == "advanced":
            tool_def["max_uses"] = 5

        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=1024,
                tools=[tool_def],
                messages=[{"role": "user", "content": query}],
            )
        except Exception as e:
            blob = str(e).lower()
            # Any error mentioning the tool type means the account / SDK doesn't
            # support it — downgrade permanently.
            if any(kw in blob for kw in ("web_search", "tool_type", "unknown", "not supported",
                                         "403", "invalid tool")):
                self._supports_web_search = False
            # Network / auth errors are transient; still return None this call.
            return None

        # Parse response: collect synthesis text and source citations
        text_parts: list[str] = []
        sources: list[dict] = []
        seen_urls: set[str] = set()

        for block in resp.content:
            btype = getattr(block, "type", "")

            if btype == "text":
                text_parts.append(getattr(block, "text", ""))
                # Citations embedded on text blocks (Anthropic's newer format)
                for cit in getattr(block, "citations", []) or []:
                    if isinstance(cit, dict):
                        url = cit.get("url", "")
                        title = cit.get("title", url)
                        snippet = ""
                    else:
                        url = getattr(cit, "url", "")
                        title = getattr(cit, "title", url)
                        snippet = ""
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        sources.append({"title": title or url, "url": url, "snippet": snippet})

            elif btype == "tool_result":
                # Tool results embedded directly in the response (server-side processing)
                for sub in getattr(block, "content", []) or []:
                    if getattr(sub, "type", "") == "web_search_result":
                        url = getattr(sub, "url", "") or ""
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            sources.append({
                                "title": getattr(sub, "title", "") or url,
                                "url": url,
                                "snippet": "",
                            })

        synthesis = "\n\n".join(text_parts).strip()

        # Attach synthesis as snippet on first source when it has none
        if sources and synthesis and not sources[0]["snippet"]:
            sources[0] = {**sources[0], "snippet": synthesis[:500]}

        return synthesis, sources

    def choose_actions(self, system, messages, tools):
        prepared = [{
            "name": t["name"], "description": t["description"],
            "input_schema": t["input_schema"],
        } for t in tools]
        resp = self._create_resilient(system, messages, thinking=False,
                                      budget_tokens=0, tools=prepared)
        return [
            ToolCall(name=b.name, args=dict(b.input))
            for b in resp.content
            if getattr(b, "type", "") == "tool_use"
        ]


# ── factory ───────────────────────────────────────────────────────────────────

def make_provider(name: str, settings) -> BaseProvider:
    if name == "openai":
        return OpenAIProvider(settings.openai_model)
    if name == "anthropic":
        return AnthropicProvider(settings.anthropic_model)
    raise ProviderUnavailable(f"unknown provider {name!r}")
