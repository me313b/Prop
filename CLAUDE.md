# CLAUDE.md — working notes for ATLAS Proposal OS

This file orients Claude Code (and any contributor) on this project. Read it first.

## What this is

ATLAS Proposal OS is a local, single-user AI co-pilot for writing EPSRC research
proposals. It runs offline with deterministic slash-commands (no keys) and, with
OpenAI and/or Anthropic keys, as a natural-language proposal co-author. A Streamlit
app is the cockpit; all logic lives in the `atlas/` package.

## Run / test commands

```bash
pip install -r requirements.txt

# offline, no keys needed:
python -m atlas.run_tests      # full regression suite — MUST stay green (currently 116/116)
python -m atlas.smoke_test     # offline end-to-end + safety properties
python -m atlas.cli            # interactive REPL

# the app:
streamlit run app.py           # opens http://localhost:8501
```

API keys are entered **in-app** (Settings → Models & control → 🔑 API keys) or via
`python -m atlas.cli set-key openai|anthropic`. They are stored in the OS keychain
(`keyring`), with a session env-var fallback when no keychain exists. **Keys are
never written to a file.** There is intentionally no `.env` writing anywhere.

## Architecture (layered; do not reintroduce overlap)

```
atlas/
  config.py            settings + keychain-backed secrets; self-heals key-as-model-id mistakes
  storage.py           atomic JSON/text writes, append-only events.jsonl
  models.py            pydantic data model; stable opaque IDs; versioned drafts; linked claims
  templates_builtin.py built-in templates (EPSRC standard + RAPID)
  workspace.py         authoritative state: project.json + events.jsonl + templates
  llm/
    providers.py       OpenAI + Anthropic adapters (text, streaming, tool-calling controller)
    router.py          single / lead_reviewer modes; controller uses one provider
  actions.py           the action registry: typed schemas, destructive/cost/llm flags, executor
  orchestrator.py      Atlas: the decide → validate → confirm → execute → narrate machine
  ingest.py            PDF/DOCX/PPTX/XLSX/CSV/image extraction + embedded-image extraction
  litsearch.py         metadata-only literature search (Semantic Scholar, OpenAlex, Crossref, IEEE)
  epsrc.py             EPSRC component/criteria definitions
  cli.py               interactive REPL
  smoke_test.py        offline pipeline + safety-property test
  run_tests.py         full regression suite
app.py                 Streamlit cockpit (v2 restructured shell)
```

## Core invariants — DO NOT BREAK

1. **Narrate from the real result.** Replies are generated *after* an action runs,
   from the actual `ActionResult`. ATLAS must never claim it did something that did
   not happen. Keep the decide → validate → confirm → execute → narrate ordering.
2. **Confirmation gate** blocks destructive (archive) and high-cost (multi-model)
   actions until the user confirms.
3. **Stable opaque IDs** for every section/source/claim. Never derive IDs from
   titles/numbers (renames would orphan data).
4. **Single source of truth** for content = `Project.info`. Templates only *map* onto
   it via `source_keys`; drafting context is a projection assembled at draft time.
5. **Claims are structurally linked to evidence** (`Claim.evidence_ids`).
   "unsupported" = zero links — a fact, not an LLM opinion.
6. **Only two text modes**: `single` and `lead_reviewer`. Do not add parallel-debate /
   consensus-merge (they average strong voices into mush).

## LLM layer (v2)

- **Extended thinking** is auto-enabled for draft/review/analysis roles
  (`_THINKING_ROLES` in `router.py`); off for chat/narrate/controller.
- **Prompt caching** wraps the system prompt for Anthropic.
- **Graceful capability fallback**: `AnthropicProvider` downgrades — permanently for
  the session — if the SDK/account rejects `thinking`, `cache_control`, or a high
  `max_tokens` (16k → 8k → 4k). The full downgrade chain is covered by the simulated
  scenarios; if you touch `providers.py`, keep that fallback intact.
- Controller uses the faster `anthropic_controller_model` (Sonnet) via
  `router._provider(name, controller=True)`; cache keys are `"<name>"` and
  `"<name>:controller"`. **Tests inject both keys** — preserve this.

## Streamlit app (v2) — structure and gotchas

- Five workspaces (radio nav in `st.session_state.nav`): Home, Write, Evidence,
  Setup, Settings. Each old tab body was extracted into a `render_<name>(atlas, st, pd, io)`
  function — they rely on module-level helpers (`_badge`, `_idx`, `ROLES`, etc.).
- **Pinned chat** (`st.chat_input` at top level) is visible on every screen; sending
  routes to Home so action results are never lost. `_send()` sets `nav="Home"`.
- **Cockpit sidebar**: progress ring, clickable section board, next-step, activity feed.
- Chat history renders via the nested `_hist()` helper in `render_chat` (clear button +
  compact "show earlier messages" fold).
- GOTCHA: the original monolith leaked variables across tabs at module scope. When
  editing a panel function, make sure every variable it uses is defined *inside* that
  function (e.g. `p = atlas.ws.get_active()`), not assumed from another panel.
- GOTCHA: model-id fields are for model *names* (`gpt-4.1`, `claude-opus-4-8`), not
  API keys. There's a guard on Apply and a self-heal in `config.load_settings`.

## Testing expectations for any change

- `python -m atlas.run_tests` must stay green (116/116).
- For UI changes, exercise each workspace headlessly:
  ```python
  from streamlit.testing.v1 import AppTest
  at = AppTest.from_file("app.py"); at.session_state["nav"] = "Settings"; at.run()
  assert not at.exception
  ```
- When changing provider behaviour, simulate unsupported features (TypeError on
  `thinking`, BadRequest on `cache_control`, `max_tokens` cap) and assert it still
  returns a reply.

## Style

Prose, not over-formatted. Keep modules focused and layered. Prefer extending the
existing `ActionSpec` contract over adding new orchestrators.
