# ATLAS Proposal OS — clean re-architecture

A local, single-user AI co-pilot for developing research proposals. This is a
ground-up rebuild based on the architecture review of the original v4 system. It
keeps the good ideas (the template layer, lead+reviewer LLM pattern, evidence/
claims control) with all improvements integrated directly into the main source
files, while fixing the structural problems that caused the original symptoms.

It runs **with no API keys** (deterministic command path) and **with OpenAI
and/or Claude** (natural-language path).

---

## Why this is structured the way it is

Each design choice traces directly to a finding in the review.

| Review finding | What this build does |
|---|---|
| ATLAS "talks but doesn't reliably act" and can claim it did things it didn't | **Two-phase loop**: decide → validate → (confirm) → execute → **narrate from the real result**. The reply is generated *after* execution from the actual `ActionResult`, so ATLAS literally cannot report an effect that didn't happen. |
| Controller emitting loose JSON we parse and hope | The controller selects from **strictly-typed tools** (one per action, schemas generated from pydantic) via native function/tool calling. Invalid args are a reported failure, never a silent no-op. |
| "Archived the wrong project" (unconfirmed destructive action) | A **confirmation gate** blocks destructive *and* high-cost (multi-model) actions until you reply `yes`. |
| State leaked across reruns ("forgot 'yes' was an answer") | Single authoritative state object loaded per interaction; the Streamlit instance lives in `session_state`; an **append-only `events.jsonl`** is the ground truth for what ATLAS has done. |
| `.env` corruption (`\n`, concatenated keys) | **No `.env` writing at all.** Keys live in the OS keychain via `keyring`, with an env-var fallback. The whole corruption class is gone. |
| Files vs database | **Files kept** (transparent, recoverable). One project = one transactional `project.json`, written **atomically** (temp + `fsync` + `os.replace`) to prevent torn writes. |
| Template notes mirrored two ways → drift | **One source of truth** (`info` sections). Templates only *map* onto it via `source_keys`; drafting context is a **projection** assembled at draft time, never a rival stored copy. |
| IDs derived from titles → orphaned data on rename | **Stable opaque IDs** everywhere, including fixed deterministic IDs for built-in templates so references survive restarts. |
| Evidence/claims "unsupported" by vibes | Claims are **structurally linked** to evidence (`evidence_ids`); "unsupported" = zero links, a fact, not an LLM guess. The flag is surfaced to the drafting model as a caution. |
| parallel_debate / consensus_merge | **Dropped.** Only `single` and `lead_reviewer` (lead writes, reviewer critiques, lead revises once) — the modes that don't average two voices into mush. |
| Engine sprawl (~22 modules, overlaps) | **7 focused modules**, layered (storage → models → workspace → llm → actions → orchestrator → interface), not overlapping orchestrators. |

---

## Layout

```
atlas/
  config.py            settings + keyring-backed secrets (no .env writing)
  storage.py           atomic JSON/text writes, append-only log
  models.py            pydantic data model; stable IDs, versioned drafts, linked claims
  templates_builtin.py built-in templates (default + EPSRC RAPID-style)
  workspace.py         authoritative state: project.json + events.jsonl + templates
  llm/
    providers.py       OpenAI + Anthropic adapters (text + tool-calling controller)
    router.py          single / lead_reviewer; one-provider controller
  actions.py           the action registry: schemas, destructive/cost/llm flags, executor
  orchestrator.py      ATLAS: the decide/confirm/execute/narrate machine
  cli.py               interactive REPL
  smoke_test.py        offline end-to-end test of the pipeline + safety properties
app.py                 optional Streamlit cockpit (one chat + live state panel)
```

---

## Run it

```bash
pip install -r requirements.txt          # pydantic is the only hard dependency

# offline, deterministic (no keys needed):
python -m atlas.run_tests                 # full regression suite (116 checks)
python -m atlas.smoke_test
python -m atlas.cli

# add providers (stored in your OS keychain):
python -m atlas.cli set-key openai
python -m atlas.cli set-key anthropic

# the app:
streamlit run app.py
```

In the CLI, everything works as an explicit command, and (with a provider set)
as natural language too:

```
/create_project "EHV aerospace machines" route=EPSRC
/set_template RAPID
/save_info novelty "First MW-class slotless machine rated at 25 kV."
/add_evidence "Rig test at 18 kV (2025)" source="lab log" strength=strong
/add_claim "Approach scales to 25 kV"          # -> flagged UNSUPPORTED
/link_claim clm_xxxx ev_yyyy                    # -> now supported
/draft_section "Overview"                       # asks to confirm (cost), needs a provider
/review_section "Overview"
/approve_section "Overview"
/assemble_cfs
/export_docx
/status
```

---

## What's implemented vs. deliberately deferred

**Implemented and tested** (full suite in `run_tests.py`): the full state/action/
safety core; both LLM modes with role-tagged usage logging; a **Models & control**
panel to see/switch providers, models, modes, and **control modes** (advisory /
confirm / auto, enforced for AI-initiated actions); the **source library** (papers,
data, images, notes) with purpose, **argumentative role** (gap / foundation /
justification / evidence / contrast) and section wiring, fed into drafting;
**stance-aware drafting** (weak prior art framed as the gap, not as support);
evidence/claims with structural linking; the **draft → review → revise → approve**
cycle with **versioned drafts** you can read, edit, and restore in the app;
cross-section **alignment** check; **interview mode** (ATLAS asks for each gap);
assembly + DOCX export; **project backup** (zip); **onboarding** empty state;
per-project event log; and crash-proofed action execution with friendly errors.

**Deferred on purpose** (clean extension points): per-reviewer-point accept/reject
in the revise loop; a multi-persona final-review panel; vision for image sources;
heavier data analysis on spreadsheets; and call-guidance ingestion. Each is a new
`ActionSpec` or a small handler — the contract is already there.

**The real remaining gate is empirical:** run a full section on a real project with
real models and judge whether the drafts are good. No feature substitutes for that.

## Literature search (metadata only)

ATLAS can find papers via **Crossref + OpenAlex** (open APIs, no key): it reads your
brief, proposes search queries, ranks results, and you choose which to add to the
source library. Every source carries a **copyright use-mode** that governs what may
reach an LLM:

* *open access* / *my own* / *internal* — text usable as drafting context (never copied);
* *metadata + abstract* — abstract used as context, cite-don't-copy;
* *licensed — metadata only* — citation + your notes only; publisher text is **never**
  summarised or sent to a model, even if the PDF is stored locally;
* *do not use* — excluded from all AI context.

**Not implemented, by design (and never should be):** scraping or downloading IEEE/
paywalled PDFs, bulk harvesting, VPN/cookie/session handling, bypassing access
controls, or sending licensed full text to OpenAI/Claude. The connectors only read
open metadata; live calls run on your machine (internet required).

**Note on models:** model IDs are editable in the Models & control panel and persist
to the workspace; availability changes per account, so verify yours.

---

## Mehdi workflow changes in this build

This version has been amended for the UCL proposal workflow:

1. **Costing removed from the app workflow**
   - The Components tab no longer contains a costing table or fEC calculator.
   - The resources narrative now reminds the user that formal costing is handled separately in UCL Worktribe.
   - Legacy backend cost functions remain only for compatibility with older saved projects/tests; they are not exposed in the UI.

2. **Automatic folder ingestion**
   - The Sources tab now includes **Auto-ingest a folder of downloaded/source files**.
   - Default folder is `~/Downloads`.
   - It imports every supported PDF, DOCX, PPTX, XLSX, CSV, TSV, TXT, MD and image file without asking for per-file confirmation.
   - It skips duplicates using source file path and SHA256 hash.

3. **Improved extraction**
   - PPTX text extraction is supported via `python-pptx`.
   - PDF embedded image extraction is supported via `PyMuPDF`.
   - PPTX embedded images are extracted where possible.
   - Extracted image paths are saved against each source and shown in the Sources tab.

Recommended install command:

```bash
python -m pip install -r requirements.txt
```

If using a virtual environment, run the command with the same Python used to launch Streamlit.

## Latest incremental improvements applied

This version keeps the existing ATLAS architecture and templates, but strengthens the proposal-writing workflow:

- **Proposal adviser:** Dashboard button for a deeper funder-logic review covering missing evidence, weak sections, next actions and PI questions.
- **Section adviser:** Drafts tab button that checks what a section must prove, which evidence is available, what is missing and how to draft/revise it.
- **Evidence profiling:** each source now has proposal-focused fields: key facts, themes, reusable evidence snippets, support category, confidence and quality note. Auto-ingested files get an initial profile; the Sources tab can refine this via “Profile as evidence”.
- **Smarter chat context:** the chat now receives a compact project-aware context including section statuses, evidence profiles, missing brief fields and unsupported claims, so replies should be more specific and less generic.
- **Stronger drafting prompts:** drafting keeps the current template structure but now includes a pre-draft reasoning checklist and stronger rules around evidence, placeholders, reviewer-critical logic and avoiding generic language.
- **Cleaner UI hooks:** Sources and Drafts now surface evidence profile information directly, and the Dashboard has a clearer high-level advisory action.

Regression tests were expanded and pass: `52/52`.

## Stronger proposal-writer upgrade

This build keeps the same ATLAS structure and templates, but adds several proposal-quality improvements:

- richer project-aware chat context, including section status, evidence profiles and the claim-evidence matrix;
- a dedicated **Claims** tab for `Claim → Evidence → Source → Section` linking;
- claim extraction from drafted sections, with automatic evidence suggestions from the source library;
- reviewer-style section quality gates using `Weak / Medium / Strong` ratings across novelty, technical credibility, evidence, funder fit, risk, impact, team capability, delivery/exploitation and clarity;
- chat suggested prompts for proposal review, unsupported claims, next actions and style rewriting;
- dashboard evidence-profile KPI.

The previous automatic source ingestion, PDF/DOCX/PPTX/XLSX/CSV/TXT/image handling, PDF/PPTX image extraction and Worktribe-only costing assumption are preserved.

## Release-candidate hardening

This release-candidate pass adds the final stability features intended before freezing major development:

- **Final readiness gate:** Dashboard and action-layer check for drafted/approved sections, placeholders/TODO markers, unsupported claims, reviewer Weak/Medium ratings, word-limit issues, evidence profiling, Worktribe reminder and human review reminder. Verdicts are `Ready`, `Almost ready` or `Not ready`.
- **Cleaner DOCX export:** improved heading/body formatting, Arial 11 pt, 2 cm margins, cleaner handling of markdown headings, bullets and internal word-count notes.
- **Backup/version safety:** automatic JSON snapshots are written before major AI edits and approvals; section draft version history and section restore remain available; full project zip backup remains in the sidebar.
- **Better failure messages:** action execution gives clearer hints for missing modules, rate limits, model ID errors and permission problems.
- **In-app guide:** new Guide tab explains the recommended workflow, ingestion, final readiness, backups, Worktribe costing boundary and submission checks.

Regression tests now pass: `60/60`.


---

## Multimodal chat

The Streamlit Chat tab supports multimodal input where the installed Streamlit version exposes it:

- attach images and proposal files directly in the chat box;
- store chat attachments as project sources/evidence;
- analyse images with a vision-capable OpenAI/Claude model when a suitable key/model is configured;
- record or upload voice notes and transcribe them with OpenAI audio transcription;
- feed the resulting transcript/attachment note into the project-aware proposal chat.

If a model/key is missing, ATLAS degrades safely: the file/audio is saved and the user gets a clear setup message rather than a traceback.

## v2 interface — restructured for orientation

The interface was rebuilt around a single principle: **never lose your bearings.**

- **Pinned chat dock.** The chat bar is fixed to the bottom of every screen. You talk to ATLAS from any workspace without leaving where you are; replies always route back to Home so an action never leaves you hunting for the result.
- **Persistent cockpit sidebar.** A live progress ring, a clickable section board (colour-coded by status), a "next best step" prompt and a recent-activity feed are always visible — so you can see what changed and where, at a glance.
- **Five workspaces instead of ten flat tabs.** Home (command centre + conversation), Write (drafts + claims), Evidence (sources + literature), Setup (style + components) and Settings (models + guide). Each opens with a one-line guidance strip explaining what it is for.
- **Refreshed visual design.** Fraunces/Newsreader display type, a warmer paper palette, an SVG progress donut, and a segmented workspace switcher.

The backend is unchanged; this is a presentation-layer restructure. All 72 regression checks pass and the full UI runs cleanly across every workspace.

## v2 finalisation — production hardening

Two last changes make the v2 upgrades safe on any account and SDK version:

- **Graceful capability fallback.** Extended thinking, prompt caching and high token limits are *opt-in extras*. If your installed `anthropic` SDK or your account does not support one of them, the provider now detects the rejection on the first call, disables just that feature permanently for the session, and retries — so you transparently get the best available behaviour instead of a crash. The same applies to per-model `max_tokens` caps (16k → 8k → 4k) and to OpenAI models. The full downgrade chain (thinking → caching → token cap) is covered by tests.
- **One-click connection test.** Settings → Models & control now has a *Test connection* button that pings each configured provider and reports, per provider, whether it responded, which model answered, and whether extended thinking and prompt caching are active on your account. Run it once after setting your keys to confirm everything works before you start drafting.

All 72 regression checks and the offline smoke test pass; the full UI runs cleanly across every workspace.
