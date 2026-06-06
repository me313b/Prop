# Continuing ATLAS in Claude Code

This project is set up to be developed in **Claude Code** (Anthropic's agentic
coding tool). It edits files in place, runs the app and tests itself, and reads
`CLAUDE.md` automatically for context.

## One-time setup

1. Unzip this project somewhere permanent, e.g. `~/projects/atlas`.
2. Install Claude Code (see the in-app recommendation, or https://claude.com/claude-code).
3. In a terminal:
   ```bash
   cd ~/projects/atlas/atlas_upgraded
   claude
   ```
   Claude Code will read `CLAUDE.md` and be immediately productive.

## Good first prompts to give Claude Code

- "Run the test suite and the app, confirm both work, then summarise the architecture."
- "Split app.py's render_* panel functions into a panels/ package without changing behaviour; keep run_tests green."
- "Add the deferred per-reviewer accept/reject loop described in the README."
- "Profile a real drafting run and tell me where the latency is."

Because it can run `python -m atlas.run_tests` and `streamlit run app.py` itself,
it verifies its own changes the way the chat assistant has been doing manually.
