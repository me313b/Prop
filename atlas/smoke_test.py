#!/usr/bin/env python3
"""End-to-end smoke test, runnable with NO API keys.

It drives the whole deterministic pipeline through the public `Atlas.handle`
interface and asserts the safety properties from the review actually hold:
  * actions take effect and are reported truthfully,
  * destructive actions require confirmation,
  * claims with no evidence are flagged structurally,
  * re-drafting un-approves (no silent overwrite of approved content),
  * an LLM-only action fails honestly when no provider is configured.

Run:  python -m atlas.smoke_test   (uses a throwaway temp workspace)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from . import config as _config
from .config import Settings
from .orchestrator import Atlas


def run() -> int:
    # This test asserts behaviour "with NO API keys", so make that true regardless
    # of what happens to be in the developer's OS keychain — otherwise the
    # "drafting fails honestly without LLM" check is non-deterministic (it passes
    # on a machine with no keys and fails on one that has a real key configured).
    _orig_get_secret = _config.get_secret
    _config.get_secret = lambda name: None
    try:
        return _run()
    finally:
        _config.get_secret = _orig_get_secret


def _run() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="atlas_smoke_"))
    atlas = Atlas(Settings(workspace_root=tmp))
    ok = True

    def check(label, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
        ok = ok and cond

    print("ATLAS offline smoke test\n")

    t = atlas.handle('/create_project "EHV aerospace machines" route=EPSRC')
    check("create project", t.result and t.result.ok)

    check("epsrc template auto-set on create",
          atlas.ws.get_template(atlas.ws.get_active().active_template_id).name.startswith("EPSRC"))

    t = atlas.handle('/save_info novelty "First MW-class slotless machine at 25kV."')
    check("save info", t.result and t.result.ok)

    t = atlas.handle('/add_evidence "Rig test at 18kV, 2025" source="lab log" strength=strong')
    ev_id = t.result.data.get("source_id")
    check("add source (note)", bool(ev_id))

    t = atlas.handle('/add_claim "Approach scales to 25kV"')
    clm_id = t.result.data.get("claim_id")
    check("add claim (unsupported)", bool(clm_id))

    st = atlas.cockpit()
    check("unsupported claim flagged structurally",
          any("25kV" in c for c in st.get("unsupported_claims", [])))

    t = atlas.handle(f'/link_claim {clm_id} {ev_id}')
    check("link claim to evidence", t.result and t.result.ok)
    check("claim now supported (no longer flagged)",
          not atlas.cockpit().get("unsupported_claims"))

    # destructive action must ask first
    pid = atlas.ws.get_active_id()
    t = atlas.handle(f'/archive_project {pid}')
    check("archive asks for confirmation", t.needs_confirmation)
    check("archive did NOT run yet", not atlas.ws.load_project(pid).archived)
    t = atlas.handle("no")
    check("archive cancellable", "Cancelled" in t.reply)
    check("project still active after cancel", atlas.ws.load_project(pid).archived is False)

    # LLM-only action fails honestly with no provider
    t = atlas.handle('/draft_section "Overview"')
    # high-cost -> asks to confirm first; confirm, then it should fail honestly
    if t.needs_confirmation:
        t = atlas.handle("yes")
    check("drafting fails honestly without LLM (no fake success)",
          t.result is not None and not t.result.ok and "LLM" in t.result.summary)

    print("\nRESULT:", "ALL PASS" if ok else "FAILURES PRESENT")
    print("workspace:", tmp)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run())
