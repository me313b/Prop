#!/usr/bin/env python3
"""ATLAS command-line co-pilot.

Run:  python -m atlas.cli
Type /help for commands, or talk normally if an LLM provider is configured.
Set keys once:  python -m atlas.cli set-key openai   (prompts, stored in keychain)
"""
from __future__ import annotations

import getpass
import sys

from . import config
from .orchestrator import Atlas


def _set_key(name: str) -> None:
    val = getpass.getpass(f"Paste {name} API key (hidden): ").strip()
    if not val:
        print("No key entered.")
        return
    try:
        config.set_secret(name, val)
        print(f"Stored {name} key in the OS keychain. Status: {config.secret_status(name)}")
    except Exception as e:
        print(f"Could not store key: {e}")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if argv and argv[0] == "set-key" and len(argv) > 1:
        _set_key(argv[1])
        return 0

    settings = config.load_settings()
    atlas = Atlas(settings)
    print("ATLAS Proposal OS. Providers:",
          ", ".join(settings.active_providers) or "none (commands only).",
          "\nType /help, /status, or talk. Ctrl-D to exit.\n")
    print(atlas.handle("/status").reply, "\n")

    while True:
        try:
            line = input("you ▸ ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return 0
        if line in ("exit", "quit"):
            return 0
        turn = atlas.handle(line)
        tag = " (needs confirmation)" if turn.needs_confirmation else ""
        prov = f"  [{turn.provenance}]" if turn.provenance else ""
        print(f"\natlas ◂{tag} {turn.reply}{prov}\n")


if __name__ == "__main__":
    raise SystemExit(main())
