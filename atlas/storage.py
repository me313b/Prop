"""
Storage primitives.

The review flagged two concrete file-storage risks for the original system:
torn writes (a crash mid-write leaves truncated JSON and a dead project) and
hand-rolled serialisation. Both are addressed here:

* Every write goes through `atomic_write_*`: write to a temp file in the same
  directory, fsync, then `os.replace` (atomic on POSIX) onto the target.
* Reads tolerate a missing file (return a default) but never silently swallow a
  corrupt file -- corruption should be loud, not papered over.

We stay file-based on purpose. For a single-user local tool, JSON + Markdown is
transparent, git-diffable and recoverable, which matters precisely because an LLM
will occasionally write something you need to inspect by hand. A database is the
right *eventual* move only once a real cross-cutting query demands it.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)  # atomic
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(Path(path), json.dumps(obj, indent=2, ensure_ascii=False))


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        # loud on purpose: never pretend a corrupt project is empty
        raise ValueError(f"corrupt JSON at {path}: {e}") from e


def append_jsonl(path: Path, obj: Any) -> None:
    """Append one record. The event log is the only intentionally non-atomic
    writer; appends are individually small and we never rewrite the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
