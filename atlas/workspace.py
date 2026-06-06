"""
Workspace: the authoritative state layer.

* One project = one transactional JSON document (`project.json`). State is loaded
  once and saved atomically as a whole, which sidesteps the multi-file torn-write
  problem and keeps the model consistent.
* An append-only `events.jsonl` records every state mutation. This is the ground
  truth for "what has ATLAS actually done" -- it is what the chat narrates from,
  what a future undo would replay, and the first thing to read when debugging.
  (The original system logged LLM calls but had no authoritative log of system
  state changes; that gap is a prime suspect for the "ATLAS forgot what it did"
  symptoms.)
* Human-readable Markdown is written only for *content* outputs (assembled CfS),
  never as a rival source of truth.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .models import Project, Template
from .storage import atomic_write_json, atomic_write_text, read_json, append_jsonl
from .templates_builtin import builtin_templates


class Workspace:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.projects_dir = self.root / "projects"
        self.templates_dir = self.root / "templates"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self._active_file = self.root / "active_project"

    # ---- projects ----

    def _proj_dir(self, pid: str) -> Path:
        return self.projects_dir / pid

    def list_projects(self) -> list[dict]:
        out = []
        for d in sorted(self.projects_dir.glob("*/")):
            data = read_json(d / "project.json")
            if data:
                out.append({"id": data["id"], "title": data["title"],
                            "archived": data.get("archived", False)})
        return out

    def create_project(self, title: str, route: str = "", scheme: str = "",
                       deadline: str = "") -> Project:
        p = Project(title=title, route=route, scheme=scheme, deadline=deadline)
        self.save_project(p)
        self.log_event(p.id, "create_project", {"title": title})
        self.set_active(p.id)
        return p

    def load_project(self, pid: str) -> Optional[Project]:
        data = read_json(self._proj_dir(pid) / "project.json")
        return Project.model_validate(data) if data else None

    def save_project(self, p: Project) -> None:
        atomic_write_json(self._proj_dir(p.id) / "project.json",
                          p.model_dump(mode="json"))

    def log_event(self, pid: str, kind: str, payload: dict) -> None:
        append_jsonl(self._proj_dir(pid) / "events.jsonl", {
            "ts": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "payload": payload,
        })

    def events(self, pid: str, limit: int = 20) -> list[dict]:
        path = self._proj_dir(pid) / "events.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
        import json
        return [json.loads(l) for l in lines if l.strip()]

    # ---- automatic safety backups ----

    def create_project_backup(self, p: Project, reason: str = "manual") -> Optional[Path]:
        """Write a lightweight point-in-time JSON snapshot before major edits.
        This is separate from the user-facing project zip export: it protects the
        working project from accidental AI edits while keeping the app simple.
        """
        try:
            import re
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            safe_reason = re.sub(r"[^a-zA-Z0-9_\-]+", "_", reason or "backup")[:50]
            bdir = self._proj_dir(p.id) / "backups"
            bdir.mkdir(parents=True, exist_ok=True)
            out = bdir / f"{stamp}_{safe_reason}.json"
            atomic_write_json(out, p.model_dump(mode="json"))
            self.log_event(p.id, "auto_backup", {"reason": reason, "path": str(out)})
            return out
        except Exception:
            # Backups should never stop the user from working. The actual edit handler
            # will still run and be reported normally.
            return None

    def list_project_backups(self, pid: str, limit: int = 10) -> list[dict]:
        bdir = self._proj_dir(pid) / "backups"
        if not bdir.exists():
            return []
        rows = []
        for f in sorted(bdir.glob("*.json"), reverse=True)[:limit]:
            rows.append({"name": f.name, "path": str(f), "size": f.stat().st_size})
        return rows

    # ---- active project pointer ----

    def get_active_id(self) -> Optional[str]:
        if self._active_file.exists():
            v = self._active_file.read_text(encoding="utf-8").strip()
            return v or None
        return None

    def set_active(self, pid: Optional[str]) -> None:
        atomic_write_text(self._active_file, pid or "")

    def get_active(self) -> Optional[Project]:
        pid = self.get_active_id()
        return self.load_project(pid) if pid else None

    # ---- templates ----

    def list_templates(self) -> list[Template]:
        tpls = {t.id: t for t in builtin_templates()}
        for f in sorted(self.templates_dir.glob("*.json")):
            data = read_json(f)
            if data:
                t = Template.model_validate(data)
                tpls[t.id] = t  # custom overrides builtin with same id (copy-on-edit)
        return list(tpls.values())

    def get_template(self, tid: str) -> Optional[Template]:
        for t in self.list_templates():
            if t.id == tid:
                return t
        # tolerate old/removed template ids (e.g. retired RAPID/default) by
        # falling back to the EPSRC standard built-in so projects still open
        builtins = [t for t in self.list_templates() if t.builtin]
        return builtins[0] if builtins else None

    def find_template_by_name(self, name: str) -> Optional[Template]:
        name_l = name.strip().lower()
        for t in self.list_templates():
            if t.name.lower() == name_l or name_l in t.name.lower():
                return t
        return None

    def save_custom_template(self, t: Template) -> None:
        t.builtin = False
        atomic_write_json(self.templates_dir / f"{t.id}.json", t.model_dump(mode="json"))

    def duplicate_as_custom(self, template: Template, new_name: Optional[str] = None) -> Template:
        """Editable copy of a template. Section IDs are kept so any existing drafts
        stay mapped; the template gets a fresh id and is marked custom."""
        from .models import _new_id
        t = template.model_copy(deep=True)
        t.id = _new_id("tpl")
        t.builtin = False
        if new_name:
            t.name = new_name
        self.save_custom_template(t)
        return t

    def delete_custom_template(self, tid: str) -> bool:
        f = self.templates_dir / f"{tid}.json"
        if f.exists():
            f.unlink()
            return True
        return False
