"""
Configuration and secret handling for ATLAS.

Design decisions (from the architecture review):

* API keys are NEVER written into a .env file by this code. The original system's
  .env corruption (literal "\\n", concatenated assignments) came from hand-editing
  a config file. We delete that entire failure class by storing secrets in the OS
  keychain via `keyring`, with an environment-variable fallback for headless use.
* Everything else (which providers are active, model ids, paths) lives in a single
  small TOML file that we read but rarely write, plus env overrides.

Nothing here ever silently invents a key or a model id.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

# --- secret storage -------------------------------------------------------

_KEYRING_SERVICE = "atlas-proposal-os"

# Logical secret names -> (keyring username, env var fallback)
_SECRETS = {
    "openai": ("OPENAI_API_KEY", "OPENAI_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
    "ieee": ("IEEE_API_KEY", "IEEE_API_KEY"),
    "tavily": ("TAVILY_API_KEY", "TAVILY_API_KEY"),
    "brave": ("BRAVE_API_KEY", "BRAVE_API_KEY"),
}


def _keyring():
    try:
        import keyring  # type: ignore

        return keyring
    except Exception:
        return None


def get_secret(name: str) -> Optional[str]:
    """Return a secret from the OS keychain, falling back to the environment.

    Returns None if it is not set anywhere. Never raises for a missing key.
    """
    if name not in _SECRETS:
        raise KeyError(f"unknown secret {name!r}")
    username, env_var = _SECRETS[name]
    kr = _keyring()
    if kr is not None:
        try:
            val = kr.get_password(_KEYRING_SERVICE, username)
            if val:
                return val.strip()
        except Exception:
            pass  # keychain unavailable -> fall through to env
    val = os.environ.get(env_var)
    return val.strip() if val else None


def set_secret(name: str, value: str) -> None:
    """Store a secret in the OS keychain. Raises if keyring is unavailable."""
    if name not in _SECRETS:
        raise KeyError(f"unknown secret {name!r}")
    kr = _keyring()
    if kr is None:
        raise RuntimeError(
            "keyring is not installed; cannot store secrets securely. "
            "Install `keyring`, or set the key via an environment variable."
        )
    username, _ = _SECRETS[name]
    kr.set_password(_KEYRING_SERVICE, username, value.strip())


def secret_status(name: str) -> str:
    """Masked status string for display (never the full key)."""
    val = get_secret(name)
    if not val:
        return "not set"
    tail = val[-4:] if len(val) >= 4 else "****"
    return f"set (…{tail})"


# --- general settings -----------------------------------------------------


@dataclass
class Settings:
    # workspace lives outside the repo by default so content survives a reinstall
    workspace_root: Path = field(
        default_factory=lambda: Path(
            os.environ.get("ATLAS_WORKSPACE", Path.home() / ".atlas" / "workspace")
        )
    )

    # v2: Anthropic Opus as lead (extended thinking + caching = biggest quality lift).
    # Sonnet as controller (fast action selection). OpenAI kept as fallback.
    controller_provider: str = "anthropic"
    lead_provider: str = "anthropic"
    reviewer_provider: str = "anthropic"

    openai_model: str = os.environ.get("ATLAS_OPENAI_MODEL", "gpt-4.1")
    anthropic_model: str = os.environ.get("ATLAS_ANTHROPIC_MODEL", "claude-opus-4-8")
    anthropic_controller_model: str = os.environ.get(
        "ATLAS_ANTHROPIC_CONTROLLER_MODEL", "claude-sonnet-4-6"
    )

    # only two text-collaboration modes are supported on purpose (review note:
    # parallel_debate / consensus_merge tend to regress to bland averaged prose).
    draft_mode: str = "lead_reviewer"     # "single" | "lead_reviewer"
    review_mode: str = "single"

    # how much autonomy ATLAS has over chat-initiated changes
    control_mode: str = "auto"   # advisory | confirm | auto

    # minimum relevance score for "Link all claims automatically" to auto-link a
    # source to a claim; below this the claim is left for manual review.
    claim_autolink_threshold: int = 6

    # how aggressively to extract claims from a section: strict | balanced | broad.
    # strict = only citation-worthy state-of-the-world / prior-art / problem claims.
    claim_extraction_sensitivity: str = "strict"

    def provider_available(self, name: str) -> bool:
        return get_secret(name) is not None

    @property
    def active_providers(self) -> list[str]:
        return [p for p in ("openai", "anthropic") if self.provider_available(p)]

    def model_for(self, provider: str) -> str:
        return self.openai_model if provider == "openai" else self.anthropic_model

    def controller_model_for(self, provider: str) -> str:
        """Faster model for action selection (controller role)."""
        if provider == "openai":
            return self.openai_model
        return self.anthropic_controller_model

    def to_public_dict(self) -> dict:
        d = asdict(self)
        d["workspace_root"] = str(self.workspace_root)
        d["openai_key"] = secret_status("openai")
        d["anthropic_key"] = secret_status("anthropic")
        d["active_providers"] = self.active_providers
        return d


LLM_SETTING_KEYS = ("controller_provider", "lead_provider", "reviewer_provider",
                    "openai_model", "anthropic_model", "anthropic_controller_model",
                    "draft_mode", "review_mode", "control_mode",
                    "claim_autolink_threshold", "claim_extraction_sensitivity")


def load_settings() -> Settings:
    """Load settings, overlaying any user changes saved to the workspace."""
    s = Settings()
    s.workspace_root.mkdir(parents=True, exist_ok=True)
    f = s.workspace_root / "settings.json"
    if f.exists():
        import json
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            for k in LLM_SETTING_KEYS:
                if data.get(k):
                    v = data[k]
                    # self-heal: never accept an API key that was mis-saved as a model id
                    if k in ("openai_model", "anthropic_model") and isinstance(v, str) \
                            and (v.strip().startswith("sk-") or len(v.strip()) > 60):
                        continue
                    setattr(s, k, v)
        except Exception:
            pass
    return s


def save_settings(s: Settings) -> None:
    from .storage import atomic_write_json
    atomic_write_json(s.workspace_root / "settings.json",
                      {k: getattr(s, k) for k in LLM_SETTING_KEYS})
