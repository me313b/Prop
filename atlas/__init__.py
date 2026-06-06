"""ATLAS Proposal OS — a clean re-architecture.

Public entry points:
    from atlas import Atlas, load_settings
    atlas = Atlas(load_settings())
    print(atlas.handle("/create_project \"My EPSRC proposal\" route=EPSRC").reply)
"""
from .config import load_settings, Settings, get_secret, set_secret, secret_status
from .orchestrator import Atlas, Turn

__all__ = ["Atlas", "Turn", "load_settings", "Settings",
           "get_secret", "set_secret", "secret_status"]
