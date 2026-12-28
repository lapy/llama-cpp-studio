"""Small request-trace labels kept out of the budgeted dataplane module."""

from __future__ import annotations

import json
from typing import Optional

from backend.engines.capabilities import capabilities_for
from backend.proxy.studio.observation import (
    PROTOCOL_NATIVE_AUDIO,
    PROTOCOL_NATIVE_SGLANG,
    protocol_for_path,
)


def protocol_for_request(path: str, engine: Optional[str]) -> str:
    capabilities = capabilities_for(engine)
    if capabilities.audio:
        return PROTOCOL_NATIVE_AUDIO
    if path.endswith("/generate") or "/generate" in path:
        return PROTOCOL_NATIVE_SGLANG
    return protocol_for_path(path)


def engine_build_label(raw: Optional[str]) -> str:
    """Compact request metadata label; full identity stays in launch manifests."""
    if not raw:
        return ""
    try:
        identity = json.loads(raw)
    except (TypeError, ValueError):
        return str(raw)[:160]
    if not isinstance(identity, dict):
        return str(raw)[:160]
    version = str(identity.get("version") or "").strip()
    commit = str(identity.get("source_commit") or identity.get("commit") or "").strip()
    if version and commit:
        return f"{version}@{commit[:12]}"
    return version or (f"commit {commit[:12]}" if commit else str(raw)[:160])


__all__ = ["engine_build_label", "protocol_for_request"]
