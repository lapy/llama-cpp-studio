"""Shared audio.cpp transport constants.

The strict v1 OpenAPI descriptor is the only operation source: paths, methods,
encodings, responses, request scope, and schemas all come from the version's
``audio-cpp.studio-contract/v1`` document
(:mod:`backend.engines.audio_cpp.integration.composer`). This module holds only
the Studio-owned transport facts that are not part of that document:

- the Studio proxy alias for the engine's generic task route,
- the native audio route family base used by the catch-all passthrough,
- the launch flags Studio always owns,
- the conservative native-path predicate used before proxying.

There is deliberately no operation/path table and no task->operation mapping
here. A new upstream route needs no Studio change: the native proxy forwards any
safe ``/v1/...`` path by prefix, and the composed descriptor is what names its
semantics.
"""

from __future__ import annotations

# Studio proxy exposes the native generic-task route on its own public prefix and
# rewrites it upstream. Everything else keeps its native path through the native proxy.
TASKS_RUN_ALIAS = "/audioapi/v1/tasks/run"
# Base prefix of the native audio route family, used by the catch-all
# passthrough for engine routes Studio has no dedicated route for yet.
NATIVE_AUDIO_BASE = "/v1/audio"

# Studio owns these CLI flags for every audio.cpp launch: the user may not set
# them through custom args or model config, in either direction (runtime
# injection here, config filtering in backend/audio/model_config.py).
STUDIO_OWNED_FLAGS = frozenset(
    {
        "--config",
        "--host",
        "--port",
        "--model",
        "--backend",
        "--device",
        "--threads",
        "--lazy-load",
        "--model-spec-override",
        "--model-spec",
        "--ui",
        "--no-ui",
        "--ui-management",
    }
)


def is_native_api_path(path: str) -> bool:
    """True when ``path`` is a native audio.cpp HTTP API path.

    audio.cpp owns its ``/v1`` API, so any safe ``/v1/...`` path is native. No
    operation table or descriptor lookup happens here: the native proxy forwards
    the whole ``/v1`` prefix, and a documented-but-unknown path (a new engine
    feature, a family-advertised endpoint) is valid without a Studio operation
    entry. ``/health`` and Studio's own ``/audioapi/...`` alias are not native
    ``/v1`` paths; query strings, fragments, and traversal/empty segments are
    rejected.
    """
    text = str(path or "").strip()
    if not text.startswith("/v1/") or "?" in text or "#" in text:
        return False
    parts = text.split("/")[1:]
    return bool(parts) and not any(part in {".", "..", ""} for part in parts)


__all__ = [
    "NATIVE_AUDIO_BASE",
    "STUDIO_OWNED_FLAGS",
    "TASKS_RUN_ALIAS",
    "is_native_api_path",
]
