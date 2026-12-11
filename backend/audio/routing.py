"""Engine-agnostic audio route and model resolution.

Studio's audio transport is not owned by one engine. This module resolves a
model named by a client to the concrete running engine target using only
generic facts:

* whether the model's engine declares audio input or output (engine capability
  registry or engine-definition modalities),
* the ordinary model id/alias set every engine shares,
* Studio's native audio path conventions.

Engine-specific contract composition (for example an engine's OpenAPI document)
stays in that engine's domain package. Nothing here dispatches on an engine id.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote

from fastapi import HTTPException

from backend.audio.shim.capabilities import is_audio_engine

# Studio's public alias for a generic audio task-run route. The native proxy
# strips the ``/audioapi`` prefix before forwarding, so every engine sees its
# own native ``/v1/tasks/run`` path.
TASKS_RUN_ALIAS = "/audioapi/v1/tasks/run"
# Base prefix of the native audio route family served by the catch-all.
NATIVE_AUDIO_BASE = "/v1/audio"


@dataclass(frozen=True)
class AudioUpstreamTarget:
    """One resolved audio model and the native proxy path that serves it."""

    path: str
    model: str
    engine_id: str = ""


def is_native_api_path(path: str) -> bool:
    """True when *path* is a safe native engine API path.

    The native proxy forwards the whole ``/v1`` prefix, so a documented or
    brand-new engine route is valid without a Studio operation table. Query
    strings, fragments, and traversal/empty segments are rejected.
    """
    text = str(path or "").strip()
    if not text.startswith("/v1/") or "?" in text or "#" in text:
        return False
    parts = text.split("/")[1:]
    return bool(parts) and not any(part in {".", "..", ""} for part in parts)


def is_audio_api_path(path: str) -> bool:
    """True for the native audio route family served by the catch-all."""
    text = str(path or "").strip()
    return text == NATIVE_AUDIO_BASE or text.startswith(f"{NATIVE_AUDIO_BASE}/")


def resolve_audio_upstream_target(
    model: str,
    native_path: str,
    *,
    store: object = None,
) -> AudioUpstreamTarget:
    """Resolve an ordinary model name/alias to its concrete engine target.

    Parameter aliases are deliberately rejected: the native passthrough does
    not apply Studio request filters, so silently resolving a parameter preset
    would promise behavior the engine never receives.
    """
    name = str(model or "").strip()
    if not name:
        raise HTTPException(400, "This audio endpoint requires a model")
    if not is_native_api_path(native_path):
        raise ValueError("Expected an audio API path without query parameters")
    if store is None:
        from backend import data_store

        store = data_store.get_store()
    from backend import data_store
    from backend.models.config import effective_model_config_from_raw

    for record in store.list_models():
        config = effective_model_config_from_raw(record.get("config"))
        if name not in data_store.collect_model_names(record, config):
            continue
        engine_id = str(config.get("engine") or "")
        if not is_audio_engine(engine_id):
            break
        stable_id = data_store.resolve_model_id(record)
        ordinary = {
            stable_id,
            *data_store.collect_model_aliases({**config, "set_params_by_id": []}, stable_id),
        }
        if name not in ordinary:
            raise HTTPException(
                400,
                "Studio proxy does not apply parameter aliases on this audio endpoint; "
                "use a concrete audio model and send its parameters in the request",
            )
        return AudioUpstreamTarget(
            path=f"/upstream/{quote(stable_id, safe='')}{native_path}",
            model=stable_id,
            engine_id=engine_id,
        )
    raise HTTPException(404, f"Unknown Studio audio model: {name}")


def audio_engine_for_config(config: Optional[object]) -> str:
    """Engine id from a model configuration when that engine handles audio."""
    if not isinstance(config, dict):
        return ""
    engine_id = str(config.get("engine") or "")
    return engine_id if is_audio_engine(engine_id) else ""


def multipart_field_value(
    body: bytes,
    content_type: str,
    field: str = "model",
    *,
    max_scan_bytes: int = 2 * 1024 * 1024,
    max_value_bytes: int = 4096,
) -> str:
    """Read one simple text field from a buffered multipart body.

    The native dataplane needs a model id before it can acquire an engine, but
    multipart transcription requests carry it in the body. Parsing the whole
    form would duplicate a potentially large file; the model field is a short
    text part, usually before the file. The scan is bounded and only used when
    no query/header/JSON model resolved first.
    """
    media = str(content_type or "").lower()
    if "multipart/form-data" not in media or not body:
        return ""
    import re

    pattern = re.compile(
        rb'content-disposition:[^\r\n]*\bname="?'
        + re.escape(str(field).encode())
        + rb'"?[^\r\n]*\r\n(?:[^\r\n]+\r\n)*\r\n([^\r\n]{0,'
        + str(max(1, max_value_bytes)).encode()
        + rb"})",
        re.IGNORECASE,
    )
    match = pattern.search(body, 0, min(len(body), max_scan_bytes))
    if not match:
        return ""
    try:
        return match.group(1).decode("utf-8", "replace").strip()
    except Exception:
        return ""


__all__ = [
    "NATIVE_AUDIO_BASE",
    "TASKS_RUN_ALIAS",
    "AudioUpstreamTarget",
    "audio_engine_for_config",
    "is_audio_api_path",
    "is_native_api_path",
    "multipart_field_value",
    "resolve_audio_upstream_target",
]
