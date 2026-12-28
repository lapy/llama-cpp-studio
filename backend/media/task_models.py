"""Managed task-generation model records.

A media model recipe becomes a first-class Studio model: Search downloads its
pinned components, then this module records a model entry that behaves like
any other library model (rename, enable/disable, delete, Model Config).  Its
config carries task routing (handler/kind/preset/GPU profile), a reference
limit and the editable default generation parameters.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from backend.media.model_catalog import load_media_model_catalog
from backend.media.manifest import default_manifest_registry


def task_generation_model_id(entry: Mapping[str, Any]) -> str:
    raw = f"taskgen-{entry.get('engine_id', '')}-{entry.get('id', '')}"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-") or "taskgen-model"


def task_generation_config(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Initial model config for a recipe: routing plus all preset defaults."""
    selection = default_manifest_registry().preset(str(entry["preset_id"]))
    allowed = list(selection.allowed_gpu_profiles) or list(selection.engine.gpu_profiles)
    gpu_profile = allowed[0] if allowed else ""
    engine_id = str(entry["engine_id"])
    kind = str(entry["kind"])
    config: dict[str, Any] = {
        "engine": engine_id,
        "engines": {engine_id: {}},
        "media_task_handler": engine_id,
        "media_task_presets": {kind: str(entry["preset_id"])},
    }
    if gpu_profile:
        config["media_task_gpu_profiles"] = {kind: gpu_profile}
    defaults = selection.defaults()
    if defaults:
        config["media_task_defaults"] = defaults
    config["media_task_reference_limit"] = selection.max_reference_images
    return config


def task_generation_marker(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "engine_id": str(entry["engine_id"]),
        "catalog_id": str(entry["id"]),
        "preset_id": str(entry["preset_id"]),
        "kind": str(entry["kind"]),
        "task": str(entry["task"]),
        "model_path": str(entry["model_path"]),
        "components": list(entry.get("components") or []),
        "files": [
            {
                "destination": file["destination"],
                "size": int(file["size"]),
                "sha256": file["sha256"],
            }
            for file in entry.get("files") or []
        ],
        "managed": True,
    }


def task_generation_model_record(
    entry: Mapping[str, Any], *, existing: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """Merge fresh recipe/install metadata into an existing model record."""
    previous = dict(existing or {})
    model_id = str(previous.get("id") or task_generation_model_id(entry))
    label = str(previous.get("display_name") or entry["label"])
    now = datetime.now(timezone.utc).isoformat()
    config = previous.get("config")
    if not isinstance(config, dict) or not config:
        config = task_generation_config(entry)
    artifact = (
        dict(previous.get("artifact") or {})
        if isinstance(previous.get("artifact"), Mapping)
        else {}
    )
    artifact.update(
        {
            "format": "safetensors",
            "package_kind": "media_bundle",
            "path": str(entry["model_path"]),
            "size": int(entry["size_bytes"]),
            "catalog_provider": "media_weights",
            "catalog_key": str(entry["id"]),
            "managed_root": str(entry["model_path"]),
            "managed_downloads": False,
        }
    )
    record: dict[str, Any] = {
        **previous,
        "id": model_id,
        "name": previous.get("name") or model_id,
        "display_name": label,
        "base_model_name": previous.get("base_model_name") or entry["label"],
        "local_path": str(entry["model_path"]),
        "model_path": str(entry["model_path"]),
        "format": "safetensors",
        "artifact_format": "safetensors",
        "quantization": previous.get("quantization") or "task-generation",
        "file_size": int(entry["size_bytes"]),
        "size_bytes": int(entry["size_bytes"]),
        "downloaded_at": previous.get("downloaded_at") or now,
        "pipeline_tag": str(entry["task"]),
        "tasks": [str(entry["task"])],
        "task": str(entry["task"]),
        "config": config,
        "source": {
            **(previous.get("source") if isinstance(previous.get("source"), dict) else {}),
            "provider": "media_weights",
            "id": str(entry["id"]),
            "url": str(entry.get("homepage") or ""),
        },
        "compatible_engines": [str(entry["engine_id"])],
        "artifact": artifact,
        "task_generation": task_generation_marker(entry),
    }
    if not previous:
        record["config_review_source"] = "download"
    return record


def ensure_task_generation_model(entry: Mapping[str, Any], store: Any = None) -> dict[str, Any]:
    """Create or refresh the library model for one installed media recipe."""
    if store is None:
        from backend.data_store import get_store

        store = get_store()
    model_id = task_generation_model_id(entry)
    existing = store.get_model(model_id)
    record = task_generation_model_record(entry, existing=existing)
    if existing is None:
        stored = store.add_model(record)
    else:
        stored = store.update_model(model_id, record)
    return stored or store.get_model(model_id) or record


def find_task_generation_model(
    entry_id: str,
    *,
    engine_id: str = "",
    models: Optional[list[Mapping[str, Any]]] = None,
) -> Optional[dict[str, Any]]:
    """Find the library model for a downloaded catalog recipe (or None)."""
    if models is None:
        from backend.data_store import get_store

        models = list(get_store().list_models() or [])
    for model in models:
        if not isinstance(model, Mapping):
            continue
        marker = model.get("task_generation")
        if not isinstance(marker, Mapping):
            continue
        if str(marker.get("catalog_id") or "") != str(entry_id):
            continue
        if engine_id and str(marker.get("engine_id") or "") != str(engine_id):
            continue
        return dict(model)
    return None


def refresh_task_generation_models(engine_id: str = "") -> int:
    """Best-effort record refresh for already installed recipes; returns count."""
    from backend.data_store import get_store

    store = get_store()
    existing = list(store.list_models() or [])
    updated = 0
    by_catalog = {}
    for model in existing:
        marker = model.get("task_generation") if isinstance(model, Mapping) else None
        if isinstance(marker, Mapping) and marker.get("catalog_id"):
            key = (str(marker.get("engine_id") or ""), str(marker.get("catalog_id")))
            by_catalog[key] = model
    if not by_catalog:
        return 0
    engine_ids = sorted({key[0] for key in by_catalog if not engine_id or key[0] == engine_id})
    for current_engine in engine_ids:
        for entry in load_media_model_catalog(current_engine):
            key = (current_engine, str(entry["id"]))
            previous = by_catalog.get(key)
            if previous is None:
                continue
            ensure_task_generation_model(entry, store=store)
            updated += 1
    return updated


__all__ = [
    "ensure_task_generation_model",
    "find_task_generation_model",
    "refresh_task_generation_models",
    "task_generation_config",
    "task_generation_marker",
    "task_generation_model_id",
    "task_generation_model_record",
]
