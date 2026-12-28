"""Generic save-time validation for a model's runtime configuration.

Extracted from the budgeted ``backend/routes/models.py`` so the media task
handler selection is validated beside the model-level request-alias checks
without growing the route module.  Engine-specific checks stay in the route
wrapper where they already lived.
"""

from __future__ import annotations

from fastapi import HTTPException

from backend.models.config import (
    MediaTaskConfigError,
    effective_model_config,
    validate_media_task_fields,
)


def validate_model_runtime_config(store, model: dict, normalized: dict) -> None:
    config = effective_model_config(normalized)
    aliases = config.get("set_params_by_id", [])
    if not isinstance(aliases, list):
        raise HTTPException(status_code=422, detail="Request parameter aliases must be a list")
    seen = set()
    for item in aliases:
        if not isinstance(item, dict) or not isinstance(item.get("params"), dict):
            raise HTTPException(status_code=422, detail="Each request alias needs a params object")
        suffix = str(item.get("sub_id") or "").strip()
        if suffix in seen or (
            suffix and not all(c.isascii() and (c.isalnum() or c in "._-") for c in suffix)
        ):
            raise HTTPException(
                status_code=422,
                detail="Request alias suffixes must be unique and contain letters, numbers, dots, underscores, or hyphens",
            )
        seen.add(suffix)
        if any(str(key).rstrip("?").split(".")[0] == "model" for key in item["params"]):
            raise HTTPException(status_code=422, detail="The model parameter is managed by Studio")
    # Media task handler/preset/GPU profile selection is model-level and must
    # resolve against an engine's declared one_shot_jobs manifest.
    try:
        validate_media_task_fields(normalized)
    except MediaTaskConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


__all__ = ["validate_model_runtime_config"]
