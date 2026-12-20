"""Definition-driven import of a local engine config as a prepared model.

Some engines describe their complete launch bundle by a prepared JSON config
instead of by a single weight file.  A definition opts in with ``model_import``
and the shared catalog import route calls this function; there is no
engine-id dispatch here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")
    return slug[:48].rstrip("-") or "config"


def import_prepared_json_model(
    engine_id: str,
    source_path: str,
    *,
    display_name: str = "",
) -> Dict[str, Any]:
    """Register one existing JSON config as a prepared model for an engine.

    The config file is user-owned input, never copied or rewritten.  The
    returned record stores its resolved path in ``local_path`` so the normal
    profile launch compiler can bind it through the declared model flag.
    """
    from backend.data_store import get_store
    from backend.engines.definitions.loader import load_default_engine_definitions
    from backend.proxy.control import mark_runtime_changed

    engine = str(engine_id or "").strip()
    definition = load_default_engine_definitions().get(engine)
    if definition is None:
        raise ValueError(f"Unknown engine {engine!r}")
    contract = dict(getattr(definition, "model_import", ()) or ())
    if not contract:
        raise ValueError(f"{definition.label} does not declare local model import")
    if str(contract.get("kind") or "") != "json_config":
        raise ValueError(f"{definition.label} declares an unsupported model import kind")

    path = os.path.realpath(os.path.abspath(os.path.expanduser(str(source_path or ""))))
    if not path or not os.path.isfile(path):
        raise ValueError(f"Model config not found: {path or source_path}")
    try:
        if os.path.getsize(path) > 16 * 1024 * 1024:
            raise ValueError("Model config is larger than 16 MiB")
        with open(path, "r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read model config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Model config must be a JSON object")
    for field in contract.get("reject_nonempty_fields") or ():
        if payload.get(str(field)):
            raise ValueError(
                f"Model config contains unsupported {field!r}; leave it empty because "
                "Studio's proxy owns client access authorization"
            )

    store = get_store()
    for existing in store.list_models():
        existing_path = str(existing.get("local_path") or "")
        if existing_path and os.path.realpath(existing_path) == path:
            if engine in (existing.get("compatible_engines") or []):
                return {"success": True, "model": existing, "model_id": existing.get("id")}

    display_field = str(contract.get("display_name_field") or "")
    configured_name = str(payload.get(display_field) or "") if display_field else ""
    name = (
        str(display_name or "").strip()
        or configured_name.strip()
        or os.path.splitext(os.path.basename(path))[0]
    )
    digest = hashlib.sha256(path.encode("utf-8")).hexdigest()[:10]
    prefix = str(contract.get("id_prefix") or engine)
    model_id = f"{prefix}--{_slug(name)}--{digest}"
    fmt = str(contract.get("format") or "").strip().lower()
    task = str(contract.get("task") or "text-generation")
    modalities = [str(item) for item in (contract.get("input_modalities") or ("text",))]
    record = {
        "id": model_id,
        "display_name": name,
        "base_model_name": name,
        "format": fmt,
        "local_path": path,
        "artifact": {
            "format": fmt,
            "path": path,
            "package_kind": "prepared_bundle",
            "size": os.path.getsize(path),
        },
        "source": {"provider": "local", "id": path},
        "compatible_engines": [engine],
        "task": task,
        "pipeline_tag": task,
        "input_modalities": modalities,
        "output_modalities": ["text"],
        "config": {"engine": engine, "engines": {engine: {}}},
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "config_review_source": "user",
    }
    stored = store.add_model(record)
    mark_runtime_changed()
    return {"success": True, "model": stored, "model_id": stored.get("id")}
