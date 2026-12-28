"""Compact model-config summary for library and routing lists.

Extracted from the budgeted model routes so the task-generation marker can be
returned beside it without growing that module.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from backend.models.config import normalize_model_config


def _compact_param_variants(value: Any) -> List[dict]:
    if not isinstance(value, list):
        return []
    variants = []
    for item in value:
        if isinstance(item, dict) and item.get("sub_id"):
            variants.append({"sub_id": item.get("sub_id")})
    return variants


def catalog_config_summary(raw: Optional[Any]) -> Dict[str, Any]:
    """Fields the library and routing picker need. Engine parameters stay on GET /config."""
    if not isinstance(raw, dict):
        return {}
    normalized = normalize_model_config(raw)
    summary: Dict[str, Any] = {}
    engine = raw.get("engine")
    if isinstance(engine, str) and engine:
        summary["engine"] = engine
    for key in ("task", "family"):
        value = raw.get(key)
        if isinstance(value, str) and value:
            summary[key] = value
    alias = normalized.get("model_alias")
    if isinstance(alias, str) and alias:
        summary["model_alias"] = alias
    if raw.get("embedding") is True:
        summary["embedding"] = True
    tasks = raw.get("tasks")
    if isinstance(tasks, list) and tasks:
        summary["tasks"] = [item for item in tasks if isinstance(item, str)]
    variants = _compact_param_variants(normalized.get("set_params_by_id"))
    if variants:
        summary["set_params_by_id"] = variants
    return summary


__all__ = ["catalog_config_summary"]
