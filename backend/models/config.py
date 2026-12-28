"""Model configuration: normalize stored YAML, effective flat view, merge on PUT."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from backend.engines.registry import EMBEDDINGS_ENGINE_IDS, VALID_ENGINE_IDS, get_engine_spec
from backend.engines.params import (
    embedding_mode_config_key_from_entry,
    get_version_entry,
)
from backend.utils.coercion import coerce_json_dict

DEFAULT_ENGINE = "llama_cpp"
DOWNLOAD_CONFIG_REVIEW_SOURCE = "download"
USER_CONFIG_REVIEW_SOURCE = "user"
# Model-level names. They are independent of whichever engine section is active.
MODEL_NAME_KEYS = ("model_alias", "swap_aliases", "set_params_by_id")
# Top-level media task handler selection.  Independent of the serving engine:
# an empty/absent handler keeps the OpenAI media endpoints on plain-forward.
MEDIA_TASK_HANDLER_KEY = "media_task_handler"
MEDIA_TASK_PRESETS_KEY = "media_task_presets"
MEDIA_TASK_GPU_PROFILES_KEY = "media_task_gpu_profiles"
MEDIA_TASK_DEFAULTS_KEY = "media_task_defaults"
MEDIA_TASK_REFERENCE_LIMIT_KEY = "media_task_reference_limit"
MEDIA_TASK_CONFIG_KEYS = (
    MEDIA_TASK_HANDLER_KEY,
    MEDIA_TASK_PRESETS_KEY,
    MEDIA_TASK_GPU_PROFILES_KEY,
    MEDIA_TASK_DEFAULTS_KEY,
    MEDIA_TASK_REFERENCE_LIMIT_KEY,
)


class MediaTaskConfigError(ValueError):
    """A supplied media task handler/preset/GPU profile selection is invalid."""


def _normalize_overrides(value: Any) -> Dict[str, str]:
    """Keep non-empty string kind -> target overrides; drop anything else."""
    if not isinstance(value, dict):
        return {}
    overrides: Dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            continue
        kind_id = key.strip()
        target = item.strip()
        if kind_id and target:
            overrides[kind_id] = target
    return overrides


def _normalize_task_defaults(value: Any) -> Dict[str, Any]:
    """Keep declared generation defaults; request-time validation owns the schema."""
    if not isinstance(value, dict):
        return {}
    defaults: Dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip() or item is None:
            continue
        defaults[key.strip()] = copy.deepcopy(item)
    return defaults


def _normalize_reference_limit(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def media_task_config_fields(raw: Any) -> Dict[str, Any]:
    """Top-level media task handler fields from a raw or normalized config.

    An empty/absent ``media_task_handler`` means plain-forward and removes the
    override maps, so old configs without any of these keys normalize to the
    exact same document as before.
    """
    if not isinstance(raw, dict):
        return {}
    fields: Dict[str, Any] = {}
    handler = raw.get(MEDIA_TASK_HANDLER_KEY)
    handler_id = handler.strip() if isinstance(handler, str) else ""
    if handler_id:
        fields[MEDIA_TASK_HANDLER_KEY] = handler_id
        for key in (MEDIA_TASK_PRESETS_KEY, MEDIA_TASK_GPU_PROFILES_KEY):
            overrides = _normalize_overrides(raw.get(key))
            if overrides:
                fields[key] = overrides
    defaults = _normalize_task_defaults(raw.get(MEDIA_TASK_DEFAULTS_KEY))
    if defaults:
        fields[MEDIA_TASK_DEFAULTS_KEY] = defaults
    reference_limit = _normalize_reference_limit(raw.get(MEDIA_TASK_REFERENCE_LIMIT_KEY))
    if reference_limit is not None:
        fields[MEDIA_TASK_REFERENCE_LIMIT_KEY] = reference_limit
    return fields


def _merge_media_task_fields(body: Dict[str, Any], existing: Dict[str, Any]) -> Dict[str, Any]:
    """Merge the top-level media task selection supplied by a config PUT.

    Presence semantics mirror the model-level names: an empty/absent handler is
    plain-forward and removes every override map; an explicit empty override map
    clears it; a handler change without new maps drops the old handler's maps.
    """
    existing_handler = str(existing.get(MEDIA_TASK_HANDLER_KEY) or "")
    if MEDIA_TASK_HANDLER_KEY in body:
        raw_handler = body[MEDIA_TASK_HANDLER_KEY]
        if raw_handler is None:
            handler = ""
        elif isinstance(raw_handler, str):
            handler = raw_handler.strip()
        else:
            raise MediaTaskConfigError("media_task_handler must be an engine id string or empty")
        handler_changed = handler != existing_handler
    else:
        handler = existing_handler
        handler_changed = False
    fields: Dict[str, Any] = {}
    if handler:
        fields[MEDIA_TASK_HANDLER_KEY] = handler
        for key in (MEDIA_TASK_PRESETS_KEY, MEDIA_TASK_GPU_PROFILES_KEY):
            if key in body:
                raw_map = body[key]
                if raw_map is None:
                    overrides: Dict[str, str] = {}
                elif isinstance(raw_map, dict):
                    overrides = {}
                    for kind_id, target in raw_map.items():
                        if not isinstance(kind_id, str) or not kind_id.strip():
                            raise MediaTaskConfigError(f"{key} keys must be media kind ids")
                        if target is None:
                            continue
                        if not isinstance(target, str):
                            raise MediaTaskConfigError(
                                f"{key}[{kind_id!r}] must be a preset or GPU profile id string"
                            )
                        if target.strip():
                            overrides[kind_id.strip()] = target.strip()
                else:
                    raise MediaTaskConfigError(
                        f"{key} must be an object mapping media kind ids to ids"
                    )
            elif handler_changed:
                overrides = {}
            else:
                overrides = _normalize_overrides(existing.get(key))
            if overrides:
                fields[key] = overrides
    if MEDIA_TASK_DEFAULTS_KEY in body:
        raw_defaults = body[MEDIA_TASK_DEFAULTS_KEY]
        if raw_defaults is not None:
            if not isinstance(raw_defaults, dict):
                raise MediaTaskConfigError(
                    "media_task_defaults must be an object of parameter values"
                )
            defaults = _normalize_task_defaults(raw_defaults)
            if defaults:
                fields[MEDIA_TASK_DEFAULTS_KEY] = defaults
    else:
        defaults = _normalize_task_defaults(existing.get(MEDIA_TASK_DEFAULTS_KEY))
        if defaults:
            fields[MEDIA_TASK_DEFAULTS_KEY] = defaults
    if MEDIA_TASK_REFERENCE_LIMIT_KEY in body:
        raw_limit = body[MEDIA_TASK_REFERENCE_LIMIT_KEY]
        if raw_limit is not None:
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 0:
                raise MediaTaskConfigError(
                    "media_task_reference_limit must be a non-negative integer"
                )
            fields[MEDIA_TASK_REFERENCE_LIMIT_KEY] = raw_limit
    else:
        reference_limit = _normalize_reference_limit(existing.get(MEDIA_TASK_REFERENCE_LIMIT_KEY))
        if reference_limit is not None:
            fields[MEDIA_TASK_REFERENCE_LIMIT_KEY] = reference_limit
    return fields


def validate_media_task_fields(fields: Dict[str, Any]) -> None:
    """Validate a normalized media task selection; empty means plain-forward."""
    if not fields.get(MEDIA_TASK_HANDLER_KEY):
        return
    from backend.media.openai_tasks import validate_media_task_config

    validate_media_task_config(fields)


def config_was_reviewed(model: Any) -> bool:
    """True only after an explicit user save.

    A download can store engine defaults. That is not a review.
    """
    if not isinstance(model, dict):
        return False
    if model.get("config_reviewed_at"):
        return True
    return model.get("config_review_source") == USER_CONFIG_REVIEW_SOURCE


def unreviewed_download_update(model: Any) -> Dict[str, Any]:
    """Provenance to store when a download writes config and the user has not saved."""
    if not isinstance(model, dict):
        return {"config_review_source": DOWNLOAD_CONFIG_REVIEW_SOURCE}
    if model.get("config_reviewed_at"):
        return {}
    source = model.get("config_review_source")
    if source == USER_CONFIG_REVIEW_SOURCE:
        return {}
    if source == DOWNLOAD_CONFIG_REVIEW_SOURCE:
        return {}
    return {"config_review_source": DOWNLOAD_CONFIG_REVIEW_SOURCE}


def _coerce_raw(config_value: Optional[Any]) -> Dict[str, Any]:
    return coerce_json_dict(config_value, copy=True)


def normalize_model_config(raw: Optional[Any]) -> Dict[str, Any]:
    """Return canonical stored shape with model-level names beside the engine map.

    Older rows kept names inside each engine section. Normalize those into one
    model-level value, preferring the active engine's section and then the
    remaining sections in storage order. The next write persists the canonical
    shape; reads never need to rewrite the document.
    """
    c = _coerce_raw(raw)
    if not c:
        return {"engine": DEFAULT_ENGINE, "engines": {}}

    engine = c.get("engine") or DEFAULT_ENGINE
    if engine not in VALID_ENGINE_IDS:
        engine = DEFAULT_ENGINE
    source_engines = c.get("engines") if isinstance(c.get("engines"), dict) else {}
    engines: Dict[str, Dict[str, Any]] = {}
    for k, v in source_engines.items():
        if k not in VALID_ENGINE_IDS:
            continue
        section = dict(v) if isinstance(v, dict) else {}
        # Preserve environment overrides from older Studio configurations.
        for old, new in (("swap_env", "runtime_env"), ("swap_env_unset", "runtime_env_unset")):
            if old in section:
                section.setdefault(new, section.pop(old))
        engines[k] = section
    names = {key: copy.deepcopy(c[key]) for key in MODEL_NAME_KEYS if key in c}
    fallback_engines = [engine, *(key for key in engines if key != engine)]
    for key in MODEL_NAME_KEYS:
        if key in names:
            continue
        for fallback in fallback_engines:
            section = engines.get(fallback)
            if isinstance(section, dict) and key in section:
                names[key] = copy.deepcopy(section[key])
                break
    for section in engines.values():
        for key in (*MODEL_NAME_KEYS, *MEDIA_TASK_CONFIG_KEYS):
            section.pop(key, None)
    return {
        "engine": engine,
        **names,
        **media_task_config_fields(c),
        "engines": engines,
    }


def effective_model_config(normalized: Dict[str, Any]) -> Dict[str, Any]:
    """Flat dict: engine + active engine params + model-level names."""
    eng = normalized.get("engine") or DEFAULT_ENGINE
    if eng not in VALID_ENGINE_IDS:
        eng = DEFAULT_ENGINE
    section = dict((normalized.get("engines") or {}).get(eng) or {})
    result = {"engine": eng, **section}
    for key in MODEL_NAME_KEYS:
        if key in normalized:
            result[key] = normalized[key]
    for key, value in media_task_config_fields(normalized).items():
        result[key] = copy.deepcopy(value)
    return result


def effective_model_config_from_raw(raw: Optional[Any]) -> Dict[str, Any]:
    return effective_model_config(normalize_model_config(raw))


def config_api_response(normalized: Dict[str, Any]) -> Dict[str, Any]:
    """GET/PUT payload: flattened effective params plus `engines` map for the UI."""
    from backend.audio.model_config import migrate_audio_request_defaults

    normalized = migrate_audio_request_defaults(normalized)
    eff = effective_model_config(normalized)
    engines = {k: dict(v) for k, v in (normalized.get("engines") or {}).items()}
    return {**eff, "engines": engines}


def _strip_empty_values(d: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in d.items():
        if key == "runtime_env" and isinstance(value, dict):
            # An explicit empty string is a value. An empty map replaces the collection.
            cleaned: Dict[str, str] = {}
            for env_key, env_value in value.items():
                name = str(env_key)
                if env_value is None:
                    continue
                cleaned[name] = env_value if isinstance(env_value, str) else str(env_value)
            out[key] = cleaned
            continue
        if key == "runtime_env_unset" and isinstance(value, list):
            out[key] = [str(item) for item in value if str(item).strip()]
            continue
        if key == "gpu_devices" and isinstance(value, list):
            out[key] = [str(item) for item in value if str(item).strip()]
            continue
        if value is None:
            out[key] = None
            continue
        if isinstance(value, str) and value == "":
            continue
        if isinstance(value, float) and value != value:  # NaN
            continue
        if isinstance(value, dict):
            nested = _strip_empty_values(value)
            if nested:
                out[key] = nested
            continue
        if isinstance(value, list) and not value:
            continue
        out[key] = value
    return out


def merge_model_config_put(
    existing_raw: Optional[Any], body: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Merge client PUT into stored config. If body contains `engines`, merge each
    provided engine section; omitted engine keys are left unchanged. Always sets `engine`
    from body when provided.
    """
    existing = normalize_model_config(existing_raw)
    from backend.audio.model_config import migrate_audio_request_defaults

    existing = migrate_audio_request_defaults(existing)
    body = body or {}

    has_engines = isinstance(body.get("engines"), dict)
    eng = body.get("engine") or existing["engine"]
    if eng not in VALID_ENGINE_IDS:
        eng = existing["engine"]
    merged_engines = {k: dict(v) for k, v in existing["engines"].items()}
    incoming_engines = body["engines"] if has_engines else {}

    # Top-level names win; legacy names accepted from the selected incoming
    # engine section first, then other provided sections. Presence with an empty
    # value clears a model-level name.
    sources = [body]
    if has_engines:
        if isinstance(incoming_engines.get(eng), dict):
            sources.append(incoming_engines[eng])
        sources.extend(
            section
            for key, section in incoming_engines.items()
            if key != eng and isinstance(section, dict)
        )
    names = {key: existing[key] for key in MODEL_NAME_KEYS if key in existing}
    for key in MODEL_NAME_KEYS:
        source = body if key in body else next((item for item in sources[1:] if key in item), None)
        if source is None:
            continue
        value = source[key]
        if value is None or value == "" or value == [] or value == {}:
            names.pop(key, None)
        elif isinstance(value, float) and value != value:
            names.pop(key, None)
        else:
            names[key] = copy.deepcopy(value)

    if has_engines:
        for k, v in incoming_engines.items():
            if k not in VALID_ENGINE_IDS or not isinstance(v, dict):
                continue
            section = {
                name: value
                for name, value in v.items()
                if name not in MODEL_NAME_KEYS and name not in MEDIA_TASK_CONFIG_KEYS
            }
            merged_engines[k] = _strip_empty_values(section)
    else:
        reserved = frozenset({"engine", "engines", *MODEL_NAME_KEYS, *MEDIA_TASK_CONFIG_KEYS})
        incoming = _strip_empty_values({k: v for k, v in body.items() if k not in reserved})
        section = dict((existing["engines"] or {}).get(eng) or {})
        section.update(incoming)
        merged_engines[eng] = section
    media = _merge_media_task_fields(body, media_task_config_fields(existing))
    return {"engine": eng, **names, **media, "engines": merged_engines}


def _section_has_settings(section: Any) -> bool:
    """True when a stored engine section has a value a user could rely on later."""
    if not isinstance(section, dict):
        return False
    for value in section.values():
        if value is None or value == "":
            continue
        if isinstance(value, (list, dict)) and not value:
            continue
        return True
    return False


def _model_reference_label(model: Dict[str, Any]) -> str:
    return str(model.get("display_name") or model.get("name") or model.get("id") or "model")


def collect_engine_model_references(models: Any) -> Dict[str, Any]:
    """Group models by the engine they run and by unused saved engine sections.

    A model with no stored config uses the default engine. A section counts as
    unused only when it has settings and is not the model's selected engine.
    """
    selected = {engine: [] for engine in VALID_ENGINE_IDS}
    dormant = {engine: [] for engine in VALID_ENGINE_IDS}
    for model in models or []:
        if not isinstance(model, dict):
            continue
        normalized = normalize_model_config(model.get("config"))
        label = _model_reference_label(model)
        chosen = str(normalized.get("engine") or DEFAULT_ENGINE)
        if chosen in selected:
            selected[chosen].append(label)
        for engine, section in (normalized.get("engines") or {}).items():
            if engine == chosen or engine not in dormant:
                continue
            if _section_has_settings(section):
                dormant[engine].append({"name": label, "engine": chosen})
    return {"selected": selected, "dormant": dormant}


def default_engine_for_format(model_format: Optional[str]) -> str:
    """Default engine for an artifact format (R76: declared, not branched)."""
    from backend.engines.registry import ENGINE_REGISTRY

    wanted = str(model_format or "").strip().lower()
    if wanted:
        for engine_id, spec in ENGINE_REGISTRY.items():
            declared = dict(spec.model_compat).get("default_for_formats") or ()
            if wanted in {str(item).lower() for item in declared}:
                return engine_id
    return DEFAULT_ENGINE


def set_embedding_flag(
    raw: Optional[Any],
    *,
    model_format: Optional[str],
    store: Any,
) -> Dict[str, Any]:
    """Return normalized config with embeddings=True on the appropriate engine section.

    Callers must pass the data store so this module stays free of store singleton access.
    """
    n = normalize_model_config(raw)
    c = _coerce_raw(raw)
    has_explicit_engine = isinstance(c, dict) and c.get("engine") in EMBEDDINGS_ENGINE_IDS
    if has_explicit_engine:
        eng = c["engine"]
    else:
        eng = default_engine_for_format(model_format)
    n["engine"] = eng
    n.setdefault("engines", {})
    n["engines"].setdefault(eng, {})

    active = store.get_active_engine_version(eng)
    if not active or not active.get("version"):
        return n
    entry = get_version_entry(store, eng, active["version"])
    if not entry or entry.get("scan_error"):
        return n

    embeddings_key = embedding_mode_config_key_from_entry(entry)
    if embeddings_key:
        n["engines"][eng][embeddings_key] = True
        # Routes/UI use ``embedding`` in effective config; keep in sync if catalog uses another key.
        if embeddings_key != "embedding":
            n["engines"][eng]["embedding"] = True
    else:
        # No embedding param in this engine's catalog (e.g. scan pending); keep previous behavior.
        n["engines"][eng]["embedding"] = True
    return n
