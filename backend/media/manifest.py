"""Projection of generic one_shot_jobs mechanics + catalog profiles into media surfaces.

This module never names an engine. It reads validated engine definitions, finds
the optional generic ``one_shot_jobs`` section, merges task kinds/presets from
the data-only media model catalog, and turns the result into presets, GPU
profiles, parameter schemas and output contracts for the generic runner and UI.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from backend.logging_config import get_logger
from backend.media.ffprobe import MediaProbeError

logger = get_logger(__name__)

_MIME_BY_SUFFIX = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_KIND_BY_SUFFIX = {
    ".mp4": "video",
    ".webm": "video",
    ".mov": "video",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
}
_PARAM_TYPE_ALIASES = {
    "integer": "integer",
    "int": "integer",
    "number": "number",
    "float": "number",
    "boolean": "boolean",
    "bool": "boolean",
    "string": "string",
    "str": "string",
    "enum": "enum",
}


class ManifestError(ValueError):
    """A requested preset, kind, profile or parameter is not declared."""


class PresetNotFoundError(ManifestError):
    pass


class GpuProfileNotFoundError(ManifestError):
    pass


MEDIA_DATA_DIR_TOKEN = "{data_dir}"


def resolve_media_manifest_path(value: Any) -> str:
    """Resolve a preset path; ``{data_dir}`` binds the deployment's writable data root."""
    raw = str(value or "")
    if raw == MEDIA_DATA_DIR_TOKEN or raw.startswith(MEDIA_DATA_DIR_TOKEN + "/"):
        from backend.paths import studio_data_dir

        suffix = raw[len(MEDIA_DATA_DIR_TOKEN) :].lstrip("/")
        root = os.path.normpath(studio_data_dir())
        return os.path.normpath(os.path.join(root, suffix)) if suffix else root
    return raw


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (list, tuple)):
        out: dict[str, Any] = {}
        for item in value:
            if isinstance(item, Mapping) and len(item) == 1:
                key, body = next(iter(item.items()))
                out[str(key)] = body
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                out[str(item[0])] = item[1]
        return out
    return {}


def _humanize(key: str) -> str:
    return " ".join(part.capitalize() for part in str(key).replace("_", " ").split())


def _normalize_param_type(value: Any) -> str:
    return _PARAM_TYPE_ALIASES.get(str(value or "").strip().lower(), "string")


@dataclass(frozen=True)
class MediaEngineManifest:
    """One engine's declared one-shot job surface."""

    engine_id: str
    engine_label: str
    config: Mapping[str, Any]
    definition: Any = None

    @property
    def timeout_seconds(self) -> int:
        try:
            value = int(self.config.get("timeout_seconds") or 3600)
        except (TypeError, ValueError):
            value = 3600
        return max(1, value)

    @property
    def executable(self) -> Mapping[str, Any]:
        value = self.config.get("executable")
        return value if isinstance(value, Mapping) else {}

    @property
    def readiness(self) -> Mapping[str, Any]:
        value = self.config.get("readiness")
        return value if isinstance(value, Mapping) else {}

    @property
    def gpu_profiles(self) -> Mapping[str, Any]:
        value = self.config.get("gpu_profiles")
        return value if isinstance(value, Mapping) else {}

    @property
    def kinds(self) -> Mapping[str, Any]:
        value = self.config.get("kinds")
        return value if isinstance(value, Mapping) else {}

    def kind(self, kind_id: str) -> Mapping[str, Any]:
        value = self.kinds.get(kind_id)
        if not isinstance(value, Mapping):
            raise ManifestError(f"{self.engine_id}: no one-shot kind {kind_id!r}")
        return value

    def kind_ids(self) -> tuple[str, ...]:
        return tuple(str(key) for key in self.kinds)

    def preset_ids(self) -> tuple[str, ...]:
        ids: list[str] = []
        for kind_id in self.kind_ids():
            presets = self.kind(kind_id).get("presets")
            if isinstance(presets, Mapping):
                ids.extend(str(key) for key in presets)
        return tuple(ids)

    def gpu_profile(self, profile_id: str) -> dict[str, Any]:
        raw = self.gpu_profiles.get(profile_id)
        if not isinstance(raw, Mapping):
            raise GpuProfileNotFoundError(f"{self.engine_id}: no GPU profile {profile_id!r}")
        return {"id": profile_id, **dict(raw)}


@dataclass(frozen=True)
class PresetSelection:
    preset_id: str
    engine: MediaEngineManifest
    kind_id: str
    kind: Mapping[str, Any]
    preset: Mapping[str, Any]

    @property
    def label(self) -> str:
        return str(self.preset.get("label") or self.preset_id)

    @property
    def description(self) -> str:
        return str(self.preset.get("description") or self.kind.get("description") or "")

    @property
    def model_path(self) -> str:
        return resolve_media_manifest_path(self.preset.get("model_path"))

    @property
    def lora_path(self) -> str:
        return resolve_media_manifest_path(self.preset.get("lora_path"))

    @property
    def allowed_gpu_profiles(self) -> tuple[str, ...]:
        raw = self.preset.get("allowed_gpu_profiles")
        if isinstance(raw, (list, tuple)):
            return tuple(str(item) for item in raw)
        return tuple(str(key) for key in self.engine.gpu_profiles)

    def parameters(self) -> dict[str, Mapping[str, Any]]:
        raw = self.kind.get("parameters")
        return raw if isinstance(raw, Mapping) else {}

    def defaults(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {}
        for key, spec in self.parameters().items():
            if isinstance(spec, Mapping) and "default" in spec:
                defaults[str(key)] = spec["default"]
        raw_defaults = self.preset.get("defaults")
        if isinstance(raw_defaults, Mapping):
            defaults.update({str(key): value for key, value in raw_defaults.items()})
        return defaults

    def prompt_binding(self) -> dict[str, Any]:
        raw = self.kind.get("prompt_binding") or self.kind.get("prompt")
        return dict(raw) if isinstance(raw, Mapping) else {}

    def bindings(self) -> Mapping[str, Any]:
        raw = self.kind.get("bindings")
        return raw if isinstance(raw, Mapping) else {}

    def binding(self, name: str) -> dict[str, Any]:
        raw = self.bindings().get(name)
        return dict(raw) if isinstance(raw, Mapping) else {}

    def reference_binding(self) -> dict[str, Any]:
        return self.binding("references")

    @property
    def max_reference_images(self) -> int:
        value = self.reference_binding().get("max", 0)
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return 0

    def output_binding(self) -> dict[str, Any]:
        return self.binding("output")

    def stages(self) -> list[dict[str, str]]:
        raw = self.kind.get("stages")
        rows: list[dict[str, str]] = []
        if isinstance(raw, Mapping):
            rows = [{"id": str(key), "label": str(value)} for key, value in raw.items()]
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                if isinstance(item, Mapping) and item.get("id"):
                    rows.append(
                        {"id": str(item["id"]), "label": str(item.get("label") or item["id"])}
                    )
        seen = {row["id"] for row in rows}
        for fallback in ("postprocessing",):
            if fallback not in seen:
                rows.append({"id": fallback, "label": "Verifying output"})
        return rows

    def output_descriptor(self) -> dict[str, Any]:
        raw = self.output_binding()
        artifact = str(raw.get("artifact") or "output.bin")
        suffix = os.path.splitext(artifact)[1].lower()
        mime_type = str(raw.get("mime_type") or _MIME_BY_SUFFIX.get(suffix) or "")
        media_kind = str(raw.get("media_kind") or _KIND_BY_SUFFIX.get(suffix) or self.kind_id)
        return {
            "mode": str(raw.get("mode") or "file"),
            "artifact": artifact,
            "mime_type": mime_type or "application/octet-stream",
            "media_kind": media_kind,
            "pattern": str(raw.get("pattern") or ""),
        }


@dataclass(frozen=True)
class JobManifestRegistry:
    """All engines that declare a one-shot job surface."""

    engines: tuple[MediaEngineManifest, ...]

    def engine(self, engine_id: str) -> Optional[MediaEngineManifest]:
        return next((item for item in self.engines if item.engine_id == engine_id), None)

    def all_presets(self) -> list[PresetSelection]:
        rows: list[PresetSelection] = []
        for engine in self.engines:
            for kind_id in engine.kind_ids():
                kind = engine.kind(kind_id)
                presets = kind.get("presets")
                if not isinstance(presets, Mapping):
                    continue
                for preset_id, preset in presets.items():
                    if isinstance(preset, Mapping):
                        rows.append(
                            PresetSelection(
                                preset_id=str(preset_id),
                                engine=engine,
                                kind_id=kind_id,
                                kind=kind,
                                preset=preset,
                            )
                        )
        return rows

    def preset(self, preset_id: str) -> PresetSelection:
        matches = [row for row in self.all_presets() if row.preset_id == preset_id]
        if not matches:
            raise PresetNotFoundError(f"unknown media preset {preset_id!r}")
        if len(matches) > 1:
            engines = ", ".join(row.engine.engine_id for row in matches)
            raise ManifestError(
                f"media preset {preset_id!r} is declared by several engines: {engines}"
            )
        return matches[0]

    def gpu_profiles(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for engine in self.engines:
            for profile_id in engine.gpu_profiles:
                spec = engine.gpu_profile(profile_id)
                rows.append(
                    {
                        "id": profile_id,
                        "label": str(spec.get("label") or profile_id),
                        "engine_id": engine.engine_id,
                        "devices": [int(item) for item in spec.get("devices") or ()],
                        "flags": [str(item) for item in spec.get("flags") or ()],
                        "safety_floor_mib": int(spec.get("safety_floor_mib") or 1024),
                    }
                )
        return rows

    def gpu_profile(self, engine_id: str, profile_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        engine = self.engine(engine_id)
        if engine is None:
            raise GpuProfileNotFoundError(f"unknown media engine {engine_id!r}")
        spec = engine.gpu_profile(profile_id)
        return spec, {
            "id": profile_id,
            "label": str(spec.get("label") or profile_id),
            "devices": [int(item) for item in spec.get("devices") or ()],
            "flags": [str(item) for item in spec.get("flags") or ()],
            "safety_floor_mib": int(spec.get("safety_floor_mib") or 1024),
        }


_REGISTRY: Optional[JobManifestRegistry] = None


def _merge_catalog_task_profiles(engine_id: str, config: dict[str, Any]) -> dict[str, Any]:
    """Merge catalog task kinds/presets into the engine's generic runner config."""
    from backend.media.model_catalog import load_media_task_kinds

    try:
        catalog_kinds = load_media_task_kinds(engine_id)
    except Exception as exc:  # noqa: BLE001 - one bad catalog must not break startup
        logger.warning("Media task profiles for %s could not be loaded: %s", engine_id, exc)
        return config
    if not catalog_kinds:
        return config
    merged = copy.deepcopy(config)
    base_kinds = dict(merged.get("kinds") or {})
    for kind_id, catalog_kind in catalog_kinds.items():
        existing = base_kinds.get(kind_id)
        if isinstance(existing, Mapping):
            combined = copy.deepcopy(dict(existing))
            combined.update({key: value for key, value in catalog_kind.items() if key != "presets"})
            combined["presets"] = {
                **copy.deepcopy(dict(existing.get("presets") or {})),
                **copy.deepcopy(dict(catalog_kind.get("presets") or {})),
            }
            base_kinds[kind_id] = combined
        else:
            base_kinds[kind_id] = copy.deepcopy(catalog_kind)
    merged["kinds"] = base_kinds
    try:
        from backend.engines.definitions.schema_jobs import validate_one_shot_jobs

        return dict(validate_one_shot_jobs(merged, f"{engine_id}.yaml"))
    except Exception as exc:  # noqa: BLE001 - invalid catalog profiles are skipped, not fatal
        logger.warning("Media task profiles for %s ignored: %s", engine_id, exc)
        return config


def load_manifest_registry(definitions: Any = None) -> JobManifestRegistry:
    """Build the job-manifest view from validated definitions, or the shipped set."""
    if definitions is None:
        from backend.engines.definitions.loader import load_default_engine_definitions

        definitions = load_default_engine_definitions()
    iterable: Iterable[Any]
    if hasattr(definitions, "all"):
        iterable = definitions.all()
    elif isinstance(definitions, Mapping):
        iterable = definitions.values()
    else:
        iterable = definitions
    engines: list[MediaEngineManifest] = []
    for definition in iterable:
        raw = getattr(definition, "one_shot_jobs", None)
        config = _as_mapping(raw)
        if not config:
            continue
        engine_id = str(getattr(definition, "id", "") or config.get("engine_id") or "")
        if not engine_id:
            continue
        config = _merge_catalog_task_profiles(engine_id, config)
        if not config.get("kinds"):
            logger.info("Media task runner %s has no task profiles; skipping", engine_id)
            continue
        engines.append(
            MediaEngineManifest(
                engine_id=engine_id,
                engine_label=str(getattr(definition, "label", "") or engine_id),
                config=config,
                definition=definition,
            )
        )
    return JobManifestRegistry(engines=tuple(engines))


def default_manifest_registry() -> JobManifestRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = load_manifest_registry()
    return _REGISTRY


def reset_manifest_registry() -> None:
    global _REGISTRY
    _REGISTRY = None


def refresh_manifest_registry() -> JobManifestRegistry:
    """Reload definitions + catalog profiles in place so existing registry holders see them."""
    global _REGISTRY
    fresh = load_manifest_registry()
    if _REGISTRY is None:
        _REGISTRY = fresh
    else:
        object.__setattr__(_REGISTRY, "engines", fresh.engines)
    return _REGISTRY


def parameter_descriptors(selection: PresetSelection) -> list[dict[str, Any]]:
    """UI/validation descriptors in manifest declaration order with defaults resolved."""
    defaults = selection.defaults()
    rows: list[dict[str, Any]] = []
    for key, raw in selection.parameters().items():
        if not isinstance(raw, Mapping):
            continue
        param_type = _normalize_param_type(raw.get("type"))
        choices: list[Any] = []
        if param_type == "enum":
            choices = [item for item in raw.get("choices") or ()]
        rows.append(
            {
                "key": str(key),
                "label": str(raw.get("label") or _humanize(str(key))),
                "type": param_type,
                "default": defaults.get(str(key), raw.get("default")),
                "choices": choices,
                "min": raw.get("min"),
                "max": raw.get("max"),
                "step": raw.get("step"),
                "description": str(raw.get("description") or ""),
                "placeholder": str(raw.get("placeholder") or ""),
            }
        )
    return rows


def preset_descriptor(selection: PresetSelection) -> dict[str, Any]:
    """The API-facing, engine-neutral preset document."""
    prompt = selection.prompt_binding()
    output = selection.output_descriptor()
    return {
        "id": selection.preset_id,
        "label": selection.label,
        "description": selection.description,
        "kind": selection.kind_id,
        "kind_label": str(selection.kind.get("label") or _humanize(selection.kind_id)),
        "engine_id": selection.engine.engine_id,
        "engine_label": selection.engine.engine_label,
        "model_path": selection.model_path,
        "subcommand": [str(item) for item in selection.kind.get("subcommand") or ()],
        "defaults": selection.defaults(),
        "params": parameter_descriptors(selection),
        "allowed_gpu_profiles": list(selection.allowed_gpu_profiles),
        "max_reference_images": selection.max_reference_images,
        "prompt": {
            "label": str(prompt.get("label") or "Prompt"),
            "required": True,
            "max_length": int(prompt.get("max_length") or 4000),
            "placeholder": str(prompt.get("placeholder") or ""),
        },
        "output": output,
        "stages": selection.stages(),
    }


def normalize_params_for_storage(
    selection: PresetSelection,
    raw_params: Mapping[str, Any],
    *,
    prompt: str,
    ref_asset_ids: Iterable[str],
) -> dict[str, Any]:
    """Merge defaults with supplied values and keep only declared parameters.

    Bounds and type validation are the caller's responsibility (the dynamic
    Pydantic validation in ``command.validate_job_params``); this helper only
    canonicalizes the persisted shape.
    """
    defaults = selection.defaults()
    resolved: dict[str, Any] = {}
    for key, spec in selection.parameters().items():
        name = str(key)
        if name in raw_params:
            resolved[name] = raw_params[name]
        elif name in defaults:
            resolved[name] = defaults[name]
        elif isinstance(spec, Mapping) and "default" in spec:
            resolved[name] = spec["default"]
    return {
        "prompt": prompt,
        "ref_asset_ids": [str(item) for item in ref_asset_ids],
        **resolved,
    }


def validate_media_pathsetting(value: Any, field: str) -> str:
    """Preset paths are server-owned trusted strings; reject obvious traversal."""
    text = str(value or "")
    if not text or "\x00" in text:
        raise ManifestError(f"{field} is empty or invalid")
    # Manifests are authored for the Linux deployment and may carry POSIX
    # absolute paths even when this process runs on a Windows development host.
    windows_absolute = len(text) >= 3 and text[1] == ":" and text[2] in {"/", "\\"}
    if not (text.startswith("/") or os.path.isabs(text) or windows_absolute):
        raise ManifestError(f"{field} must be an absolute manifest path")
    return text


def output_mime_type(path: str) -> str:
    return _MIME_BY_SUFFIX.get(os.path.splitext(path)[1].lower(), "application/octet-stream")


__all__ = [
    "GpuProfileNotFoundError",
    "JobManifestRegistry",
    "ManifestError",
    "MediaEngineManifest",
    "MediaProbeError",
    "PresetNotFoundError",
    "PresetSelection",
    "default_manifest_registry",
    "load_manifest_registry",
    "normalize_params_for_storage",
    "parameter_descriptors",
    "preset_descriptor",
    "refresh_manifest_registry",
    "reset_manifest_registry",
    "resolve_media_manifest_path",
]
