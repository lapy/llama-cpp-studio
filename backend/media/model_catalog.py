"""Data-only media model catalog, independent of engine definitions.

An engine definition declares only the generic one-shot runner mechanics
(executable, readiness probes, GPU profiles). Task kinds, CLI bindings,
parameter schemas, stage/progress grammar and model presets live in the same
catalog data as the download recipes (pinned files, SHA-256 and component
links):

* ``backend/media/model_catalogs/<engine>.json`` is the bundled seed;
* ``<data>/media/model_catalogs/<engine>.json`` can add or override entries
  without a Studio release;
* a media engine install may ship ``media-models.json`` under its install,
  source or binary directory; those files are discovered on scan/activation.

Profiles are merged into the active engine's manifest at load time, so adding
a task model never requires editing the engine definition. A new engine scan
refreshes catalog discovery and re-evaluates which profiles and models are
available.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import quote

from backend.logging_config import get_logger

logger = get_logger(__name__)

CATALOG_SCHEMA_VERSION = 1
CATALOG_SUBDIR = "model_catalogs"
ENGINE_CATALOG_FILENAMES = (
    "media-models.json",
    "media-model-catalog.json",
    os.path.join("model-catalog", "media-models.json"),
)

_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40,64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_ENGINE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_HOMEPAGE_PREFIXES = ("https://", "http://")
_TASK_KIND_KEYS = frozenset(
    {
        "label",
        "description",
        "subcommand",
        "scan",
        "prompt_binding",
        "bindings",
        "parameters",
        "stages",
        "progress",
    }
)
_PRESET_PROFILE_KEYS = frozenset(
    {"label", "description", "model_path", "lora_path", "allowed_gpu_profiles", "defaults"}
)


class MediaModelCatalogError(ValueError):
    """A bundled or engine-provided media model catalog document is invalid."""


def media_model_catalog_dir() -> str:
    return str(Path(__file__).resolve().parent / CATALOG_SUBDIR)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MediaModelCatalogError(message)


def _relative_path(value: Any, where: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{where} must be a path")
    path = value.strip()
    _require(
        "\x00" not in path and "\\" not in path and not path.startswith("/"),
        f"{where} must be a relative POSIX path",
    )
    _require(
        all(part not in {"", ".", ".."} for part in path.split("/")),
        f"{where} must not contain empty, '.' or '..' path segments",
    )
    return path


def _text(value: Any, where: str, *, required: bool = True) -> str:
    if value is None and not required:
        return ""
    _require(isinstance(value, str) and bool(value.strip()), f"{where} must be a non-empty string")
    return value.strip()


def _validate_file(raw: Any, where: str) -> dict[str, Any]:
    _require(isinstance(raw, Mapping), f"{where} must be an object")
    allowed = {"repository", "revision", "path", "destination", "size", "sha256"}
    unknown = set(raw) - allowed
    _require(not unknown, f"{where} has unknown keys {sorted(unknown, key=str)}")
    repository = _text(raw.get("repository"), f"{where}.repository")
    _require(bool(_REPOSITORY_RE.match(repository)), f"{where}.repository must be 'owner/name'")
    revision = _text(raw.get("revision"), f"{where}.revision").lower()
    _require(bool(_REVISION_RE.match(revision)), f"{where}.revision must be a pinned commit SHA")
    path = _relative_path(raw.get("path"), f"{where}.path")
    destination = (
        _relative_path(raw.get("destination"), f"{where}.destination")
        if raw.get("destination") is not None
        else path
    )
    size = raw.get("size")
    _require(
        isinstance(size, int) and not isinstance(size, bool) and size > 0,
        f"{where}.size must be a positive integer",
    )
    sha256 = _text(raw.get("sha256"), f"{where}.sha256").lower()
    _require(bool(_SHA256_RE.match(sha256)), f"{where}.sha256 must be 64 hex characters")
    url = f"https://huggingface.co/{repository}/resolve/{revision}/{quote(path, safe='/')}"
    return {
        "repository": repository,
        "revision": revision,
        "path": path,
        "destination": destination,
        "size": size,
        "sha256": sha256,
        "revision_url": url,
    }


def validate_catalog_component(component_id: str, raw: Any) -> dict[str, Any]:
    where = f"media component {component_id!r}"
    _require(bool(_TOKEN_RE.match(str(component_id or ""))), f"{where}: invalid id")
    _require(isinstance(raw, Mapping), f"{where} must be an object")
    unknown = set(raw) - {"label", "description", "files"}
    _require(not unknown, f"{where} has unknown keys {sorted(unknown, key=str)}")
    raw_files = raw.get("files")
    _require(
        isinstance(raw_files, (list, tuple)) and bool(raw_files),
        f"{where}.files must be a non-empty list",
    )
    files = [
        _validate_file(item, f"{where}.files[{index}]") for index, item in enumerate(raw_files)
    ]
    destinations = [item["destination"] for item in files]
    _require(len(set(destinations)) == len(destinations), f"{where}: duplicate destinations")
    return {
        "id": component_id,
        "label": _text(raw.get("label") or component_id, f"{where}.label"),
        "description": _text(raw.get("description"), f"{where}.description", required=False),
        "files": files,
    }


def validate_catalog_model(
    entry_id: str,
    raw: Any,
    components: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    where = f"media model {entry_id!r}"
    _require(bool(_TOKEN_RE.match(str(entry_id or ""))), f"{where}: invalid id")
    _require(isinstance(raw, Mapping), f"{where} must be an object")
    allowed = {
        "label",
        "description",
        "preset",
        "task",
        "homepage",
        "components",
        "kind",
        "preset_profile",
    }
    unknown = set(raw) - allowed
    _require(not unknown, f"{where} has unknown keys {sorted(unknown, key=str)}")
    entry: dict[str, Any] = {
        "id": entry_id,
        "label": _text(raw.get("label"), f"{where}.label"),
        "description": _text(raw.get("description"), f"{where}.description", required=False),
        "preset": _text(raw.get("preset"), f"{where}.preset"),
        "task": _text(raw.get("task"), f"{where}.task"),
    }
    _require(bool(_TOKEN_RE.match(entry["task"])), f"{where}.task must be a lower-case token")
    has_kind = "kind" in raw
    has_profile = "preset_profile" in raw
    _require(
        has_kind == has_profile,
        f"{where}: kind and preset_profile must be declared together",
    )
    if has_kind:
        kind_id = _text(raw.get("kind"), f"{where}.kind")
        _require(bool(_TOKEN_RE.match(kind_id)), f"{where}.kind must be a lower-case token")
        profile = raw.get("preset_profile")
        _require(isinstance(profile, Mapping), f"{where}.preset_profile must be an object")
        unknown_profile = set(profile) - _PRESET_PROFILE_KEYS
        _require(
            not unknown_profile,
            f"{where}.preset_profile has unknown keys {sorted(unknown_profile, key=str)}",
        )
        _text(profile.get("label"), f"{where}.preset_profile.label")
        _text(profile.get("model_path"), f"{where}.preset_profile.model_path")
        if "description" in profile:
            _require(
                isinstance(profile["description"], str),
                f"{where}.preset_profile.description must be a string",
            )
        if "lora_path" in profile:
            _text(profile.get("lora_path"), f"{where}.preset_profile.lora_path")
        allowed_profiles = profile.get("allowed_gpu_profiles")
        _require(
            isinstance(allowed_profiles, (list, tuple))
            and bool(allowed_profiles)
            and all(isinstance(item, str) and item for item in allowed_profiles),
            f"{where}.preset_profile.allowed_gpu_profiles must be a non-empty string list",
        )
        if "defaults" in profile:
            _require(
                isinstance(profile["defaults"], Mapping),
                f"{where}.preset_profile.defaults must be an object",
            )
        entry["kind"] = kind_id
        entry["preset_profile"] = copy.deepcopy(dict(profile))
    homepage = raw.get("homepage")
    if homepage is not None:
        homepage_text = _text(homepage, f"{where}.homepage")
        _require(
            homepage_text.startswith(_HOMEPAGE_PREFIXES),
            f"{where}.homepage must be an HTTP(S) URL",
        )
        entry["homepage"] = homepage_text
    raw_components = raw.get("components")
    _require(
        isinstance(raw_components, (list, tuple)) and bool(raw_components),
        f"{where}.components must be a non-empty list",
    )
    component_ids: list[str] = []
    files: list[dict[str, Any]] = []
    component_files: dict[str, list[dict[str, Any]]] = {}
    seen_destinations: set[str] = set()
    for index, raw_component in enumerate(raw_components):
        component_id = _text(raw_component, f"{where}.components[{index}]")
        _require(
            component_id in components,
            f"{where}.components[{index}] references unknown component {component_id!r}",
        )
        _require(
            component_id not in component_ids,
            f"{where}.components contains duplicate component {component_id!r}",
        )
        component_ids.append(component_id)
        component = components[component_id]
        for file in component["files"]:
            _require(
                file["destination"] not in seen_destinations,
                f"{where}: destination {file['destination']!r} is provided by two components",
            )
            seen_destinations.add(file["destination"])
            files.append(dict(file))
        component_files[component_id] = [dict(file) for file in component["files"]]
    entry["components"] = component_ids
    entry["component_files"] = component_files
    entry["files"] = files
    entry["size_bytes"] = sum(int(file["size"]) for file in files)
    return entry


def _read_catalog_document(path: str, *, source: str) -> dict[str, Any]:
    import json

    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, ValueError) as exc:
        raise MediaModelCatalogError(f"{source}: cannot read {path}: {exc}") from exc
    _require(isinstance(document, Mapping), f"{source}: catalog root must be an object")
    _require(
        document.get("schema_version") == CATALOG_SCHEMA_VERSION,
        f"{source}: unsupported catalog schema_version {document.get('schema_version')!r}",
    )
    raw_components = document.get("components", {})
    _require(isinstance(raw_components, Mapping), f"{source}: components must be an object")
    components: dict[str, dict[str, Any]] = {}
    for component_id, raw_component in raw_components.items():
        components[str(component_id)] = validate_catalog_component(str(component_id), raw_component)
    raw_models = document.get("models")
    _require(isinstance(raw_models, Mapping), f"{source}: models must be an object")
    raw_task_kinds = document.get("task_kinds", {})
    _require(isinstance(raw_task_kinds, Mapping), f"{source}: task_kinds must be an object")
    task_kinds: dict[str, dict[str, Any]] = {}
    for kind_id, raw_kind in raw_task_kinds.items():
        kind_key = str(kind_id)
        _require(bool(_TOKEN_RE.match(kind_key)), f"{source}: invalid task kind id {kind_id!r}")
        _require(
            isinstance(raw_kind, Mapping),
            f"{source}: task_kinds.{kind_key} must be an object",
        )
        unknown_kind = set(raw_kind) - _TASK_KIND_KEYS
        _require(
            not unknown_kind,
            f"{source}: task_kinds.{kind_key} has unknown keys {sorted(unknown_kind, key=str)}",
        )
        task_kinds[kind_key] = copy.deepcopy(dict(raw_kind))
    entries: dict[str, dict[str, Any]] = {}
    for entry_id, raw in raw_models.items():
        entries[str(entry_id)] = validate_catalog_model(str(entry_id), raw, components)
    return {"task_kinds": task_kinds, "models": entries}


def _safe_engine_key(engine_id: str) -> str:
    value = str(engine_id or "")
    _require(bool(_ENGINE_ID_RE.match(value)), f"invalid engine id {engine_id!r} for media catalog")
    return value


def _active_version_row(engine_id: str) -> dict[str, Any]:
    try:
        from backend.data_store import get_store

        row = get_store().get_active_engine_version(engine_id)
    except Exception:  # noqa: BLE001 - catalog discovery must never break Search
        return {}
    return dict(row) if isinstance(row, Mapping) else {}


def _engine_catalog_dirs(engine_id: str) -> list[str]:
    row = _active_version_row(engine_id)
    candidates: list[str] = []
    for key in (
        "install_dir",
        "install_path",
        "source_path",
        "checkout_path",
        "worktree",
        "engine_root",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())
    binary = row.get("server_binary_path")
    if isinstance(binary, str) and binary.strip():
        candidates.append(os.path.dirname(binary.strip()))
    seen: list[str] = []
    for item in candidates:
        if item and item not in seen:
            seen.append(item)
    return seen


def engine_catalog_paths(engine_id: str) -> list[str]:
    """Installed-engine manifests that Studio discovers automatically on scan."""
    paths: list[str] = []
    for directory in _engine_catalog_dirs(engine_id):
        for filename in ENGINE_CATALOG_FILENAMES:
            candidate = os.path.join(directory, filename)
            if os.path.isfile(candidate) and candidate not in paths:
                paths.append(candidate)
    return paths


def catalog_source_paths(engine_id: str) -> list[tuple[str, str]]:
    """Ordered catalog sources: bundled seed, user data, then engine installs."""
    key = _safe_engine_key(engine_id)
    sources: list[tuple[str, str]] = []
    bundled = os.path.join(media_model_catalog_dir(), f"{key}.json")
    if os.path.isfile(bundled):
        sources.append(("bundled", bundled))
    try:
        from backend.paths import studio_data_dir

        user = os.path.join(studio_data_dir(), "media", CATALOG_SUBDIR, f"{key}.json")
    except Exception:  # noqa: BLE001
        user = ""
    if user and os.path.isfile(user):
        sources.append(("user", user))
    for path in engine_catalog_paths(key):
        sources.append(("engine", path))
    return sources


def _enrich_entry(
    engine_id: str, entry: Mapping[str, Any], source: str
) -> Optional[dict[str, Any]]:
    from backend.media.manifest import ManifestError, default_manifest_registry

    try:
        selection = default_manifest_registry().preset(str(entry.get("preset") or ""))
    except ManifestError:
        logger.info(
            "Media model catalog %s entry %s skipped: preset %r is not declared",
            source,
            entry.get("id"),
            entry.get("preset"),
        )
        return None
    entry_kind = str(entry.get("kind") or selection.kind_id)
    if entry_kind != selection.kind_id:
        logger.info(
            "Media model catalog %s entry %s skipped: kind %r does not match preset kind %r",
            source,
            entry.get("id"),
            entry_kind,
            selection.kind_id,
        )
        return None
    if selection.engine.engine_id != engine_id:
        logger.info(
            "Media model catalog %s entry %s skipped: preset belongs to %s",
            source,
            entry.get("id"),
            selection.engine.engine_id,
        )
        return None
    enriched = copy.deepcopy(dict(entry))
    enriched.update(
        {
            "engine_id": engine_id,
            "engine_label": selection.engine.engine_label,
            "kind": selection.kind_id,
            "kind_label": str(selection.kind.get("label") or selection.kind_id),
            "model_path": selection.model_path,
            "preset_id": selection.preset_id,
            "source": source,
        }
    )
    return enriched


def load_media_model_catalog(engine_id: str) -> list[dict[str, Any]]:
    """Return supported media model recipes for one engine.

    Sources are merged by entry id (later sources override).  A recipe whose
    preset the currently scanned engine does not declare is dropped.  This is
    the inference step: model metadata is data, while support is derived from
    the live engine manifest and scan.
    """
    key = _safe_engine_key(engine_id)
    merged: dict[str, tuple[dict[str, Any], str]] = {}
    errors: list[str] = []
    for source, path in catalog_source_paths(key):
        try:
            document = _read_catalog_document(path, source=f"{source}:{os.path.basename(path)}")
        except MediaModelCatalogError as exc:
            errors.append(str(exc))
            logger.warning("Media model catalog ignored: %s", exc)
            continue
        for entry_id, entry in document["models"].items():
            merged[entry_id] = (entry, source)
    enriched: list[dict[str, Any]] = []
    for _entry_id, (entry, source) in merged.items():
        item = _enrich_entry(key, entry, source)
        if item is not None:
            enriched.append(item)
    enriched.sort(key=lambda item: (item["kind"], item["label"].lower(), item["id"]))
    return enriched


def load_media_task_kinds(engine_id: str) -> dict[str, dict[str, Any]]:
    """Return catalog-defined task kinds with model presets merged in.

    This is the profile half of the catalog. It deliberately does not consult
    the manifest registry: the manifest loader calls it to build the engine's
    effective ``one_shot_jobs.kinds`` before Search/Media project the result.
    Later catalog sources override task kinds and model profiles by id; a
    later model override that omits ``preset_profile`` keeps the prior profile.
    """
    key = _safe_engine_key(engine_id)
    task_kinds: dict[str, dict[str, Any]] = {}
    profiles: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for source, path in catalog_source_paths(key):
        try:
            document = _read_catalog_document(path, source=f"{source}:{os.path.basename(path)}")
        except MediaModelCatalogError as exc:
            logger.warning("Media model catalog profiles ignored: %s", exc)
            continue
        for kind_id, kind in document["task_kinds"].items():
            task_kinds[kind_id] = copy.deepcopy(kind)
        for entry_id, entry in document["models"].items():
            profile = entry.get("preset_profile")
            if isinstance(profile, Mapping) and entry.get("kind") and entry.get("preset"):
                profiles[entry_id] = (
                    str(entry["kind"]),
                    str(entry["preset"]),
                    copy.deepcopy(dict(profile)),
                )
    kinds: dict[str, dict[str, Any]] = {}
    for kind_id, kind in task_kinds.items():
        kinds[kind_id] = {**copy.deepcopy(kind), "presets": {}}
    for entry_id, (kind_id, preset_id, profile) in profiles.items():
        kind = kinds.get(kind_id)
        if kind is None:
            logger.warning(
                "Media model catalog profile %s skipped: unknown task kind %r",
                entry_id,
                kind_id,
            )
            continue
        kind["presets"][preset_id] = profile
    return {kind_id: kind for kind_id, kind in kinds.items() if kind["presets"]}


def get_media_model_entry(engine_id: str, entry_id: str) -> Optional[dict[str, Any]]:
    for entry in load_media_model_catalog(engine_id):
        if entry["id"] == entry_id:
            return entry
    return None


def find_media_model_entry(entry_key: str) -> Optional[dict[str, Any]]:
    """Resolve a catalog provider item id (``<engine>--<entry>``)."""
    raw = str(entry_key or "").strip()
    if "--" not in raw:
        return None
    engine_id, entry_id = raw.split("--", 1)
    return get_media_model_entry(engine_id, entry_id)


def catalog_file_paths(entry: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], str]]:
    root = str(entry.get("model_path") or "")
    return [(file, os.path.join(root, str(file["destination"]))) for file in entry["files"]]


def media_model_file_status(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Cheap presence check: size match follows symlinks; installation hashes."""
    files = list(entry.get("files") or [])
    present = 0
    present_bytes = 0
    missing: list[str] = []
    for file, target in catalog_file_paths(entry):
        size = int(file.get("size") or 0)
        try:
            matches = os.path.isfile(target) and os.path.getsize(target) == size
        except OSError:
            matches = False
        if matches:
            present += 1
            present_bytes += size
        else:
            missing.append(str(file["destination"]))
    return {
        "installed": bool(files) and present == len(files),
        "files_total": len(files),
        "files_present": present,
        "missing_files": len(files) - present,
        "missing_destinations": missing,
        "size_bytes": sum(int(item.get("size") or 0) for item in files),
        "present_bytes": present_bytes,
    }


def invalidate_media_model_catalog_cache() -> None:
    """Drop Search's catalog payload cache after an engine scan/activation."""
    try:
        from backend.media.manifest import refresh_manifest_registry

        refresh_manifest_registry()
    except Exception:  # noqa: BLE001 - catalog refresh is best-effort
        logger.debug("Media manifest registry refresh failed", exc_info=True)
    try:
        from backend.media import service as media_service

        existing_service = getattr(media_service, "_SERVICE", None)
        capabilities = getattr(existing_service, "capabilities", None)
        if capabilities is not None:
            capabilities.invalidate()
    except Exception:  # noqa: BLE001 - capability cache clear is best-effort
        logger.debug("Media capability cache invalidation failed", exc_info=True)
    try:
        from backend.model_catalog.service import ModelCatalogService

        ModelCatalogService._cache.clear()
    except Exception:  # noqa: BLE001 - best-effort cache invalidation
        pass


__all__ = [
    "CATALOG_SCHEMA_VERSION",
    "MediaModelCatalogError",
    "catalog_file_paths",
    "catalog_source_paths",
    "engine_catalog_paths",
    "find_media_model_entry",
    "get_media_model_entry",
    "invalidate_media_model_catalog_cache",
    "load_media_model_catalog",
    "load_media_task_kinds",
    "media_model_file_status",
    "validate_catalog_component",
    "validate_catalog_model",
]
