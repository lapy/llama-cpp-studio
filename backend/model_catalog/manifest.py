"""Definition-declared, bundled pipe-delimited model catalogs.

An engine definition may add a named catalog provider under
``catalog.manifests``.  The provider reads a versioned catalog shipped beside
the definition (for example NInfer-All's upstream ``model-catalog.txt``) and
turns its model/adapter rows into normalized catalog items.  Required companion
artifacts (n-gram tables, base models, loop adapters and the recommended launch
config) travel with the install variant so the catalog remains a complete
recipe rather than a filename list.

This module is deliberately independent of any engine id: the definition owns
the path, format and label, and the provider id is the one the definition
declares.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from backend.model_catalog.base import item_matches_filters, normalized_item, unique_strings


@dataclass(frozen=True)
class ManifestCatalogConfig:
    engine_id: str
    provider_id: str
    format: str
    manifest_path: str
    configs_dir: str
    label: str
    source_repo: str = ""
    source_revision: str = ""
    homepage: str = ""


def find_manifest_provider(provider_id: str) -> Optional[ManifestCatalogConfig]:
    """Resolve a catalog provider declared by any loaded engine definition."""
    pid = str(provider_id or "").strip()
    if not pid:
        return None
    from backend.engines.definitions.loader import load_default_engine_definitions

    registry = load_default_engine_definitions()
    for engine_id, definition in sorted(registry.definitions.items()):
        catalog = dict(definition.catalog or ())
        providers = [str(item) for item in (catalog.get("providers") or ())]
        manifests = catalog.get("manifests") or {}
        if pid not in providers or not isinstance(manifests, Mapping):
            continue
        raw = manifests.get(pid)
        if not isinstance(raw, Mapping):
            continue
        base = os.path.dirname(os.path.abspath(definition.source_path))
        manifest_rel = str(raw.get("path") or "")
        if not manifest_rel:
            raise RuntimeError(f"{engine_id}: catalog manifest {pid!r} has no path")
        manifest_path = os.path.realpath(os.path.join(base, manifest_rel))
        base_real = os.path.realpath(base)
        try:
            inside = os.path.commonpath([base_real, manifest_path]) == base_real
        except ValueError:
            inside = False
        if not inside:
            raise RuntimeError(
                f"{engine_id}: catalog manifest path {manifest_rel!r} escapes the definitions directory"
            )
        configs_dir = ""
        configs_rel = str(raw.get("configs") or "")
        if configs_rel:
            configs_dir = os.path.realpath(os.path.join(base, configs_rel))
            try:
                inside_configs = os.path.commonpath([base_real, configs_dir]) == base_real
            except ValueError:
                inside_configs = False
            if not inside_configs:
                raise RuntimeError(
                    f"{engine_id}: catalog configs path {configs_rel!r} escapes the definitions directory"
                )
        return ManifestCatalogConfig(
            engine_id=str(engine_id),
            provider_id=pid,
            format=str(raw.get("format") or "").strip().lower(),
            manifest_path=manifest_path,
            configs_dir=configs_dir,
            label=str(raw.get("label") or pid),
            source_repo=str(raw.get("source_repo") or "").strip(),
            source_revision=str(raw.get("source_revision") or "").strip(),
            homepage=str(raw.get("homepage") or "").strip(),
        )
    return None


def manifest_provider_ids() -> Tuple[str, ...]:
    """Every manifest catalog provider declared by the loaded definitions."""
    from backend.engines.definitions.loader import load_default_engine_definitions

    ids: List[str] = []
    for definition in load_default_engine_definitions().definitions.values():
        catalog = dict(definition.catalog or ())
        manifests = catalog.get("manifests") or {}
        providers = set(str(item) for item in (catalog.get("providers") or ()))
        for provider_id in manifests or {}:
            if provider_id in providers and provider_id not in ids:
                ids.append(str(provider_id))
    return tuple(sorted(ids))


def manifest_model_id(provider_id: str, item_id: str) -> str:
    """Stable managed model id for a manifest catalog item."""
    raw = f"{provider_id}--{item_id}"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._")
    return (safe or "catalog-model")[:160]


def _parse_entry(row: str, line_number: int, path: str) -> Optional[Dict[str, Any]]:
    fields = row.split("|")
    if len(fields) != 10:
        raise ValueError(
            f"{path}:{line_number}: expected 10 pipe-delimited fields, got {len(fields)}"
        )
    key, kind, repository, revision, filename, size, sha256, needs, config, title = fields
    key = key.strip()
    if not key:
        raise ValueError(f"{path}:{line_number}: catalog row has no key")
    try:
        bytes_value = int(size)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: invalid byte size {size!r}") from exc
    digest = sha256.strip().lower()
    if digest != "-" and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError(f"{path}:{line_number}: invalid sha256 {sha256!r}")
    need_list = [] if needs.strip() in {"", "-"} else [part for part in needs.split(",") if part]
    return {
        "key": key,
        "kind": kind.strip(),
        "repository": repository.strip(),
        "revision": revision.strip(),
        "filename": filename.strip(),
        "bytes": bytes_value,
        "sha256": digest,
        "needs": need_list,
        "config": config.strip(),
        "title": title.strip(),
    }


def load_manifest_entries(path: str) -> Dict[str, Dict[str, Any]]:
    """Read and validate a pipe-delimited manifest catalog into keyed entries."""
    entries: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            row = raw.strip()
            if not row or row.startswith("#"):
                continue
            entry = _parse_entry(row, line_number, path)
            assert entry is not None
            key = entry["key"]
            if key in entries:
                raise ValueError(f"{path}:{line_number}: duplicate catalog key {key!r}")
            entries[key] = entry
    if not entries:
        raise ValueError(f"{path}: catalog has no entries")
    return entries


def _remote_file(entry: Mapping[str, Any], role: str) -> Dict[str, Any]:
    repository = str(entry.get("repository") or "")
    revision = str(entry.get("revision") or "")
    filename = str(entry.get("filename") or "")
    return {
        "role": role,
        "filename": filename,
        "repository": repository,
        "revision": revision,
        "revision_url": f"https://huggingface.co/{repository}/resolve/{revision}/{filename}",
        "size": int(entry.get("bytes") or 0),
        "sha256": str(entry.get("sha256") or ""),
    }


def _bundle(
    entries: Mapping[str, Mapping[str, Any]],
    root_key: str,
    config: ManifestCatalogConfig,
) -> Optional[Dict[str, Any]]:
    """Return the variant recipe for a model/adapter row, or None when not servable."""
    root = entries.get(root_key)
    if not root or str(root.get("kind")) not in {"model", "adapter"}:
        return None
    visited: set = set()
    files: List[Dict[str, Any]] = []
    dependencies: List[str] = []

    def add_artifact(entry: Mapping[str, Any], role: str) -> None:
        files.append(_remote_file(entry, role))
        visited.add(str(entry.get("key")))

    def add_table_needs(entry: Mapping[str, Any]) -> None:
        for need_key in entry.get("needs") or []:
            need = entries.get(str(need_key))
            if not need:
                raise ValueError(
                    f"catalog entry {entry.get('key')!r} needs unknown key {need_key!r}"
                )
            if str(need_key) in visited:
                continue
            kind = str(need.get("kind"))
            if kind == "model":
                # An adapter's needs list names its base model; that artifact
                # was already selected as the served model above.
                continue
            if kind == "table":
                add_artifact(need, "ngram_table")
                dependencies.append(str(need_key))
            elif kind == "drafter":
                add_artifact(need, "draft_model")
                dependencies.append(str(need_key))
            elif kind == "adapter":
                add_artifact(need, "loop_adapter")
                dependencies.append(str(need_key))
            else:
                raise ValueError(
                    f"catalog entry {entry.get('key')!r} needs unsupported {kind!r} {need_key!r}"
                )

    if str(root.get("kind")) == "adapter":
        base_entry: Optional[Mapping[str, Any]] = None
        for need_key in root.get("needs") or []:
            need = entries.get(str(need_key))
            if need and str(need.get("kind")) == "model":
                base_entry = need
                break
        if base_entry is None:
            raise ValueError(f"adapter {root_key!r} has no base model in its needs")
        dependencies.append(str(base_entry.get("key")))
        add_artifact(base_entry, "model")
        add_table_needs(base_entry)
        add_artifact(root, "loop_adapter")
    else:
        add_artifact(root, "model")
        add_table_needs(root)
    config_name = str(root.get("config") or "-")
    if config_name not in {"", "-"}:
        config_path = os.path.join(config.configs_dir, config_name) if config.configs_dir else ""
        if not config_path or not os.path.isfile(config_path):
            raise ValueError(f"catalog entry {root_key!r} names missing config {config_name!r}")
        files.append(
            {
                "role": "config",
                "filename": config_name,
                "bundled": config_name,
                "size": os.path.getsize(config_path),
            }
        )
    return {
        "id": root_key,
        "label": str(root.get("title") or root_key),
        "method": "direct",
        "method_label": "Pinned",
        "method_hint": (
            "Downloads the catalog's pinned .ninfer artifact and any required table, "
            "base model or adapter, verifies size and SHA-256, then adds the model."
        ),
        "format": config.format,
        "model_id": manifest_model_id(config.provider_id, root_key),
        "installable": True,
        "default": True,
        "size_bytes": sum(int(entry.get("size") or 0) for entry in files),
        "files": files,
        "dependencies": dependencies,
        "config": None if config_name in {"", "-"} else config_name,
    }


def _item_for_entry(
    key: str,
    entries: Mapping[str, Mapping[str, Any]],
    config: ManifestCatalogConfig,
) -> Optional[Dict[str, Any]]:
    entry = entries[key]
    kind = str(entry.get("kind") or "")
    if kind not in {"model", "adapter"}:
        # Tables/drafters are dependencies, not standalone served models.  The
        # upstream launcher tests the same way; install variants bundle them.
        return None
    try:
        variant = _bundle(entries, key, config)
    except ValueError as exc:
        variant = None
        unavailable_reason: Optional[str] = str(exc)
    else:
        unavailable_reason = None if variant else "Only model and adapter rows are servable."
    variants = [variant] if variant else []
    description_parts = [str(entry.get("title") or key)]
    if variant:
        needed = list(variant.get("dependencies") or [])
        if needed:
            description_parts.append("Includes " + ", ".join(needed))
        if variant.get("config"):
            description_parts.append(f"Launch config: {variant['config']}")
    item = normalized_item(
        provider=config.provider_id,
        item_id=key,
        display_name=str(entry.get("title") or key),
        source={
            "provider": "huggingface",
            "id": entry.get("repository") or "",
            "repo_id": entry.get("repository") or "",
            "revision": entry.get("revision") or "",
            "url": f"https://huggingface.co/{entry.get('repository') or ''}",
        },
        description=" · ".join(part for part in description_parts if part),
        artifact_format=config.format,
        package_kind="single_file",
        tasks=["text-generation"],
        family=config.format,
        features=[],
        compatible_engines=[config.engine_id],
        install_variants=variants,
        size_bytes=(variant or {}).get("size_bytes"),
        release_status="stable" if variant else "unavailable",
        unavailable_reason=unavailable_reason,
        metadata={
            "raw": dict(entry),
            "kind": kind,
            "dependencies": list((variant or {}).get("dependencies") or []),
            "config": (variant or {}).get("config"),
            "provider_label": config.label,
            "catalog": {
                "provider": config.provider_id,
                "key": key,
                "label": config.label,
                "homepage": config.homepage,
                "source_repo": config.source_repo,
                "source_revision": config.source_revision,
            },
        },
    )
    return item


class ManifestCatalogProvider:
    """Local catalog provider backed by a definition-declared manifest file."""

    # Parsed entries keyed by (path, mtime, size); the bundled catalogs are
    # tiny but search/lookup re-reads them per request otherwise.
    _entry_cache: Dict[Tuple[str, float, int], Dict[str, Dict[str, Any]]] = {}

    def __init__(self, config: ManifestCatalogConfig):
        self.config = config
        self.id = config.provider_id
        self.status: Dict[str, Any] = {
            "available": True,
            "source": "bundled",
            "manifest": os.path.basename(config.manifest_path),
        }

    def _entries(self) -> Dict[str, Dict[str, Any]]:
        stat = os.stat(self.config.manifest_path)
        cache_key = (self.config.manifest_path, stat.st_mtime, stat.st_size)
        cached = ManifestCatalogProvider._entry_cache.get(cache_key)
        if cached is not None:
            # Callers mutate the mapping (items()/sort order); hand out a copy.
            return dict(cached)
        entries = load_manifest_entries(self.config.manifest_path)
        ManifestCatalogProvider._entry_cache.clear()
        ManifestCatalogProvider._entry_cache[cache_key] = entries
        return dict(entries)

    def items(self) -> List[Dict[str, Any]]:
        entries = self._entries()
        items: List[Dict[str, Any]] = []
        for key, entry in entries.items():
            if str(entry.get("kind")) not in {"model", "adapter"}:
                continue
            item = _item_for_entry(key, entries, self.config)
            if item is not None:
                items.append(item)
        self.status = {
            **self.status,
            "entries": len(entries),
            "models": len(items),
        }
        return items

    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        entries = self._entries()
        key = str(item_id or "")
        if key not in entries:
            return None
        return _item_for_entry(key, entries, self.config)

    async def search(
        self,
        query: str = "",
        limit: int = 20,
        filters: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        filters = dict(filters or {})
        items = [item for item in self.items() if item_matches_filters(item, filters)]
        terms = [term for term in re.findall(r"[a-z0-9]+", str(query or "").lower()) if term]
        if terms:
            matched = []
            for item in items:
                raw = (item.get("metadata") or {}).get("raw") or {}
                hay = " ".join(
                    str(value or "")
                    for value in (
                        item.get("display_name"),
                        item.get("provider_item_id"),
                        item.get("description"),
                        (item.get("source") or {}).get("id"),
                        raw.get("key"),
                        raw.get("config"),
                        raw.get("title"),
                    )
                ).lower()
                if all(term in hay for term in terms):
                    matched.append(item)
            items = matched
        return items[: max(1, int(limit or 20))]


__all__ = [
    "ManifestCatalogConfig",
    "ManifestCatalogProvider",
    "find_manifest_provider",
    "load_manifest_entries",
    "manifest_model_id",
    "manifest_provider_ids",
]
