"""Search catalog provider for definition-declared media model recipes.

Items appear in the normal Model Search results.  Downloading one installs a
managed task-generation model; Configure then opens the standard Model Config
page.  Compatibility is derived from the live engine manifest: the catalog
entries are data and are only shown when their preset exists in the engine.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from backend.media.model_catalog import (
    load_media_model_catalog,
    media_model_file_status,
)
from backend.media.task_models import task_generation_model_id
from backend.media.manifest import default_manifest_registry
from backend.model_catalog.base import normalized_item

PROVIDER_ID = "media_weights"


def media_item_key(engine_id: str, entry_id: str) -> str:
    return f"{engine_id}--{entry_id}"


def _catalog_entries() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for engine in default_manifest_registry().engines:
        try:
            entries = load_media_model_catalog(engine.engine_id)
        except Exception:  # noqa: BLE001 - one broken catalog must not hide others
            continue
        rows.extend(entries)
    return rows


def _item_for_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    status = media_model_file_status(entry)
    model_id = task_generation_model_id(entry)
    item_key = media_item_key(str(entry["engine_id"]), str(entry["id"]))
    files = []
    for file in entry["files"]:
        files.append(
            {
                "role": "media_weight",
                "filename": file["path"],
                "repository": file["repository"],
                "revision": file["revision"],
                "revision_url": file["revision_url"],
                "size": file["size"],
                "sha256": file["sha256"],
                "destination": file["destination"],
            }
        )
    variant = {
        "id": entry["id"],
        "label": "Pinned media bundle",
        "method": "media_bundle",
        "method_label": "Media weights",
        "method_hint": (
            "Downloads only the pinned files this recipe needs, verifies SHA-256, reuses shared "
            "components, and registers a task-generation model. Configure opens Model Config."
        ),
        "format": "safetensors",
        "installable": True,
        "default": True,
        "size_bytes": entry["size_bytes"],
        "files": files,
        "components": list(entry.get("components") or []),
        "preset_id": entry["preset_id"],
        "target": entry["model_path"],
        "installed": status["installed"],
        "installed_files": status["files_present"],
        "missing_files": status["missing_files"],
        "model_id": model_id,
    }
    homepage = str(entry.get("homepage") or "")
    repo_id = homepage.rstrip("/").rsplit("/", 2)[-2:] if homepage else []
    primary_repo = "/".join(repo_id) if len(repo_id) == 2 else ""
    return normalized_item(
        provider=PROVIDER_ID,
        item_id=item_key,
        display_name=str(entry["label"]),
        description=str(entry.get("description") or ""),
        source={
            "provider": "huggingface",
            "id": primary_repo,
            "repo_id": primary_repo,
            "url": homepage,
        },
        artifact_format="safetensors",
        package_kind="media_bundle",
        tasks=[str(entry["task"])],
        family=str(entry.get("engine_label") or ""),
        features=["media-weights", "task-generation"],
        compatible_engines=[str(entry["engine_id"])],
        install_variants=[variant],
        size_bytes=int(entry["size_bytes"]),
        release_status="stable",
        metadata={
            "provider_label": "Media weights",
            "featured": True,
            "engine_id": entry["engine_id"],
            "engine_label": entry.get("engine_label"),
            "preset_id": entry["preset_id"],
            "kind": entry["kind"],
            "kind_label": entry.get("kind_label"),
            "task": entry["task"],
            "model_id": model_id,
            "installed": bool(status["installed"]),
            "files_total": status["files_total"],
            "files_present": status["files_present"],
            "missing_files": status["missing_files"],
            "components": list(entry.get("components") or []),
            "target": entry["model_path"],
            "raw": {
                "catalog_id": entry["id"],
                "components": list(entry.get("components") or []),
                "files": files,
            },
        },
    )


def _query_tokens(query: str) -> list[str]:
    return [token for token in str(query or "").lower().split() if token]


def _matches_query(item: Mapping[str, Any], tokens: list[str]) -> bool:
    if not tokens:
        return True
    metadata = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
    raw = metadata.get("raw") if isinstance(metadata.get("raw"), Mapping) else {}
    hay_parts = [
        str(item.get("display_name") or ""),
        str(item.get("description") or ""),
        str(item.get("provider_item_id") or ""),
        str(metadata.get("preset_id") or ""),
        str(metadata.get("kind") or ""),
        str(metadata.get("task") or ""),
        str(metadata.get("engine_label") or ""),
        " ".join(str(file.get("repository") or "") for file in raw.get("files") or []),
    ]
    hay = " ".join(hay_parts).lower()
    return all(token in hay for token in tokens)


class MediaWeightsCatalogProvider:
    id = PROVIDER_ID
    label = "Media weights"

    def __init__(self) -> None:
        self.status = {"available": True, "label": self.label}

    async def search(
        self, query: str, limit: int, filters: Optional[Mapping[str, Any]] = None
    ) -> list[dict[str, Any]]:
        tokens = _query_tokens(query)
        items: list[dict[str, Any]] = []
        for entry in _catalog_entries():
            item = _item_for_entry(entry)
            if _matches_query(item, tokens):
                items.append(item)
        items.sort(key=lambda item: (str(item["display_name"]).lower(), item["id"]))
        return items[: max(0, int(limit or 0))]

    def get_item(self, item_id: str) -> Optional[dict[str, Any]]:
        for entry in _catalog_entries():
            if media_item_key(str(entry["engine_id"]), str(entry["id"])) == item_id:
                return _item_for_entry(entry)
        return None


__all__ = ["PROVIDER_ID", "MediaWeightsCatalogProvider", "media_item_key"]
