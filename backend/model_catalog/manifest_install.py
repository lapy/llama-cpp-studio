"""Install and clean up models from a definition-declared manifest catalog.

Downloads are pinned to a repository/revision/file from the trusted bundled
manifest (never from a client-supplied URL), verified against the catalog's
size and SHA-256, and stored content-addressed below the Studio data root so
tables and base models shared by several model entries are fetched once.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException

from backend.data_store import get_store
from backend.logging_config import get_logger, log_failure
from backend.model_catalog.manifest import (
    ManifestCatalogConfig,
    ManifestCatalogProvider,
    find_manifest_provider,
)
from backend.models.files import normalize_model_files
from backend.operations.progress import get_progress_manager
from backend.paths import studio_data_dir
from backend.task_cancel_registry import (
    TaskCancelledError,
    is_task_cancel_requested,
    register_task_cancel,
    unregister_task_cancel,
)


logger = get_logger(__name__)

MANIFEST_INSTALL_TASK_TYPE = "model_catalog_install"


def manifest_storage_root(provider_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", str(provider_id or "")).strip("-._") or "catalog"
    return os.path.join(studio_data_dir(), "model-catalog", safe)


def _safe_filename(filename: str) -> str:
    value = str(filename or "").strip()
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or value.startswith(".")
        or not value.isprintable()
    ):
        raise RuntimeError(f"Unsafe catalog filename {filename!r}")
    return value


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_file(path: str, *, size: Optional[int], sha256: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    if size not in (None, "") and os.path.getsize(path) != int(size):
        return False
    return bool(sha256) and _sha256_file(path).lower() == str(sha256).lower()


async def _download_to_file(
    url: str,
    dest: str,
    *,
    task_id: str,
    expected_size: int,
    expected_sha256: str,
    on_bytes: Optional[Callable[[int], None]] = None,
) -> None:
    """Stream one pinned HTTP(S) file to ``dest`` with cancellation checks."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise RuntimeError("Refusing download from a non-HTTP URL")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = f"{dest}.part-{task_id}"
    headers = {"User-Agent": "llama-cpp-studio"}
    try:
        from backend.models.hub import get_huggingface_token

        token = get_huggingface_token()
        if token and (parsed.hostname or "").endswith("huggingface.co"):
            headers["Authorization"] = f"Bearer {token}"
    except Exception:  # noqa: BLE001 — token optional
        pass
    downloaded = 0
    try:
        async with httpx.AsyncClient(timeout=None, follow_redirects=True) as client:
            async with client.stream("GET", url, headers=headers) as response:
                response.raise_for_status()
                with open(part, "wb") as handle:
                    async for chunk in response.aiter_bytes(1024 * 1024):
                        if is_task_cancel_requested(task_id):
                            raise TaskCancelledError("Model installation cancelled")
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if on_bytes is not None:
                            on_bytes(len(chunk))
        actual_size = os.path.getsize(part)
        if expected_size and actual_size != int(expected_size):
            raise RuntimeError(
                f"Downloaded {os.path.basename(dest)} is {actual_size} bytes; "
                f"catalog expects {expected_size}"
            )
        actual_sha = await asyncio.to_thread(_sha256_file, part)
        if expected_sha256 and actual_sha.lower() != str(expected_sha256).lower():
            raise RuntimeError(
                f"Checksum mismatch for {os.path.basename(dest)}: "
                f"expected {expected_sha256}, got {actual_sha}"
            )
        os.replace(part, dest)
    except Exception:
        try:
            if os.path.isfile(part):
                os.remove(part)
        except OSError:
            pass
        raise


def _resolve_variant(
    provider_id: str, item_id: str, variant_id: Optional[str]
) -> tuple[ManifestCatalogConfig, ManifestCatalogProvider, Dict[str, Any], Dict[str, Any]]:
    config = find_manifest_provider(provider_id)
    if config is None:
        raise RuntimeError(f"Unknown manifest catalog provider {provider_id!r}")
    provider = ManifestCatalogProvider(config)
    item = provider.get_item(item_id)
    if item is None:
        raise RuntimeError(f"Catalog item {item_id!r} was not found in provider {provider_id!r}")
    variants = list(item.get("install_variants") or [])
    wanted = str(variant_id or "").strip()
    variant = next(
        (entry for entry in variants if str(entry.get("id")) == wanted),
        None,
    )
    if variant is None and not wanted and len(variants) == 1:
        variant = variants[0]
    if variant is None:
        raise RuntimeError(f"Catalog item {item_id!r} has no install variant {variant_id!r}")
    if not variant.get("installable"):
        raise RuntimeError(
            str(item.get("unavailable_reason") or f"Catalog item {item_id!r} is not installable")
        )
    return config, provider, item, variant


async def install_manifest_variant(
    task_id: str,
    provider_id: str,
    item_id: str,
    variant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Download one catalog variant and record its managed Studio model."""
    config, _provider, item, variant = _resolve_variant(provider_id, item_id, variant_id)
    files = [entry for entry in (variant.get("files") or []) if isinstance(entry, Mapping)]
    model_files = [entry for entry in files if entry.get("role") == "model"]
    if len(model_files) != 1:
        raise RuntimeError(f"Catalog variant {variant_id!r} must declare exactly one model file")
    root = manifest_storage_root(config.provider_id)
    blobs_root = os.path.join(root, "blobs")
    configs_root = os.path.join(root, "configs")
    pm = get_progress_manager()
    total_bytes = sum(int(entry.get("size") or 0) for entry in files)
    completed = 0
    last_percent = -1
    paths: Dict[str, str] = {}
    ledger: List[Dict[str, Any]] = []
    file_metadata: Dict[str, Dict[str, Any]] = {}

    def advance(downloaded: int) -> None:
        nonlocal completed, last_percent
        completed += max(0, int(downloaded))
        if total_bytes <= 0:
            return
        percent = min(96, int(completed * 96 / total_bytes))
        if percent <= last_percent:
            return
        last_percent = percent
        pm.update_task(
            task_id,
            progress=percent,
            message=f"Downloading {item.get('display_name') or item_id} "
            f"({completed / (1024 * 1024 * 1024):.2f} GB)",
        )

    for entry in files:
        role = str(entry.get("role") or "companion")
        if is_task_cancel_requested(task_id):
            raise TaskCancelledError("Model installation cancelled")
        if entry.get("bundled"):
            name = _safe_filename(str(entry.get("bundled")))
            if not config.configs_dir:
                raise RuntimeError(
                    f"Catalog {config.provider_id!r} has no bundled configs directory"
                )
            source = os.path.join(config.configs_dir, name)
            if not os.path.isfile(source):
                raise RuntimeError(f"Bundled launch config {name!r} is missing")
            dest = os.path.join(configs_root, name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(source, dest)
            final_path = dest
            size = os.path.getsize(dest)
            sha256 = await asyncio.to_thread(_sha256_file, dest)
            completed += size
            advance(0)
        else:
            filename = _safe_filename(str(entry.get("filename") or ""))
            repository = str(entry.get("repository") or "")
            revision = str(entry.get("revision") or "")
            sha256 = str(entry.get("sha256") or "").strip().lower()
            size = int(entry.get("size") or 0)
            if not repository or not revision or not sha256:
                raise RuntimeError(f"Catalog file {filename!r} is missing pin metadata")
            dest = os.path.join(blobs_root, sha256[:2], sha256, filename)
            if not await asyncio.to_thread(_valid_file, dest, size=size, sha256=sha256):
                url = str(entry.get("revision_url") or "")
                if not url:
                    url = f"https://huggingface.co/{repository}/resolve/{revision}/{filename}"
                await _download_to_file(
                    url,
                    dest,
                    task_id=task_id,
                    expected_size=size,
                    expected_sha256=sha256,
                    on_bytes=advance,
                )
            else:
                completed += size
                advance(0)
            final_path = dest
        paths[role] = final_path
        file_metadata[role] = {
            "filename": str(entry.get("filename") or entry.get("bundled") or ""),
            "role": role,
            "size": size,
            "sha256": sha256,
            "repository": entry.get("repository"),
            "revision": entry.get("revision"),
            "bundled": bool(entry.get("bundled")),
        }
        ledger.append(
            {
                "filename": file_metadata[role]["filename"],
                "role": role,
                "size": size,
                "sha256": sha256,
            }
        )
        pm.update_task(
            task_id,
            metadata_update={"stage": "downloading", "file": file_metadata[role]["filename"]},
        )
    main_path = paths["model"]
    companions = {role: path for role, path in paths.items() if role not in {"model"}}
    # Keep role metadata beside the paths; companion_args reads these by key.
    model_id = str(variant.get("model_id") or "")
    if not model_id:
        from backend.model_catalog.manifest import manifest_model_id

        model_id = manifest_model_id(config.provider_id, item_id)
    store = get_store()
    existing = store.get_model(model_id) or {}
    main_meta = file_metadata["model"]
    repository = str(main_meta.get("repository") or "")
    revision = str(main_meta.get("revision") or "")
    now = datetime.now(timezone.utc).isoformat()
    total_size = sum(int(entry.get("size") or 0) for entry in ledger)
    config_doc = (
        existing.get("config")
        if isinstance(existing.get("config"), dict) and existing.get("config")
        else {
            "engine": config.engine_id,
            "engines": {config.engine_id: {}},
            "config_review_source": "download",
        }
    )
    record: Dict[str, Any] = {
        "id": model_id,
        "name": item_id,
        "display_name": str(item.get("display_name") or item_id),
        "huggingface_id": repository,
        "local_path": main_path,
        "base_model_name": str(item.get("display_name") or item_id),
        "quantization": item_id,
        "format": config.format,
        "file_size": total_size,
        "downloaded_at": existing.get("downloaded_at") or now,
        "pipeline_tag": "text-generation",
        "tasks": ["text-generation"],
        "files": normalize_model_files(ledger),
        "config": config_doc,
        "source": {
            "provider": "huggingface",
            "id": repository,
            "repo_id": repository,
            "revision": revision,
            "url": f"https://huggingface.co/{repository}",
        },
        "compatible_engines": [config.engine_id],
        "artifact": {
            "format": config.format,
            "package_kind": "single_file",
            "path": main_path,
            "size": int(main_meta.get("size") or 0),
            "sha256": str(main_meta.get("sha256") or ""),
            "companions": companions,
            "companion_meta": {
                role: {
                    key: value
                    for key, value in meta.items()
                    if key in {"filename", "sha256", "size", "repository", "revision", "bundled"}
                }
                for role, meta in file_metadata.items()
                if role != "model"
            },
            "catalog_provider": config.provider_id,
            "catalog_key": item_id,
            "catalog_label": config.label,
            "managed_root": root,
            "managed_downloads": True,
        },
    }
    if not existing:
        record["config_review_source"] = "download"
    stored = store.update_model(model_id, record) if existing else store.add_model(record)
    if stored is None:
        stored = store.get_model(model_id) or record
    return stored


async def run_manifest_install(
    task_id: str, provider_id: str, item_id: str, variant_id: Optional[str]
) -> None:
    pm = get_progress_manager()
    try:
        record = await install_manifest_variant(task_id, provider_id, item_id, variant_id)
        pm.update_task(
            task_id,
            progress=100,
            metadata_update={
                "model_id": record.get("id"),
                "stage": "complete",
                "catalog_provider": provider_id,
            },
        )
        pm.complete_task(task_id, f"Installed {record.get('display_name') or item_id}")
        pm.emit("models_changed", {"action": "installed", "model_id": record.get("id")})
    except TaskCancelledError:
        pm.fail_task(task_id, "Model installation cancelled")
    except Exception as exc:  # noqa: BLE001 — task failures are reported through progress
        log_failure(logger, f"Catalog model installation failed for {item_id}", exc)
        pm.fail_task(task_id, str(exc))
    finally:
        unregister_task_cancel(task_id)


async def schedule_manifest_install(
    provider_id: str, item_id: str, variant_id: Optional[str]
) -> Dict[str, Any]:
    """Validate, admit and spawn one manifest catalog install task."""
    try:
        config, _provider, item, variant = _resolve_variant(provider_id, item_id, variant_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from backend.operations.action_recovery import ActionAdmissionError
    from backend.operations.supervisor import ResourceBusyError, get_supervisor
    from backend.store_io import StoreDurabilityError

    pm = get_progress_manager()
    metadata = {
        "provider": provider_id,
        "catalog_provider": provider_id,
        "provider_item_id": item_id,
        "variant_id": variant.get("id"),
        "model_id": variant.get("model_id"),
        "catalog_label": config.label,
        "stage": "queued",
        "resource_key": f"catalog:{provider_id}:{item_id}",
    }
    try:
        task_id = pm.create_task(
            MANIFEST_INSTALL_TASK_TYPE,
            f"Install {item.get('display_name') or item_id}",
            metadata=metadata,
        )
        await get_supervisor().fence_effect_started(task_id)
    except ActionAdmissionError as exc:
        raise HTTPException(status_code=409, detail=exc.detail) from exc
    except ResourceBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except StoreDurabilityError as exc:
        raise HTTPException(
            status_code=503 if exc.committed is False else 500,
            detail={
                "code": "ACTION_NOT_SENT",
                "committed": exc.committed,
                "message": (
                    "The install had not started. It was not launched."
                    if exc.committed is False
                    else "Whether this install started could not be established. It was not launched."
                ),
            },
        ) from exc
    register_task_cancel(task_id)
    get_supervisor().spawn(
        task_id,
        run_manifest_install(task_id, provider_id, item_id, str(variant.get("id") or "")),
    )
    return {
        "success": True,
        "task_id": task_id,
        "message": f"Installation of {item.get('display_name') or item_id} started",
    }


def cleanup_manifest_model(
    store, model: Mapping[str, Any], *, retire_references: bool = False
) -> bool:
    """Remove unreferenced files of a managed manifest model (closest cleanup).

    Blob paths are content-addressed and may be shared by several catalog
    models (an n-gram table or base model); a file is only deleted when no
    other stored model still references the same path.  Returns True when the
    model was a managed manifest install.
    """
    artifact = model.get("artifact") if isinstance(model.get("artifact"), Mapping) else {}
    root = str(artifact.get("managed_root") or "").strip()
    if not root or not artifact.get("managed_downloads"):
        return False
    root_real = os.path.realpath(root)
    own_paths = set()
    for value in [artifact.get("path"), *(artifact.get("companions") or {}).values()]:
        if str(value or "").strip():
            own_paths.add(os.path.realpath(str(value)))
    referenced = set()
    for other in store.list_models() or []:
        if other.get("id") == model.get("id"):
            continue
        other_art = other.get("artifact") if isinstance(other.get("artifact"), Mapping) else {}
        for value in [other_art.get("path"), *(other_art.get("companions") or {}).values()]:
            if str(value or "").strip():
                referenced.add(os.path.realpath(str(value)))
    for path in sorted(own_paths - referenced):
        try:
            inside = os.path.commonpath([root_real, path]) == root_real and path != root_real
        except ValueError:
            inside = False
        if not inside:
            continue
        if os.path.isfile(path):
            from backend.utils.fs_ops import release_launch_hold

            release_launch_hold(path, retire_references=retire_references)
            try:
                os.remove(path)
            except OSError:
                continue
        parent = os.path.dirname(path)
        while parent and parent.startswith(root_real) and parent != root_real:
            try:
                os.rmdir(parent)
            except OSError:
                break
            parent = os.path.dirname(parent)
    return True


__all__ = [
    "MANIFEST_INSTALL_TASK_TYPE",
    "cleanup_manifest_model",
    "install_manifest_variant",
    "manifest_storage_root",
    "run_manifest_install",
    "schedule_manifest_install",
]
