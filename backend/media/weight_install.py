"""Download pinned media model components and register the task model.

Recipes come from the data-only media catalog.  Files are content-addressed by
SHA-256: the shared text encoder/tokenizer are downloaded once and symlinked
into each model directory (copying is a fallback), so installing the second H3
model does not transfer the shared components again.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
from typing import Any, Callable, Mapping, Optional

from fastapi import HTTPException

from backend.logging_config import get_logger, log_failure
from backend.media.manifest import resolve_media_manifest_path
from backend.media.model_catalog import (
    find_media_model_entry,
    load_media_model_catalog,
)
from backend.media.task_models import ensure_task_generation_model, task_generation_model_id
from backend.model_catalog.manifest_install import (
    _download_to_file,
    _safe_filename,
)
from backend.operations.progress import get_progress_manager
from backend.paths import studio_data_dir
from backend.task_cancel_registry import (
    TaskCancelledError,
    is_task_cancel_requested,
    register_task_cancel,
    unregister_task_cancel,
)

logger = get_logger(__name__)

MEDIA_WEIGHTS_INSTALL_TASK_TYPE = "media_weights_install"


def media_weights_blobs_root() -> str:
    return os.path.join(studio_data_dir(), "media", "weights", "blobs")


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _blob_path(file: Mapping[str, Any]) -> str:
    sha = str(file["sha256"]).lower()
    name = _safe_filename(os.path.basename(str(file["path"])))
    return os.path.join(media_weights_blobs_root(), sha[:2], sha, name)


def _marker_path(blob: str) -> str:
    return f"{blob}.verified"


def _blob_is_verified(blob: str, file: Mapping[str, Any]) -> bool:
    try:
        if not os.path.isfile(blob) or os.path.getsize(blob) != int(file["size"]):
            return False
        with open(_marker_path(blob), "r", encoding="ascii") as handle:
            return handle.read().strip() == str(file["sha256"]).lower()
    except OSError:
        return False


def _write_marker(blob: str, file: Mapping[str, Any]) -> None:
    try:
        with open(_marker_path(blob), "w", encoding="ascii") as handle:
            handle.write(str(file["sha256"]).lower())
    except OSError:
        pass


def _target_present(target: str, size: int) -> bool:
    try:
        return os.path.isfile(target) and os.path.getsize(target) == int(size)
    except OSError:
        return False


def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath(
            [os.path.realpath(path), os.path.realpath(root)]
        ) == os.path.realpath(root)
    except ValueError:
        return False


async def _verify_existing_target(file: Mapping[str, Any], target: str) -> None:
    """Verify a pre-existing file (manual staging) or our verified symlink."""
    blob = _blob_path(file)
    if os.path.islink(target) and _inside(target, media_weights_blobs_root()):
        if _blob_is_verified(os.path.realpath(target), file):
            return
    actual = await asyncio.to_thread(_sha256_file, target)
    if actual.lower() != str(file["sha256"]).lower():
        raise RuntimeError(
            f"Existing file {target} does not match the pinned SHA-256 for "
            f"{file['destination']}; move it aside or choose another model directory."
        )


async def _ensure_blob(
    file: Mapping[str, Any],
    *,
    task_id: str,
    on_bytes: Callable[[int], None],
) -> tuple[str, int]:
    """Return (blob path, bytes downloaded this call)."""
    blob = _blob_path(file)
    size = int(file["size"])
    sha = str(file["sha256"]).lower()
    if _blob_is_verified(blob, file):
        return blob, 0
    if os.path.isfile(blob) and os.path.getsize(blob) == size:
        actual = await asyncio.to_thread(_sha256_file, blob)
        if actual == sha:
            _write_marker(blob, file)
            return blob, 0
    if is_task_cancel_requested(task_id):
        raise TaskCancelledError("Media weights download cancelled")
    received = 0

    def count(chunk: int) -> None:
        nonlocal received
        received += max(0, int(chunk))
        on_bytes(max(0, int(chunk)))

    await _download_to_file(
        str(file["revision_url"]),
        blob,
        task_id=task_id,
        expected_size=size,
        expected_sha256=sha,
        on_bytes=count,
    )
    _write_marker(blob, file)
    return blob, received


def _materialize(target: str, blob: str, size: int) -> None:
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    if os.path.lexists(target):
        if os.path.isdir(target):
            raise RuntimeError(f"Target path {target} is a directory")
        if os.path.islink(target):
            if _target_present(target, size):
                return
            os.unlink(target)
        elif _target_present(target, size):
            return
        else:
            raise RuntimeError(
                f"Target file {target} exists with the wrong size; move it aside or choose "
                "another model directory."
            )
    try:
        os.symlink(os.path.abspath(blob), target)
    except OSError:
        try:
            os.link(blob, target)
        except OSError:
            shutil.copy2(blob, target)
    if not _target_present(target, size):
        raise RuntimeError(f"Could not materialize media weight {target}")


async def install_media_model_weights(task_id: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """Download one recipe's components, materialize its model dir, register model."""
    pm = get_progress_manager()
    files = list(entry.get("files") or [])
    total = sum(int(file["size"]) for file in files)
    completed = 0
    last_percent = -1
    model_root = resolve_media_manifest_path(entry["model_path"])
    label = str(entry["label"])

    def report() -> None:
        nonlocal last_percent
        if total <= 0:
            return
        percent = min(95, int(completed * 95 / total))
        if percent <= last_percent:
            return
        last_percent = percent
        pm.update_task(
            task_id,
            progress=percent,
            message=(
                f"Downloading {label} ({completed / (1024**3):.2f} / {total / (1024**3):.2f} GiB)"
            ),
        )

    def advance(count: int) -> None:
        nonlocal completed
        completed += max(0, int(count))
        report()

    pm.update_task(
        task_id,
        progress=0,
        message=f"Preparing {label} weights",
        metadata_update={"stage": "preparing"},
    )
    # Fail before transferring anything when the target is not writable by the
    # Studio process (for example a container without /models mounted).
    try:
        os.makedirs(model_root, exist_ok=True)
        writable = os.path.isdir(model_root) and os.access(model_root, os.W_OK | os.X_OK)
    except OSError as exc:
        raise RuntimeError(
            f"Media model directory {model_root} cannot be created: {exc}. "
            "Set the preset model_path to a directory this deployment can write "
            "(the default uses {data_dir}/models/...)."
        ) from exc
    if not writable:
        raise RuntimeError(
            f"Media model directory {model_root} is not writable by the Studio process. "
            "Set the preset model_path to a directory this deployment can write "
            "(the default uses {data_dir}/models/...)."
        )
    pending: list[tuple[Mapping[str, Any], str]] = []
    for file in files:
        if is_task_cancel_requested(task_id):
            raise TaskCancelledError("Media weights download cancelled")
        target = os.path.join(model_root, str(file["destination"]))
        if _target_present(target, int(file["size"])):
            await _verify_existing_target(file, target)
            advance(int(file["size"]))
        else:
            pending.append((file, target))
    report()

    for index, (file, target) in enumerate(pending, start=1):
        if is_task_cancel_requested(task_id):
            raise TaskCancelledError("Media weights download cancelled")
        size = int(file["size"])
        blob, received = await _ensure_blob(file, task_id=task_id, on_bytes=advance)
        _materialize(target, blob, size)
        advance(max(0, size - received))
        pm.update_task(
            task_id,
            metadata_update={"stage": "downloading", "component_index": index},
        )

    if is_task_cancel_requested(task_id):
        raise TaskCancelledError("Media weights download cancelled")
    pm.update_task(
        task_id,
        progress=97,
        message=f"Verifying {label} files",
        metadata_update={"stage": "verifying"},
    )
    for file, target in [
        (file, os.path.join(model_root, str(file["destination"]))) for file in files
    ]:
        if not _target_present(target, int(file["size"])):
            raise RuntimeError(f"Missing media weight after install: {target}")

    model = ensure_task_generation_model(entry)
    pm.update_task(
        task_id,
        progress=100,
        message=f"Downloaded {label} weights",
        metadata_update={
            "stage": "complete",
            "model_id": model.get("id"),
            "preset_id": entry.get("preset_id"),
            "engine_id": entry.get("engine_id"),
            "bundle_id": entry.get("id"),
        },
    )
    pm.complete_task(task_id, f"Installed {label}")
    pm.emit(
        "media_weights_changed",
        {
            "action": "installed",
            "engine_id": entry.get("engine_id"),
            "bundle_id": entry.get("id"),
            "model_id": model.get("id"),
        },
    )
    pm.emit("models_changed", {"action": "installed", "model_id": model.get("id")})
    try:
        from backend.model_catalog.service import ModelCatalogService

        ModelCatalogService._cache.clear()
    except Exception:  # noqa: BLE001
        pass
    return model


async def run_media_weights_install(task_id: str, item_key: str) -> None:
    pm = get_progress_manager()
    try:
        entry = find_media_model_entry(item_key)
        if entry is None:
            raise RuntimeError(f"Unknown media model recipe {item_key!r}")
        await install_media_model_weights(task_id, entry)
    except TaskCancelledError:
        pm.fail_task(task_id, "Media weights download cancelled")
    except Exception as exc:  # noqa: BLE001 - task failures are reported through progress
        log_failure(logger, f"Media weights download failed for {item_key}", exc)
        pm.fail_task(task_id, str(exc))
    finally:
        unregister_task_cancel(task_id)


def _resolve_entry(item_key: str) -> dict[str, Any]:
    entry = find_media_model_entry(item_key)
    if entry is None:
        # Accept a bare recipe id when it is unique across engines.
        matches = []
        for candidate in load_media_model_catalog_engines():
            for item in load_media_model_catalog(candidate):
                if item["id"] == item_key:
                    matches.append(item)
        if len(matches) == 1:
            entry = matches[0]
    if entry is None:
        raise RuntimeError(f"Unknown media model recipe {item_key!r}")
    return entry


def load_media_model_catalog_engines() -> list[str]:
    """Engines that currently have media catalog recipes."""
    from backend.media.manifest import default_manifest_registry

    return [engine.engine_id for engine in default_manifest_registry().engines]


async def schedule_media_weights_install(item_key: str, variant_id: Optional[str] = None) -> dict:
    """Validate, admit and spawn one pinned media weights download task."""
    try:
        entry = _resolve_entry(item_key)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if variant_id and str(variant_id) not in {entry["id"], entry["preset_id"]}:
        raise HTTPException(
            status_code=400,
            detail=f"Media model recipe {entry['id']!r} has no download variant {variant_id!r}",
        )

    from backend.operations.action_recovery import ActionAdmissionError
    from backend.operations.supervisor import ResourceBusyError, get_supervisor
    from backend.store_io import StoreDurabilityError

    pm = get_progress_manager()
    metadata = {
        "provider": "media_weights",
        "catalog_provider": "media_weights",
        "provider_item_id": item_key,
        "variant_id": entry["id"],
        "bundle_id": entry["id"],
        "preset_id": entry["preset_id"],
        "engine_id": entry["engine_id"],
        "kind": entry["kind"],
        "task": entry["task"],
        "target": entry["model_path"],
        "stage": "queued",
        "resource_key": f"media-weights:{entry['engine_id']}:{entry['id']}",
    }
    try:
        task_id = pm.create_task(
            MEDIA_WEIGHTS_INSTALL_TASK_TYPE,
            f"Download {entry['label']} weights",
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
    get_supervisor().spawn(task_id, run_media_weights_install(task_id, item_key))
    return {
        "success": True,
        "task_id": task_id,
        "model_id": task_generation_model_id(entry),
        "message": f"Download of {entry['label']} weights started.",
    }


__all__ = [
    "MEDIA_WEIGHTS_INSTALL_TASK_TYPE",
    "install_media_model_weights",
    "media_weights_blobs_root",
    "run_media_weights_install",
    "schedule_media_weights_install",
]
