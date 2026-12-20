"""Managed model-file removal shared by single-delete and group-delete routes."""

from __future__ import annotations

import os

from fastapi import HTTPException

from backend.engines.audio_cpp.identity import is_audio_engine_id
from backend.models.files import iter_model_files
from backend.models.hub import delete_cached_model_file, purge_hf_repo_cache


def _other_models_share_companion(
    store,
    huggingface_id: str,
    field: str,
    filename: str,
    exclude_model_id: str,
) -> bool:
    for m in store.list_models():
        if m.get("id") == exclude_model_id:
            continue
        if m.get("huggingface_id") != huggingface_id:
            continue
        if m.get(field) == filename:
            return True
    return False


def _other_models_share_mmproj(
    store,
    huggingface_id: str,
    mmproj_filename: str,
    exclude_model_id: str,
) -> bool:
    return _other_models_share_companion(
        store, huggingface_id, "mmproj_filename", mmproj_filename, exclude_model_id
    )


def _other_models_share_mtp(
    store,
    huggingface_id: str,
    mtp_filename: str,
    exclude_model_id: str,
) -> bool:
    return _other_models_share_companion(
        store, huggingface_id, "mtp_filename", mtp_filename, exclude_model_id
    )


def _other_models_share_dflash(
    store,
    huggingface_id: str,
    dflash_filename: str,
    exclude_model_id: str,
) -> bool:
    return _other_models_share_companion(
        store, huggingface_id, "dflash_filename", dflash_filename, exclude_model_id
    )


async def _remove_model_from_disk(store, model: dict, *, retire_references: bool = False) -> None:
    """Delete managed model files before dropping the store row."""
    from backend.model_catalog.manifest_install import cleanup_manifest_model

    if cleanup_manifest_model(store, model, retire_references=retire_references):
        return
    fmt = (model.get("format") or "gguf").lower()
    hf_id = model.get("huggingface_id")
    mid = model.get("id")
    artifact = model.get("artifact") if isinstance(model.get("artifact"), dict) else {}
    source = model.get("source") if isinstance(model.get("source"), dict) else {}
    package_kind = str(artifact.get("package_kind") or model.get("package_kind") or "")
    compatible = set(model.get("compatible_engines") or [])
    if package_kind == "prepared_bundle" and (
        any(is_audio_engine_id(item) for item in compatible)
        or is_audio_engine_id(str(source.get("provider") or ""))
    ):
        from backend.engines.audio_cpp.manager import get_audio_cpp_manager
        from backend.utils.fs_ops import robust_rmtree

        managed_root = os.path.realpath(get_audio_cpp_manager().models_dir)
        bundle_path = os.path.realpath(
            str(
                artifact.get("bundle_path")
                or model.get("bundle_path")
                or artifact.get("path")
                or model.get("local_path")
                or ""
            )
        )
        if (
            not bundle_path
            or bundle_path == managed_root
            or os.path.commonpath([managed_root, bundle_path]) != managed_root
        ):
            raise HTTPException(
                status_code=400,
                detail="Refusing to delete an audio bundle outside managed storage",
            )
        if os.path.isdir(bundle_path):
            robust_rmtree(bundle_path, retire_references=retire_references)
    elif fmt == "safetensors" and hf_id:
        purge_hf_repo_cache(hf_id, retire_references=retire_references)
    elif fmt == "gguf" and hf_id:
        for entry in iter_model_files(model, roles={"weight", "shard"}):
            filename = entry.get("filename")
            if filename:
                delete_cached_model_file(hf_id, filename, retire_references=retire_references)
        mmproj = model.get("mmproj_filename")
        if mmproj and not _other_models_share_mmproj(store, hf_id, mmproj, mid):
            delete_cached_model_file(hf_id, mmproj, retire_references=retire_references)
        mtp = model.get("mtp_filename")
        if mtp and not _other_models_share_mtp(store, hf_id, mtp, mid):
            delete_cached_model_file(hf_id, mtp, retire_references=retire_references)
        dflash = model.get("dflash_filename")
        if dflash and not _other_models_share_dflash(store, hf_id, dflash, mid):
            delete_cached_model_file(hf_id, dflash, retire_references=retire_references)
        # Last library model for this HF repo: clear leftover companions + hub cache.
        if not any(
            m.get("id") != mid and m.get("huggingface_id") == hf_id for m in store.list_models()
        ):
            purge_hf_repo_cache(hf_id, retire_references=retire_references)
