"""Management API routes for persisted audio results.

Mounted through :mod:`backend.media.routes` under ``/api/media`` so the unified
Media gallery uses the same management auth/CSRF middleware as the rest of the
management API.  The routes are generic: any engine or task that can produce
an audio file can POST it here with its own labels and metadata.

Endpoints::

    POST   /api/media/audio-results                multipart upload -> 201 result
    GET    /api/media/audio-results                list (newest first)
    GET    /api/media/audio-results/{id}           metadata
    GET    /api/media/audio-results/{id}/audio     FileResponse (Range/206, inline)
    HEAD   /api/media/audio-results/{id}/audio     headers only
    DELETE /api/media/audio-results/{id}           204 (row + file)

The store is synchronous, so every call is dispatched through
``backend.concurrency.run_blocking`` to keep SQLite and file I/O off the event
loop.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse

from backend.concurrency import run_blocking
from backend.media.audio_results import (
    MAX_AUDIO_RESULT_BYTES,
    AudioResultError,
    AudioResultListResponse,
    AudioResultResponse,
    AudioResultStore,
)
from backend.paths import studio_data_dir

router = APIRouter()

_STORE: AudioResultStore | None = None
_STORE_ROOT: str | None = None
_STORE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Dependency
# --------------------------------------------------------------------------- #


def get_audio_result_store() -> AudioResultStore:
    """FastAPI dependency resolving the store under ``<STUDIO_DATA_DIR>/media``.

    The instance is cached per resolved media root so concurrent requests share
    one store object (the store itself keeps no persistent SQLite connection).
    Tests override this dependency with a store on a temporary root; the cache
    is also reset when ``STUDIO_DATA_DIR`` changes between calls.
    """
    global _STORE, _STORE_ROOT
    root = os.path.abspath(os.path.join(studio_data_dir(), "media"))
    with _STORE_LOCK:
        if _STORE is None or _STORE_ROOT != root:
            _STORE = AudioResultStore(root)
            _STORE_ROOT = root
        return _STORE


def reset_audio_result_store() -> None:
    """Drop the cached default store (tests and data-root changes)."""
    global _STORE, _STORE_ROOT
    with _STORE_LOCK:
        _STORE = None
        _STORE_ROOT = None


# --------------------------------------------------------------------------- #
# Errors and form-field parsing
# --------------------------------------------------------------------------- #


def _http_error(exc: AudioResultError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=str(exc))


def _not_found(audio_id: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Audio result not found: {audio_id}")


def _parse_input_json(raw: str | None) -> dict[str, Any] | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="input_json must contain valid JSON") from None
    if parsed is None:
        return None
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="input_json must be a JSON object")
    return parsed


def _parse_optional_positive_int(raw: str | None, field: str) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    digits = text[1:] if text[:1] in {"+", "-"} else text
    if not digits.isdigit():
        raise HTTPException(status_code=400, detail=f"{field} must be an integer")
    value = int(text)
    if value <= 0:
        raise HTTPException(status_code=400, detail=f"{field} must be a positive integer")
    return value


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


async def _load_record(store: AudioResultStore, audio_id: str) -> dict[str, Any]:
    """Fetch one result or raise the mapped 404 error."""
    try:
        record = await run_blocking(store.get_result, audio_id)
    except AudioResultError as exc:
        raise _http_error(exc) from None
    if record is None:
        raise _not_found(audio_id)
    return record


async def _audio_file_response(store: AudioResultStore, audio_id: str) -> FileResponse:
    record = await _load_record(store, audio_id)
    try:
        path = await run_blocking(store.resolve_audio, audio_id)
    except AudioResultError as exc:
        raise _http_error(exc) from None
    # FileResponse implements HTTP Range (206) and HEAD for browser audio
    # scrubbing; the stored MIME type is canonical for the detected format.
    return FileResponse(
        path,
        media_type=str(record["mime_type"]),
        filename=str(record["filename"]),
        content_disposition_type="inline",
        headers={"Cache-Control": "private, max-age=0, must-revalidate"},
    )


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@router.post("/audio-results", response_model=AudioResultResponse, status_code=201)
async def create_audio_result(
    file: UploadFile = File(...),
    label: str | None = Form(None),
    filename: str | None = Form(None),
    model_id: str | None = Form(None),
    model_label: str | None = Form(None),
    task: str | None = Form(None),
    task_label: str | None = Form(None),
    prompt: str | None = Form(None),
    input_json: str | None = Form(None),
    sample_rate: str | None = Form(None),
    channels: str | None = Form(None),
    store: AudioResultStore = Depends(get_audio_result_store),
) -> AudioResultResponse:
    """Upload one generated audio result as multipart ``file`` plus optional metadata."""
    try:
        data = await file.read(MAX_AUDIO_RESULT_BYTES + 1)
    finally:
        await file.close()
    if len(data) > MAX_AUDIO_RESULT_BYTES:
        limit_mib = MAX_AUDIO_RESULT_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=413, detail=f"Audio upload exceeds the {limit_mib} MiB limit"
        )
    parsed_input = _parse_input_json(input_json)
    parsed_sample_rate = _parse_optional_positive_int(sample_rate, "sample_rate")
    parsed_channels = _parse_optional_positive_int(channels, "channels")
    # The optional form ``filename`` is a display/download override; otherwise
    # the multipart upload's own filename is used.  Either is sanitized by the
    # store and only ever used for display, never as a storage path.
    display_name = filename if filename else (file.filename or "")
    try:
        result = await run_blocking(
            store.save_result,
            data,
            label=label or "",
            filename=display_name,
            mime_type=file.content_type or "",
            model_id=model_id or "",
            model_label=model_label or "",
            task=task or "",
            task_label=task_label or "",
            prompt=prompt or "",
            input=parsed_input,
            sample_rate=parsed_sample_rate,
            channels=parsed_channels,
        )
    except AudioResultError as exc:
        raise _http_error(exc) from None
    except OSError:
        raise HTTPException(status_code=500, detail="Could not store audio result") from None
    return AudioResultResponse.model_validate(result)


@router.get("/audio-results", response_model=AudioResultListResponse)
async def list_audio_results(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    store: AudioResultStore = Depends(get_audio_result_store),
) -> AudioResultListResponse:
    """List persisted audio results newest first."""
    try:
        rows, total = await run_blocking(store.list_results, limit, offset)
    except AudioResultError as exc:
        raise _http_error(exc) from None
    return AudioResultListResponse(
        items=[AudioResultResponse.model_validate(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/audio-results/{audio_id}", response_model=AudioResultResponse)
async def get_audio_result(
    audio_id: str,
    store: AudioResultStore = Depends(get_audio_result_store),
) -> AudioResultResponse:
    """Return metadata for one persisted audio result."""
    record = await _load_record(store, audio_id)
    return AudioResultResponse.model_validate(record)


@router.get("/audio-results/{audio_id}/audio")
async def get_audio_result_audio(
    audio_id: str,
    store: AudioResultStore = Depends(get_audio_result_store),
) -> FileResponse:
    """Serve the audio bytes inline with HTTP Range (206) support."""
    return await _audio_file_response(store, audio_id)


@router.head("/audio-results/{audio_id}/audio")
async def head_audio_result_audio(
    audio_id: str,
    store: AudioResultStore = Depends(get_audio_result_store),
) -> FileResponse:
    """Serve audio headers only (Content-Length/MIME) for players and probes."""
    return await _audio_file_response(store, audio_id)


@router.delete("/audio-results/{audio_id}", status_code=204, response_class=Response)
async def delete_audio_result(
    audio_id: str,
    store: AudioResultStore = Depends(get_audio_result_store),
) -> Response:
    """Delete one result row and its audio file."""
    try:
        deleted = await run_blocking(store.delete_result, audio_id)
    except AudioResultError as exc:
        raise _http_error(exc) from None
    except OSError:
        raise HTTPException(status_code=500, detail="Could not delete audio result") from None
    if not deleted:
        raise _not_found(audio_id)
    return Response(status_code=204)


__all__ = [
    "get_audio_result_store",
    "reset_audio_result_store",
    "router",
]
