"""Management API routes for the generic one-shot media job runner."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from backend.media.assets import MAX_ASSET_BYTES
from backend.media.audio_routes import (
    get_audio_result_store,
    reset_audio_result_store,
    router as audio_router,
)
from backend.media.contracts import (
    MediaAssetResponse,
    MediaJobCreate,
    MediaJobListResponse,
    MediaJobResponse,
    MediaPresetsResponse,
)
from backend.media.service import MediaService

router = APIRouter()


def get_media_service() -> MediaService:
    """FastAPI dependency; tests override it with a service on a temporary root."""
    from backend.media.service import get_media_service as _get_media_service

    return _get_media_service()


@router.get("/presets", response_model=MediaPresetsResponse)
async def list_media_presets(
    refresh: bool = Query(False, description="Force a fresh engine capability probe"),
    service: MediaService = Depends(get_media_service),
) -> MediaPresetsResponse:
    payload = await service.list_presets(refresh=refresh)
    return MediaPresetsResponse.model_validate(payload)


@router.post("/assets", response_model=MediaAssetResponse)
async def upload_media_asset(
    file: UploadFile = File(...),
    service: MediaService = Depends(get_media_service),
) -> MediaAssetResponse:
    try:
        data = await file.read(MAX_ASSET_BYTES + 1)
    finally:
        await file.close()
    metadata = await service.upload_asset(
        data,
        filename=file.filename or "",
        content_type=file.content_type or "",
    )
    return MediaAssetResponse.model_validate(metadata)


@router.get("/assets/{asset_id}")
async def get_media_asset(
    asset_id: str,
    service: MediaService = Depends(get_media_service),
) -> FileResponse:
    path, mime_type, filename = await service.resolve_asset(asset_id)
    return FileResponse(
        path,
        media_type=mime_type,
        filename=filename,
        content_disposition_type="inline",
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


@router.post("/jobs", response_model=MediaJobResponse, status_code=202)
async def create_media_job(
    payload: MediaJobCreate,
    service: MediaService = Depends(get_media_service),
) -> MediaJobResponse:
    job = await service.create_job(payload)
    return MediaJobResponse.model_validate(job)


@router.get("/jobs", response_model=MediaJobListResponse)
async def list_media_jobs(
    kind: Optional[str] = Query(None, max_length=64),
    status: Optional[str] = Query(None, max_length=32),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    service: MediaService = Depends(get_media_service),
) -> MediaJobListResponse:
    payload = await service.list_jobs(kind=kind, status=status, limit=limit, offset=offset)
    return MediaJobListResponse.model_validate(payload)


@router.get("/jobs/{job_id}", response_model=MediaJobResponse)
async def get_media_job(
    job_id: str,
    service: MediaService = Depends(get_media_service),
) -> MediaJobResponse:
    job = await service.get_job(job_id)
    return MediaJobResponse.model_validate(job)


@router.get("/jobs/{job_id}/events")
async def stream_media_job_events(
    job_id: str,
    service: MediaService = Depends(get_media_service),
) -> StreamingResponse:
    # Resolve existence before the response starts; StreamingResponse cannot
    # turn an in-generator error into a 404 once headers are sent.
    await service.get_job(job_id)
    return StreamingResponse(
        service.event_stream(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/jobs/{job_id}/cancel", response_model=MediaJobResponse)
async def cancel_media_job(
    job_id: str,
    service: MediaService = Depends(get_media_service),
) -> MediaJobResponse:
    job = await service.cancel_job(job_id)
    return MediaJobResponse.model_validate(job)


@router.delete("/jobs/{job_id}", status_code=204, response_class=Response)
async def delete_media_job(
    job_id: str,
    service: MediaService = Depends(get_media_service),
) -> Response:
    await service.delete_job(job_id)
    return Response(status_code=204)


async def _artifact_file(service: MediaService, job_id: str) -> FileResponse:
    path, mime_type = await service.artifact_response(job_id)
    # FileResponse serves Range requests (206 Partial Content) for browser
    # video scrubbing; StreamingResponse would not.
    return FileResponse(
        path,
        media_type=mime_type,
        headers={"Cache-Control": "private, max-age=0, must-revalidate"},
    )


@router.get("/artifacts/{job_id}")
async def get_media_artifact(
    job_id: str,
    service: MediaService = Depends(get_media_service),
) -> FileResponse:
    return await _artifact_file(service, job_id)


@router.head("/artifacts/{job_id}")
async def head_media_artifact(
    job_id: str,
    service: MediaService = Depends(get_media_service),
) -> FileResponse:
    return await _artifact_file(service, job_id)


# Persisted audio results (upload/list/play/delete) share the /api/media mount
# and its management auth; the sub-router owns the /audio-results paths.
router.include_router(audio_router)


__all__ = [
    "get_audio_result_store",
    "get_media_service",
    "reset_audio_result_store",
    "router",
]
