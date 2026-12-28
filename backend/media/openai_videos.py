"""OpenAI-style asynchronous video jobs for media task-generation models.

``POST /v1/videos`` creates a durable Media job immediately and returns an
OpenAI ``Video`` object.  The other endpoints expose the same job:

* ``GET    /v1/videos``                      list recent videos
* ``GET    /v1/videos/{id}``                 retrieve status/progress
* ``GET    /v1/videos/{id}/content``         stream the completed MP4
* ``POST   /v1/videos/{id}/cancel``          cancel an active job (Studio extension)
* ``DELETE /v1/videos/{id}``                 delete a terminal job and its files

The synchronous ``POST /v1/videos/generations`` endpoint stays available.
Everything here is manifest-driven through :mod:`backend.media.openai_tasks`;
no engine id is named in this module.  Video job access is limited to the
inference keys allowed to use the task-generation model that produced it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional
from urllib.parse import parse_qs

from fastapi import HTTPException
from starlette.responses import FileResponse, Response

from backend.data_store import resolve_model_id
from backend.media import openai_tasks

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
VIDEO_PREFIX = "/v1/videos"
_MAX_LIST_LIMIT = 100
_DEFAULT_LIST_LIMIT = 20


@dataclass(frozen=True)
class VideoRouteOutcome:
    """A response for the native dataplane to send, or a file to stream."""

    status_code: int
    payload: Optional[dict[str, Any]] = None
    code: str = ""
    model_id: str = ""
    response: Optional[Response] = None


# --------------------------------------------------------------------------- #
# OpenAI Video object mapping
# --------------------------------------------------------------------------- #


def _epoch(value: Any) -> Optional[int]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp())


def _duration_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _size_text(meta: Mapping[str, Any], params: Mapping[str, Any]) -> str:
    width = meta.get("width")
    height = meta.get("height")
    if (
        isinstance(width, int)
        and not isinstance(width, bool)
        and isinstance(height, int)
        and not isinstance(height, bool)
        and width > 0
        and height > 0
    ):
        return f"{width}x{height}"
    explicit = params.get("size")
    return explicit if isinstance(explicit, str) else ""


def _video_status(raw: Any) -> str:
    if raw == "completed":
        return "completed"
    if raw in ("failed", "cancelled"):
        return "failed"
    if raw in ("evicting_gpus", "running", "postprocessing"):
        return "in_progress"
    return "queued"


def _progress_percent(job: Mapping[str, Any]) -> int:
    raw = str(job.get("status") or "")
    if raw == "completed":
        return 100
    if raw in ("failed", "cancelled", "queued"):
        return 0
    progress = job.get("progress") if isinstance(job.get("progress"), Mapping) else {}
    step = progress.get("step")
    total = progress.get("total_steps")
    if (
        isinstance(step, int)
        and not isinstance(step, bool)
        and isinstance(total, int)
        and not isinstance(total, bool)
        and total > 0
    ):
        return max(0, min(100, int(round(100 * step / total))))
    stage = str(progress.get("stage") or "")
    if raw == "postprocessing" or stage in ("muxing", "postprocessing", "saving"):
        return 95
    if stage in ("loading", "load"):
        return 5
    if raw in ("evicting_gpus", "running"):
        return 5
    return 0


def video_job_object(job: Mapping[str, Any], *, model_id: str = "") -> dict[str, Any]:
    """Serialize a Media job as an OpenAI ``Video`` object.

    Extra Studio fields (``job_id``, ``artifact_url``, ``media_meta``) are
    additive; standard clients ignore them.  A cancelled Media job is exposed
    as ``failed`` with an error code because OpenAI's Video status has no
    separate cancelled state.
    """
    raw_status = str(job.get("status") or "")
    params = job.get("params") if isinstance(job.get("params"), Mapping) else {}
    meta = job.get("media_meta") if isinstance(job.get("media_meta"), Mapping) else {}
    error: Optional[dict[str, Any]] = None
    if raw_status == "failed":
        error = {
            "code": "generation_failed",
            "message": str(job.get("error") or "Video generation failed"),
            "type": "server_error",
        }
    elif raw_status == "cancelled":
        error = {
            "code": "cancelled",
            "message": str(job.get("error") or "Video generation was cancelled"),
            "type": "invalid_request_error",
        }
    payload: dict[str, Any] = {
        "id": str(job.get("id") or ""),
        "object": "video",
        "model": model_id,
        "status": _video_status(raw_status),
        "progress": _progress_percent(job),
        "created_at": _epoch(job.get("created_at")) or 0,
        "completed_at": (
            _epoch(job.get("finished_at"))
            if raw_status in ("completed", "failed", "cancelled")
            else None
        ),
        "seconds": _duration_text(params.get("duration")),
        "size": _size_text(meta, params),
        "prompt": params.get("prompt") if isinstance(params.get("prompt"), str) else None,
        "error": error,
        # Additive Studio fields.
        "job_id": str(job.get("id") or ""),
        "media_meta": dict(meta) if meta else None,
        "artifact_url": job.get("artifact_url"),
    }
    return payload


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


def _error(
    status_code: int,
    code: str,
    message: str,
    *,
    error_type: Optional[str] = None,
    job_id: Optional[str] = None,
    detail: Any = None,
) -> VideoRouteOutcome:
    if error_type is None:
        if status_code == 404:
            error_type = "not_found_error"
        elif status_code < 500:
            error_type = "invalid_request_error"
        else:
            error_type = "server_error"
    payload: dict[str, Any] = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
            "param": None,
        }
    }
    if detail is not None:
        payload["detail"] = detail
    if job_id:
        payload["job_id"] = job_id
    return VideoRouteOutcome(status_code, payload, code)


def _from_media_task_error(exc: Any) -> VideoRouteOutcome:
    error_type = "server_error" if exc.status_code >= 500 else "invalid_request_error"
    payload: dict[str, Any] = {
        "error": {
            "message": str(exc.error),
            "type": error_type,
            "code": str(exc.code),
            "param": None,
        }
    }
    if exc.detail is not None:
        payload["detail"] = exc.detail
    if exc.job_id:
        payload["job_id"] = exc.job_id
    return VideoRouteOutcome(exc.status_code, payload, str(exc.code))


def _from_http_error(exc: HTTPException, *, default_code: str = "video_error") -> VideoRouteOutcome:
    status = int(exc.status_code)
    message = openai_tasks._detail_message(exc.detail)
    code = default_code
    if status == 404:
        code = "video_not_found"
    elif status == 409:
        code = "video_conflict"
    return _error(status, code, message, detail=exc.detail)


# --------------------------------------------------------------------------- #
# Task-model resolution and access control
# --------------------------------------------------------------------------- #


def _list_models(models: Optional[list[Mapping[str, Any]]]) -> list[Mapping[str, Any]]:
    rows = models if models is not None else list(openai_tasks.get_store().list_models() or [])
    return [row for row in rows if isinstance(row, Mapping)]


def _video_models(
    models: Optional[list[Mapping[str, Any]]],
    manifests: Any = None,
) -> list[tuple[str, Any]]:
    """Return ``(model_id, MediaTaskPlan)`` for every configured video task model."""
    rows = _list_models(models)
    found: list[tuple[str, Any]] = []
    for row in rows:
        model_id = resolve_model_id(row)
        if not model_id:
            continue
        marker = row.get("task_generation")
        if isinstance(marker, Mapping) and marker.get("kind") not in (None, "video"):
            continue
        try:
            plan = openai_tasks.resolve_media_task(
                model_id, "video", manifests=manifests, models=rows
            )
        except openai_tasks.MediaTaskError:
            continue
        if plan is not None:
            found.append((model_id, plan))
    return found


def _job_matches(job: Mapping[str, Any], plan: Any) -> bool:
    return str(job.get("engine_id") or "") == str(plan.handler_engine_id) and str(
        job.get("preset_id") or ""
    ) == str(plan.preset_id)


def _identity_has_inference_scope(identity: Optional[Mapping[str, Any]]) -> bool:
    if identity is None:
        return True
    if identity.get("internal") or identity.get("anonymous"):
        return True
    return "inference" in (identity.get("scopes") or ["inference"])


def _identity_allows(identity: Optional[Mapping[str, Any]], model_id: str) -> bool:
    if identity is None:
        return True
    if identity.get("internal") or identity.get("anonymous"):
        return True
    allowed = identity.get("models") or []
    return not allowed or model_id in allowed


def _matching_video_model(
    job: Mapping[str, Any],
    video_models: list[tuple[str, Any]],
    identity: Optional[Mapping[str, Any]],
) -> Optional[str]:
    for model_id, plan in video_models:
        if _job_matches(job, plan) and _identity_allows(identity, model_id):
            return model_id
    return None


async def _get_job(service: Any, video_id: str) -> Optional[dict[str, Any]]:
    if not isinstance(video_id, str) or not JOB_ID_RE.fullmatch(video_id):
        return None
    try:
        job = await service.get_job(video_id)
    except HTTPException:
        return None
    if not isinstance(job, Mapping) or job.get("kind") != "video":
        return None
    return dict(job)


# --------------------------------------------------------------------------- #
# Create (POST /v1/videos)
# --------------------------------------------------------------------------- #


async def create_video_task(
    *,
    model_id: str,
    requested_model: str,
    body: Any,
    service: Any = None,
    manifests: Any = None,
    models: Optional[list[Mapping[str, Any]]] = None,
) -> Optional[VideoRouteOutcome]:
    """Create a video job and return its OpenAI ``Video`` object immediately.

    Returns ``None`` when the model has no media-task handler, so the caller
    can continue with the plain-forward path for native video-serving models.
    """
    try:
        record = openai_tasks._find_model_record(model_id, models)
        marker = record.get("task_generation") if isinstance(record, Mapping) else None
        if isinstance(marker, Mapping) and marker.get("kind") not in (None, "video"):
            return _error(
                400,
                "task_generation_kind_mismatch",
                "This task-generation model does not declare the video task",
            )
        plan = openai_tasks.resolve_media_task(
            model_id,
            "video",
            manifests=manifests,
            models=models,
            requested_model=requested_model,
        )
        if plan is None:
            return None
        payload = openai_tasks.parse_media_task_body(body)
        if payload.get("input_reference") is not None:
            return _error(
                400,
                "unsupported_input_reference",
                "input_reference is not supported for this task-generation model; "
                "upload reference images with POST /api/media/assets and pass ref_asset_ids",
            )
        mapped = openai_tasks.map_media_task_request(plan, body)
        task_service = service if service is not None else openai_tasks.get_media_service()
        try:
            job = await task_service.create_job(mapped.job)
        except HTTPException as exc:
            raise openai_tasks._error_from_service(exc) from None
        if not isinstance(job, Mapping) or not job.get("id"):
            raise openai_tasks.MediaTaskError(502, "media_task_failed", "Media job was not created")
        return VideoRouteOutcome(
            200,
            video_job_object(job, model_id=plan.model_id),
            model_id=plan.model_id,
        )
    except openai_tasks.MediaTaskError as exc:
        return _from_media_task_error(exc)


# --------------------------------------------------------------------------- #
# Resource routes (list / retrieve / content / cancel / delete)
# --------------------------------------------------------------------------- #


def parse_video_resource(method: str, path: str) -> Optional[tuple[str, Optional[str]]]:
    """Classify a ``/v1/videos`` resource route; None leaves it to other paths."""
    if path == VIDEO_PREFIX:
        return ("list", None) if method == "GET" else None
    if not path.startswith(VIDEO_PREFIX + "/"):
        return None
    tail = path[len(VIDEO_PREFIX) + 1 :]
    if tail == "generations":
        return None
    parts = tail.split("/")
    if len(parts) == 1:
        if method in ("GET", "HEAD"):
            return ("retrieve", parts[0])
        if method == "DELETE":
            return ("delete", parts[0])
    if len(parts) == 2 and parts[1] == "content" and method in ("GET", "HEAD"):
        return ("content", parts[0])
    if len(parts) == 2 and parts[1] == "cancel" and method == "POST":
        return ("cancel", parts[0])
    if method in ("GET", "HEAD", "POST", "DELETE"):
        return ("unsupported", None)
    return None


def _list_query(query: Any) -> tuple[int, str, str]:
    params = parse_qs(
        "" if query is None else (query.decode() if isinstance(query, bytes) else str(query))
    )
    raw_limit = (params.get("limit") or [_DEFAULT_LIST_LIMIT])[0]
    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        raise ValueError("limit must be an integer between 0 and 100") from None
    if limit < 0 or limit > _MAX_LIST_LIMIT:
        raise ValueError("limit must be an integer between 0 and 100")
    order = (params.get("order") or ["desc"])[0]
    if order not in ("asc", "desc"):
        raise ValueError("order must be 'asc' or 'desc'")
    after = (params.get("after") or [""])[0]
    return limit, order, after


async def _all_video_jobs(service: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while offset < 10000:
        page = await service.list_jobs(kind="video", limit=100, offset=offset)
        items = page.get("items", []) if isinstance(page, Mapping) else []
        rows.extend(dict(item) for item in items if isinstance(item, Mapping))
        if len(items) < 100:
            break
        offset += 100
    return rows


async def _list_videos(
    *,
    query: Any,
    identity: Optional[Mapping[str, Any]],
    service: Any,
    models: Optional[list[Mapping[str, Any]]],
    manifests: Any,
) -> VideoRouteOutcome:
    if not _identity_has_inference_scope(identity):
        return _error(403, "model_or_scope_forbidden", "Key lacks inference permission")
    try:
        limit, order, after = _list_query(query)
    except ValueError as exc:
        return _error(400, "invalid_query", str(exc))
    video_models = _video_models(models, manifests)
    allowed = [
        (model_id, plan) for model_id, plan in video_models if _identity_allows(identity, model_id)
    ]
    try:
        rows = await _all_video_jobs(service)
    except HTTPException as exc:
        return _from_http_error(exc)
    rows = [row for row in rows if any(_job_matches(row, plan) for _mid, plan in allowed)]
    rows.sort(key=lambda row: (str(row.get("created_at") or ""), str(row.get("id") or "")))
    if order == "desc":
        rows.reverse()
    if after:
        ids = [str(row.get("id") or "") for row in rows]
        if after not in ids:
            return _error(400, "invalid_after", "after does not identify an available video")
        rows = rows[ids.index(after) + 1 :]
    page_rows = rows[:limit]
    data = []
    for row in page_rows:
        model_id = _matching_video_model(row, allowed, identity) or ""
        data.append(video_job_object(row, model_id=model_id))
    first_id = data[0]["id"] if data else None
    last_id = data[-1]["id"] if data else None
    return VideoRouteOutcome(
        200,
        {
            "object": "list",
            "data": data,
            "first_id": first_id,
            "last_id": last_id,
            "has_more": len(rows) > len(page_rows),
        },
    )


async def _retrieve_video(
    *,
    video_id: str,
    identity: Optional[Mapping[str, Any]],
    service: Any,
    models: Optional[list[Mapping[str, Any]]],
    manifests: Any,
    content: bool,
    query: Any = b"",
) -> VideoRouteOutcome:
    if not _identity_has_inference_scope(identity):
        return _error(403, "model_or_scope_forbidden", "Key lacks inference permission")
    job = await _get_job(service, video_id)
    if job is None:
        return _error(404, "video_not_found", f"Video {video_id!r} was not found")
    allowed_models = _video_models(models, manifests)
    model_id = _matching_video_model(job, allowed_models, identity)
    if model_id is None:
        return _error(404, "video_not_found", f"Video {video_id!r} was not found")
    if content:
        params = parse_qs(
            "" if query is None else (query.decode() if isinstance(query, bytes) else str(query))
        )
        variant = (params.get("variant") or ["video"])[0]
        if variant != "video":
            return _error(
                400,
                "unsupported_video_variant",
                "Only variant=video is available for this video",
                error_type="invalid_request_error",
            )
        if job.get("status") != "completed":
            return _error(
                409,
                "video_not_ready",
                "Video content is available only after generation completes",
                error_type="invalid_request_error",
                job_id=video_id,
            )
        try:
            path, mime_type = await service.artifact_response(video_id)
        except HTTPException as exc:
            return _from_http_error(exc, default_code="video_not_ready")
        response = FileResponse(
            str(path),
            media_type=mime_type or "video/mp4",
            headers={"Cache-Control": "private, max-age=0, must-revalidate"},
        )
        return VideoRouteOutcome(200, None, "", model_id, response)
    return VideoRouteOutcome(200, video_job_object(job, model_id=model_id), "", model_id)


async def _cancel_video(
    *,
    video_id: str,
    identity: Optional[Mapping[str, Any]],
    service: Any,
    models: Optional[list[Mapping[str, Any]]],
    manifests: Any,
) -> VideoRouteOutcome:
    if not _identity_has_inference_scope(identity):
        return _error(403, "model_or_scope_forbidden", "Key lacks inference permission")
    job = await _get_job(service, video_id)
    if job is None:
        return _error(404, "video_not_found", f"Video {video_id!r} was not found")
    allowed_models = _video_models(models, manifests)
    model_id = _matching_video_model(job, allowed_models, identity)
    if model_id is None:
        return _error(404, "video_not_found", f"Video {video_id!r} was not found")
    try:
        cancelled = await service.cancel_job(video_id)
    except HTTPException as exc:
        return _from_http_error(exc, default_code="video_not_cancelled")
    return VideoRouteOutcome(200, video_job_object(cancelled, model_id=model_id), "", model_id)


async def _delete_video(
    *,
    video_id: str,
    identity: Optional[Mapping[str, Any]],
    service: Any,
    models: Optional[list[Mapping[str, Any]]],
    manifests: Any,
) -> VideoRouteOutcome:
    if not _identity_has_inference_scope(identity):
        return _error(403, "model_or_scope_forbidden", "Key lacks inference permission")
    job = await _get_job(service, video_id)
    if job is None:
        return _error(404, "video_not_found", f"Video {video_id!r} was not found")
    allowed_models = _video_models(models, manifests)
    if _matching_video_model(job, allowed_models, identity) is None:
        return _error(404, "video_not_found", f"Video {video_id!r} was not found")
    if job.get("status") not in ("completed", "failed", "cancelled"):
        return _error(
            409,
            "video_not_terminal",
            "An active video must be cancelled before it can be deleted",
            error_type="invalid_request_error",
            job_id=video_id,
        )
    try:
        await service.delete_job(video_id)
    except HTTPException as exc:
        return _from_http_error(exc, default_code="video_not_deleted")
    return VideoRouteOutcome(
        200,
        {"id": video_id, "object": "video.deleted", "deleted": True},
    )


async def handle_video_resource_route(
    *,
    method: str,
    path: str,
    query: Any,
    identity: Optional[Mapping[str, Any]],
    service: Any = None,
    models: Optional[list[Mapping[str, Any]]] = None,
    manifests: Any = None,
) -> Optional[VideoRouteOutcome]:
    """Handle list/retrieve/content/cancel/delete routes; None is not ours."""
    parsed = parse_video_resource(method, path)
    if parsed is None:
        return None
    action, video_id = parsed
    if action == "unsupported":
        return _error(
            404,
            "unsupported_video_operation",
            "This video operation is not supported for task-generation models",
            error_type="not_found_error",
        )
    task_service = service if service is not None else openai_tasks.get_media_service()
    if action == "list":
        return await _list_videos(
            query=query,
            identity=identity,
            service=task_service,
            models=models,
            manifests=manifests,
        )
    assert video_id is not None
    if action == "retrieve":
        return await _retrieve_video(
            video_id=video_id,
            identity=identity,
            service=task_service,
            models=models,
            manifests=manifests,
            content=False,
        )
    if action == "content":
        return await _retrieve_video(
            video_id=video_id,
            identity=identity,
            service=task_service,
            models=models,
            manifests=manifests,
            content=True,
            query=query,
        )
    if action == "cancel":
        return await _cancel_video(
            video_id=video_id,
            identity=identity,
            service=task_service,
            models=models,
            manifests=manifests,
        )
    return await _delete_video(
        video_id=video_id,
        identity=identity,
        service=task_service,
        models=models,
        manifests=manifests,
    )


async def handle_video_task_route(
    *,
    method: str,
    path: str,
    resolved: Any,
    requested: str,
    body: Any,
    service: Any = None,
    models: Optional[list[Mapping[str, Any]]] = None,
    manifests: Any = None,
) -> Optional[VideoRouteOutcome]:
    """Handle ``POST /v1/videos`` creation and reject serving-route task models."""
    if method == "POST" and path == VIDEO_PREFIX:
        outcome = await create_video_task(
            model_id=resolved.model_id,
            requested_model=requested,
            body=body,
            service=service,
            models=models,
            manifests=manifests,
        )
        if outcome is not None:
            return outcome
    if getattr(resolved, "task_generation", False):
        return VideoRouteOutcome(
            400,
            {
                "error": "This task-generation model runs through Media or the OpenAI "
                "media endpoints, not the serving runtime",
                "code": "task_generation_model_requires_media_endpoint",
            },
            "task_generation_model_requires_media_endpoint",
        )
    return None


async def handle_task_route(
    *,
    method: str,
    path: str,
    resolved: Any,
    requested: str,
    body: Any,
    service: Any = None,
    models: Optional[list[Mapping[str, Any]]] = None,
    manifests: Any = None,
) -> Optional[Any]:
    """Handle synchronous media-task routes, then async video create/guard."""
    sync_outcome = await openai_tasks.handle_sync_media_route(
        method=method,
        path=path,
        model_id=resolved.model_id,
        requested_model=requested,
        body=body,
        service=service,
        models=models,
        manifests=manifests,
    )
    if sync_outcome is not None:
        return sync_outcome
    return await handle_video_task_route(
        method=method,
        path=path,
        resolved=resolved,
        requested=requested,
        body=body,
        service=service,
        models=models,
        manifests=manifests,
    )


async def send_video_response(
    outcome: VideoRouteOutcome,
    *,
    scope: Any,
    receive: Any,
    send: Any,
    origin: Optional[str],
    trace: dict[str, Any],
) -> None:
    """Send a video route outcome through the native dataplane's send path."""
    from backend.proxy.studio.responses import json_response

    code = getattr(outcome, "code", "")
    model_id = getattr(outcome, "model_id", "")
    response = getattr(outcome, "response", None)
    if code:
        trace["error"] = code
    if model_id:
        trace["model"] = model_id
        trace.setdefault("requested_model", model_id)
    if response is not None:
        await response(scope, receive, send)
    else:
        await json_response(send, outcome.status_code, outcome.payload or {}, origin=origin)


__all__ = [
    "JOB_ID_RE",
    "VIDEO_PREFIX",
    "VideoRouteOutcome",
    "create_video_task",
    "handle_task_route",
    "handle_video_resource_route",
    "handle_video_task_route",
    "parse_video_resource",
    "send_video_response",
    "video_job_object",
]
