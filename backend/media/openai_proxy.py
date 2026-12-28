"""Management-origin pass-through for the OpenAI-style media endpoints.

Studio exposes ``POST /v1/images/generations`` and ``POST /v1/videos/generations``
on both origins:

* the native proxy (port 2000) owns auth, model resolution, model-scope checks
  and the task-vs-plain-forward decision in :class:`StudioDataPlane`;
* the management API (8080/8081, this module) always forwards the request
  verbatim to the native proxy with the internal service credential, exactly
  like ``backend.routes.audio_openai_proxy`` does for audio.

No task resolution or job execution happens here.  A native engine without a
``media_task_handler`` still receives the body unchanged through the same path.
"""

from __future__ import annotations

from typing import AsyncIterator, Iterable

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

from backend.logging_config import get_logger
from backend.proxy.client import get_proxy_port

logger = get_logger(__name__)
router = APIRouter()

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
# Image/video jobs may legitimately run for the manifest timeout, so only
# connection setup is bounded; the native proxy owns the request deadline.
PASSTHROUGH_TIMEOUT = httpx.Timeout(30.0, read=None)
_get_proxy_port = get_proxy_port


def _upstream_base() -> str:
    return f"http://127.0.0.1:{_get_proxy_port()}"


def _filter_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    values = list(headers)
    excluded = set(HOP_BY_HOP)
    for key, value in values:
        if key.lower() == "connection":
            excluded.update(token.strip().lower() for token in value.split(","))
    # The internal credential is always minted here; never forward a
    # client-supplied one (case-insensitive header names).
    excluded.add("x-studio-service-key")
    return {key: value for key, value in values if key.lower() not in excluded}


async def _close_upstream(client: httpx.AsyncClient, upstream: httpx.Response) -> None:
    # Response disconnects cancel the streaming task; cleanup must survive that
    # cancellation so an abandoned connection is not retained.
    with anyio.CancelScope(shield=True):
        try:
            await upstream.aclose()
        except Exception:
            pass
        try:
            await client.aclose()
        except Exception:
            pass


async def _open_upstream(
    request: Request, upstream_path: str
) -> tuple[httpx.AsyncClient, httpx.Response]:
    from backend.inference_auth import internal_service_key

    url = f"{_upstream_base()}{upstream_path}"
    # Keep the client query string byte-for-byte (e.g. ``?model=`` pins).
    query = request.url.query
    if query:
        url = f"{url}?{query}"
    body = await request.body()
    headers = _filter_headers(request.headers.items())
    headers["X-Studio-Service-Key"] = internal_service_key()
    client = httpx.AsyncClient(timeout=PASSTHROUGH_TIMEOUT, trust_env=False)
    try:
        outgoing = client.build_request("POST", url, headers=headers, content=body)
        upstream = await client.send(outgoing, stream=True)
    except BaseException as exc:
        with anyio.CancelScope(shield=True):
            await client.aclose()
        if isinstance(exc, httpx.RequestError):
            logger.warning("media task proxy upstream error for %s: %s", upstream_path, exc)
            raise HTTPException(502, "Media task upstream is unavailable") from exc
        raise
    return client, upstream


def _stream_response(client: httpx.AsyncClient, upstream: httpx.Response) -> StreamingResponse:
    async def chunks() -> AsyncIterator[bytes]:
        try:
            # Raw bytes preserve Content-Encoding (decoding while retaining the
            # header would break downstream clients).
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await _close_upstream(client, upstream)

    return StreamingResponse(
        chunks(),
        status_code=upstream.status_code,
        headers=_filter_headers(upstream.headers.items()),
        background=BackgroundTask(_close_upstream, client, upstream),
    )


async def _forward_media_task(request: Request, upstream_path: str) -> StreamingResponse:
    client, upstream = await _open_upstream(request, upstream_path)
    return _stream_response(client, upstream)


@router.post("/images/generations")
async def proxy_image_generations(request: Request):
    """Forward ``POST /v1/images/generations`` to the native proxy."""
    return await _forward_media_task(request, "/v1/images/generations")


@router.post("/videos/generations")
async def proxy_video_generations(request: Request):
    """Forward ``POST /v1/videos/generations`` to the native proxy."""
    return await _forward_media_task(request, "/v1/videos/generations")


__all__ = ["HOP_BY_HOP", "PASSTHROUGH_TIMEOUT", "_filter_headers", "router"]
