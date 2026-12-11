"""ASGI response helpers shared by the native proxy dataplane.

Kept outside ``dataplane.py`` because they are a cohesive HTTP-shaping unit
(header filtering, JSON errors, late stream failures) and the dataplane itself
is a budgeted module.
"""

from __future__ import annotations

import json
from typing import Callable

import httpx

from backend.proxy.studio.cors import cors_headers


def safe_upstream_headers(upstream: httpx.Response, *, drop: tuple[str, ...] = ()) -> list:
    """Strip hop-by-hop and upstream CORS headers from a proxied response.

    The daemon is the only CORS authority (Studio proxy issue #85: duplicated
    ``Access-Control-Allow-Origin`` values break strict clients).
    """
    connection_tokens = {
        token.strip().lower()
        for token in upstream.headers.get("connection", "").split(",")
        if token.strip()
    }
    skip = {
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
        *connection_tokens,
    }
    skip.update(drop)
    return [
        (key, value)
        for key, value in upstream.headers.multi_items()
        if key.lower() not in skip and not key.lower().startswith("access-control-")
    ]


async def send_response_start(send: Callable, status: int, headers: list, origin: str) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(key.encode("latin-1"), value.encode("latin-1")) for key, value in headers]
            + cors_headers(origin),
        }
    )


async def json_response(
    send: Callable,
    status: int,
    payload: dict,
    *,
    origin: str = "",
    extra_headers: list | None = None,
) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *(extra_headers or []),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def late_error(send: Callable, status: int, detail: str, started: bool = True) -> None:
    """Report a failure after headers may already have been committed."""
    if started:
        await send({"type": "http.response.body", "body": b"", "more_body": False})
    else:
        await json_response(send, status, {"error": detail})


__all__ = [
    "json_response",
    "late_error",
    "safe_upstream_headers",
    "send_response_start",
]
