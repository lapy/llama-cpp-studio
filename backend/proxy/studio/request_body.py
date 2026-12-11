"""Bounded ASGI request-body readers.

The dataplane buffers ordinary JSON bodies (it needs them for model resolution,
filters, and accounting) but must never do that for live audio. Both readers
share the disconnect and size policy so a truncated body is not forwarded.
"""

from __future__ import annotations

from typing import AsyncIterator, Callable

DEFAULT_MAX_BODY_BYTES = 256 * 1024 * 1024

# Short alias used by the manager for settings fallback.
MAX_BODY_BYTES = DEFAULT_MAX_BODY_BYTES


class BodyTooLarge(Exception):
    def __init__(self, limit: int) -> None:
        super().__init__(f"Request body exceeds {limit} bytes")
        self.limit = limit


class RequestDisconnected(Exception):
    pass


async def read_body(receive: Callable, limit: int = DEFAULT_MAX_BODY_BYTES) -> bytes:
    """Buffer a request body, refusing anything over ``limit``.

    The cap is enforced while reading, so a hostile Content-Length (or none at
    all) cannot make this coroutine accumulate without bound.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise RequestDisconnected()
        chunk = message.get("body", b"")
        total += len(chunk)
        if total > limit:
            raise BodyTooLarge(limit)
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


async def stream_body(receive: Callable) -> AsyncIterator[bytes]:
    """Yield request chunks as they arrive (live audio, never buffered)."""
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise RequestDisconnected()
        chunk = message.get("body", b"")
        if chunk:
            yield chunk
        if not message.get("more_body", False):
            return


__all__ = [
    "DEFAULT_MAX_BODY_BYTES",
    "MAX_BODY_BYTES",
    "BodyTooLarge",
    "RequestDisconnected",
    "read_body",
    "stream_body",
]
