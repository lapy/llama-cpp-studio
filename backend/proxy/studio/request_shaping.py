"""Pure request and route shaping helpers for the native proxy dataplane.

Extracted from the budgeted ``dataplane.py`` so that module stays within its
physical-line budget; behavior is unchanged and the dataplane re-exports the
historical private names for its callers and tests.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import parse_qs, quote, unquote

from backend.proxy.studio import audio_transport
from backend.proxy.studio.filters import apply_request_filters


def json_body(body: bytes) -> dict:
    if not body:
        return {}
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def sequence_scope(body: bytes, path: str) -> str:
    payload = json_body(body)
    n = payload.get("n", 1)
    if isinstance(n, int) and not isinstance(n, bool) and n > 1:
        return "multi_choice"
    if path.endswith("/responses") and (
        payload.get("previous_response_id") or payload.get("conversation")
    ):
        return "stateful"
    prompt = payload.get("prompt")
    if (
        not path.endswith("/chat/completions")
        and isinstance(prompt, list)
        and prompt
        and all(isinstance(item, str) for item in prompt)
    ):
        return "batched_prompts"
    return "single"


def usage_tokens(body: bytes) -> tuple[int, int]:
    """Extract OpenAI usage from JSON or SSE without buffering unbounded output."""
    candidates = [body]
    if body.startswith(b"data:") or b"\ndata:" in body:
        candidates = [
            line[5:].strip()
            for line in body.splitlines()
            if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]")
        ]
    prompt = completion = 0
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (ValueError, UnicodeDecodeError):
            continue
        usage = payload.get("usage") if isinstance(payload, dict) else None
        if not isinstance(usage, dict):
            continue
        prompt = max(prompt, int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0))
        completion = max(
            completion,
            int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        )
    return prompt, completion


def requested_model(scope: dict[str, Any], body: bytes) -> str:
    for key, value in scope.get("headers", []):
        if key.lower() in (b"x-studio-model", b"x-llama-swap-model"):
            return value.decode("utf-8", "replace").strip()
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() == "model" and values:
            return values[0].strip()
    payload = json_body(body)
    return str(payload.get("model") or "").strip() or audio_transport.multipart_model(scope, body)


def requested_stream(body: bytes) -> bool | None:
    """Return the client's explicit ``stream`` intent, or None when absent."""
    if not body:
        return None
    payload = json_body(body)
    value = payload.get("stream")
    return value if isinstance(value, bool) else None


def prepare_body(body: bytes, resolved: Any, requested: str) -> bytes:
    """Apply Studio proxy filter semantics and useModelName to a JSON body."""
    if not body:
        return body
    payload = json_body(body)
    if not payload:
        return body
    if resolved.filters:
        payload = apply_request_filters(
            payload, resolved.filters, resolved.request_name or requested
        )
    if resolved.use_model_name and payload.get("model") != resolved.use_model_name:
        payload["model"] = resolved.use_model_name
    return json.dumps(payload, separators=(",", ":")).encode()


def strip_version_prefix(path: str) -> str:
    """Versionless /v/... routes reach the upstream as /... (Studio proxy #728)."""
    if path.startswith("/v/"):
        return path[len("/v") :]
    if path.startswith("/audioapi/"):
        return path[len("/audioapi") :]
    return path


def model_route(path: str) -> tuple[str, str]:
    prefix = next(
        (
            item
            for item in ("/ui/", "/upstream/", "/audiocpp/", "/comfyui/")
            if path.startswith(item)
        ),
        "",
    )
    if not prefix:
        return "", path
    if prefix in ("/audiocpp/", "/comfyui/"):
        # Fixed-model passthroughs from Studio proxy. Studio has no fixed model;
        # resolve via ?model= or a single registered model in the resolver.
        return "", path[len(prefix) - 1 :]
    rest = path[len(prefix) :]
    encoded_model, separator, suffix = rest.partition("/")
    if not encoded_model:
        return "", path
    return unquote(encoded_model), "/" + suffix if separator else "/"


def rewrite_html_base(body: bytes, model_id: str) -> bytes:
    """Pin relative UI assets and links to this model's proxy namespace."""
    base = f'<base href="/ui/{quote(model_id, safe="")}/">'.encode()
    lower = body.lower()
    start = lower.find(b"<base ")
    if start >= 0:
        end = lower.find(b">", start)
        if end >= 0:
            return body[:start] + base + body[end + 1 :]
    head = lower.find(b"<head")
    if head >= 0:
        end = lower.find(b">", head)
        if end >= 0:
            return body[: end + 1] + base + body[end + 1 :]
    return base + body


__all__ = [
    "json_body",
    "model_route",
    "prepare_body",
    "requested_model",
    "requested_stream",
    "rewrite_html_base",
    "sequence_scope",
    "strip_version_prefix",
    "usage_tokens",
]
