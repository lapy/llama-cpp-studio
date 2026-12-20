"""Upstream audio.cpp OpenAPI contract discovery (audio.cpp#1486).

audio.cpp publishes its server surface as an OpenAPI 3.1 document at
``GET /openapi.json`` (source ``app/server/server_contract.json``, embedded in
the binary; 0xShug0/audio.cpp#1486). OpenAPI is the only contract format Studio
accepts: the product does not support legacy audio.cpp versions or a hand
written ``{"operations": [...]}`` document. The machine-readable-contract issue
audio.cpp#852 was closed by #1486 plus #1722, which adds per-model discovery
flags to ``GET /v1/models`` and build identity to ``GET /health``.
:func:`fetch_upstream_models` and :func:`fetch_upstream_health` are the typed
readers for that live-server surface.

:func:`fetch_upstream_contract` reads the embedded source from the recorded
checkout/install roots (``app/server/server_contract.json``, or a release
prebuilt's ``server_contract.json``) and probes ``{base_url}/openapi.json`` only
when a live server URL is supplied. There is no feature flag, CLI probe, or
custom-document fallback: a version without a usable OpenAPI document is
unsupported and composition fails explicitly
(``AudioContractUnavailable`` in :mod:`backend.engines.audio_cpp.integration.composer`).

A discovered document is returned as
``{"openapi": payload, "schema": OPENAPI_CONTRACT_SCHEMA, "source": ...}``.
:func:`normalize_openapi_contract` turns it into the deterministic
operations/schemas shape persisted with the composed contract. Every failure
mode (no binary, missing file, timeout, malformed JSON, non-3.1 document,
missing ``paths``) returns ``None``; discovery never raises and never installs,
builds, activates, or changes engine state.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

from backend.logging_config import get_logger

logger = get_logger(__name__)

#: Marker carried by an OpenAPI wrapper document. ``schema`` names the upstream
#: contract family, not the OpenAPI patch version in the payload.
OPENAPI_CONTRACT_SCHEMA = "audio-cpp.openapi/3.1"

#: Probe budget. Contract detection is a diagnostic, not a scan; it must never
#: hold a route open for the usual engine-probe timeout.
_PROBE_TIMEOUT_SECONDS = 5.0

#: Well-known checkout/install locations, in probe order.
#: ``app/server/server_contract.json`` is the embedded OpenAPI source shipped by
#: 0xShug0/audio.cpp#1486; a release prebuilt writes the same document to its
#: install root as ``server_contract.json``.
UPSTREAM_CONTRACT_FILE_CANDIDATES = (
    "app/server/server_contract.json",
    "server_contract.json",
)

#: OpenAPI HTTP methods Studio projects into normalized operations. Order is
#: fixed so parsed output is deterministic.
_OPENAPI_METHODS = ("GET", "POST", "PUT", "DELETE", "PATCH")

#: Bound on the component schemas persisted with a normalized upstream
#: contract. Studio collects only components its documented operations reach
#: (transitively), never the whole ``components.schemas`` map.
_MAX_REFERENCED_SCHEMAS = 200

#: JSON Pointer prefix that identifies a component schema in a ``$ref``.
_COMPONENT_SCHEMA_REF_PREFIX = "#/components/schemas/"

#: ``/health`` fields Studio is allowed to expose from the upstream server.
_HEALTH_FIELDS = ("version", "git", "git_date", "backend", "models", "ui", "ui_management")

#: Query audio.cpp#1722 added to ``GET /v1/models``. Every flag is independent;
#: Studio requests all four so a live server returns configured session options,
#: declared request/session option metadata, and the resolved model spec when
#: its build supports them. Older servers ignore unknown flags.
_MODEL_DISCOVERY_QUERY = (
    "include_session_options=true&include_params=true&include_session_params=true&include_spec=true"
)


def fetch_upstream_contract(
    version_row: Optional[dict] = None,
    *,
    base_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return the upstream OpenAPI 3.1 document for this engine version, or ``None``.

    Reads the embedded source ``app/server/server_contract.json`` (or a
    prebuilt install's ``server_contract.json``) from the recorded
    checkout/install roots, and probes ``{base_url}/openapi.json`` only when a
    live server URL is supplied. OpenAPI discovery is always on; there is no
    flag and no custom-contract fallback.

    Returns ``{"openapi": payload, "schema": OPENAPI_CONTRACT_SCHEMA,
    "source": ...}`` for a usable document. Every failure mode returns
    ``None``; this function never raises.
    """
    row = version_row if isinstance(version_row, dict) else {}
    document = _read_known_contract_file(row)
    if document is not None:
        return document
    if base_url:
        return _fetch_openapi_over_http(base_url)
    return None


def normalize_openapi_contract(payload: Any) -> Optional[Dict[str, Any]]:
    """Normalize an upstream OpenAPI 3.1 document into Studio's persisted shape.

    Accepts the adapter's normalized wrapper (``{"openapi": doc, ...}``) or a
    bare OpenAPI document. Returns ``None`` when the payload is not OpenAPI 3.1
    or documents no ``paths``.

    The result carries everything later routing needs without re-reading the
    upstream file:

    - ``schema``/``openapi``/``info`` identity plus ``path_count``/
      ``operation_count``;
    - one entry per documented path and :data:`_OPENAPI_METHODS`, with request
      encodings, parameters, request body, response content, and
      ``x-sse-events`` schemas; ``$ref`` strings are preserved verbatim;
    - every component schema those entries reference, transitively, bounded by
      :data:`_MAX_REFERENCED_SCHEMAS` (missing refs are ignored);
    - ``schema_hash`` over the operations and schemas, for fingerprinting.

    Operation identity is document-derived: the documented ``operationId`` when
    present, otherwise ``http:<METHOD> <path>``. Studio does not compare the
    document with its internal operation table here.

    Ordering is deterministic (sorted paths, fixed method order) and a
    malformed document, path item, operation, or schema is degraded or skipped
    instead of raising.
    """
    document = _openapi_document(payload)
    if document is None:
        return None
    paths = document.get("paths")
    if not isinstance(paths, dict) or not paths:
        return None

    components = document.get("components")
    raw_component_schemas = components.get("schemas") if isinstance(components, dict) else None
    component_schemas = raw_component_schemas if isinstance(raw_component_schemas, dict) else {}

    operations: List[Dict[str, Any]] = []
    for native_path in sorted(path for path in paths if isinstance(path, str)):
        path_item = paths[native_path]
        if not isinstance(path_item, dict):
            continue
        for method in _OPENAPI_METHODS:
            raw_operation = _openapi_operation(path_item, method)
            if raw_operation is None:
                continue
            operations.append(
                _normalized_openapi_operation(native_path, method, path_item, raw_operation)
            )

    schemas = _referenced_component_schemas(operations, component_schemas)
    raw_info = document.get("info")
    info = raw_info if isinstance(raw_info, dict) else {}
    normalized: Dict[str, Any] = {
        "schema": OPENAPI_CONTRACT_SCHEMA,
        "openapi": str(document.get("openapi") or "").strip(),
        "info": {
            "title": str(info.get("title") or "").strip(),
            "version": str(info.get("version") or "").strip(),
        },
        "path_count": len(paths),
        "operation_count": len(operations),
        "operations": operations,
        "schemas": schemas,
    }
    normalized["schema_hash"] = _contract_schema_hash(operations, schemas)
    return normalized


def fetch_upstream_health(base_url: Optional[str]) -> Optional[Dict[str, Any]]:
    """Read the upstream ``/health`` subset Studio cares about, or ``None``.

    audio.cpp#1486 added ``version``, ``git``, and ``git_date`` to the existing
    ``backend``/``models``/``ui``/``ui_management`` fields. Only that subset is
    returned; any other field is dropped. HTTP, non-JSON, or non-object
    responses return ``None`` and never raise. Intended for diagnostics and
    tests; the normal Studio path does not poll it.
    """
    text = str(base_url or "").strip()
    if not text:
        return None
    payload = _http_get_json(f"{text.rstrip('/')}/health")
    if not isinstance(payload, dict):
        return None
    return {field: payload[field] for field in _HEALTH_FIELDS if field in payload}


def fetch_upstream_models(base_url: Optional[str]) -> Optional[List[Dict[str, Any]]]:
    """Read audio.cpp's live model discovery entries, or ``None``.

    Calls ``GET {base_url}/v1/models`` with the four discovery flags introduced
    by audio.cpp#1722 (the final piece of audio.cpp#852): configured
    ``session_options``, declared ``params``/``session_params`` (enum presets
    expanded by the server), and the complete resolved ``spec`` when available.
    A server predating #1722 ignores the unknown flags and returns its basic
    entries, so callers must treat the optional fields as additive.

    Entries are returned as the server sent them (unknown fields preserved,
    non-object rows skipped); ``None`` means the URL was empty or the request,
    JSON decoding, or ``{"data": [...]}`` envelope failed. This function never
    raises. Intended for live-server discovery and validation: Studio's offline
    scans run without a server process and read the installed ``model_specs``
    tree (or the configured ``model_spec_override``), which is the same v1 spec
    the server resolves.
    """
    text = str(base_url or "").strip()
    if not text:
        return None
    payload = _http_get_json(f"{text.rstrip('/')}/v1/models?{_MODEL_DISCOVERY_QUERY}")
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return None
    return [dict(item) for item in payload["data"] if isinstance(item, dict)]


def _fetch_openapi_over_http(base_url: Any) -> Optional[Dict[str, Any]]:
    base = str(base_url or "").strip()
    if not base:
        return None
    url = f"{base.rstrip('/')}/openapi.json"
    payload = _http_get_json(url)
    if payload is None:
        return None
    document = _contract_document(payload, source=url)
    if document is None:
        logger.debug("audio.cpp %s is not a usable OpenAPI 3.1 document", url)
    return document


def _http_get_json(url: str) -> Any:
    """GET *url* and decode JSON with the short probe budget; never raises."""
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=_PROBE_TIMEOUT_SECONDS) as response:
            raw = response.read()
    except Exception as exc:
        logger.debug("audio.cpp HTTP probe failed for %s: %s", url, exc)
        return None
    try:
        return json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
    except (TypeError, ValueError):
        logger.debug("audio.cpp HTTP probe returned non-JSON from %s", url)
        return None


def _read_known_contract_file(row: dict) -> Optional[Dict[str, Any]]:
    for root in _candidate_roots(row):
        for relative in UPSTREAM_CONTRACT_FILE_CANDIDATES:
            path = os.path.join(root, relative)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError) as exc:
                logger.debug("audio.cpp upstream contract file unreadable at %s: %s", path, exc)
                continue
            document = _contract_document(payload, source=os.path.normpath(path))
            if document is not None:
                return document
    return None


def _contract_document(payload: Any, *, source: str) -> Optional[Dict[str, Any]]:
    """Wrap a usable OpenAPI 3.1 document; return ``None`` for anything else.

    A document without ``paths`` cannot describe the server surface, so it is
    not a usable contract. A legacy custom ``{"operations": [...]}`` document
    is not OpenAPI and is rejected here.
    """
    if not _looks_like_openapi(payload):
        return None
    paths = payload.get("paths")
    if not isinstance(paths, dict) or not paths:
        return None
    return {
        "openapi": payload,
        "schema": OPENAPI_CONTRACT_SCHEMA,
        "source": source,
    }


def _looks_like_openapi(payload: Any) -> bool:
    """True for an OpenAPI 3.1 document (the only supported contract family)."""
    if not isinstance(payload, dict):
        return False
    version = payload.get("openapi")
    return isinstance(version, str) and version.strip().startswith("3.1")


def _openapi_document(payload: Any) -> Optional[dict]:
    """Return the bare OpenAPI document from a wrapper or a raw document."""
    if not isinstance(payload, dict):
        return None
    wrapped = payload.get("openapi")
    if isinstance(wrapped, dict):
        payload = wrapped
    if not _looks_like_openapi(payload):
        return None
    return payload


def _openapi_operation(path_item: dict, method: str) -> Optional[dict]:
    """Return the operation object for *method* (OpenAPI keys are lowercase)."""
    for key in (method.lower(), method):
        candidate = path_item.get(key)
        if isinstance(candidate, dict):
            return candidate
    return None


def _normalized_openapi_operation(
    native_path: str, method: str, path_item: dict, raw_operation: dict
) -> Dict[str, Any]:
    """One deterministic operation entry for :func:`normalize_openapi_contract`."""
    raw_operation_id = str(raw_operation.get("operationId") or "").strip()
    request_body = _normalized_request_body(raw_operation)
    response_content = _normalized_response_content(raw_operation)
    return {
        "id": raw_operation_id or f"http:{method} {native_path}",
        "operation_id": raw_operation_id or None,
        "method": method,
        "native_path": native_path,
        "studio_path": native_path,
        "summary": str(raw_operation.get("summary") or "").strip(),
        "tags": _string_list(raw_operation.get("tags")),
        "encodings": sorted(request_body["content"]) if request_body else [],
        "responses": sorted(response_content),
        "parameters": _normalized_parameters(path_item, raw_operation),
        "request_body": request_body,
        "response_content": response_content,
        "sse_events": _sse_event_schemas(raw_operation),
        "provenance": "upstream",
    }


def _normalized_parameters(path_item: dict, operation: dict) -> List[Dict[str, Any]]:
    """Path-item parameters then operation parameters, in documented order."""
    parameters: List[Dict[str, Any]] = []
    for source in (path_item.get("parameters"), operation.get("parameters")):
        if not isinstance(source, list):
            continue
        for item in source:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            location = str(item.get("in") or "").strip()
            if not name or not location:
                continue
            schema = item.get("schema")
            parameters.append(
                {
                    "name": name,
                    "in": location,
                    "required": bool(item.get("required")),
                    "schema": schema if isinstance(schema, dict) else {},
                    "description": str(item.get("description") or "").strip(),
                }
            )
    return parameters


def _normalized_request_body(operation: dict) -> Optional[Dict[str, Any]]:
    raw = operation.get("requestBody")
    if not isinstance(raw, dict):
        return None
    content = raw.get("content")
    if not isinstance(content, dict):
        return None
    return {
        "required": bool(raw.get("required")),
        "content": _schema_content_map(content),
    }


def _normalized_response_content(operation: dict) -> Dict[str, Dict[str, Any]]:
    raw = operation.get("responses")
    if not isinstance(raw, dict):
        return {}
    content: Dict[str, Dict[str, Any]] = {}
    for key in sorted(raw, key=lambda item: str(item)):
        status = str(key).strip()
        if not status:
            continue
        response = raw[key]
        body = response.get("content") if isinstance(response, dict) else None
        content[status] = _schema_content_map(body)
    return content


def _schema_content_map(raw: Any) -> Dict[str, Any]:
    """Media type -> schema, preserving ``$ref`` strings as documented."""
    content: Dict[str, Any] = {}
    if not isinstance(raw, dict):
        return content
    for key in sorted(raw, key=lambda item: str(item)):
        media = str(key).strip()
        if not media:
            continue
        entry = raw[key]
        schema = entry.get("schema") if isinstance(entry, dict) else None
        content[media] = schema if isinstance(schema, dict) else {}
    return content


def _sse_event_schemas(operation: dict) -> List[Dict[str, Any]]:
    """The ``x-sse-events`` schemas (list form, or a name->schema mapping)."""
    raw = operation.get("x-sse-events")
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        return [
            raw[key]
            for key in sorted(raw, key=lambda item: str(item))
            if isinstance(raw[key], dict)
        ]
    return []


def _referenced_component_schemas(
    operations: List[Dict[str, Any]], component_schemas: dict
) -> Dict[str, Any]:
    """Collect the schemas *operations* reference, transitively, in order."""
    schemas: Dict[str, Any] = {}
    pending: List[str] = []
    queued: set[str] = set()
    for name in _iter_schema_refs(operations):
        if name not in queued:
            queued.add(name)
            pending.append(name)
    index = 0
    while index < len(pending) and len(schemas) < _MAX_REFERENCED_SCHEMAS:
        name = pending[index]
        index += 1
        if name in schemas:
            continue
        schema = component_schemas.get(name)
        if not isinstance(schema, dict):
            continue  # Missing or malformed component: refs stay untouched.
        schemas[name] = schema
        for nested in _iter_schema_refs(schema):
            if nested not in queued:
                queued.add(nested)
                pending.append(nested)
    return schemas


def _iter_schema_refs(value: Any) -> Iterator[str]:
    """Yield component-schema names referenced anywhere inside *value*."""
    if isinstance(value, dict):
        ref = value.get("$ref")
        if isinstance(ref, str):
            name = _component_schema_name(ref)
            if name:
                yield name
        for item in value.values():
            yield from _iter_schema_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_schema_refs(item)


def _component_schema_name(ref: str) -> str:
    text = str(ref or "").strip()
    if not text.startswith(_COMPONENT_SCHEMA_REF_PREFIX):
        return ""
    name = text[len(_COMPONENT_SCHEMA_REF_PREFIX) :].strip()
    if not name or "/" in name:
        return ""
    return name


def _contract_schema_hash(operations: List[Dict[str, Any]], schemas: Dict[str, Any]) -> str:
    """sha256 over the normalized operations and schemas, key-order independent."""
    payload = json.dumps(
        {"operations": operations, "schemas": schemas},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _string_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _candidate_roots(row: dict) -> List[str]:
    """Checkout/install roots to search, deduplicated in probe order."""
    roots: List[str] = []
    for value in (row.get("source_path"), row.get("install_dir")):
        text = str(value or "").strip()
        if text:
            roots.append(text)
    for key in ("server_binary_path", "cli_binary_path"):
        binary = str(row.get(key) or "").strip()
        if not binary:
            continue
        parent = os.path.dirname(binary)
        if parent:
            roots.append(parent)
            grandparent = os.path.dirname(parent)
            if grandparent:
                roots.append(grandparent)
    seen: set[str] = set()
    ordered: List[str] = []
    for root in roots:
        if root not in seen:
            seen.add(root)
            ordered.append(root)
    return ordered


__all__ = [
    "OPENAPI_CONTRACT_SCHEMA",
    "UPSTREAM_CONTRACT_FILE_CANDIDATES",
    "fetch_upstream_contract",
    "fetch_upstream_health",
    "fetch_upstream_models",
    "normalize_openapi_contract",
]
