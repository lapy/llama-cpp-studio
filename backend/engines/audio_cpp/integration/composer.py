"""Compose the effective audio.cpp integration contract per engine version.

The composed descriptor is the single source of truth every Studio consumer
(routes, proxy, param registry, frontend) reads. It is derived, cached, and
reproducible, and it is always dynamic: schema
``audio-cpp.studio-contract/v1`` with ``operation_source="upstream"`` and an
``operations`` table projected from the version's OpenAPI 3.1 document
(:func:`_operations_from_openapi`). Every task declared by upstream model
metadata (``family_tasks`` and ``family_contract_tasks``) routes through
``tasks_run``, and the emitted operations carry no Studio ``serves_tasks``
claims: the upstream task surface, not a Studio-owned table, drives execution.
Each row also exposes compact schema-derived metadata (``request_schema``,
``request_fields``, ``request_envelope_fields``, ``sse_events``,
``response_schema``) so the frontend can build the generic request envelope and
name streamed events without loading the whole document; the full component
schemas stay in ``upstream_openapi.schemas``.

There is no fallback. The product does not support legacy audio.cpp versions or
the originally proposed custom audio.cpp#852 document (upstream closed #852
with OpenAPI #1486 plus ``GET /v1/models`` discovery flags in #1722): a version
whose document lacks a usable ``POST /v1/tasks/run`` cannot be composed, and
:func:`compose_version_contract` raises :class:`AudioContractUnavailable` with
an actionable message. There is no internal operation table either: every
operation's path, method, encodings, responses, and schemas come from the
document, and :mod:`backend.engines.audio_cpp.integration.constants` holds only
the Studio proxy alias and transport predicate.

Conflict policy: engine observations validate the upstream table. When an
observed family endpoint cannot be matched to any emitted operation, that is
drift and becomes a warning on the descriptor, surfaced through the same
activation warnings channel as capability deltas.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.engines.audio_cpp.integration import upstream_adapter
from backend.engines.audio_cpp.integration.constants import TASKS_RUN_ALIAS
from backend.logging_config import get_logger

logger = get_logger(__name__)

#: Schema of the composed descriptor. It is always the OpenAPI-derived dynamic
#: table; the legacy ``audio-cpp.studio-contract/v0`` registry contract is not
#: produced anymore.
DYNAMIC_CONTRACT_SCHEMA = "audio-cpp.studio-contract/v1"

#: First audio.cpp release line that publishes the OpenAPI 3.1 document Studio
#: requires. Older versions are unsupported (no fallback exists).
MINIMUM_OPENAPI_ENGINE_VERSION = "0.9.8"

#: Native path of the upstream generic task route. Its Studio proxy alias is
#: :data:`backend.engines.audio_cpp.integration.constants.TASKS_RUN_ALIAS`.
_TASKS_RUN_NATIVE_PATH = "/v1/tasks/run"


class AudioContractUnavailable(RuntimeError):
    """The engine version does not publish a contract Studio can execute.

    Raised by :func:`compose_version_contract` (and therefore by the version
    scan) when the upstream document is missing, not OpenAPI 3.1, or does not
    document a usable ``POST /v1/tasks/run``. There is no fallback: the caller
    must surface this message and refuse the version.
    """


def contract_unavailable_message(version: Any = None) -> str:
    """Actionable error text for a version without a usable OpenAPI contract."""
    label = str(version or "").strip() or "unknown"
    return (
        f"audio.cpp {label} does not publish a usable OpenAPI 3.1 "
        f"POST /v1/tasks/run; this Studio build requires "
        f"v{MINIMUM_OPENAPI_ENGINE_VERSION}+ (OpenAPI-capable)"
    )


#: HTTP-method words upstream embeds in generated ``operationId`` values
#: (``post_v1_audio_speech``), stripped before ``v1_``/``audio_``.
_OPERATION_ID_METHOD_PREFIXES = ("get_", "post_", "put_", "delete_", "patch_")

#: Request content type -> Studio body envelope, in precedence order. A request
#: that offers several media types takes the first match.
_BODY_SHAPE_BY_MEDIA_TYPE = (
    ("application/json", "openai-json"),
    ("multipart/form-data", "multipart-form"),
    ("application/octet-stream", "raw-pcm"),
)

#: Upper bound on the ``$ref``/composition hops used to derive the compact
#: schema metadata on a dynamic operation row. Upstream schemas may be
#: recursive or nested arbitrarily deep; extraction must degrade, never hang.
_SCHEMA_RESOLUTION_DEPTH = 4

_INSTRUCTIONS_POLICIES = frozenset(
    {
        "caption_option",
        "text_prefix",
        "openai_instruct",
        "soft_tags",
        "none",
    }
)


def normalize_instructions_policy(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    return text if text in _INSTRUCTIONS_POLICIES else ""


# Deterministic alias table for instructions policy inferred from *declared*
# engine options (model spec request options / model-aware help). No fuzzy
# matching: the option key must equal one of these or start with ``caption_``.
_INSTRUCT_OPTION_KEYS = frozenset({"instruction", "instruct", "instructions"})


def policy_from_declared_options(keys: Optional[Sequence[str]]) -> str:
    """Instructions policy from option names the engine itself declares."""
    names = {
        str(key or "").strip().lower().replace("-", "_")
        for key in (keys or [])
        if str(key or "").strip()
    }
    if not names:
        return ""
    if "caption" in names or any(name.startswith("caption_") for name in names):
        return "caption_option"
    if names & _INSTRUCT_OPTION_KEYS:
        return "openai_instruct"
    return ""


def compose_version_contract(
    capabilities: Optional[dict],
    *,
    source_path: Optional[str] = None,
    upstream: Optional[Dict[str, Any]] = None,
    version: Optional[str] = None,
) -> Dict[str, Any]:
    """Compose the version-level descriptor from an OpenAPI 3.1 contract.

    ``capabilities`` is the dict persisted by ``scan_audio_cpp_version``
    (``families``, ``family_tasks``, ``family_modes``, ``family_policies``,
    ``family_endpoints``, ``family_contract_sources`` ...). Engine observations
    only annotate the document-derived table; they never replace it.

    ``upstream`` is the wrapper returned by
    :func:`upstream_adapter.fetch_upstream_contract` (or a bare OpenAPI
    document). A missing, non-3.1, or non-usable document raises
    :class:`AudioContractUnavailable` with the actionable message; there is no
    fallback.
    """
    caps = capabilities if isinstance(capabilities, dict) else {}
    family_endpoints = _string_map_list(caps.get("family_endpoints"))
    family_policies = {
        str(family).strip().lower(): normalize_instructions_policy(policy)
        for family, policy in (caps.get("family_policies") or {}).items()
        if normalize_instructions_policy(policy)
    }
    family_modes = _string_map_list(caps.get("family_modes"))
    family_tasks = _string_map_list(caps.get("family_tasks"))
    family_contract_tasks = _string_map_list(caps.get("family_contract_tasks"))
    families = [str(f).strip().lower() for f in (caps.get("families") or []) if str(f).strip()]

    version_label = (
        str(version or "").strip()
        or str(caps.get("engine_version") or "").strip()
        or str(caps.get("version") or "").strip()
    )
    normalized_openapi = upstream_adapter.normalize_openapi_contract(upstream or {})
    if normalized_openapi is None:
        raise AudioContractUnavailable(contract_unavailable_message(version_label))
    if _generic_tasks_run_operation(normalized_openapi["operations"]) is None:
        raise AudioContractUnavailable(contract_unavailable_message(version_label))

    operations = _operations_from_openapi(normalized_openapi)
    provenance_by_id = {str(op["id"]): "upstream" for op in operations}
    drift_warnings: List[str] = []

    # Family-observed endpoints validate/annotate the operation table; a
    # family advertising an unknown route is drift, not a silent remap. The
    # emitted (upstream-derived) table is the only authority.
    observed_endpoints = sorted(
        {endpoint for values in family_endpoints.values() for endpoint in values}
    )
    emitted_paths = {_normalized_endpoint_path(op.get("native_path")) for op in operations}
    for endpoint in observed_endpoints:
        if endpoint in (TASKS_RUN_ALIAS, _TASKS_RUN_NATIVE_PATH):
            continue
        if _normalized_endpoint_path(endpoint) not in emitted_paths:
            drift_warnings.append(
                "Engine advertises an endpoint Studio has no operation for: "
                f"{endpoint}; requests fall through to /v1/tasks/run handling"
            )

    family_routing: Dict[str, Dict[str, Any]] = {}
    for family in families:
        endpoints = family_endpoints.get(family) or []
        entry: Dict[str, Any] = {
            "tasks": family_tasks.get(family) or [],
            "modes": family_modes.get(family) or [],
            "endpoints": list(endpoints),
            "api_endpoint": endpoints[0] if endpoints else None,
            "instructions_policy": family_policies.get(family) or None,
        }
        # Match the family's advertised endpoint to a document-derived
        # operation by native path (first endpoint wins).
        dynamic_op = _operation_for_endpoints(operations, endpoints)
        if dynamic_op is not None:
            entry["operation_id"] = str(dynamic_op["id"])
            entry["studio_path"] = str(dynamic_op["studio_path"])
            entry["request_defaults_key"] = str(dynamic_op["request_defaults_key"])
        family_routing[family] = entry

    # Upstream task surface (the task names the engine's own model metadata
    # declares, from loaders JSON and model specs) is authoritative: every task
    # routes through ``tasks_run`` and the emitted operation rows carry no
    # Studio ``serves_tasks`` claims.
    task_routing = _generic_task_routing(family_tasks, family_contract_tasks)
    for op in operations:
        op["serves_tasks"] = []

    descriptor: Dict[str, Any] = {
        "schema": DYNAMIC_CONTRACT_SCHEMA,
        "operations": operations,
        "provenance": provenance_by_id,
        "defaults_keys": {"tasks_run": "task_defaults"},
        "task_routing": task_routing,
        "generic_studio_path": TASKS_RUN_ALIAS,
        "families": families,
        "family_routing": family_routing,
        "drift_warnings": drift_warnings,
        "upstream_contract": True,
        "operation_source": "upstream",
        "execution": "generic",
    }
    upstream_openapi = {
        "schema": normalized_openapi["openapi"],
        "path_count": normalized_openapi["path_count"],
        "operation_count": normalized_openapi["operation_count"],
        "schema_hash": normalized_openapi["schema_hash"],
        "operations": normalized_openapi["operations"],
        "schemas": normalized_openapi["schemas"],
        "info": normalized_openapi["info"],
        "execution": "generic",
        # The document is the contract: report its operation count, not the
        # old Studio-table matched/missing/unknown audit counts.
        "transport": {"mode": "dynamic", "operation_count": len(operations)},
    }
    descriptor["upstream_openapi"] = upstream_openapi
    if source_path:
        descriptor["spec_source"] = str(source_path)
    descriptor["descriptor_fingerprint"] = hashlib.sha256(
        json.dumps(
            _fingerprint_input(descriptor),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    return descriptor


def _fingerprint_input(descriptor: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: descriptor.get(key)
        for key in (
            "schema",
            "operations",
            "defaults_keys",
            "task_routing",
            "generic_studio_path",
            "family_routing",
            # Ingested upstream contract identity: an upstream change must move
            # the descriptor fingerprint even when Studio routing does not.
            "upstream_openapi",
        )
    }


def _operations_from_openapi(normalized_openapi: Dict[str, Any]) -> List[dict]:
    """Project the normalized upstream document onto Studio operation dicts.

    The emitted rows are exactly the documented operations, in the normalized
    document's deterministic order (sorted paths, fixed method order), with five
    compact schema-derived metadata fields (:func:`_schema_metadata`).
    The full request/response/SSE detail is not duplicated here; it stays in
    ``upstream_openapi``, and the row schemas keep their ``$ref`` strings
    instead of inlining the components map.

    Identity rules (generic, no path table beyond the generic task route):

    - ``POST /v1/tasks/run`` -> ``tasks_run``;
    - otherwise a generated ``operationId`` is stripped of its leading HTTP
      method word, then ``v1_``, then ``audio_`` (``post_v1_audio_speech`` ->
      ``speech``, ``get_v1_health`` -> ``health``);
    - an operation without an ``operationId`` derives its id from the path
      (``/v1/`` stripped, path parameters dropped, ``/`` and ``-`` -> ``_``);
    - duplicate ids get a deterministic ``-2``, ``-3``, ... suffix.

    Reachability follows the native proxy's prefix routing, not a Studio table:
    every documented ``/v1`` operation is ``served=True`` /
    ``upstream_only=False`` because the proxy forwards any safe ``/v1/...``
    path (``constants.is_native_api_path`` never consults a table).
    ``/health`` is the exception: proxy health/readiness is separate and has no
    generic browser route, so it stays ``served=False`` / ``upstream_only=True``.
    Any non-``/v1`` operation that survives the document filter is likewise
    unserved.
    """
    raw_operations = normalized_openapi.get("operations")
    if not isinstance(raw_operations, list):
        return []
    raw_schemas = normalized_openapi.get("schemas")
    schemas = raw_schemas if isinstance(raw_schemas, dict) else {}
    rows: List[Tuple[dict, str, str, bool]] = []
    for raw_operation in raw_operations:
        if not isinstance(raw_operation, dict):
            continue
        native_path = str(raw_operation.get("native_path") or "").strip()
        method = str(raw_operation.get("method") or "").strip().upper()
        if not native_path or not method:
            continue
        # Studio integrates the server API, not the embedded WebUI/static
        # bundle. Keep /health and every /v1 route; skip root/UI assets.
        if native_path != "/health" and not native_path.startswith("/v1/"):
            continue
        generic = native_path == _TASKS_RUN_NATIVE_PATH and method == "POST"
        rows.append((raw_operation, native_path, method, generic))

    used_ids: set[str] = set()
    # ``tasks_run`` is a contractual id (the frontend and the generic model
    # contract look it up), so reserve it before document order can hand it to a
    # colliding upstream operation; that operation takes the suffix instead.
    generic_ids = {
        index: _unique_operation_id("tasks_run", used_ids)
        for index, row in enumerate(rows)
        if row[3]
    }
    operations: List[dict] = []
    for index, (raw_operation, native_path, method, generic) in enumerate(rows):
        operation_id = generic_ids.get(index) or _unique_operation_id(
            _operation_id_from_openapi(raw_operation), used_ids
        )
        # The native proxy routes by prefix, so every documented /v1 operation
        # is reachable without a Studio row. /health stays unserved: it is
        # proxy health/readiness, not a generic browser route.
        served = native_path.startswith("/v1/")
        # The generic task endpoints share the nested {model, request}
        # envelope; detect it from the upstream request schema rather than
        # hardcoding the path. Other JSON operations stay openai-json.
        schema_metadata = _schema_metadata(raw_operation, schemas)
        envelope_fields = schema_metadata.get("request_envelope_fields") or []
        body_shape = (
            "tasks-run"
            if generic or "request" in envelope_fields
            else _body_shape_from_openapi(raw_operation)
        )
        operations.append(
            {
                "id": operation_id,
                "native_path": native_path,
                "studio_path": TASKS_RUN_ALIAS if generic else native_path,
                "method": method,
                "encodings": _string_items(raw_operation.get("encodings")),
                "responses": _string_items(raw_operation.get("responses")),
                "errors": "openai-envelope",
                "serves_tasks": [],
                "provenance": "upstream",
                "served": served,
                "upstream_only": not served,
                "request_defaults_key": "task_defaults",
                "body_shape": body_shape,
                **schema_metadata,
            }
        )
    return operations


def _operation_id_from_openapi(operation: Dict[str, Any]) -> str:
    """Stable Studio operation id for one normalized upstream operation."""
    native_path = str(operation.get("native_path") or "").strip()
    method = str(operation.get("method") or "").strip().upper()
    if native_path == _TASKS_RUN_NATIVE_PATH and method == "POST":
        return "tasks_run"
    raw_operation_id = str(operation.get("operation_id") or "").strip()
    if raw_operation_id:
        derived = _strip_operation_id_prefixes(raw_operation_id)
        if derived:
            return derived
    return _operation_id_from_path(native_path, method)


def _strip_operation_id_prefixes(raw_operation_id: str) -> str:
    """Strip ``get_``/``post_``/... then ``v1_`` then ``audio_`` from an id."""
    text = raw_operation_id
    for prefix in _OPERATION_ID_METHOD_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    if text.startswith("v1_"):
        text = text[len("v1_") :]
    if text.startswith("audio_"):
        text = text[len("audio_") :]
    return text.strip()


def _operation_id_from_path(native_path: str, method: str) -> str:
    """Derive a deterministic id from a documented path."""
    parts = [part for part in native_path.split("/") if part]
    if parts and parts[0] == "v1":
        parts = parts[1:]
    parts = [
        part
        for part in parts
        if not (part.startswith("{") and part.endswith("}")) and not part.startswith(":")
    ]
    base = "_".join(parts).replace("-", "_")
    return base or method.strip().lower() or "operation"


def _unique_operation_id(base: str, used_ids: set[str]) -> str:
    """Return *base* or the first free deterministic ``base-N`` suffix."""
    candidate = base or "operation"
    if candidate in used_ids:
        suffix = 2
        while f"{candidate}-{suffix}" in used_ids:
            suffix += 1
        candidate = f"{candidate}-{suffix}"
    used_ids.add(candidate)
    return candidate


def _body_shape_from_openapi(operation: Dict[str, Any]) -> str:
    """Client envelope implied by the documented request content.

    A request offering several media types takes the first match in
    :data:`_BODY_SHAPE_BY_MEDIA_TYPE`; a request body in an unrecognized media
    type (or no request body at all) yields ``none``.
    """
    request_body = operation.get("request_body")
    content = request_body.get("content") if isinstance(request_body, dict) else None
    media_types: Any = content if isinstance(content, dict) else operation.get("encodings")
    normalized = {
        str(media_type).split(";", 1)[0].strip().lower()
        for media_type in (media_types or [])
        if str(media_type).strip()
    }
    for media_type, body_shape in _BODY_SHAPE_BY_MEDIA_TYPE:
        if media_type in normalized:
            return body_shape
    return "none"


def _schema_metadata(operation: Dict[str, Any], schemas: Dict[str, Any]) -> Dict[str, Any]:
    """Compact schema-derived metadata for one dynamic operation row.

    Only top-level field/event names and the raw (unresolved) request/response
    schemas are exposed, so a row stays small: the full component schemas stay
    in ``upstream_openapi.schemas``. Every value degrades gracefully, so a
    malformed or recursive document still yields a serializable row.
    """
    request_schema = _request_schema(operation)
    return {
        "request_schema": request_schema,
        "request_fields": _request_field_names(request_schema, schemas),
        "request_envelope_fields": _request_envelope_field_names(request_schema, schemas),
        "sse_events": _sse_event_names(operation.get("sse_events")),
        "response_schema": _response_schema(operation),
    }


def _request_schema(operation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The raw request-body schema a dynamic operation row exposes.

    The documented ``application/json`` schema wins; an operation that only
    documents another media type exposes that first media type's schema
    instead. ``$ref`` strings stay unresolved and the component map is never
    inlined. ``None`` means the operation documents no request body, no
    content, or no schema for the selected media type (an empty schema object
    carries no information and is treated as absent).
    """
    request_body = operation.get("request_body")
    content = request_body.get("content") if isinstance(request_body, dict) else None
    return _content_schema(content)


def _response_schema(operation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The raw ``200`` (or first ``2xx``) response schema of the operation.

    JSON content wins over other media types, mirroring the request schema.
    ``$ref`` strings stay unresolved and ``None`` means the operation documents
    no successful response content schema.
    """
    response_content = operation.get("response_content")
    if not isinstance(response_content, dict):
        return None
    for code in response_content:
        status = str(code).strip()
        if status == "200" or status.startswith("2"):
            return _content_schema(response_content[code])
    return None


def _content_schema(content: Any) -> Optional[Dict[str, Any]]:
    """The JSON schema in a media-type -> schema map, else the first one's."""
    if not isinstance(content, dict) or not content:
        return None
    media_type = next(
        (
            media
            for media in content
            if str(media).split(";", 1)[0].strip().lower() == "application/json"
        ),
        next(iter(content)),
    )
    schema = content.get(media_type)
    return schema if isinstance(schema, dict) and schema else None


def _sse_event_names(events: Any) -> List[str]:
    """Compact ordered names of the SSE event schemas a row exposes.

    A ``$ref`` event takes its component name (the last path segment); an
    inline event takes its ``title`` or ``inline``. Names are deduplicated in
    document order so a row stays small and deterministic.
    """
    names: List[str] = []
    seen: set[str] = set()
    for event in events if isinstance(events, list) else []:
        if not isinstance(event, dict):
            continue
        ref = event.get("$ref")
        if isinstance(ref, str) and ref.strip():
            name = ref.strip().rsplit("/", 1)[-1].strip()
        else:
            name = str(event.get("title") or "").strip() or "inline"
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _schema_ref_name(schema: Any) -> str:
    """Last path segment of a schema's local ``$ref``, or ``""`` when absent."""
    if not isinstance(schema, dict):
        return ""
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return ""
    return ref.strip().rsplit("/", 1)[-1].strip()


def _resolved_schema(
    schema: Any,
    schemas: Dict[str, Any],
    *,
    depth: int = 0,
    seen: frozenset[str] = frozenset(),
) -> Optional[Dict[str, Any]]:
    """Resolve a local ``$ref`` chain against the normalized component map.

    An inline object is returned unchanged. A ref is followed one component at
    a time (a component may itself be a ref) for at most
    :data:`_SCHEMA_RESOLUTION_DEPTH` hops. ``None`` means the schema is
    malformed, references a component the normalized document does not persist
    (missing ref), exceeds the depth bound, or revisits a ref already on the
    chain (cycle).
    """
    if not isinstance(schema, dict):
        return None
    ref_name = _schema_ref_name(schema)
    if not ref_name:
        return schema
    if ref_name in seen or depth >= _SCHEMA_RESOLUTION_DEPTH:
        return None
    target = schemas.get(ref_name)
    if not isinstance(target, dict):
        return None
    return _resolved_schema(target, schemas, depth=depth + 1, seen=seen | {ref_name})


def _schema_property_variants(
    schema: Any,
    schemas: Dict[str, Any],
    *,
    depth: int = 0,
    seen: frozenset[str] = frozenset(),
) -> List[Dict[str, Any]]:
    """Top-level property maps of an object schema and its alternatives.

    ``$ref`` chains resolve through *schemas*; ``allOf`` members merge into the
    variant they compose; ``oneOf``/``anyOf`` members become separate variants.
    A schema's own ``properties`` stay the first variant when it declares any.
    Only top-level ``properties`` are read: non-object, missing-ref, malformed,
    and cyclic schemas contribute nothing, and recursion stops at
    :data:`_SCHEMA_RESOLUTION_DEPTH`.
    """
    if depth > _SCHEMA_RESOLUTION_DEPTH:
        return []
    resolved = _resolved_schema(schema, schemas, depth=depth, seen=seen)
    if resolved is None:
        return []
    ref_name = _schema_ref_name(schema)
    if ref_name:
        seen = seen | {ref_name}

    properties: Dict[str, Any] = {}
    declared = resolved.get("properties")
    if isinstance(declared, dict):
        properties.update((str(name), value) for name, value in declared.items())

    alternatives: List[Dict[str, Any]] = []
    for keyword in ("oneOf", "anyOf"):
        members = resolved.get(keyword)
        for member in members if isinstance(members, list) else []:
            alternatives.extend(
                _schema_property_variants(member, schemas, depth=depth + 1, seen=seen)
            )
    merged = resolved.get("allOf")
    for member in merged if isinstance(merged, list) else []:
        for member_properties in _schema_property_variants(
            member, schemas, depth=depth + 1, seen=seen
        ):
            properties.update(member_properties)

    if properties or not alternatives:
        alternatives.insert(0, properties)
    return alternatives


def _schema_properties(schema: Any, schemas: Dict[str, Any]) -> Dict[str, Any]:
    """Union of the top-level properties of every resolvable schema variant."""
    properties: Dict[str, Any] = {}
    for variant in _schema_property_variants(schema, schemas):
        properties.update(variant)
    return properties


def _request_field_names(schema: Any, schemas: Dict[str, Any]) -> List[str]:
    """Sorted, unique top-level request property names of the request schema."""
    return sorted(name for name in _schema_properties(schema, schemas) if name)


def _request_envelope_field_names(schema: Any, schemas: Dict[str, Any]) -> List[str]:
    """Sorted top-level fields of the request variant that declares ``request``.

    The generic task envelope is the request-schema alternative carrying a
    ``request`` property (``NestedRunRequest`` for ``tasks_run``): its ``model``,
    ``request``, and operation-wide fields are what the frontend submits. A
    request schema with no such alternative exposes no envelope fields.
    """
    for variant in _schema_property_variants(schema, schemas):
        if "request" in variant:
            return sorted(name for name in variant if name)
    return []


def _operation_for_endpoints(
    operations: Sequence[dict], endpoints: Sequence[str]
) -> Optional[dict]:
    """First emitted operation whose native path matches an advertised endpoint."""
    by_native_path: Dict[str, dict] = {}
    for op in operations:
        if not isinstance(op, dict):
            continue
        path = _normalized_endpoint_path(op.get("native_path"))
        if path and path not in by_native_path:
            by_native_path[path] = op
    for endpoint in endpoints:
        path = _normalized_endpoint_path(endpoint)
        if path and path in by_native_path:
            return by_native_path[path]
    return None


def _normalized_endpoint_path(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) > 1:
        text = text.rstrip("/")
    return text if text.startswith("/") else f"/{text}"


def _string_items(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _generic_tasks_run_operation(operations: Any) -> Optional[dict]:
    """The operation table's usable upstream generic task route, if any.

    Generic execution is an upstream fact: the document-derived table must
    carry ``POST /v1/tasks/run``. Its presence is what makes a version
    supported at all.
    """
    for op in operations if isinstance(operations, list) else []:
        if not isinstance(op, dict):
            continue
        if (
            str(op.get("native_path") or "").strip() == _TASKS_RUN_NATIVE_PATH
            and str(op.get("method") or "").upper() == "POST"
        ):
            return op
    return None


def _generic_task_routing(*declared: Dict[str, List[str]]) -> Dict[str, str]:
    """Route every task upstream model metadata declares through ``tasks_run``.

    ``declared`` maps family -> task names (loaders JSON ``family_tasks`` and
    model-spec ``family_contract_tasks``). There is no Studio task table, so a
    task the engine declares always routes and no route is claimed without an
    engine declaration.
    """
    task_routing: Dict[str, str] = {}
    for family_tasks in declared:
        for tasks in family_tasks.values():
            for task in tasks:
                key = str(task).strip().lower()
                if key:
                    task_routing.setdefault(key, "tasks_run")
    return task_routing


def compose_model_contract(
    version_descriptor: Optional[dict],
    *,
    family: Optional[str] = None,
    task: Optional[str] = None,
    inspection: Optional[dict] = None,
    family_endpoints: Optional[List[str]] = None,
    family_policy: Optional[str] = None,
    spec: Optional[dict] = None,
    declared_option_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compose the per-model request policy from engine-observed fields only.

    Every supported version executes generically: its OpenAPI document
    describes a usable ``POST /v1/tasks/run``, so the returned policy always
    targets that operation. Inspect/family/model-spec endpoint preferences
    cannot override it — they only contribute the observed instructions
    policy/vocabulary, and the generic operation's encodings/responses ride
    along so callers never re-derive them.

    A missing or stale version descriptor (for example a model preview before
    the first scan) still yields the generic ``tasks_run`` transport constants:
    they are the only request surface Studio can execute, not a table fallback.
    """
    descriptor = version_descriptor if isinstance(version_descriptor, dict) else {}
    policy_raw = ""
    vocabulary: Any = None
    if isinstance(inspection, dict):
        policy_raw = str(inspection.get("instructions_policy") or "")
        vocabulary = inspection.get("instructions_vocabulary") or inspection.get(
            "instructions_vocab"
        )
        task_key = str(task or "").strip().lower()
        for row in inspection.get("tasks") or []:
            if (
                isinstance(row, dict)
                and task_key
                and str(row.get("task") or row.get("name") or row.get("id") or "").lower()
                == task_key
            ):
                policy_raw = str(row.get("instructions_policy") or policy_raw)
                vocabulary = row.get("instructions_vocabulary") or vocabulary
                break

    declared_policy = policy_from_declared_options(declared_option_keys)
    policy = (
        normalize_instructions_policy(policy_raw)
        or normalize_instructions_policy(family_policy)
        or normalize_instructions_policy((spec or {}).get("instructions_policy"))
        or declared_policy
    )
    provenance = "engine"
    if not policy_raw and not family_policy and not (spec or {}).get("instructions_policy"):
        provenance = "engine_options" if declared_policy else "unreported"

    vocab_list: Optional[List[str]] = None
    if isinstance(vocabulary, list):
        vocab_list = [str(item).strip() for item in vocabulary if str(item).strip()]
    elif isinstance(vocabulary, dict):
        collected: List[str] = []
        for value in vocabulary.values():
            if isinstance(value, list):
                collected.extend(str(item).strip() for item in value if str(item).strip())
            elif value:
                collected.append(str(value).strip())
        vocab_list = list(dict.fromkeys(collected)) or None

    instructions = {
        "instructions_policy": policy or "none",
        "instructions_policy_source": provenance,
        "instructions_vocabulary": vocab_list,
    }

    generic_op = _generic_tasks_run_operation(descriptor.get("operations")) or {}
    native_path = str(generic_op.get("native_path") or _TASKS_RUN_NATIVE_PATH).strip()
    studio_path = str(generic_op.get("studio_path") or TASKS_RUN_ALIAS).strip()
    return {
        "operation_id": "tasks_run",
        # Generic execution targets the upstream operation directly, so its
        # native path is the call target and Studio's proxy alias remains the
        # declared Studio path.
        "api_endpoint": native_path,
        "native_path": native_path,
        "studio_path": studio_path,
        "upstream_only": bool(generic_op.get("upstream_only")),
        "request_defaults_key": "task_defaults",
        "body_shape": "tasks-run",
        "encodings": list(generic_op.get("encodings") or []),
        "responses": list(generic_op.get("responses") or []),
        "errors": str(generic_op.get("errors") or "audio-cpp-error"),
        "endpoint_provenance": "upstream-generic",
        **instructions,
    }


def _string_map_list(value: Any) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not isinstance(value, dict):
        return out
    for key, raw in value.items():
        family = str(key).strip().lower()
        if not family:
            continue
        if isinstance(raw, str):
            out[family] = [raw.strip()] if raw.strip() else []
        elif isinstance(raw, list):
            out[family] = [str(item).strip() for item in raw if str(item).strip()]
    return out


__all__ = [
    "DYNAMIC_CONTRACT_SCHEMA",
    "MINIMUM_OPENAPI_ENGINE_VERSION",
    "AudioContractUnavailable",
    "compose_model_contract",
    "compose_version_contract",
    "contract_unavailable_message",
    "normalize_instructions_policy",
    "policy_from_declared_options",
]
