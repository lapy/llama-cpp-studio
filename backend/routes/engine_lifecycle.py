"""Generic ``/api/engines/{engine_id}`` lifecycle router (refactoring plan Phase 3/4).

ONE router over the shared ``EngineLifecycle`` records that the compatibility
routers and native lifecycle registrations create (see
``routes/engine_versions.py``). Every body and error contract is produced by
the same ``lifecycle_*`` callables the legacy per-engine prefixes run, so the
two surfaces are identical BY CONSTRUCTION — pinned by
``tests/test_generic_engine_router.py`` (same-payload equality of both
surfaces for every verb, including error statuses).

Response typing follows docs/engine-surface-contract-matrix.md: the typed
models from ``backend/models/engine_contracts.py`` are attached via
``responses=`` (OpenAPI documentation only). ``response_model=`` is
deliberately NOT used — it would re-serialize and inject null keys for
fields producers legitimately omit (one family's status has no ``engine``
key), changing bytes on a brand-new surface that promises legacy equality.

Membership: a registered ``EngineLifecycle`` record. The five python-venv
engines register the shared installer machinery; the native llama-family
engines supply per-verb overrides — the source-build ones delegate to their
own route functions, the release-assets one to its declared host (see
``EngineLifecycle`` docstring) — and verbs they do not implement answer 405
rather than being faked (no per-engine ``status``, no engine-wide
``remove``). A YAML-only native engine (``native_host`` plus a ``lifecycle``
block) registers the native host installer and serves the same generic verbs
with no legacy prefix. The audio engine registers a generic record whose verbs
delegate to its implementation library, while its typed contract/community-voice
extensions are served by an engine-scoped extension router (see matrix §7).

Version-scoped verbs (``/{engine_id}/versions...``, ``build-options``,
``scan-params``) also delegate to the shared
``backend.engines.llama_cpp.build_service`` implementations, so their
payloads/statuses are the legacy ones. The engine path segment is the only
added contract: unknown engines answer 404 and a version registered to another
engine is refused (400) before delegation.
"""

import inspect
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Body, HTTPException, Query

from backend.concurrency import run_blocking
from backend.models.engine_contracts import (
    CancelAccepted,
    InstallAccepted,
    VenvEngineStatus,
)
from backend.routes.engine_versions import (
    LIFECYCLE,
    EngineLifecycle,
    lifecycle_cancel,
    lifecycle_check_updates,
    lifecycle_get_build_settings,
    lifecycle_install,
    lifecycle_install_source,
    lifecycle_logs,
    lifecycle_remove,
    lifecycle_save_build_settings,
    lifecycle_settings_schema,
    lifecycle_status,
)


router = APIRouter()


def _lifecycle(engine_id: str) -> EngineLifecycle:
    lc = LIFECYCLE.get(engine_id)
    if lc is None:
        raise HTTPException(status_code=404, detail=f"Unknown engine: {engine_id}")
    return lc


def _known_engine_id(engine_id: str) -> bool:
    """Registry membership: lifecycle engines plus definition-owned engines
    (e.g. audio.cpp) whose version rows still ride the shared store before
    their generic lifecycle migration."""
    if engine_id in LIFECYCLE:
        return True
    from backend.engines.registry import get_engine_spec

    return get_engine_spec(engine_id) is not None


def _version_engine(engine_id: str) -> None:
    """Version-store verbs accept any registered engine, not only engines with
    a generic lifecycle record: audio.cpp keeps its flag-gated lifecycle while
    using the shared version store."""
    if not _known_engine_id(engine_id):
        raise HTTPException(status_code=404, detail=f"Unknown engine: {engine_id}")


def _legacy_versions():
    """Import the shared llama-family version implementation lazily.

    ``backend.main`` imports this router and the shared list route; importing
    ``backend.engines.llama_cpp.build_service`` at module scope here would
    couple the two import orders. The module is already loaded by the time
    requests are served, so resolving it per call is cheap.
    """
    from backend.engines.llama_cpp import build_service

    return build_service


def _declared_repository_source(engine_id: str) -> str:
    """The ``repository_source`` display name the engine definition declares."""
    from backend.engines.registry import get_engine_spec

    spec = get_engine_spec(engine_id)
    return str(spec.repository_source) if spec is not None else ""


def _row_engine_prefix(row: Dict[str, Any]) -> str:
    version_id = str(row.get("id") or "")
    return version_id.split(":", 1)[0] if ":" in version_id else ""


def _engine_owns_version_row(engine_id: str, row: Dict[str, Any]) -> bool:
    """Whether one shared-list row belongs to ``engine_id``.

    Rows are partitioned with the same two identity facts the clients use:
    the ``engine:version`` id prefix (authoritative when present) and the
    ``repository_source`` display name declared by the engine's definition
    (``EngineSpec.repository_source``). A row carrying neither fact is not
    claimed by any engine.
    """
    prefix = _row_engine_prefix(row)
    if prefix:
        return prefix == engine_id
    declared = _declared_repository_source(engine_id)
    source = str(row.get("repository_source") or "").strip()
    return bool(declared and source) and source == declared


def _split_version_prefix(version_id: str) -> Tuple[str, str]:
    """Split ``engine:version`` only when the prefix names a known engine.

    Unknown prefixes stay part of the version name, mirroring the legacy
    resolver's ``engine in VALID_ENGINE_IDS`` rule.
    """
    if ":" in version_id:
        prefix, name = version_id.split(":", 1)
        if _known_engine_id(prefix):
            return prefix, name
    return "", version_id


def _version_identity_conflict(engine_id: str, version_id: str) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail=f"Version '{version_id}' does not belong to engine '{engine_id}'",
    )


def _registered_version_row(store: Any, engine_id: str, version: str) -> Optional[Dict[str, Any]]:
    return next(
        (
            row
            for row in store.get_engine_versions(engine_id)
            if str(row.get("version")) == str(version)
        ),
        None,
    )


def _version_target(engine_id: str, version_id: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Resolve ``version_id`` under ``engine_id``; return ``(row, canonical id)``.

    The canonical id is ``engine:version`` so the delegated implementation can
    never resolve a bare version name to another engine's row. A version that
    is registered to a DIFFERENT engine is refused here (400) before the
    delegate touches it. An absent version returns the canonical id anyway;
    the delegated implementation then produces its exact legacy not-found
    response (404 for the mutating verbs, a false verification for verify).
    Disk-only orphans are not registered anywhere: they resolve through the
    delegated flow's own root rules (which stay engine-scoped for every
    engine except the shared native source-build root).
    """
    from backend.data_store import get_store

    prefix, name = _split_version_prefix(str(version_id))
    if prefix and prefix != engine_id:
        raise _version_identity_conflict(engine_id, version_id)
    store = get_store()
    row = _registered_version_row(store, engine_id, name)
    if row is not None:
        return row, f"{engine_id}:{name}"
    other_row, other_engine = _legacy_versions()._find_version_entry(store, str(version_id))
    if other_row is not None and other_engine and other_engine != engine_id:
        raise _version_identity_conflict(engine_id, version_id)
    return None, f"{engine_id}:{name}"


def _bare_version_name(engine_id: str, version_id: str) -> str:
    prefix, name = _split_version_prefix(str(version_id))
    if not prefix:
        return str(version_id)
    return name if prefix == engine_id else str(version_id)


def _version_body(
    engine_id: str, version_id: str, payload: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    """Merge an optional legacy-shaped body with the version id from the PATH.

    The path is authoritative: a body ``version_id`` naming a different
    version is rejected rather than silently retargeted. Legacy callers that
    still send ``{"version_id": ...}`` keep working when it names the same
    version.
    """
    body = dict(payload or {})
    supplied = body.get("version_id")
    if supplied is not None and _bare_version_name(engine_id, str(supplied)) != _bare_version_name(
        engine_id, version_id
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Version identity conflict: path version '{version_id}' "
                f"does not accept body version_id '{supplied}'"
            ),
        )
    body["version_id"] = version_id
    return body


@router.get(
    "/{engine_id}/check-updates",
    operation_id="generic_engine_check_updates",
)
async def check_updates(engine_id: str) -> Dict:
    return await lifecycle_check_updates(_lifecycle(engine_id))


@router.get(
    "/{engine_id}/status",
    operation_id="generic_engine_status",
    responses={200: {"model": VenvEngineStatus}},
)
async def status(engine_id: str) -> Dict:
    return await lifecycle_status(_lifecycle(engine_id))


@router.get(
    "/{engine_id}/settings/schema",
    operation_id="generic_engine_settings_schema",
)
async def settings_schema(engine_id: str) -> Dict:
    """Server-authoritative install-settings schema (type, order, group)."""
    return await lifecycle_settings_schema(_lifecycle(engine_id))


@router.get("/{engine_id}/logs", operation_id="generic_engine_logs")
async def logs(
    engine_id: str,
    max_bytes: int = Query(16384, ge=256, le=262144),
) -> Dict[str, Any]:
    """Tail this engine's installer log (installer-backed engines only)."""
    return await lifecycle_logs(_lifecycle(engine_id), max_bytes)


@router.get("/{engine_id}/build-settings", operation_id="generic_engine_get_build_settings")
async def get_build_settings(engine_id: str) -> Dict:
    return await lifecycle_get_build_settings(_lifecycle(engine_id))


@router.put("/{engine_id}/build-settings", operation_id="generic_engine_save_build_settings")
async def save_build_settings(engine_id: str, settings: Optional[Dict] = Body(None)) -> Dict:
    return await lifecycle_save_build_settings(_lifecycle(engine_id), settings)


@router.post(
    "/{engine_id}/install",
    operation_id="generic_engine_install",
    responses={200: {"model": InstallAccepted}},
)
async def install(engine_id: str, request: Optional[Dict[str, Any]] = None) -> Dict:
    return await lifecycle_install(_lifecycle(engine_id), request)


@router.post(
    "/{engine_id}/install-source",
    operation_id="generic_engine_install_source",
    responses={200: {"model": InstallAccepted}},
)
async def install_source(engine_id: str, request: Optional[Dict[str, Any]] = None) -> Dict:
    return await lifecycle_install_source(_lifecycle(engine_id), request)


@router.post(
    "/{engine_id}/remove",
    operation_id="generic_engine_remove",
    responses={200: {"model": InstallAccepted}},
)
async def remove(engine_id: str, payload: Optional[dict] = Body(default=None)) -> Dict:
    return await lifecycle_remove(_lifecycle(engine_id), payload)


@router.post(
    "/{engine_id}/cancel",
    operation_id="generic_engine_cancel",
    responses={200: {"model": CancelAccepted}},
)
async def cancel(engine_id: str, payload: dict = Body(...)) -> Dict:
    return await lifecycle_cancel(_lifecycle(engine_id), payload)


# --- Version-scoped surfaces -------------------------------------------------------
#
# Every route below delegates to the implementation that already serves the
# corresponding shared version-list verb, so payloads, statuses and error
# detail are identical by construction. The added contract is the engine path
# segment: the engine must be registered (LIFECYCLE, 404) and a version that
# is registered to a different engine is refused with 400 before delegation.
# The shared list builder is reused unchanged, so the row shape/order on
# GET /{engine_id}/versions is byte-identical to the matching subset of the
# shared version list.


@router.get("/{engine_id}/versions", operation_id="generic_engine_list_versions")
async def list_versions(engine_id: str) -> List[Dict[str, Any]]:
    """List installed versions of THIS engine, in the shared list row shape."""
    _version_engine(engine_id)
    rows = await run_blocking(_legacy_versions()._list_llama_versions_payload)
    return [row for row in rows if _engine_owns_version_row(engine_id, row)]


@router.post(
    "/{engine_id}/versions/{version_id}/activate",
    operation_id="generic_engine_activate_version",
)
async def activate_version(
    engine_id: str,
    version_id: str,
    payload: Optional[Dict[str, Any]] = Body(None),
) -> Dict:
    """Activate one engine version (delegates to the shared activate flow)."""
    _version_engine(engine_id)
    _row, target = _version_target(engine_id, version_id)
    return await _legacy_versions()._do_activate_version(
        target, _version_body(engine_id, target, payload)
    )


@router.delete(
    "/{engine_id}/versions/{version_id}",
    operation_id="generic_engine_delete_version",
)
async def delete_version(
    engine_id: str,
    version_id: str,
    confirm_operation_id: Optional[str] = None,
    confirm_state: Optional[str] = None,
    retire_launch_references: bool = False,
) -> Dict:
    """Delete one engine version; same query parameters as the shared route."""
    _version_engine(engine_id)
    _row, target = _version_target(engine_id, version_id)
    return await _legacy_versions().delete_version(
        target,
        confirm_operation_id=confirm_operation_id,
        confirm_state=confirm_state,
        retire_launch_references=retire_launch_references,
    )


@router.post(
    "/{engine_id}/versions/{version_id}/sync",
    operation_id="generic_engine_sync_version",
)
async def sync_version(
    engine_id: str,
    version_id: str,
    payload: Optional[Dict[str, Any]] = Body(None),
) -> Dict:
    """Sync a branch-tracking source install (delegates to the shared flow)."""
    _version_engine(engine_id)
    _row, target = _version_target(engine_id, version_id)
    return await _legacy_versions().sync_version_body(_version_body(engine_id, target, payload))


@router.post(
    "/{engine_id}/versions/{version_id}/retry",
    operation_id="generic_engine_retry_version",
)
async def retry_version(
    engine_id: str,
    version_id: str,
    payload: Optional[Dict[str, Any]] = Body(None),
) -> Dict:
    """Retry a failed/broken version (delegates to the shared retry flow)."""
    _version_engine(engine_id)
    _row, target = _version_target(engine_id, version_id)
    return await _legacy_versions().retry_version_body(_version_body(engine_id, target, payload))


@router.get(
    "/{engine_id}/versions/{version_id}/verify",
    operation_id="generic_engine_verify_version",
)
async def verify_version(engine_id: str, version_id: str) -> Dict:
    """Verify one version's binaries (delegates to the shared verify route)."""
    _version_engine(engine_id)
    _row, target = _version_target(engine_id, version_id)
    _prefix, name = _split_version_prefix(target)
    return await _legacy_versions().verify_version(name)


@router.put(
    "/{engine_id}/versions/{version_id}/build-config",
    operation_id="generic_engine_save_version_build_config",
)
async def save_version_build_config(
    engine_id: str,
    version_id: str,
    payload: Optional[Dict[str, Any]] = Body(None),
) -> Dict:
    """Persist a version's frozen CMake config.

    Body is ``{"build_config": {...}}``; the legacy ``{"version_id": ...,
    "build_config": {...}}`` shape is accepted too when the ids agree, because
    the path is authoritative.
    """
    _version_engine(engine_id)
    _row, target = _version_target(engine_id, version_id)
    return await _legacy_versions().update_version_build_config(
        _version_body(engine_id, target, payload)
    )


@router.get("/{engine_id}/build-options", operation_id="generic_engine_build_options")
async def build_options(engine_id: str) -> Dict:
    """The CMake build-option catalog filtered to this engine (delegates)."""
    lc = _lifecycle(engine_id)
    # A record that serves its own catalog declares a ``build_options`` verb
    # override (audio.cpp's per-engine catalog); every other engine keeps the
    # shared llama-family CMake catalog, filtered by the path engine. (Kept as
    # a comment: the docstring is the generated OpenAPI operation description.)
    override = lc.verbs.get("build_options")
    if override is not None:
        result = override()
        if inspect.isawaitable(result):
            result = await result
        return result
    return await _legacy_versions().get_build_options(engine_id)


@router.post("/{engine_id}/scan-params", operation_id="generic_engine_scan_params")
async def scan_params(
    engine_id: str,
    payload: Optional[Dict[str, Any]] = Body(None),
) -> Dict:
    """Re-scan this engine's CLI ``--help`` params; the PATH engine is forced."""
    _version_engine(engine_id)
    body = dict(payload or {})
    body["engine"] = engine_id
    return await _legacy_versions().scan_engine_params_route(body)


@router.get(
    "/{engine_id}/build-capabilities",
    operation_id="generic_engine_build_capabilities",
)
async def build_capabilities(engine_id: str) -> Dict:
    """Host build capabilities for an engine lifecycle (delegates)."""
    _lifecycle(engine_id)
    return await _legacy_versions().get_build_capabilities_endpoint()
