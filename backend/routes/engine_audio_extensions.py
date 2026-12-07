"""Engine-scoped audio extension surfaces (the integration contract).

Audio.cpp is managed through the generic ``/api/engines/{engine_id}`` lifecycle.
Its own typed extension endpoint (the composed integration contract) lives one
level below it at ``/api/engines/{engine_id}/audio/contract``. There is no
legacy per-engine HTTP prefix any more.

The implementation remains ``backend.engines.audio_cpp.service``: this module
owns ONLY the HTTP wiring and delegates to the same functions the retired legacy
router served, under the same feature gate and engine context. Payloads and
status codes therefore cannot drift from the library.

The ``AUDIO_CPP_ENABLED`` gate is evaluated per request (not at mount time) so a
running process fails closed when the operator flips it off, exactly like the
retired router's dependency. An unknown engine, or a known engine that does not
declare the audio runtime capability, answers 404 without evaluating the gate.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict

from fastapi import APIRouter, HTTPException

from backend.engines.audio_cpp import service as audio_cpp_service
from backend.engines.audio_cpp.identity import audio_engine_ids
from backend.engines.definitions.extensions import assert_extensions_served
from backend.routes import engine_lifecycle


router = APIRouter()


def _audio_engine(engine_id: str) -> str:
    """Return *engine_id* when it declares the audio runtime capability."""
    if str(engine_id or "") not in audio_engine_ids():
        raise HTTPException(status_code=404, detail=f"Unknown engine: {engine_id}")
    return str(engine_id)


async def _delegate(
    engine_id: str,
    fn: Callable[..., Awaitable[Any]],
    *args: Any,
) -> Any:
    """Run one audio implementation function under the requested engine."""
    engine = _audio_engine(engine_id)
    audio_cpp_service._require_audio_cpp_enabled()
    token = audio_cpp_service.set_engine_context(engine)
    try:
        return await fn(*args)
    finally:
        audio_cpp_service.reset_engine_context(token)


@router.get("/{engine_id}/audio/contract")
async def get_audio_contract(engine_id: str) -> Dict[str, Any]:
    """The composed integration descriptor for the engine's active version."""
    return await _delegate(engine_id, audio_cpp_service.get_integration_contract)


def _assert_declared_extensions_served() -> None:
    """Fail import/startup when a declared audio extension is not mounted.

    The declaration is engine data (schema-v2 ``extensions``). It is split over
    two routers: the generic lifecycle router serves the lifecycle verbs, while
    this module serves the ``/audio/contract`` suffix. Validate both mounted
    surfaces together so a declaration that drifts from either one refuses
    startup instead of describing endpoints that do not exist.
    """
    routes = [*router.routes, *engine_lifecycle.router.routes]
    prefixes = (f"/{{engine_id}}/audio", "/{engine_id}")
    for engine_id in audio_engine_ids():
        assert_extensions_served(engine_id, routes, prefixes=prefixes)


_assert_declared_extensions_served()
