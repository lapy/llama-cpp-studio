"""Generic ``/api/engines/{engine_id}`` lifecycle record for audio.cpp.

audio.cpp is managed through the generic engine lifecycle plus its engine-scoped
extension router (``routes/engine_audio_extensions.py`` for contract and
community voices). The implementation library
(``backend/engines/audio_cpp/service.py``) stays the single source of the
version verbs and is not mounted at a legacy prefix any more. This module
registers the GENERIC engine lifecycle record for the same engines, so
``/api/engines/{engine_id}/{verb}`` runs the audio route functions and answers
byte-identically to the retired per-engine URL.

The record carries verb overrides only (no ``get_installer``, no
``update_source``):

* every verb delegates to the existing audio implementation — none of the
  route bodies is duplicated here;
* each delegated call binds the audio engine context
  (``set_engine_context``/``reset_engine_context``) that the legacy middleware
  sets from the URL path, so the payload is computed for the SAME engine;
* each delegated call re-checks the ``AUDIO_CPP_ENABLED`` kill switch, so a
  process that booted with the flag on still fails closed after it is turned
  off (the legacy router checks per request);
* verbs the legacy surface does not serve (engine-wide ``remove``) are absent,
  so the generic route answers 405 instead of faking them.

``register_audio_lifecycle`` is called once at import from ``backend/main.py``
(so ``TestClient`` sees it without the lifespan) and is idempotent: an engine
that already has a lifecycle record is never replaced.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from backend.engines.audio_cpp import service as audio_cpp_service
from backend.engines.audio_cpp.identity import audio_engine_ids
from backend.feature_flags import audio_cpp_enabled
from backend.routes import engine_versions
from backend.routes.engine_versions import EngineLifecycle


async def _call(engine_id: str, fn: Callable[..., Any], *args: Any) -> Any:
    """Run one audio route function under the request's engine context.

    The feature gate is checked here (per request, like the legacy router's
    ``dependencies``) instead of at registration: a long-running process must
    fail closed when the operator flips ``AUDIO_CPP_ENABLED`` off.
    """
    audio_cpp_service._require_audio_cpp_enabled()
    token = audio_cpp_service.set_engine_context(engine_id)
    try:
        return await fn(*args)
    finally:
        audio_cpp_service.reset_engine_context(token)


def _verbs_for(engine_id: str) -> Dict[str, Callable[..., Any]]:
    """The generic-surface verb map, each delegating to the audio route."""

    def status() -> Any:
        return _call(engine_id, audio_cpp_service.status)

    def check_updates() -> Any:
        # The optional ``ref`` query is not part of the generic contract.
        return _call(engine_id, audio_cpp_service.check_updates, None)

    def get_build_settings() -> Any:
        return _call(engine_id, audio_cpp_service.get_build_settings)

    def save_build_settings(settings: Any = None) -> Any:
        return _call(
            engine_id,
            audio_cpp_service.save_build_settings,
            settings if isinstance(settings, dict) else {},
        )

    def install(request: Any = None) -> Any:
        return _call(engine_id, audio_cpp_service.update, request or {})

    def install_source(request: Any = None) -> Any:
        return _call(engine_id, audio_cpp_service.build_source, request or {})

    def cancel(payload: Any = None) -> Any:
        return _call(engine_id, audio_cpp_service.cancel, payload or {})

    def build_options() -> Any:
        return _call(engine_id, audio_cpp_service.get_build_options)

    return {
        "status": status,
        "check_updates": check_updates,
        "get_build_settings": get_build_settings,
        "save_build_settings": save_build_settings,
        "install": install,
        "install_source": install_source,
        "cancel": cancel,
        "build_options": build_options,
    }


def _register_install_settings(engine_id: str) -> None:
    """Register DECLARED install-settings defaults, never invented ones.

    audio.cpp declares no ``settings_defaults``/``lifecycle`` block today, so
    this is a no-op: its build settings are the audio-specific catalog served
    by the verb overrides. A definition that grows either block receives the
    same derivation every other definition uses.
    """
    from backend.engines.definitions.loader import load_default_engine_definitions
    from backend.routes.engine_versions import definition_install_defaults
    from backend.venv_install_settings import register_engine_install_settings

    definition = load_default_engine_definitions().definitions.get(engine_id)
    if definition is None:
        return
    if not definition.lifecycle and not definition.settings_defaults:
        return
    register_engine_install_settings(engine_id, definition_install_defaults(definition))


def register_audio_lifecycle() -> list[str]:
    """Register the generic lifecycle record for every declared audio engine.

    Skips engines whose feature flag is off (a process booted with
    ``AUDIO_CPP_ENABLED`` false serves no audio lifecycle at all) and engines
    that already have a record (re-running startup must not replace it).
    Returns the ids for which a NEW record was created.
    """
    registered: list[str] = []
    for engine_id in audio_engine_ids():
        if not audio_cpp_enabled():
            continue
        if engine_id in engine_versions.LIFECYCLE:
            continue
        _register_install_settings(engine_id)
        engine_versions.LIFECYCLE[engine_id] = EngineLifecycle(
            engine_id=engine_id,
            url_prefix=f"/api/engines/{engine_id}",
            # The shared version store serves these; the llama-family binary
            # verify probe does not apply to audio.cpp.
            version_actions=("activate", "delete", "sync", "retry", "build-config"),
            verbs=_verbs_for(engine_id),
        )
        registered.append(engine_id)
    return registered


__all__ = ["register_audio_lifecycle"]
