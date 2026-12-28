"""Engine capability descriptors."""

from fastapi import APIRouter

from backend.concurrency import run_blocking
from backend.data_store import get_store
from backend.engines.registry import (
    active_engine_row_is_runnable,
    engine_registry_payload,
)
from backend.feature_flags import audio_cpp_enabled
from backend.media.manifest import default_manifest_registry
from backend.media.openai_tasks import media_task_descriptor
from backend.routes.engine_versions import LIFECYCLE, generic_verb_names


router = APIRouter()

# Version-scoped actions a lifecycle family serves. The generic version routes
# exist for every engine; this declaration is what the UI may offer without
# inventing a verb the installer/host cannot execute.
VERSION_ACTIONS_BY_INSTALL_KIND = {
    "python_venv": ("activate", "delete", "sync", "retry"),
    "cmake": ("activate", "delete", "sync", "retry", "verify", "build-config"),
    "prebuilt": ("activate", "delete"),
}


@router.get("")
async def list_engine_descriptors():
    """Engine descriptors plus per-engine store reads (off the event loop)."""
    return await run_blocking(_engine_descriptors_payload)


def _engine_descriptors_payload():
    store = get_store()
    payload = engine_registry_payload()
    media_manifests = default_manifest_registry()
    for descriptor in payload["engines"]:
        engine_id = descriptor["id"]
        active = store.get_active_engine_version(engine_id)
        descriptor["active_version"] = active.get("version") if active else None
        descriptor["runnable"] = active_engine_row_is_runnable(engine_id, active)
        descriptor["installed_versions"] = len(store.get_engine_versions(engine_id))
        descriptor["enabled"] = audio_cpp_enabled() if engine_id == "audio_cpp" else True
        # Authoritative (YAML-onboarded) engines carry their routing facts so
        # the UI needs no local entry.
        lc = LIFECYCLE.get(engine_id)
        if lc is not None:
            descriptor["generic_lifecycle"] = True
            descriptor["generic_verbs"] = generic_verb_names(lc)
            # An engine whose definition prefers source installs (e.g. the
            # SGLang SM70 forks) serves `install` by scheduling a source build;
            # the UI must not offer a release install it cannot perform.
            descriptor["prefer_source_install"] = bool(lc.prefer_source_install)
            install_kind = str(descriptor.get("install_kind") or "")
            descriptor["version_actions"] = list(
                lc.version_actions
                or VERSION_ACTIONS_BY_INSTALL_KIND.get(install_kind, ("activate", "delete"))
            )
            descriptor["build_options"] = install_kind == "cmake"
            # The installer handle is the log-tail capability: only
            # venv/native-host records have one.
            descriptor["logs"] = lc.get_installer is not None
            if lc.update_source is not None:
                descriptor["update_kind"] = lc.update_source.kind
        if engine_id == "audio_cpp" and active:
            build_config = (
                active.get("build_config") if isinstance(active.get("build_config"), dict) else {}
            )
            backend = str(build_config.get("backend") or "cpu")
            descriptor["available_runtime_backends"] = list(dict.fromkeys(["cpu", backend]))
            descriptor["active_source_commit"] = active.get("source_commit")
        media_signal = media_task_descriptor(media_manifests.engine(engine_id))
        if media_signal is not None:
            descriptor.update(media_signal)
    return payload
