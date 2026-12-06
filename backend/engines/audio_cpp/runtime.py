"""Pure runtime adapter for one audio.cpp model behind Studio proxy."""

from __future__ import annotations

from backend.engines.audio_cpp.identity import default_audio_engine_id

import hashlib
import os
import re
from typing import Any, Dict, List

from backend.engines.audio_cpp.artifact import (
    audio_builtin_model_id,
    audio_model_ready,
    audio_sidecar_root,
    resolve_audio_bundle_root,
    resolve_audio_model_path,
)
from backend.engines.audio_cpp.voices import (
    colocate_packaged_embeddings,
    discover_packaged_voices,
    spec_default_voice,
)
from backend.engines.audio_cpp.build_capabilities import server_ui_available
from backend.audio.community_voices import installed_voice_dir
from backend.audio.model_config import validate_audio_model_config
from backend.audio.families.tts import family_requires_session_voice, is_tts_task
from backend.audio.voice_presets import (
    normalize_default_voice_preset,
    normalize_voice_presets,
    resolve_session_voice_default,
    seed_session_voice_from_ids,
)
from backend.engines.params import get_version_entry, param_index_from_entry
from backend.engines.audio_cpp.integration.constants import STUDIO_OWNED_FLAGS as _STUDIO_FLAGS
from backend.engines.scan.scanner import (
    _audio_cpp_model_spec_override,
    _audio_cpp_source_root,
)
from backend.feature_flags import audio_cpp_enabled
from backend.logging_config import get_logger
from backend.models.config import normalize_model_config
from backend.reference_audio import reference_audio_storage_root
from backend.runtime_env import audio_cpp_library_dirs, build_runtime_process_env


logger = get_logger(__name__)


def _sidecar_root() -> str:
    return audio_sidecar_root()


def launch_macro() -> Dict[str, str]:
    """Launch-manifest macro that carries the sidecar config (engine data)."""
    from backend.engines.registry import get_engine_spec

    spec = get_engine_spec(default_audio_engine_id())
    protocol = dict(spec.protocol) if spec is not None else {}
    launch = dict(protocol.get("launch") or {})
    if not launch:
        raise RuntimeError("audio.cpp launch macro contract is unavailable")
    return launch


def _safe_sidecar_name(stable_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", stable_id).strip("-._")[:72]
    digest = hashlib.sha256(stable_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug or 'audio-model'}-{digest}.json"


def _artifact_model_path(model: dict) -> str:
    return resolve_audio_model_path(model)


def _clean_options(value: Any) -> dict:
    if not isinstance(value, dict):
        return {}
    return {
        str(key): nested
        for key, nested in value.items()
        if str(key) and nested is not None and nested != ""
    }


def _custom_args(raw: Any) -> List[str]:
    import shlex

    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid custom_args shell syntax: {exc}") from exc
    for token in tokens:
        if token.split("=", 1)[0] in _STUDIO_FLAGS:
            raise ValueError(f"{token.split('=', 1)[0]} is Studio-owned for audio.cpp")
    return tokens


def _flag_tokens(key: str, value: Any, row: dict) -> List[str]:
    flag = row.get("primary_flag")
    negative = row.get("negative_flag")
    kind = row.get("value_kind") or "scalar"
    if kind == "flag":
        if value is True and flag:
            return [str(flag)]
        if value is False and negative:
            return [str(negative)]
        return []
    if value is None or value == "" or value == [] or not flag:
        return []
    if kind == "repeatable":
        output: List[str] = []
        for item in value if isinstance(value, list) else [value]:
            output.extend([str(flag), str(item)])
        return output
    return [str(flag), str(value)]


def _server_flag_tokens(store: Any, active: dict, config: dict) -> List[str]:
    entry = get_version_entry(store, default_audio_engine_id(), str(active.get("version") or ""))
    # CLI help also advertises keys such as log/backend. Filter before indexing
    # so a CLI-only row cannot hide the server's supported flag of the same name.
    server_entry = {
        **(entry or {}),
        "sections": [
            {
                **section,
                "params": [
                    row
                    for row in section.get("params") or []
                    if row.get("transport") == "server_flag" and row.get("scope") == "process"
                ],
            }
            for section in (entry or {}).get("sections") or []
        ],
    }
    index = param_index_from_entry(server_entry)
    output: List[str] = []
    for key, row in index.items():
        if row.get("reserved"):
            continue
        if str(row.get("scope") or "process") != "process":
            continue
        if str(row.get("transport") or "server_flag") != "server_flag":
            continue
        flag = str(row.get("primary_flag") or "")
        if flag in (_STUDIO_FLAGS - {"--ui", "--no-ui", "--ui-management"}) or key in {
            "config",
            "host",
            "port",
            "backend",
            "device",
            "threads",
            "lazy_load",
        }:
            continue
        if key in {"ui", "ui_management"} and not server_ui_available(active):
            continue
        value = config.get(key)
        if _is_help_artifact_value(row, value):
            # A config saved while help prose was read as a default (for
            # example "default preserves existing dispatch" -> backend_impl
            # "preserves") would make the engine reject the launch. The engine
            # default dispatch is the intended behavior, so drop the value.
            logger.warning(
                "Ignoring %s=%r for audio.cpp: the value came from help prose, "
                "not from a stated default",
                key,
                value,
            )
            continue
        output.extend(_flag_tokens(key, value, row))
    output.extend(_custom_args(config.get("custom_args")))
    return output


def _is_help_artifact_value(row: dict, value: Any) -> bool:
    """True when ``value`` was copied from help prose rather than stated as a default."""
    if value is None or value == "":
        return False
    from backend.engines.scan.default_fragments import is_documentation_default_artifact

    return is_documentation_default_artifact(str(row.get("description") or ""), value)


def _runtime_env(active: dict, config: dict) -> List[str]:
    raw = config.get("runtime_env")
    user_env = {
        str(key): str(value)
        for key, value in (raw.items() if isinstance(raw, dict) else [])
        if str(key)
        and not str(key).startswith("LLAMA_STUDIO_")
        and value is not None
        and value != ""
    }
    server_binary = str(active.get("server_binary_path") or "")
    source_path = str(active.get("source_path") or "")
    build_backend = str((active.get("build_config") or {}).get("backend") or "cpu").lower()
    include_cuda = build_backend == "cuda"
    env = build_runtime_process_env(
        user_env,
        library_dirs=audio_cpp_library_dirs(server_binary, source_path),
        include_cuda=include_cuda,
    )
    # audio.cpp's launcher is the frozen audio family compiler, not a runtime
    # profile, so it applies the same managed native cache policy here. The
    # driver's compute cache (PTX/cubin finalization) and audio.cpp's own
    # eSpeak extraction cache both default under $HOME.
    from backend.engines.caches import (
        NATIVE_JIT_CACHES,
        cache_environment,
        ensure_cache_dirs,
        install_dir_for,
    )

    install_dir = install_dir_for(active)
    if install_dir:
        ensure_cache_dirs(install_dir, NATIVE_JIT_CACHES)
        for name, path in cache_environment(install_dir, NATIVE_JIT_CACHES).items():
            env.setdefault(name, path)
    return [f"{key}={env[key]}" for key in sorted(env)]


def build_audio_cpp_runtime(
    store: Any,
    model: dict,
    config: dict,
    stable_id: str,
) -> Dict[str, Any]:
    """Return command, environment, and generated sidecar content without writing."""

    if not audio_cpp_enabled():
        raise ValueError("The audio.cpp integration is disabled by AUDIO_CPP_ENABLED")
    active = store.get_active_engine_version(default_audio_engine_id())
    if not active or not active.get("server_binary_path"):
        raise ValueError("No active audio.cpp server binary configured")
    server_binary = os.path.abspath(str(active["server_binary_path"]))
    if not os.path.isfile(server_binary):
        raise ValueError(f"audio.cpp server binary not found at: {server_binary}")
    model_path = _artifact_model_path(model)
    if not audio_model_ready(model):
        raise ValueError("Prepared audio.cpp model path does not exist")
    builtin = bool(audio_builtin_model_id(model))
    if not builtin:
        colocate_packaged_embeddings(model_path)

    validate_audio_model_config(
        store,
        model,
        normalize_model_config(model.get("config")),
        allow_scan=False,
    )

    sidecar_path = os.path.join(
        _sidecar_root(),
        _safe_sidecar_name(stable_id),
    )
    # Source builds are not AUDIOCPP_DEPLOYMENT_BUILD — package/contract specs live
    # under the checkout's model_specs/. Inject --model-spec-override and start the
    # server with cwd=source root: some server paths call model_contract() outside
    # ScopedSpecOverride and only discover specs via current_path().
    cli_or_server = str(active.get("cli_binary_path") or server_binary)
    source_root = _audio_cpp_source_root(active, cli_or_server)
    if not source_root:
        recorded = str(active.get("source_path") or "").strip()
        if recorded and os.path.isdir(recorded):
            source_root = os.path.abspath(recorded)
    spec_override = str(config.get("model_spec_override") or "").strip()
    family = str(config["family"])
    if not spec_override:
        discovered = _audio_cpp_model_spec_override(active, cli_or_server)
        # Source-checkout model_specs/ does not contain every bundled family
        # (silero_vad is embedded). Only inject the override when this family
        # actually has a spec file, otherwise the server fails to start.
        if (
            discovered
            and os.path.isdir(discovered)
            and os.path.isfile(os.path.join(discovered, f"{family}.json"))
        ):
            spec_override = discovered
    model_row: Dict[str, Any] = {
        "id": stable_id,
        "family": str(config["family"]),
        "path": model_path,
        "task": str(config["task"]),
        "mode": str(config["mode"]),
        "load_options": _clean_options(config.get("load_options")),
        "session_options": _clean_options(config.get("session_options")),
    }
    for key in ("config", "weight"):
        if config.get(key) not in (None, ""):
            model_row[key] = config[key]
    if spec_override:
        model_row["model_spec_override"] = spec_override
    if "model_lazy" in config:
        model_row["lazy"] = bool(config["model_lazy"])
    bundle_root = (
        ""
        if builtin
        else resolve_audio_bundle_root(model)
        or (model_path if os.path.isdir(model_path) else os.path.dirname(model_path))
    )
    reference_root = reference_audio_storage_root(
        bundle_root,
        storage_key=model.get("id"),
    )
    presets = normalize_voice_presets(
        config.get("voice_presets"),
        model_root=bundle_root,
        reference_root=reference_root,
    )
    if presets:
        model_row["voice_presets"] = presets
    default_preset = normalize_default_voice_preset(
        config.get("default_voice_preset"),
        model_root=bundle_root,
        reference_root=reference_root,
        voice_presets=presets,
    )
    if is_tts_task(config.get("task")) and family_requires_session_voice(
        config.get("family"),
        spec_override or source_root,
    ):
        default_preset = resolve_session_voice_default(
            config,
            model_root=bundle_root,
            reference_root=reference_root,
            voice_presets=presets,
        )
        if default_preset is None:
            source_path = spec_override or source_root
            preferred_voice = spec_default_voice(source_path, config.get("family"))
            voices = discover_packaged_voices(
                model_path,
                family=config.get("family"),
                source_path=source_path,
            )
            if seed_session_voice_from_ids(
                config,
                voices,
                model_root=bundle_root,
                reference_root=reference_root,
                preferred=preferred_voice,
            ):
                presets = normalize_voice_presets(
                    config.get("voice_presets"),
                    model_root=bundle_root,
                    reference_root=reference_root,
                )
                if presets:
                    model_row["voice_presets"] = presets
                default_preset = resolve_session_voice_default(
                    config,
                    model_root=bundle_root,
                    reference_root=reference_root,
                    voice_presets=presets,
                )
    if default_preset is not None:
        model_row["default_voice_preset"] = default_preset

    sidecar = {
        "host": "127.0.0.1",
        "port": 8080,
        "backend": str(config.get("backend") or "cpu"),
        "models": [model_row],
    }
    if not server_ui_available(active):
        sidecar.update(ui=False, ui_management=False)
    # Absence means the installed engine's default, not a Studio-pinned value.
    for key in ("device", "threads"):
        if config.get(key) not in (None, ""):
            sidecar[key] = int(config[key])
    if config.get("lazy_load") is not None:
        sidecar["lazy_load"] = bool(config["lazy_load"])
    if spec_override:
        sidecar["model_spec_override"] = spec_override
    voice_dir = installed_voice_dir()
    if voice_dir:
        sidecar["voice_dir"] = voice_dir
    launch = launch_macro()
    macro = launch["config_macro"]
    argv = [
        server_binary,
        launch["config_flag"],
        f"${{{macro}}}",
        "--host",
        "127.0.0.1",
        "--port",
        "${PORT}",
        *_server_flag_tokens(store, active, config),
    ]
    if spec_override:
        argv.extend(["--model-spec-override", spec_override])
    return {
        "cmd_argv": argv,
        "cmd_cwd": source_root,
        "env": _runtime_env(active, config),
        "macros": {macro: sidecar_path},
        "sidecar_path": sidecar_path,
        "sidecar": sidecar,
        "use_model_name": stable_id,
        "proxy_model_id": stable_id,
    }
