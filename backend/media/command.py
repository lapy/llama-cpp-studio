"""Manifest- and CLI-scan-driven validation and safe argv construction.

No shell is ever involved. Preset paths are server-owned; client values are
validated against the manifest's parameter schema, and only declared flags are
emitted. Flag spellings come from the scanned ``--help`` catalogue (verified by
the capability probe), so a future engine shares this builder without a code
branch.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    ValidationError,
    create_model,
)

from backend.media.manifest import (
    ManifestError,
    PresetSelection,
    validate_media_pathsetting,
)


class CommandBuildError(ValueError):
    """A job cannot be turned into a safe, manifest-declared command."""


class MediaParamValidationError(ValueError):
    """Manifest parameter validation refused a request before enqueue."""

    def __init__(self, errors: list[dict[str, Any]]):
        super().__init__("invalid media job parameters")
        self.errors = errors


def _scan_index(sections: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Map normalized parameter keys to their advertised primary flag."""
    index: dict[str, str] = {}
    for section in sections or ():
        for param in (section or {}).get("params") or ():
            if not isinstance(param, Mapping):
                continue
            key = str(param.get("key") or "").strip().lower()
            if not key:
                continue
            flag = str(param.get("primary_flag") or "").strip()
            if not flag:
                flags = [
                    str(item) for item in param.get("flags") or () if str(item).startswith("--")
                ]
                flag = flags[-1] if flags else ""
            if flag:
                index.setdefault(key, flag)
    return index


def scanned_flags(sections: Sequence[Mapping[str, Any]]) -> set[str]:
    """Every long flag advertised by a scanned help catalogue."""
    flags: set[str] = set()
    for section in sections or ():
        for param in (section or {}).get("params") or ():
            if not isinstance(param, Mapping):
                continue
            for flag in param.get("flags") or ():
                text = str(flag)
                if text.startswith("--"):
                    flags.add(text)
    return flags


def _normalize_key(key: str) -> str:
    return str(key).strip().lower().replace("-", "_")


def required_flags(selection: PresetSelection, gpu_profile: Mapping[str, Any]) -> list[str]:
    """Flags the manifest promises to emit for this preset/profile."""
    flags: list[str] = []
    prompt = selection.prompt_binding()
    if prompt.get("flag"):
        flags.append(str(prompt["flag"]))
    for name in ("model", "lora", "output", "references"):
        flag = selection.binding(name).get("flag")
        if flag:
            flags.append(str(flag))
    for _key, spec in selection.parameters().items():
        explicit = spec.get("flag") if isinstance(spec, Mapping) else None
        if explicit:
            flags.append(str(explicit))
    for token in gpu_profile.get("flags") or ():
        if str(token).startswith("-"):
            flags.append(str(token).split("=", 1)[0])
    return list(dict.fromkeys(flags))


def missing_advertised_flags(
    selection: PresetSelection,
    gpu_profile: Mapping[str, Any],
    sections: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Declared flags absent from the installed CLI help.

    Parameters without an explicit ``flag`` are checked by normalized key so a
    renamed upstream flag is reported too.
    """
    advertised = scanned_flags(sections)
    index = _scan_index(sections)
    missing = [flag for flag in required_flags(selection, gpu_profile) if flag not in advertised]
    for key, spec in selection.parameters().items():
        if isinstance(spec, Mapping) and spec.get("flag"):
            continue
        flag = index.get(_normalize_key(key))
        if flag is None:
            missing.append(f"--{str(key).replace('_', '-')}")
        elif flag not in advertised:
            missing.append(flag)
    return list(dict.fromkeys(missing))


def _json_scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _field_for_param(
    key: str,
    spec: Mapping[str, Any],
    default: Any = None,
    *,
    has_default: bool = False,
) -> tuple[Any, Any]:
    """Build a Pydantic field declaration from one manifest parameter."""
    param_type = str(spec.get("type") or "string").lower()
    if not has_default and "default" in spec:
        default = spec.get("default")
        has_default = True
    if param_type in {"int", "integer"}:
        kwargs: dict[str, Any] = {}
        if isinstance(spec.get("min"), (int, float)):
            kwargs["ge"] = int(spec["min"])
        if isinstance(spec.get("max"), (int, float)):
            kwargs["le"] = int(spec["max"])
        kwargs["strict"] = True
        return (int, Field(default=default, **kwargs) if has_default else Field(**kwargs))
    if param_type in {"float", "number"}:
        kwargs = {}
        if isinstance(spec.get("min"), (int, float)):
            kwargs["ge"] = float(spec["min"])
        if isinstance(spec.get("max"), (int, float)):
            kwargs["le"] = float(spec["max"])
        annotation = StrictInt | StrictFloat
        return (
            annotation,
            Field(default=default, **kwargs) if has_default else Field(**kwargs),
        )
    if param_type in {"bool", "boolean"}:
        return (
            bool,
            Field(default=default, strict=True) if has_default else Field(strict=True),
        )
    if param_type == "enum":
        choices = [
            item for item in spec.get("choices") or () if isinstance(item, (str, int, float, bool))
        ]
        if not choices:
            raise CommandBuildError(f"enum parameter {key!r} has no scalar choices")
        from typing import Literal

        literal = Literal[tuple(choices)]  # type: ignore[valid-type]
        return (
            literal,
            Field(default=default) if has_default else Field(...),
        )
    value = str(default) if has_default else ...
    max_length = spec.get("max_length")
    if isinstance(max_length, int) and max_length > 0:
        return (
            str,
            Field(default=value, max_length=max_length)
            if has_default
            else Field(..., max_length=max_length),
        )
    return (str, Field(default=value) if has_default else Field(...))


def validate_job_params(selection: PresetSelection, supplied: Mapping[str, Any]) -> dict[str, Any]:
    """Validate resolved parameter values with a manifest-derived Pydantic model.

    Raises :class:`MediaParamValidationError` carrying field-level errors, which
    the route renders as a 422 validation response before anything is queued.
    """
    parameters = selection.parameters()
    unknown = sorted(set(str(key) for key in supplied) - {str(key) for key in parameters})
    if unknown:
        raise MediaParamValidationError(
            [
                {
                    "loc": [name],
                    "msg": "Extra inputs are not permitted",
                    "type": "extra_forbidden",
                }
                for name in unknown
            ]
        )
    defaults = selection.defaults()
    fields: dict[str, tuple[Any, Any]] = {}
    for key, spec in parameters.items():
        if isinstance(spec, Mapping):
            name = str(key)
            fields[name] = _field_for_param(
                name, spec, defaults.get(name), has_default=name in defaults
            )
    model = create_model(
        "MediaJobParams",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    try:
        validated = model.model_validate(dict(supplied))
    except ValidationError as exc:
        raise MediaParamValidationError(
            [
                {
                    # A union branch adds its type name after the field; expose
                    # one stable field location to API/UI consumers.
                    "loc": [str(error.get("loc", ("",))[0])] if error.get("loc") else [],
                    "msg": str(error.get("msg") or "invalid value"),
                    "type": str(error.get("type") or "value_error"),
                }
                for error in exc.errors()
            ]
        ) from None
    return validated.model_dump()


def validate_job_request(
    selection: PresetSelection,
    *,
    prompt: str,
    supplied_params: Mapping[str, Any],
    ref_asset_ids: Sequence[str],
) -> tuple[dict[str, Any], str]:
    """Validate prompt, reference count and params; return (resolved params, prompt)."""
    prompt_spec = selection.prompt_binding()
    max_length = int(prompt_spec.get("max_length") or 4000)
    text = str(prompt if prompt is not None else "")
    if not text.strip():
        raise MediaParamValidationError(
            [{"loc": ["prompt"], "msg": "Prompt must not be empty", "type": "string_too_short"}]
        )
    if len(text) > max_length:
        raise MediaParamValidationError(
            [
                {
                    "loc": ["prompt"],
                    "msg": f"Prompt is longer than {max_length} characters",
                    "type": "string_too_long",
                }
            ]
        )
    if "\x00" in text:
        raise MediaParamValidationError(
            [{"loc": ["prompt"], "msg": "Prompt contains a NUL byte", "type": "value_error"}]
        )
    references = list(ref_asset_ids or ())
    limit = selection.max_reference_images
    if len(references) > limit:
        message = (
            f"This preset accepts at most {limit} reference image(s)"
            if limit
            else "This preset does not accept reference images"
        )
        raise MediaParamValidationError(
            [{"loc": ["ref_asset_ids"], "msg": message, "type": "too_many_items"}]
        )
    resolved = validate_job_params(selection, supplied_params)
    return resolved, text


def scalar_to_arg(value: Any) -> str:
    """Render one scalar for argv without locale or shell conventions."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CommandBuildError("non-finite numeric value")
        return format(value, ".15g")
    return str(value)


@dataclass
class BuiltJobCommand:
    """Every input needed to spawn one job and reproduce it on disk."""

    executable: str
    args: list[str]
    cwd: Optional[str]
    env_set: dict[str, str] = field(default_factory=dict)
    env_unset: list[str] = field(default_factory=list)
    output_mode: str = "file"
    output_arg: str = ""
    artifact_path: str = ""
    output_dir: Optional[str] = None
    gpu_devices: tuple[int, ...] = ()
    request_document: dict[str, Any] = field(default_factory=dict)

    @property
    def argv(self) -> list[str]:
        return [self.executable, *self.args]


def _binding_flag(selection: PresetSelection, name: str) -> Optional[str]:
    flag = selection.binding(name).get("flag")
    return str(flag) if flag else None


def _parameter_flag(key: str, spec: Mapping[str, Any], index: Mapping[str, str]) -> str:
    explicit = spec.get("flag")
    if explicit:
        return str(explicit)
    flag = index.get(_normalize_key(key))
    if not flag:
        raise CommandBuildError(
            f"parameter {key!r} has no explicit flag and was not found in scanned help"
        )
    return flag


def build_job_command(
    selection: PresetSelection,
    *,
    gpu_profile: Mapping[str, Any],
    resolved_params: Mapping[str, Any],
    ref_paths: Sequence[str],
    job_dir: str,
    executable: str,
    scan_sections: Sequence[Mapping[str, Any]],
    active_row: Mapping[str, Any] | None = None,
) -> BuiltJobCommand:
    """Build explicit argv/env for one preset from the manifest + scanned CLI."""
    del active_row  # executable/environment resolution happens in the service layer
    scan = _scan_index(scan_sections)
    advertised = scanned_flags(scan_sections)
    missing = missing_advertised_flags(selection, gpu_profile, scan_sections)
    if missing:
        raise CommandBuildError(
            "installed CLI does not advertise required flags: " + ", ".join(missing)
        )

    subcommand = [str(item) for item in selection.kind.get("subcommand") or ()]
    if not subcommand:
        raise CommandBuildError(f"kind {selection.kind_id!r} declares no subcommand")
    args: list[str] = list(subcommand)

    model_path = validate_media_pathsetting(selection.model_path, "model_path")
    model_flag = _binding_flag(selection, "model")
    if not model_flag:
        raise CommandBuildError("manifest declares no model binding flag")
    args += [model_flag, model_path]

    prompt_binding = selection.prompt_binding()
    prompt_flag = str(prompt_binding.get("flag") or "")
    if not prompt_flag:
        raise CommandBuildError("manifest declares no prompt binding flag")
    args += [prompt_flag, str(resolved_params.get("prompt") or "")]

    parameters = selection.parameters()
    bool_keys = [
        key
        for key, spec in parameters.items()
        if isinstance(spec, Mapping) and str(spec.get("type") or "").lower() in {"bool", "boolean"}
    ]
    ordered_keys = [key for key in parameters if key not in bool_keys]
    for key in ordered_keys:
        spec = parameters[key]
        if not isinstance(spec, Mapping):
            continue
        flag = _parameter_flag(str(key), spec, scan)
        if flag not in advertised:
            raise CommandBuildError(f"parameter flag {flag} is not advertised by help")
        value = resolved_params.get(key, spec.get("default"))
        if value is None:
            continue
        args += [flag, scalar_to_arg(value)]

    output = selection.output_descriptor()
    artifact_name = str(output["artifact"])
    if os.path.basename(artifact_name) != artifact_name or artifact_name in {"", ".", ".."}:
        raise CommandBuildError("unsafe artifact filename in manifest")
    output_flag = _binding_flag(selection, "output")
    if not output_flag:
        raise CommandBuildError("manifest declares no output binding flag")
    artifact_path = os.path.join(job_dir, artifact_name)
    output_dir: Optional[str] = None
    if output["mode"] == "directory":
        output_dir = os.path.join(job_dir, "_output")
        os.makedirs(output_dir, exist_ok=True)
        output_arg = output_dir
    else:
        output_arg = artifact_path
    args += [output_flag, output_arg]

    lora_path = selection.lora_path
    lora_flag = _binding_flag(selection, "lora")
    if lora_path:
        if not lora_flag:
            raise CommandBuildError("preset supplies lora_path but manifest has no lora binding")
        args += [lora_flag, validate_media_pathsetting(lora_path, "lora_path")]

    for key in bool_keys:
        spec = parameters[key]
        if not isinstance(spec, Mapping):
            continue
        flag = _parameter_flag(str(key), spec, scan)
        if flag not in advertised:
            raise CommandBuildError(f"parameter flag {flag} is not advertised by help")
        if bool(resolved_params.get(key, spec.get("default"))):
            args.append(flag)

    reference_flag = _binding_flag(selection, "references")
    if ref_paths:
        if not reference_flag:
            raise CommandBuildError(
                "reference images supplied but manifest has no reference binding"
            )
        for path in ref_paths:
            args += [reference_flag, str(path)]

    for token in gpu_profile.get("flags") or ():
        text = str(token)
        if text.startswith("-") and text.split("=", 1)[0] not in advertised:
            raise CommandBuildError(f"GPU profile flag {text} is not advertised by help")
        args.append(text)

    devices = tuple(int(item) for item in gpu_profile.get("devices") or ())
    if not devices:
        raise CommandBuildError("GPU profile has no target devices")
    request_document = {
        "schema_version": 1,
        "preset_id": selection.preset_id,
        "engine_id": selection.engine.engine_id,
        "kind": selection.kind_id,
        "gpu_profile": str(gpu_profile.get("id") or ""),
        "gpu_devices": list(devices),
        "gpu_profile_flags": [str(item) for item in gpu_profile.get("flags") or ()],
        "model_path": model_path,
        "lora_path": lora_path or None,
        "params": dict(resolved_params),
        "argv": [executable, *args],
        "cwd": None,
        "output": {
            "mode": output["mode"],
            "arg": output_arg,
            "artifact": artifact_path,
        },
    }
    return BuiltJobCommand(
        executable=executable,
        args=args,
        cwd=None,
        output_mode=str(output["mode"]),
        output_arg=output_arg,
        artifact_path=artifact_path,
        output_dir=output_dir,
        gpu_devices=devices,
        request_document=request_document,
    )


def resolve_reference_paths(
    selection: PresetSelection, asset_ids: Sequence[str], asset_store: Any
) -> list[str]:
    """Resolve client asset IDs strictly inside the content-addressed asset root."""
    paths: list[str] = []
    for asset_id in asset_ids:
        try:
            path = asset_store.resolve(asset_id)
        except Exception as exc:  # noqa: BLE001 - normalize storage errors to a 422 field error
            raise MediaParamValidationError(
                [
                    {
                        "loc": ["ref_asset_ids"],
                        "msg": f"Unknown or invalid reference image {str(asset_id)[:80]!r}: {exc}",
                        "type": "value_error",
                    }
                ]
            ) from None
        paths.append(str(path))
    return paths


# ---------------------------------------------------------------------------
# Runtime environment for one-shot jobs
# ---------------------------------------------------------------------------


def build_job_environment(
    selection: PresetSelection,
    *,
    active: Mapping[str, Any],
    executable: str,
    devices: Sequence[int],
) -> tuple[dict[str, str], list[str], Optional[str]]:
    """Compose the process environment using the definition's runtime profile.

    Reuses Studio's launch environment contract (baseline allowlist, managed
    CUDA/cache paths, required-variable validation) while forcing an explicit
    CUDA visibility selection for the job's GPU profile.
    """
    from backend.engines.caches import resolve_profile_caches
    from backend.proxy.launch_spec import LaunchCompileError, _compile_env

    definition = selection.engine.definition
    profile: Mapping[str, Any] = {}
    if definition is not None:
        try:
            profile = definition.profile("")
        except Exception:  # noqa: BLE001 - no profile still allows a manifest-only job
            profile = {}
    env_spec = profile.get("env") if isinstance(profile.get("env"), Mapping) else {}
    engine_defaults = {
        str(key): str(value) for key, value in (env_spec.get("defaults") or {}).items()
    }
    bin_dir = os.path.dirname(executable)
    engine_defaults.update(resolve_profile_caches(env_spec, active))
    required_env = []
    for entry in env_spec.get("required") or ():
        if isinstance(entry, Mapping):
            required_env.append((str(entry.get("name") or ""), str(entry.get("error") or "")))
        else:
            required_env.append((str(entry), ""))
    required_path: list[str] = []
    kind = str(
        ((definition.profile("") if definition else {}) or {}).get("executable", {}).get("kind")
        or ""
    )
    if bin_dir and (
        kind in {"venv_console_script", "venv_python"} or env_spec.get("prepend_bin_to_path")
    ):
        required_path = [bin_dir]
    required_ld: list[str] = []
    cuda_spec = env_spec.get("cuda")
    if cuda_spec:
        from backend.cuda_installer import get_cuda_installer

        cuda_version = str((active or {}).get("cuda_version") or "")
        if not cuda_version and isinstance(cuda_spec, str):
            cuda_version = cuda_spec
        try:
            cuda_env = get_cuda_installer().get_cuda_env(cuda_version or None)
        except Exception:  # noqa: BLE001 - release bundles carry their own runtime
            cuda_env = {}
        required_ld = [
            part for part in str(cuda_env.get("LD_LIBRARY_PATH") or "").split(os.pathsep) if part
        ]
        required_path = [
            part for part in str(cuda_env.get("PATH") or "").split(os.pathsep) if part
        ] + required_path
        engine_defaults.update(
            {
                key: value
                for key, value in cuda_env.items()
                if key not in {"PATH", "LD_LIBRARY_PATH"}
            }
        )
        cuda_root = str(cuda_env.get("CUDA_HOME") or cuda_env.get("CUDA_PATH") or "")
        if cuda_root:
            from backend.cuda_host_compiler import cuda12_runtime_host_compiler_env

            for name, value in cuda12_runtime_host_compiler_env(
                cuda_root, cuda_version or None
            ).items():
                engine_defaults.setdefault(name, value)

    expected_visible = ",".join(str(index) for index in devices)
    try:
        # Compose through the shared launch environment contract. Use the
        # explicit visibility value rather than gpu_mode=selected so an empty
        # startup inventory cannot reject a lease-validated device set; the
        # lease manager itself verifies every device with a live probe.
        env = _compile_env(
            {"runtime_env": {"CUDA_VISIBLE_DEVICES": expected_visible}},
            engine=selection.engine.engine_id,
            required_ld=required_ld,
            required_path=required_path,
            engine_defaults=engine_defaults,
            active=active,
        )
    except LaunchCompileError as exc:
        raise CommandBuildError(f"could not compose runtime environment: {exc}") from exc

    final_env = dict(os.environ)
    final_env.update({str(key): str(value) for key, value in env.set.items()})
    for key in env.unset:
        final_env.pop(key, None)
    missing = [(name, message) for name, message in required_env if not final_env.get(name)]
    if missing:
        name, message = missing[0]
        raise CommandBuildError(message or f"runtime requires {name}")

    actual_visible = str(env.set.get("CUDA_VISIBLE_DEVICES") or "")
    if actual_visible != expected_visible:
        raise CommandBuildError("CUDA_VISIBLE_DEVICES was not pinned to the GPU profile devices")
    return dict(env.set), list(env.unset), None


__all__ = [
    "BuiltJobCommand",
    "CommandBuildError",
    "MediaParamValidationError",
    "build_job_command",
    "build_job_environment",
    "missing_advertised_flags",
    "required_flags",
    "resolve_reference_paths",
    "scalar_to_arg",
    "scanned_flags",
    "validate_job_params",
    "validate_job_request",
]
