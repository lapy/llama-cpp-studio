"""Validation for the schema-v2 ``one_shot_jobs`` manifest section.

The generic media job runner is engine-neutral. The owning engine definition
declares the generic runner mechanics (executable, readiness probes, GPU
profiles); task kinds, CLI bindings, parameters, stages/progress rules and
presets come from data-only media model catalog profiles and are merged into
the manifest registry before this vocabulary validates them. Legacy engines
may still declare ``kinds`` directly in YAML.

This module owns the strict hand-rolled vocabulary for that section. Unknown
keys are rejected and cross-references (preset -> GPU profiles, progress rule
-> stage, preset defaults -> kind parameters, parameter flags -> bindings) are
checked at definition/catalog load time, not when a job is submitted.

Defaults are normalised into the returned mapping: ``timeout_seconds`` becomes
3600, a GPU profile's ``safety_floor_mib`` becomes 1024, a parameter's binding
``flag`` is derived from its key when not given explicitly, and model/LoRA
bindings report ``required``/``optional``.  Preset ``defaults`` stay as the
declared overrides; :func:`merge_parameter_defaults` resolves them over the
kind's parameter defaults with the same type/bounds validation.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from backend.engines.definitions.schema import (
    PROFILE_EXECUTABLE_KINDS,
    _TOKEN_RE,
    DefinitionError,
    _check_argv_list,
    _check_bool,
    _check_kind,
    _check_str,
    _require,
)

DEFAULT_TIMEOUT_SECONDS = 3600
DEFAULT_SAFETY_FLOOR_MIB = 1024

TOP_LEVEL_KEYS = frozenset({"timeout_seconds", "executable", "readiness", "gpu_profiles", "kinds"})
KIND_KEYS = frozenset(
    {
        "label",
        "description",
        "subcommand",
        "scan",
        "prompt_binding",
        "bindings",
        "parameters",
        "stages",
        "progress",
        "presets",
    }
)
BINDING_KEYS = ("model", "lora", "output", "references")
PARAMETER_TYPES = frozenset({"enum", "integer", "number", "boolean", "string"})
OUTPUT_MODES = frozenset({"file", "directory"})
POSTPROCESSING_STAGE = "postprocessing"

_FLAG_RE = re.compile(r"^--[A-Za-z0-9][A-Za-z0-9_.-]*$")
_ARTIFACT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_JSON_PATH_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")
_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")
MEDIA_DATA_DIR_TOKEN = "{data_dir}"


# ---------------------------------------------------------------------------
# Small shared checks
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _reject_unknown(value: Mapping[str, Any], allowed: Any, name: str, where: str) -> None:
    unknown = set(value) - set(allowed)
    _require(not unknown, f"{name} has unknown keys {sorted(unknown, key=str)}", where)


def _check_token(name: str, value: Any, where: str) -> str:
    token = _check_str(name, value, where)
    _require(
        bool(_TOKEN_RE.match(token)),
        f"{name} {token!r} must be a lower-case token",
        where,
    )
    return token


def _check_flag(name: str, value: Any, where: str) -> str:
    flag = _check_str(name, value, where)
    _require(
        bool(_FLAG_RE.match(flag)),
        f"{name} must be a long CLI flag (--flag), got {flag!r}",
        where,
    )
    return flag


def _check_argv(name: str, value: Any, where: str, *, allow_empty: bool = False) -> List[str]:
    argv = _check_argv_list(name, value, where)
    _require(allow_empty or bool(argv), f"{name} must not be empty", where)
    return list(argv)


def _check_regex(pattern: str, name: str, where: str) -> None:
    try:
        re.compile(pattern)
    except re.error as exc:
        raise DefinitionError(f"{where}: {name} is not a valid regex: {exc}") from None


def _check_absolute_path(name: str, value: Any, where: str) -> str:
    path = _check_str(name, value, where)
    _require("\x00" not in path, f"{name} must not contain NUL bytes", where)
    token_prefix = path == MEDIA_DATA_DIR_TOKEN or path.startswith(MEDIA_DATA_DIR_TOKEN + "/")
    absolute = (
        token_prefix
        or path.startswith("/")
        or bool(_WINDOWS_ABS_RE.match(path))
        or path.startswith("\\\\")
    )
    _require(
        absolute,
        f"{name} must be an absolute path or start with {MEDIA_DATA_DIR_TOKEN}/, got {path!r}",
        where,
    )
    parts = [part for part in re.split(r"[\\/]+", path) if part]
    _require(".." not in parts, f"{name} must not contain '..' path segments", where)
    _require("." not in parts, f"{name} must not contain '.' path segments", where)
    return path


def _scalar_equal(left: Any, right: Any) -> bool:
    # bool is an int subclass; an enum choice True must not accept 1.
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    return left == right


def _is_json_scalar(value: Any) -> bool:
    if value is None or isinstance(value, (str, bool)):
        return True
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


# ---------------------------------------------------------------------------
# Readiness probes
# ---------------------------------------------------------------------------


def _validate_probe(probe: Any, where: str) -> Dict[str, Any]:
    _require(isinstance(probe, Mapping), "probe must be a mapping", where)
    _reject_unknown(probe, {"id", "argv", "expect_regex", "json_expect"}, "probe", where)
    out: Dict[str, Any] = {
        "id": _check_token("probe.id", probe.get("id"), where),
        "argv": _check_argv("probe.argv", probe.get("argv"), where),
    }
    if "expect_regex" in probe:
        pattern = _check_str("probe.expect_regex", probe["expect_regex"], where)
        _check_regex(pattern, "probe.expect_regex", where)
        out["expect_regex"] = pattern
    if "json_expect" in probe:
        expected = probe["json_expect"]
        _require(
            isinstance(expected, Mapping) and bool(expected),
            "probe.json_expect must be a non-empty mapping",
            where,
        )
        normalized: Dict[str, Any] = {}
        for path, value in expected.items():
            _require(
                isinstance(path, str) and bool(_JSON_PATH_RE.match(path)),
                f"probe.json_expect has invalid dotted path {path!r}",
                where,
            )
            if isinstance(value, (list, tuple)):
                _require(
                    bool(value) and all(_is_json_scalar(item) for item in value),
                    f"probe.json_expect.{path} must be a scalar or non-empty list "
                    "of scalar expected values",
                    where,
                )
                normalized[path] = list(value)
            else:
                _require(
                    _is_json_scalar(value),
                    f"probe.json_expect.{path} must be a scalar or non-empty list "
                    "of scalar expected values",
                    where,
                )
                normalized[path] = value
        out["json_expect"] = normalized
    return out


def _validate_readiness(value: Any, where: str) -> Dict[str, Any]:
    _require(isinstance(value, Mapping), "readiness must be a mapping", where)
    _reject_unknown(value, {"probes"}, "readiness", where)
    probes = value.get("probes")
    _require(
        isinstance(probes, Sequence) and not isinstance(probes, (str, bytes)) and bool(probes),
        "readiness.probes must be a non-empty list",
        where,
    )
    rows: List[Dict[str, Any]] = []
    seen_ids: List[str] = []
    for index, probe in enumerate(probes):
        row = _validate_probe(probe, f"{where}.probes[{index}]")
        _require(row["id"] not in seen_ids, f"duplicate readiness probe id {row['id']!r}", where)
        seen_ids.append(row["id"])
        rows.append(row)
    return {"probes": rows}


# ---------------------------------------------------------------------------
# Executable and GPU profiles
# ---------------------------------------------------------------------------


def _validate_executable(value: Any, where: str) -> Dict[str, Any]:
    _require(isinstance(value, Mapping), "executable must be a mapping", where)
    _reject_unknown(value, {"kind", "name"}, "executable", where)
    kind = _check_kind("executable.kind", value.get("kind"), PROFILE_EXECUTABLE_KINDS, where)
    if kind in {"native_artifact", "venv_console_script"} or "name" in value:
        name = _check_str("executable.name", value.get("name"), where)
        return {"kind": kind, "name": name}
    return {"kind": kind}


def _validate_gpu_profile(profile: Any, where: str) -> Dict[str, Any]:
    _require(isinstance(profile, Mapping), "gpu profile must be a mapping", where)
    _reject_unknown(
        profile, {"label", "devices", "flags", "safety_floor_mib"}, "gpu profile", where
    )
    label = _check_str("gpu profile label", profile.get("label"), where)
    devices = profile.get("devices")
    _require(
        isinstance(devices, Sequence) and not isinstance(devices, (str, bytes)) and bool(devices),
        "gpu profile devices must be a non-empty list",
        where,
    )
    normalized_devices: List[int] = []
    for index, device in enumerate(devices):
        _require(
            _is_int(device) and device >= 0,
            f"gpu profile devices[{index}] must be an integer >= 0",
            where,
        )
        normalized_devices.append(int(device))
    _require(
        len(set(normalized_devices)) == len(normalized_devices),
        "gpu profile devices contains duplicates",
        where,
    )
    flags = _check_argv("gpu profile flags", profile.get("flags", []), where, allow_empty=True)
    floor = profile.get("safety_floor_mib", DEFAULT_SAFETY_FLOOR_MIB)
    _require(
        _is_number(floor) and floor > 0,
        "gpu profile safety_floor_mib must be a positive number",
        where,
    )
    return {
        "label": label,
        "devices": normalized_devices,
        "flags": flags,
        "safety_floor_mib": floor,
    }


def _validate_gpu_profiles(value: Any, where: str) -> Dict[str, Dict[str, Any]]:
    _require(
        isinstance(value, Mapping) and bool(value),
        "gpu_profiles must be a non-empty mapping",
        where,
    )
    profiles: Dict[str, Dict[str, Any]] = {}
    for raw_name, raw_profile in value.items():
        name = _check_token("gpu profile id", raw_name, where)
        profiles[name] = _validate_gpu_profile(raw_profile, f"{where}.{name}")
    return profiles


# ---------------------------------------------------------------------------
# Typed parameters and preset defaults
# ---------------------------------------------------------------------------


def _validate_parameter_value(name: str, spec: Mapping[str, Any], value: Any, where: str) -> None:
    """Validate one resolved value (default or override) against its parameter schema."""
    param_type = spec["type"]
    if param_type == "enum":
        choices = spec["choices"]
        _require(
            any(_scalar_equal(value, choice) for choice in choices),
            f"parameter {name!r} must be one of {choices!r}, got {value!r}",
            where,
        )
    elif param_type == "integer":
        _require(_is_int(value), f"parameter {name!r} must be an integer, got {value!r}", where)
        _require(
            spec["min"] <= value <= spec["max"],
            f"parameter {name!r} must be within {spec['min']}..{spec['max']}, got {value!r}",
            where,
        )
    elif param_type == "number":
        _require(
            _is_number(value), f"parameter {name!r} must be a finite number, got {value!r}", where
        )
        _require(
            spec["min"] <= value <= spec["max"],
            f"parameter {name!r} must be within {spec['min']}..{spec['max']}, got {value!r}",
            where,
        )
    elif param_type == "boolean":
        _require(
            isinstance(value, bool),
            f"parameter {name!r} must be a boolean, got {value!r}",
            where,
        )
    elif param_type == "string":
        _require(
            isinstance(value, str),
            f"parameter {name!r} must be a string, got {value!r}",
            where,
        )
    else:  # pragma: no cover - the type was validated when the parameter was built
        raise DefinitionError(f"{where}: parameter {name!r} has unknown type {param_type!r}")


def _validate_parameter(name: str, spec: Any, where: str) -> Dict[str, Any]:
    _require(isinstance(spec, Mapping), "parameter must be a mapping", where)
    param_type = _check_kind("type", spec.get("type"), PARAMETER_TYPES, where)
    allowed = {"type", "label", "description", "default", "flag"}
    if param_type == "enum":
        allowed.add("choices")
    elif param_type in {"integer", "number"}:
        allowed |= {"min", "max", "step"}
    _reject_unknown(spec, allowed, f"parameter {name!r}", where)
    _require("default" in spec, f"parameter {name!r} requires 'default'", where)
    default = spec["default"]

    normalized: Dict[str, Any] = {"type": param_type}
    for optional in ("label", "description"):
        if optional in spec:
            normalized[optional] = _check_str(f"parameter {optional}", spec[optional], where)
    if "flag" in spec:
        normalized["flag"] = _check_flag("parameter flag", spec["flag"], where)
    else:
        normalized["flag"] = parameter_flag(name)

    if param_type == "enum":
        choices = spec.get("choices")
        _require(
            isinstance(choices, Sequence)
            and not isinstance(choices, (str, bytes))
            and bool(choices),
            f"parameter {name!r} choices must be a non-empty list",
            where,
        )
        normalized_choices: List[Any] = []
        for index, choice in enumerate(choices):
            _require(
                _is_json_scalar(choice) and choice is not None,
                f"parameter {name!r} choices[{index}] must be a non-null scalar",
                where,
            )
            normalized_choices.append(choice)
        _require(
            all(
                not _scalar_equal(a, b)
                for index, a in enumerate(normalized_choices)
                for b in normalized_choices[index + 1 :]
            ),
            f"parameter {name!r} choices contains duplicates",
            where,
        )
        _require(
            any(_scalar_equal(default, choice) for choice in normalized_choices),
            f"parameter {name!r} default {default!r} must be one of its choices",
            where,
        )
        normalized["choices"] = normalized_choices
    elif param_type == "integer":
        minimum, maximum = spec.get("min"), spec.get("max")
        _require(
            _is_int(minimum) and _is_int(maximum),
            f"parameter {name!r} requires integer 'min' and 'max'",
            where,
        )
        _require(minimum <= maximum, f"parameter {name!r} min must be <= max", where)
        _require(_is_int(default), f"parameter {name!r} default must be an integer", where)
        _require(
            minimum <= default <= maximum,
            f"parameter {name!r} default must be within {minimum}..{maximum}",
            where,
        )
        normalized["min"] = minimum
        normalized["max"] = maximum
        if "step" in spec:
            step = spec["step"]
            _require(
                _is_int(step) and step > 0,
                f"parameter {name!r} step must be a positive integer",
                where,
            )
            normalized["step"] = step
    elif param_type == "number":
        minimum, maximum = spec.get("min"), spec.get("max")
        _require(
            _is_number(minimum) and _is_number(maximum),
            f"parameter {name!r} requires numeric 'min' and 'max'",
            where,
        )
        _require(minimum <= maximum, f"parameter {name!r} min must be <= max", where)
        _require(_is_number(default), f"parameter {name!r} default must be a finite number", where)
        _require(
            minimum <= default <= maximum,
            f"parameter {name!r} default must be within {minimum}..{maximum}",
            where,
        )
        normalized["min"] = minimum
        normalized["max"] = maximum
        if "step" in spec:
            step = spec["step"]
            _require(
                _is_number(step) and step > 0,
                f"parameter {name!r} step must be a positive number",
                where,
            )
            normalized["step"] = step
    elif param_type == "boolean":
        _require(
            isinstance(default, bool),
            f"parameter {name!r} default must be a boolean",
            where,
        )
    else:  # string
        _require(
            isinstance(default, str),
            f"parameter {name!r} default must be a string",
            where,
        )

    _validate_parameter_value(name, normalized, default, where)
    normalized["default"] = default
    return normalized


def _validate_parameters(value: Any, where: str) -> Dict[str, Dict[str, Any]]:
    _require(isinstance(value, Mapping), "parameters must be a mapping", where)
    parameters: Dict[str, Dict[str, Any]] = {}
    for raw_name, raw_spec in value.items():
        name = _check_token("parameter key", raw_name, where)
        parameters[name] = _validate_parameter(name, raw_spec, f"{where}.{name}")
    return parameters


def _validate_parameter_overrides(
    overrides: Any, parameters: Mapping[str, Mapping[str, Any]], where: str
) -> Dict[str, Any]:
    _require(isinstance(overrides, Mapping), "defaults must be a mapping", where)
    normalized: Dict[str, Any] = {}
    for key, value in overrides.items():
        _require(
            isinstance(key, str) and key in parameters,
            f"defaults references unknown parameter {key!r}",
            where,
        )
        _validate_parameter_value(key, parameters[key], value, f"{where}.{key}")
        normalized[key] = value
    return normalized


def merge_parameter_defaults(
    parameters: Mapping[str, Mapping[str, Any]],
    overrides: Any = None,
    where: str = "one_shot_jobs",
) -> Dict[str, Any]:
    """Resolve a kind's parameter defaults with preset overrides.

    Overrides are validated with the same rules as parameter defaults: an
    unknown parameter, a wrong type or an out-of-bounds value raises
    :class:`DefinitionError` instead of silently producing an invalid job.
    """
    merged = {key: spec["default"] for key, spec in parameters.items()}
    if overrides is not None:
        merged.update(_validate_parameter_overrides(overrides, parameters, where))
    return merged


# ---------------------------------------------------------------------------
# Kind bindings, stages, progress and presets
# ---------------------------------------------------------------------------


def _validate_prompt_binding(value: Any, where: str) -> Dict[str, Any]:
    _require(isinstance(value, Mapping), "prompt_binding must be a mapping", where)
    _reject_unknown(value, {"flag", "label", "max_length"}, "prompt_binding", where)
    max_length = value.get("max_length")
    _require(
        _is_int(max_length) and max_length > 0,
        "prompt_binding.max_length must be a positive integer",
        where,
    )
    return {
        "flag": _check_flag("prompt_binding.flag", value.get("flag"), where),
        "label": _check_str("prompt_binding.label", value.get("label"), where),
        "max_length": max_length,
    }


def _validate_output_binding(value: Any, where: str) -> Dict[str, Any]:
    _require(isinstance(value, Mapping), "bindings.output must be a mapping", where)
    _reject_unknown(value, {"flag", "mode", "artifact", "pattern"}, "bindings.output", where)
    flag = _check_flag("bindings.output.flag", value.get("flag"), where)
    mode = _check_kind("bindings.output.mode", value.get("mode"), OUTPUT_MODES, where)
    artifact = _check_str("bindings.output.artifact", value.get("artifact"), where)
    _require(
        bool(_ARTIFACT_RE.match(artifact)),
        "bindings.output.artifact must be a safe basename (no directories or traversal)",
        where,
    )
    out: Dict[str, Any] = {"flag": flag, "mode": mode, "artifact": artifact}
    if "pattern" in value:
        _require(
            mode == "directory",
            "bindings.output.pattern is only valid when mode is 'directory'",
            where,
        )
        pattern = _check_str("bindings.output.pattern", value["pattern"], where)
        _require(
            not any(sep in pattern for sep in ("/", "\\", "\x00"))
            and ".." not in pattern
            and all(character.isprintable() for character in pattern),
            "bindings.output.pattern must be a basename glob without traversal",
            where,
        )
        out["pattern"] = pattern
    return out


def _validate_bindings(value: Any, where: str) -> Dict[str, Dict[str, Any]]:
    _require(isinstance(value, Mapping), "bindings must be a mapping", where)
    _reject_unknown(value, BINDING_KEYS, "bindings", where)
    _require("model" in value, "bindings requires 'model'", where)
    _require("output" in value, "bindings requires 'output'", where)
    out: Dict[str, Dict[str, Any]] = {}

    model = value["model"]
    mwhere = f"{where}.model"
    _require(isinstance(model, Mapping), "bindings.model must be a mapping", mwhere)
    _reject_unknown(model, {"flag", "source", "required"}, "bindings.model", mwhere)
    source = _check_str("bindings.model.source", model.get("source"), mwhere)
    _require(
        source == "model_path",
        f"bindings.model.source must be 'model_path', got {source!r}",
        mwhere,
    )
    out["model"] = {
        "flag": _check_flag("bindings.model.flag", model.get("flag"), mwhere),
        "source": source,
        "required": _check_bool("bindings.model.required", model["required"], mwhere)
        if "required" in model
        else True,
    }

    if "lora" in value:
        lora = value["lora"]
        lwhere = f"{where}.lora"
        _require(isinstance(lora, Mapping), "bindings.lora must be a mapping", lwhere)
        _reject_unknown(lora, {"flag", "source", "optional"}, "bindings.lora", lwhere)
        lora_source = _check_str("bindings.lora.source", lora.get("source"), lwhere)
        _require(
            lora_source == "lora_path",
            f"bindings.lora.source must be 'lora_path', got {lora_source!r}",
            lwhere,
        )
        out["lora"] = {
            "flag": _check_flag("bindings.lora.flag", lora.get("flag"), lwhere),
            "source": lora_source,
            "optional": _check_bool("bindings.lora.optional", lora["optional"], lwhere)
            if "optional" in lora
            else True,
        }

    out["output"] = _validate_output_binding(value["output"], f"{where}.output")

    if "references" in value:
        references = value["references"]
        rwhere = f"{where}.references"
        _require(isinstance(references, Mapping), "bindings.references must be a mapping", rwhere)
        _reject_unknown(references, {"flag", "max"}, "bindings.references", rwhere)
        maximum = references.get("max")
        _require(
            _is_int(maximum) and 1 <= maximum <= 9,
            "bindings.references.max must be an integer between 1 and 9",
            rwhere,
        )
        out["references"] = {
            "flag": _check_flag("bindings.references.flag", references.get("flag"), rwhere),
            "max": maximum,
        }
    return out


def _validate_stages(value: Any, where: str) -> Dict[str, str]:
    _require(
        isinstance(value, Mapping) and bool(value), "stages must be a non-empty mapping", where
    )
    stages: Dict[str, str] = {}
    for raw_id, raw_label in value.items():
        stage_id = _check_token("stage id", raw_id, where)
        stages[stage_id] = _check_str(f"stages.{stage_id}", raw_label, where)
    return stages


def _validate_progress(value: Any, stages: Mapping[str, str], where: str) -> Dict[str, Any]:
    _require(isinstance(value, Mapping), "progress must be a mapping", where)
    _reject_unknown(value, {"rules"}, "progress", where)
    rules = value.get("rules")
    _require(
        isinstance(rules, Sequence) and not isinstance(rules, (str, bytes)),
        "progress.rules must be a list",
        where,
    )
    out: List[Dict[str, str]] = []
    for index, rule in enumerate(rules):
        rwhere = f"{where}.rules[{index}]"
        _require(isinstance(rule, Mapping), "progress rule must be a mapping", rwhere)
        _reject_unknown(rule, {"stage", "regex"}, "progress rule", rwhere)
        stage = _check_str("progress rule stage", rule.get("stage"), rwhere)
        _require(
            stage in stages or stage == POSTPROCESSING_STAGE,
            f"progress rule stage {stage!r} is not declared in stages or '{POSTPROCESSING_STAGE}'",
            rwhere,
        )
        pattern = _check_str("progress rule regex", rule.get("regex"), rwhere)
        _check_regex(pattern, "progress rule regex", rwhere)
        out.append({"stage": stage, "regex": pattern})
    return {"rules": out}


def _validate_presets(
    value: Any,
    parameters: Mapping[str, Mapping[str, Any]],
    gpu_profiles: Mapping[str, Mapping[str, Any]],
    has_lora_binding: bool,
    where: str,
) -> Dict[str, Dict[str, Any]]:
    _require(
        isinstance(value, Mapping) and bool(value), "presets must be a non-empty mapping", where
    )
    presets: Dict[str, Dict[str, Any]] = {}
    for raw_id, raw_preset in value.items():
        preset_id = _check_token("preset id", raw_id, where)
        pwhere = f"{where}.{preset_id}"
        _require(isinstance(raw_preset, Mapping), "preset must be a mapping", pwhere)
        _reject_unknown(
            raw_preset,
            {"label", "description", "model_path", "lora_path", "allowed_gpu_profiles", "defaults"},
            "preset",
            pwhere,
        )
        preset: Dict[str, Any] = {
            "label": _check_str("preset.label", raw_preset.get("label"), pwhere),
        }
        if "description" in raw_preset:
            preset["description"] = _check_str(
                "preset.description", raw_preset["description"], pwhere
            )
        preset["model_path"] = _check_absolute_path(
            "preset.model_path", raw_preset.get("model_path"), pwhere
        )
        if "lora_path" in raw_preset:
            _require(
                has_lora_binding,
                f"preset {preset_id!r} declares lora_path but the kind has no 'bindings.lora'",
                pwhere,
            )
            preset["lora_path"] = _check_absolute_path(
                "preset.lora_path", raw_preset["lora_path"], pwhere
            )

        allowed = raw_preset.get("allowed_gpu_profiles")
        _require(
            isinstance(allowed, Sequence)
            and not isinstance(allowed, (str, bytes))
            and bool(allowed),
            "preset.allowed_gpu_profiles must be a non-empty list",
            pwhere,
        )
        normalized_allowed: List[str] = []
        for profile_id in allowed:
            _require(
                isinstance(profile_id, str) and profile_id in gpu_profiles,
                f"preset.allowed_gpu_profiles references unknown profile {profile_id!r}",
                pwhere,
            )
            _require(
                profile_id not in normalized_allowed,
                f"preset.allowed_gpu_profiles contains duplicate {profile_id!r}",
                pwhere,
            )
            normalized_allowed.append(profile_id)
        preset["allowed_gpu_profiles"] = normalized_allowed
        preset["defaults"] = _validate_parameter_overrides(
            raw_preset.get("defaults", {}), parameters, f"{pwhere}.defaults"
        )
        presets[preset_id] = preset
    return presets


def _validate_kind(
    raw_kind: Any,
    gpu_profiles: Mapping[str, Mapping[str, Any]],
    where: str,
) -> Dict[str, Any]:
    _require(isinstance(raw_kind, Mapping), "kind must be a mapping", where)
    _reject_unknown(raw_kind, KIND_KEYS, "kind", where)

    label = _check_str("kind.label", raw_kind.get("label"), where)
    description = _check_str("kind.description", raw_kind.get("description"), where)
    subcommand = _check_argv("kind.subcommand", raw_kind.get("subcommand"), where)

    scan = raw_kind.get("scan")
    swhere = f"{where}.scan"
    _require(isinstance(scan, Mapping), "kind.scan must be a mapping", swhere)
    _reject_unknown(scan, {"argv"}, "scan", swhere)
    scan_argv = _check_argv("scan.argv", scan.get("argv"), swhere)

    prompt_binding = _validate_prompt_binding(
        raw_kind.get("prompt_binding"), f"{where}.prompt_binding"
    )
    bindings = _validate_bindings(raw_kind.get("bindings"), f"{where}.bindings")
    parameters = _validate_parameters(raw_kind.get("parameters", {}), f"{where}.parameters")
    stages = _validate_stages(raw_kind.get("stages"), f"{where}.stages")
    progress = _validate_progress(
        raw_kind.get("progress", {"rules": []}), stages, f"{where}.progress"
    )

    seen_flags: Dict[str, str] = {}

    def claim(flag: str, owner: str) -> None:
        existing = seen_flags.get(flag)
        _require(
            existing is None,
            f"flag {flag!r} is bound by both {existing} and {owner}",
            where,
        )
        seen_flags[flag] = owner

    claim(prompt_binding["flag"], "prompt_binding")
    for binding_name in BINDING_KEYS:
        if binding_name in bindings:
            claim(bindings[binding_name]["flag"], f"bindings.{binding_name}")
    for parameter_name, parameter in parameters.items():
        claim(parameter["flag"], f"parameters.{parameter_name}")

    presets = _validate_presets(
        raw_kind.get("presets"),
        parameters,
        gpu_profiles,
        "lora" in bindings,
        f"{where}.presets",
    )
    return {
        "label": label,
        "description": description,
        "subcommand": subcommand,
        "scan": {"argv": scan_argv},
        "prompt_binding": prompt_binding,
        "bindings": bindings,
        "parameters": parameters,
        "stages": stages,
        "progress": progress,
        "presets": presets,
    }


# ---------------------------------------------------------------------------
# Public entry points and manifest helpers
# ---------------------------------------------------------------------------


def validate_one_shot_jobs(value: Any, where: str) -> Tuple[Tuple[str, Any], ...]:
    """Validate a schema-v2 ``one_shot_jobs`` section; return sorted key/value pairs.

    ``kinds`` may be empty in an engine definition because model catalog
    profiles are merged by the manifest registry; the merged section must be
    non-empty before Media surfaces it.
    """
    _require(isinstance(value, Mapping), "one_shot_jobs must be a mapping", where)
    root = f"{where}.one_shot_jobs"
    _reject_unknown(value, TOP_LEVEL_KEYS, "one_shot_jobs", where)

    timeout = value.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    _require(
        _is_number(timeout) and timeout > 0,
        "one_shot_jobs.timeout_seconds must be a positive number",
        where,
    )
    executable = _validate_executable(value.get("executable"), f"{root}.executable")
    readiness = _validate_readiness(value.get("readiness"), f"{root}.readiness")
    gpu_profiles = _validate_gpu_profiles(value.get("gpu_profiles"), f"{root}.gpu_profiles")
    raw_kinds = value.get("kinds", {})
    _require(isinstance(raw_kinds, Mapping), "one_shot_jobs.kinds must be a mapping", where)
    kinds: Dict[str, Dict[str, Any]] = {}
    for raw_id, raw_kind in raw_kinds.items():
        kind_id = _check_token("kind id", raw_id, f"{root}.kinds")
        kinds[kind_id] = _validate_kind(raw_kind, gpu_profiles, f"{root}.kinds.{kind_id}")

    return (
        ("executable", executable),
        ("gpu_profiles", gpu_profiles),
        ("kinds", kinds),
        ("readiness", readiness),
        ("timeout_seconds", timeout),
    )


def parameter_flag(name: str, spec: Mapping[str, Any] | None = None) -> str:
    """Long flag bound to a manifest parameter (explicit ``flag`` or derived from its key)."""
    if isinstance(spec, Mapping) and isinstance(spec.get("flag"), str) and spec["flag"]:
        return spec["flag"]
    return "--" + name.replace("_", "-").replace(".", "-")


def required_kind_flags(kind: Mapping[str, Any]) -> Tuple[str, ...]:
    """Every CLI flag the manifest binds for one kind: prompt, IO and parameters."""
    flags: List[str] = []
    prompt = (kind.get("prompt_binding") or {}).get("flag")
    if prompt:
        flags.append(prompt)
    bindings = kind.get("bindings") or {}
    for binding_name in BINDING_KEYS:
        binding = bindings.get(binding_name)
        if isinstance(binding, Mapping) and binding.get("flag"):
            flags.append(binding["flag"])
    for name, spec in (kind.get("parameters") or {}).items():
        flags.append(parameter_flag(name, spec))
    return tuple(dict.fromkeys(flags))


def required_manifest_flags(one_shot_jobs: Any, kind_id: str) -> Tuple[str, ...]:
    """Every flag a capability probe must find in ``<kind> --help``.

    Includes the kind's prompt/IO/parameter bindings plus the GPU-profile
    flags of every profile its presets allow (for example ``--compact``).
    """
    jobs = dict(one_shot_jobs or ())
    kind = (jobs.get("kinds") or {}).get(kind_id)
    if not isinstance(kind, Mapping):
        raise DefinitionError(f"unknown one_shot_jobs kind {kind_id!r}")
    flags = list(required_kind_flags(kind))
    profiles = jobs.get("gpu_profiles") or {}
    allowed_profiles: List[str] = []
    for preset in (kind.get("presets") or {}).values():
        for profile_id in (preset or {}).get("allowed_gpu_profiles") or ():
            if profile_id not in allowed_profiles:
                allowed_profiles.append(profile_id)
    for profile_id in allowed_profiles:
        profile = profiles.get(profile_id) or {}
        flags.extend(profile.get("flags") or ())
    return tuple(dict.fromkeys(flags))
