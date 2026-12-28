"""Protocol and extension-surface validation for schema-v2 definitions.

Extracted from :mod:`backend.engines.definitions.schema` so that the schema
module stays within its size budget (scripts/module-size-budgets.json).  The
protocol constants (inspect probe flags and the artifact path contract) and
the typed, engine-owned extension surfaces form one cohesive "integration
contract" unit; the general schema helpers remain owned by the schema module.
"""

from __future__ import annotations

import re
from typing import Any, List, Mapping, Sequence, Tuple

from backend.engines.definitions.schema import (
    _TOKEN_RE,
    DefinitionError,
    _check_str,
    _require,
)

_PROTOCOL_PROBE_KEYS = frozenset(
    {
        "model_flag",
        "family_flag",
        "spec_override_flag",
        "load_option_flag",
        "inspect_flag",
        "json_flag",
    }
)
_PROTOCOL_ARTIFACT_KEYS = frozenset(
    {"builtin_family", "root_gguf_name", "gguf_suffix", "builtin_id_pattern"}
)


def validate_protocol(value: Any, where: str) -> Tuple[Tuple[str, Any], ...]:
    """Engine protocol constants: inspect probe flags + artifact path contract."""
    _require(isinstance(value, Mapping), "protocol must be a mapping", where)
    unknown = set(value) - {"probe", "artifact", "launch"}
    _require(not unknown, f"protocol has unknown keys {sorted(unknown)}", where)
    probe = value.get("probe")
    _require(isinstance(probe, Mapping), "protocol.probe must be a mapping", where)
    unknown = set(probe) - _PROTOCOL_PROBE_KEYS
    _require(not unknown, f"protocol.probe has unknown keys {sorted(unknown)}", where)
    for key, flag in probe.items():
        flag_text = _check_str(f"protocol.probe.{key}", flag, where)
        _require(flag_text.startswith("--"), f"protocol.probe.{key} must be a flag", where)
    artifact = value.get("artifact")
    _require(isinstance(artifact, Mapping), "protocol.artifact must be a mapping", where)
    unknown = set(artifact) - _PROTOCOL_ARTIFACT_KEYS
    _require(not unknown, f"protocol.artifact has unknown keys {sorted(unknown)}", where)
    for key, raw in artifact.items():
        _check_str(f"protocol.artifact.{key}", raw, where)
    suffix = artifact.get("gguf_suffix")
    if suffix is not None:
        _require(
            str(suffix).startswith("."),
            "protocol.artifact.gguf_suffix must start with '.'",
            where,
        )
    pattern = artifact.get("builtin_id_pattern")
    if pattern is not None:
        try:
            re.compile(str(pattern))
        except re.error as exc:  # pragma: no cover - defensive
            raise DefinitionError(
                f"{where}: protocol.artifact.builtin_id_pattern is not a regex: {exc}"
            ) from None
    launch = value.get("launch")
    if launch is not None:
        _require(isinstance(launch, Mapping), "protocol.launch must be a mapping", where)
        unknown = set(launch) - {"config_flag", "config_macro"}
        _require(not unknown, f"protocol.launch has unknown keys {sorted(unknown)}", where)
        config_flag = _check_str("protocol.launch.config_flag", launch.get("config_flag"), where)
        _require(
            config_flag.startswith("--"),
            "protocol.launch.config_flag must be a flag",
            where,
        )
        config_macro = _check_str("protocol.launch.config_macro", launch.get("config_macro"), where)
        _require(
            bool(_TOKEN_RE.match(config_macro)),
            f"invalid launch macro name {config_macro!r}",
            where,
        )
    return tuple((key, value[key]) for key in sorted(value))


def validate_extensions(value: Any, where: str) -> Tuple[Mapping[str, Any], ...]:
    """Typed extension surfaces the engine's own router declares and serves."""
    _require(
        isinstance(value, Sequence) and not isinstance(value, (str, bytes)),
        "extensions must be a list",
        where,
    )
    seen_ids: List[str] = []
    seen_paths: List[str] = []
    out: List[Mapping[str, Any]] = []
    for index, extension in enumerate(value):
        ewhere = f"{where}.extensions[{index}]"
        _require(isinstance(extension, Mapping), "extension must be a mapping", ewhere)
        unknown = set(extension) - {"id", "path", "methods", "description"}
        _require(not unknown, f"extension has unknown keys {sorted(unknown)}", ewhere)
        extension_id = _check_str("id", extension.get("id"), ewhere)
        _require(
            bool(_TOKEN_RE.match(extension_id)), f"invalid extension id {extension_id!r}", ewhere
        )
        path = _check_str("path", extension.get("path"), ewhere)
        _require(path.startswith("/"), "extension path must start with '/'", ewhere)
        methods = extension.get("methods") or ["GET"]
        _require(
            isinstance(methods, Sequence)
            and not isinstance(methods, (str, bytes))
            and bool(methods),
            "extension methods must be a non-empty list",
            ewhere,
        )
        for method in methods:
            _check_str("methods item", method, ewhere)
            _require(
                str(method).isupper(), f"extension method {method!r} must be upper-case", ewhere
            )
        if "description" in extension:
            _check_str("description", extension["description"], ewhere)
        _require(extension_id not in seen_ids, f"duplicate extension id {extension_id!r}", ewhere)
        _require(path not in seen_paths, f"duplicate extension path {path!r}", ewhere)
        seen_ids.append(extension_id)
        seen_paths.append(path)
        out.append(dict(extension))
    return tuple(out)
