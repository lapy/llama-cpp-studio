"""Model-source, compatibility, and local-import vocabulary for engine definitions."""

from __future__ import annotations

from typing import Any, FrozenSet, Mapping, Sequence, Tuple

from backend.engines.definitions.schema import _check_kind, _check_str, _require

MODEL_SOURCE_KINDS: FrozenSet[str] = frozenset(
    {"hf_repo", "gguf_file", "prepared_bundle", "builtin"}
)
MODEL_IMPORT_KINDS: FrozenSet[str] = frozenset({"json_config"})
MODEL_IMPORT_KEYS: FrozenSet[str] = frozenset(
    {
        "kind",
        "format",
        "id_prefix",
        "display_name_field",
        "task",
        "input_modalities",
        "reject_nonempty_fields",
    }
)
_MODEL_COMPAT_KEYS: FrozenSet[str] = frozenset({"default_for_formats", "prepared_bundle_formats"})


def validate_model_sources(value: Any, where: str) -> Tuple[str, ...]:
    _require(
        isinstance(value, Sequence) and not isinstance(value, (str, bytes)),
        "model_sources must be a list",
        where,
    )
    items = tuple(
        _check_kind("model source kind", item, MODEL_SOURCE_KINDS, where) for item in value
    )
    _require(len(set(items)) == len(items), "model_sources contains duplicates", where)
    return items


def validate_model_compat(value: Any, where: str) -> Tuple[Tuple[str, Any], ...]:
    """Model-compatibility declarations: default-for-format + bundle formats."""
    _require(isinstance(value, Mapping), "model_compat must be a mapping", where)
    unknown = set(value) - _MODEL_COMPAT_KEYS
    _require(not unknown, f"model_compat has unknown keys {sorted(unknown)}", where)
    for key_name, raw in value.items():
        _require(
            isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and bool(raw),
            f"model_compat.{key_name} must be a non-empty list",
            where,
        )
        for item in raw:
            _check_str(f"model_compat.{key_name} item", item, where)
        _require(
            len(set(raw)) == len(raw),
            f"model_compat.{key_name} contains duplicates",
            where,
        )
    return tuple((key, value[key]) for key in sorted(value))


def validate_model_import(value: Any, where: str) -> Tuple[Tuple[str, Any], ...]:
    """A definition-declared local artifact import surface.

    Only a JSON engine config is accepted today.  The importer stores that file
    as the model's local artifact path; the launch profile remains the authority
    for which engine flag consumes it.
    """
    _require(isinstance(value, Mapping), "model_import must be a mapping", where)
    unknown = set(value) - MODEL_IMPORT_KEYS
    _require(not unknown, f"model_import has unknown keys {sorted(unknown)}", where)
    _check_kind("model_import.kind", value.get("kind"), MODEL_IMPORT_KINDS, where)
    _check_str("model_import.format", value.get("format"), where)
    for key in ("id_prefix", "display_name_field"):
        if key in value:
            _check_str(f"model_import.{key}", value[key], where)
    if "task" in value:
        _check_str("model_import.task", value["task"], where)
    if "reject_nonempty_fields" in value:
        fields = value["reject_nonempty_fields"]
        _require(
            isinstance(fields, Sequence) and not isinstance(fields, (str, bytes)) and bool(fields),
            "model_import.reject_nonempty_fields must be a non-empty list",
            where,
        )
        for field in fields:
            _check_str("model_import.reject_nonempty_fields item", field, where)
    if "input_modalities" in value:
        modalities = value["input_modalities"]
        _require(
            isinstance(modalities, Sequence)
            and not isinstance(modalities, (str, bytes))
            and bool(modalities),
            "model_import.input_modalities must be a non-empty list",
            where,
        )
        for modality in modalities:
            _check_str("model_import.input_modalities item", modality, where)
    return tuple((key, value[key]) for key in sorted(value))
