"""Runtime-profile, launch-policy and catalog-surface validation for schema-v2 definitions.

Extracted from :mod:`backend.engines.definitions.schema` so that the schema
module stays within its size budget. The schema delegates here at call time.
The runtime-profile vocabularies (profile keys, bindings, launch families)
live here beside the validator that consumes them; the general schema helpers
and constants remain owned by the schema module.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

from backend.engines.definitions.schema import (
    _ENV_NAME_RE,
    _TOKEN_RE,
    PROFILE_EXECUTABLE_KINDS,
    _check_argv_list,
    _check_bool,
    _check_kind,
    _check_str,
    _require,
)


MODEL_BINDING_MODES = frozenset({"positional", "flag"})
MODEL_BINDING_SOURCES = frozenset({"huggingface_id", "local_path", "hf_local_path"})
# Values a Studio-managed profile argument can derive at launch compile time:
# `request_log` is a Studio-owned metadata file path; `selected_cuda_devices`
# is the in-process index list of the GPUs chosen in Studio's GPU control.
MANAGED_ARG_VALUE_SOURCES = frozenset({"request_log", "selected_cuda_devices"})
PROFILE_KEYS = frozenset(
    {
        "description",
        "default",
        "executable",
        "argv_prefix",
        "model_binding",
        "port_binding",
        "alias_binding",
        "managed_args",
        "env",
        "scan",
        "runtime_switch",
        "launch_family",
        "launch_args",
        "companion_args",
    }
)
# A profile may NAME the launch mechanism that composes it (family profile)
# instead of declaring an argv skeleton. The mechanism lives in one shared
# place and owns everything that is ENGINE-FAMILY behaviour — executable
# resolution, model-source composition, companions, library path, alias — so
# the profile only declares the Studio-owned port flag (and an optional
# prefix). A family profile may not ALSO declare the keys the mechanism
# composes: a declared-but-ignored key is worse than an absent one.
LAUNCH_FAMILIES = frozenset({"gguf_llama_server"})
FAMILY_PROFILE_KEYS = frozenset(
    {
        "description",
        "default",
        "launch_family",
        "argv_prefix",
        "port_binding",
        "launch_args",
        # The family composes executable/cwd/argv, but a managed cache tree is
        # still Studio data anchored to the install row. A family profile may
        # declare ONLY `env.caches`; cwd/cuda/required belong to the mechanism.
        "env",
    }
)
LAUNCH_ARG_KEYS = frozenset({"model", "hf_repo", "alias", "mmproj", "draft", "spec_type"})


COMPANION_ARG_KEYS = frozenset({"key", "flag", "required"})

CATALOG_MANIFEST_KEYS = frozenset(
    {"path", "configs", "format", "label", "source_repo", "source_revision", "homepage"}
)


def validate_catalog_manifest(provider_id: Any, manifest: Any, where: str) -> None:
    """Validate one ``catalog.manifests`` entry; raises on drift."""
    mwhere = f"{where}.catalog.manifests.{provider_id}"
    _require(
        isinstance(provider_id, str) and bool(_TOKEN_RE.match(provider_id)),
        f"invalid catalog manifest provider {provider_id!r}",
        where,
    )
    _require(isinstance(manifest, Mapping), "catalog manifest must be a mapping", mwhere)
    unknown = set(manifest) - CATALOG_MANIFEST_KEYS
    _require(not unknown, f"catalog manifest has unknown keys {sorted(unknown)}", mwhere)
    for field_name in ("path", "configs"):
        if field_name not in manifest:
            continue
        relative = _check_str(f"catalog manifest {field_name}", manifest[field_name], mwhere)
        _require(
            not relative.startswith(("/", "\\"))
            and ".." not in relative.replace("\\", "/").split("/"),
            f"catalog manifest {field_name} must stay below the definitions directory",
            mwhere,
        )
    if "format" in manifest:
        fmt = _check_str("catalog manifest format", manifest["format"], mwhere)
        _require(bool(_TOKEN_RE.match(fmt)), f"invalid catalog manifest format {fmt!r}", mwhere)
    if "label" in manifest:
        _check_str("catalog manifest label", manifest["label"], mwhere)


def validate_profile(name: str, value: Any, where: str) -> Dict[str, Any]:
    item_where = f"{where}.runtime_profiles.{name}"
    _require(isinstance(value, Mapping), f"profile {name!r} must be a mapping", item_where)
    unknown = set(value) - PROFILE_KEYS
    _require(not unknown, f"profile {name!r} has unknown keys {sorted(unknown)}", item_where)

    if "launch_family" in value:
        # Family profile: the named mechanism composes the launch, so the
        # profile declares only the parts Studio still chooses (port flag).
        family = _check_kind(
            "launch_family", value.get("launch_family"), LAUNCH_FAMILIES, item_where
        )
        disallowed = set(value) - FAMILY_PROFILE_KEYS
        _require(
            not disallowed,
            f"profile {name!r} declaring launch_family {family!r} cannot also "
            f"declare {sorted(disallowed)}: the family mechanism composes those",
            item_where,
        )
        _require(
            "port_binding" in value,
            f"profile {name!r} requires 'port_binding'",
            item_where,
        )
        launch_args = value.get("launch_args")
        if launch_args is not None:
            _require(
                isinstance(launch_args, Mapping),
                "launch_args must be a mapping",
                item_where,
            )
            unknown = set(launch_args) - LAUNCH_ARG_KEYS
            _require(
                not unknown,
                f"launch_args has unknown keys {sorted(unknown)}",
                item_where,
            )
            for key, flag in launch_args.items():
                _check_str(f"launch_args.{key}", flag, item_where)
    else:
        for required in ("executable", "model_binding", "port_binding"):
            _require(required in value, f"profile {name!r} requires '{required}'", item_where)

        executable = value["executable"]
        _require(isinstance(executable, Mapping), "executable must be a mapping", item_where)
        unknown = set(executable) - {"kind", "name"}
        _require(not unknown, f"executable has unknown keys {sorted(unknown)}", item_where)
        kind = _check_kind(
            "executable.kind", executable.get("kind"), PROFILE_EXECUTABLE_KINDS, item_where
        )
        if kind == "venv_console_script":
            _check_str("executable.name", executable.get("name"), item_where)

        binding = value["model_binding"]
        _require(isinstance(binding, Mapping), "model_binding must be a mapping", item_where)
        unknown = set(binding) - {"mode", "flag", "source"}
        _require(not unknown, f"model_binding has unknown keys {sorted(unknown)}", item_where)
        mode = _check_kind(
            "model_binding.mode", binding.get("mode"), MODEL_BINDING_MODES, item_where
        )
        _check_kind(
            "model_binding.source", binding.get("source"), MODEL_BINDING_SOURCES, item_where
        )
        if mode == "flag":
            _check_str("model_binding.flag", binding.get("flag"), item_where)

    port_binding = value["port_binding"]
    _require(isinstance(port_binding, Mapping), "port_binding must be a mapping", item_where)
    unknown = set(port_binding) - {"flag"}
    _require(not unknown, f"port_binding has unknown keys {sorted(unknown)}", item_where)
    _check_str("port_binding.flag", port_binding.get("flag"), item_where)

    if "alias_binding" in value:
        # Engines that validate the request's `model` field announce the
        # Studio proxy model id as their public model name through this flag
        # (`--model-id` style). Studio owns the value, like the port.
        alias_binding = value["alias_binding"]
        _require(isinstance(alias_binding, Mapping), "alias_binding must be a mapping", item_where)
        unknown = set(alias_binding) - {"flag"}
        _require(not unknown, f"alias_binding has unknown keys {sorted(unknown)}", item_where)
        _check_str("alias_binding.flag", alias_binding.get("flag"), item_where)

    if "managed_args" in value:
        # Studio-owned flag/value pairs appended by the profile interpreter.
        # `value` is a literal; `value_from` derives it from Studio state.
        managed_args = value["managed_args"]
        _require(isinstance(managed_args, list), "managed_args must be a list", item_where)
        for index, entry in enumerate(managed_args):
            ewhere = f"{item_where}.managed_args[{index}]"
            _require(isinstance(entry, Mapping), "managed_args entry must be a mapping", ewhere)
            unknown = set(entry) - {"flag", "value", "value_from"}
            _require(
                not unknown,
                f"managed_args entry has unknown keys {sorted(unknown)}",
                ewhere,
            )
            _check_str("managed_args.flag", entry.get("flag"), ewhere)
            has_value = "value" in entry
            has_source = "value_from" in entry
            _require(
                has_value != has_source,
                "managed_args entry needs exactly one of 'value' or 'value_from'",
                ewhere,
            )
            if has_value:
                _check_str("managed_args.value", entry.get("value"), ewhere)
            else:
                _check_kind(
                    "managed_args.value_from",
                    entry.get("value_from"),
                    MANAGED_ARG_VALUE_SOURCES,
                    ewhere,
                )

    if "argv_prefix" in value:
        _check_argv_list("argv_prefix", value["argv_prefix"], item_where)
    if "default" in value:
        _check_bool("default", value["default"], item_where)
    if "description" in value:
        _check_str("description", value["description"], item_where)
    if "env" in value:
        env = value["env"]
        _require(isinstance(env, Mapping), "env must be a mapping", item_where)
        unknown = set(env) - {
            "required",
            "defaults",
            "prepend_bin_to_path",
            "cwd",
            "cuda",
            "caches",
        }
        _require(not unknown, f"env has unknown keys {sorted(unknown)}", item_where)
        if "launch_family" in value:
            # The family mechanism composes cwd/CUDA/required/path itself;
            # only the Studio-owned managed cache declarations belong here.
            disallowed_env = set(env) - {"caches"}
            _require(
                not disallowed_env,
                f"profile {name!r} declaring launch_family cannot also "
                f"declare env {sorted(disallowed_env)}: the family mechanism "
                "composes those",
                item_where,
            )
        if "caches" in env:
            # Managed JIT/kernel caches resolved to <install_dir>/caches/<var>.
            # The variable NAMES are data; Studio owns the path and the flush.
            caches = env["caches"]
            _require(
                isinstance(caches, list) and bool(caches),
                "env.caches must be a non-empty list of environment variable names",
                item_where,
            )
            for cache_name in caches:
                _require(
                    isinstance(cache_name, str) and bool(_ENV_NAME_RE.match(cache_name)),
                    f"env.caches contains invalid name {cache_name!r}",
                    item_where,
                )
        if "cuda" in env:
            # Studio-managed CUDA environment resolved per active install
            # (mirrors the installer's `build_env: cuda`). A string value is
            # the DEFAULT CUDA version used when the active row has none.
            cuda = env["cuda"]
            if isinstance(cuda, str):
                _check_str("env.cuda", cuda, item_where)
            else:
                _check_bool("env.cuda", cuda, item_where)
        for req in env.get("required", []):
            if isinstance(req, Mapping):
                unknown = set(req) - {"name", "error"}
                _require(
                    not unknown,
                    f"env.required entry has unknown keys {sorted(unknown)}",
                    item_where,
                )
                _require(
                    isinstance(req.get("name"), str) and bool(_ENV_NAME_RE.match(req["name"])),
                    f"env.required contains invalid name {req.get('name')!r}",
                    item_where,
                )
                _check_str("env.required.error", req.get("error"), item_where)
                continue
            _require(
                isinstance(req, str) and bool(_ENV_NAME_RE.match(req)),
                f"env.required contains invalid name {req!r}",
                item_where,
            )
        defaults = env.get("defaults", {})
        _require(isinstance(defaults, Mapping), "env.defaults must be a mapping", item_where)
        for env_name, env_value in defaults.items():
            _require(
                isinstance(env_name, str) and bool(_ENV_NAME_RE.match(env_name)),
                f"env.defaults contains invalid name {env_name!r}",
                item_where,
            )
            _check_str(f"env.defaults.{env_name}", env_value, item_where)
        if "prepend_bin_to_path" in env:
            _check_bool("env.prepend_bin_to_path", env["prepend_bin_to_path"], item_where)
        if "cwd" in env:
            _require(
                env["cwd"] in {"venv_root", "none"},
                f"env.cwd must be 'venv_root' or 'none', got {env['cwd']!r}",
                item_where,
            )
    if "scan" in value:
        scan = value["scan"]
        _require(isinstance(scan, Mapping), "scan must be a mapping", item_where)
        unknown = set(scan) - {"probe_argv_prefix", "unavailable_hint"}
        _require(not unknown, f"scan has unknown keys {sorted(unknown)}", item_where)
        if "probe_argv_prefix" in scan:
            _check_argv_list("scan.probe_argv_prefix", scan["probe_argv_prefix"], item_where)
        if "unavailable_hint" in scan:
            _check_str("scan.unavailable_hint", scan["unavailable_hint"], item_where)
    if "runtime_switch" in value:
        switch = value["runtime_switch"]
        _require(isinstance(switch, Mapping), "runtime_switch must be a mapping", item_where)
        unknown = set(switch) - {"config_key", "default", "variants"}
        _require(
            not unknown,
            f"runtime_switch has unknown keys {sorted(unknown)}",
            item_where,
        )
        _check_str("runtime_switch.config_key", switch.get("config_key"), item_where)
        _check_str("runtime_switch.default", switch.get("default"), item_where)
        variants = switch.get("variants")
        _require(
            isinstance(variants, Mapping) and bool(variants),
            "runtime_switch.variants must be a non-empty mapping",
            item_where,
        )
        for variant_name, variant in variants.items():
            variant_where = f"{item_where}.runtime_switch.variants.{variant_name}"
            _require(
                isinstance(variant_name, str) and bool(_TOKEN_RE.match(variant_name)),
                f"invalid runtime variant name {variant_name!r}",
                item_where,
            )
            _require(
                isinstance(variant, Mapping),
                "runtime variant must be a mapping",
                variant_where,
            )
            unknown = set(variant) - {"argv_prefix", "scanned_catalog"}
            _require(
                not unknown,
                f"runtime variant has unknown keys {sorted(unknown)}",
                variant_where,
            )
            if "argv_prefix" in variant:
                _check_argv_list("argv_prefix", variant["argv_prefix"], variant_where)
            if "scanned_catalog" in variant:
                _check_str("scanned_catalog", variant["scanned_catalog"], variant_where)
    if "companion_args" in value:
        # Optional model-record file arguments (for example a ninfer launch
        # config or ngram table). Keys name entries in artifact.companions;
        # the launcher appends the flag/value only when the record has one.
        companion_args = value["companion_args"]
        _require(
            isinstance(companion_args, Sequence)
            and not isinstance(companion_args, (str, bytes))
            and bool(companion_args),
            "companion_args must be a non-empty list",
            item_where,
        )
        seen_keys: set = set()
        for index, entry in enumerate(companion_args):
            ewhere = f"{item_where}.companion_args[{index}]"
            _require(isinstance(entry, Mapping), "companion arg must be a mapping", ewhere)
            unknown = set(entry) - COMPANION_ARG_KEYS
            _require(not unknown, f"companion arg has unknown keys {sorted(unknown)}", ewhere)
            key = _check_str("companion arg key", entry.get("key"), ewhere)
            _require(bool(_TOKEN_RE.match(key)), f"invalid companion arg key {key!r}", ewhere)
            _require(key not in seen_keys, f"duplicate companion arg key {key!r}", ewhere)
            seen_keys.add(key)
            flag = _check_str("companion arg flag", entry.get("flag"), ewhere)
            _require(flag.startswith("-"), "companion arg flag must start with '-'", ewhere)
            if "required" in entry:
                _check_bool("companion arg required", entry["required"], ewhere)
    return dict(value)


INPUT_MODALITIES = frozenset({"text", "image", "audio", "video"})


def validate_launch_policy(value: Any, where: str) -> Tuple[Tuple[str, Any], ...]:
    """Launch policy: CPU support, GPU archs, env invariants, ctx key, modality flags."""
    _require(isinstance(value, Mapping), "launch_policy must be a mapping", where)
    unknown = set(value) - {
        "cpu_supported",
        "gpu_archs",
        "gpu_only_invariants",
        "runtime_context_key",
        "capcompat",
        "input_modality_params",
    }
    _require(not unknown, f"launch_policy has unknown keys {sorted(unknown)}", where)
    if "capcompat" in value:
        _check_bool("launch_policy.capcompat", value["capcompat"], where)
    if "cpu_supported" in value:
        _check_bool("launch_policy.cpu_supported", value["cpu_supported"], where)
    if "gpu_archs" in value:
        archs = value["gpu_archs"]
        _require(
            isinstance(archs, Sequence) and not isinstance(archs, (str, bytes)) and bool(archs),
            "launch_policy.gpu_archs must be a non-empty list",
            where,
        )
        for arch in archs:
            _require(
                isinstance(arch, str) and bool(_TOKEN_RE.match(arch)),
                f"launch_policy.gpu_archs contains invalid arch {arch!r}",
                where,
            )
    if "gpu_only_invariants" in value:
        invariants = value["gpu_only_invariants"]
        _require(
            isinstance(invariants, Sequence) and not isinstance(invariants, (str, bytes)),
            "launch_policy.gpu_only_invariants must be a list of environment names",
            where,
        )
        for name in invariants:
            _require(
                isinstance(name, str) and bool(_ENV_NAME_RE.match(name)),
                f"launch_policy.gpu_only_invariants contains invalid name {name!r}",
                where,
            )
    if "runtime_context_key" in value:
        _check_str("launch_policy.runtime_context_key", value["runtime_context_key"], where)
    if "input_modality_params" in value:
        params = value["input_modality_params"]
        _require(
            isinstance(params, Mapping),
            "launch_policy.input_modality_params must be a mapping",
            where,
        )
        for modality, key in params.items():
            _require(
                isinstance(modality, str) and modality in INPUT_MODALITIES,
                f"launch_policy.input_modality_params has invalid modality {modality!r}",
                where,
            )
            _require(
                isinstance(key, str) and bool(_TOKEN_RE.match(key)),
                f"launch_policy.input_modality_params.{modality} must be a config parameter token",
                where,
            )
    normalized = dict(value)
    if "gpu_archs" in normalized:
        normalized["gpu_archs"] = tuple(normalized["gpu_archs"])
    if "gpu_only_invariants" in normalized:
        normalized["gpu_only_invariants"] = tuple(normalized["gpu_only_invariants"])
    if "input_modality_params" in normalized:
        normalized["input_modality_params"] = {
            str(modality): str(key) for modality, key in normalized["input_modality_params"].items()
        }
    return tuple((key, normalized[key]) for key in sorted(normalized))


def validate_release_assets_with(step_id: str, value: Any, where: str) -> None:
    """Validate a ``prereqs.resolve_release_assets`` recipe step."""
    _require(isinstance(value, Mapping), f"step {step_id!r} 'with' must be a mapping", where)
    unknown = set(value) - {"repository", "wheel_groups", "error", "tag_prefix"}
    _require(not unknown, f"step {step_id!r} 'with' has unknown keys {sorted(unknown)}", where)
    _check_str("prereqs.resolve_release_assets.repository", value.get("repository"), where)
    if "error" in value:
        _check_str("prereqs.resolve_release_assets.error", value["error"], where)
    if "tag_prefix" in value:
        _check_str("prereqs.resolve_release_assets.tag_prefix", value["tag_prefix"], where)
    groups = value.get("wheel_groups")
    _require(
        isinstance(groups, Sequence) and not isinstance(groups, (str, bytes)) and bool(groups),
        "prereqs.resolve_release_assets.wheel_groups must be a non-empty list",
        where,
    )
    for index, group in enumerate(groups):
        gwhere = f"{where}.prereqs.resolve_release_assets.wheel_groups[{index}]"
        _require(isinstance(group, Mapping), "wheel group must be a mapping", gwhere)
        unknown = set(group) - {"prefixes", "required_prefixes"}
        _require(not unknown, f"wheel group has unknown keys {sorted(unknown)}", gwhere)
        _check_argv_list("wheel group prefixes", group.get("prefixes"), gwhere)
        if "required_prefixes" in group:
            _check_argv_list("wheel group required_prefixes", group["required_prefixes"], gwhere)
