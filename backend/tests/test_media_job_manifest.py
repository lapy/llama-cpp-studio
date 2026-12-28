"""Manifest, clap-scan and readiness contracts for generic one-shot media jobs.

Covers the schema-v2 ``one_shot_jobs`` validator, the 1catrt engine declaration
(generic runner mechanics plus catalog-loaded video/image profiles, presets,
typed bounds, stages/progress and readiness probes), the generic clap long-help
parser, and the flag-coverage helper capability probes use.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from backend.engines.definitions import load_default_engine_definitions
from backend.engines.definitions.schema import DefinitionError, validate_definition
from backend.engines.definitions.schema_jobs import (
    merge_parameter_defaults,
    parameter_flag,
    required_kind_flags,
    required_manifest_flags,
    validate_one_shot_jobs,
)
from backend.engines.scan.clap_help import (
    clap_help_flags,
    missing_advertised_flags,
    parse_clap_help_to_sections,
)
from backend.media.manifest import default_manifest_registry

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "param_scans"
ENGINE_ID = "1catrt"
VIDEO_PRESET = "minimax_h3_ref2va_turbo8"
IMAGE_PRESET = "minimax_h3_image"

# A minimal schema-v2 definition to exercise validate_definition wiring without
# depending on any shipped engine.
BASE_ENGINE = {
    "schema_version": 2,
    "id": "mediafixture",
    "label": "Media Fixture",
    "repository_source": "MediaFixture",
    "install_kind": "prebuilt",
    "runtime_kind": "onecat_rt",
    "scanner_kind": "onecat_help",
    "active_path_fields": ["server_binary_path"],
    "artifact_formats": ["safetensors"],
    "package_kinds": ["hf_snapshot"],
    "tasks": ["image-generation"],
    "input_modalities": ["text"],
    "output_modalities": ["image"],
}


def _base_doc(one_shot_jobs=None, *, schema_version=2):
    doc = copy.deepcopy(BASE_ENGINE)
    doc["schema_version"] = schema_version
    if one_shot_jobs is not None:
        doc["one_shot_jobs"] = copy.deepcopy(one_shot_jobs)
    return doc


def _set_path(target, path, value):
    parts = path.split(".")
    node = target
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node[part]
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def _del_path(target, path):
    parts = path.split(".")
    node = target
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node[part]
    del node[parts[-1]]


def _reject(jobs, match):
    with pytest.raises(DefinitionError, match=match):
        validate_one_shot_jobs(jobs, "test.yaml")


def _json_path(payload, path):
    node = payload
    for part in path.split("."):
        node = node[part]
    return node


@pytest.fixture(scope="module")
def definition():
    found = load_default_engine_definitions().get(ENGINE_ID)
    assert found is not None
    return found


@pytest.fixture(scope="module")
def engine():
    found = default_manifest_registry().engine(ENGINE_ID)
    assert found is not None
    return found


@pytest.fixture(scope="module")
def jobs(engine):
    return dict(engine.config)


# ---------------------------------------------------------------------------
# 1catrt declaration: presets, profiles, typed bounds and io contract
# ---------------------------------------------------------------------------


def test_one_shot_jobs_is_schema_v2_definition_data(definition, jobs):
    assert definition.schema_version == 2
    base_jobs = dict(definition.one_shot_jobs)
    assert [key for key, _value in base_jobs.items()] == [
        "executable",
        "gpu_profiles",
        "kinds",
        "readiness",
        "timeout_seconds",
    ]
    # The engine YAML keeps only generic runner mechanics. Task kinds and
    # presets come from the media model catalog profiles.
    assert base_jobs["kinds"] == {}
    assert set(jobs["kinds"]) == {"video", "image"}
    assert set(jobs["kinds"]["video"]["presets"]) == {VIDEO_PRESET}
    assert set(jobs["kinds"]["image"]["presets"]) == {
        IMAGE_PRESET,
        "minimax_h3_image_nvfp4",
    }
    assert "one_shot_jobs" not in definition.to_api_dict()
    # The validator is idempotent: normalized output validates as-is.
    assert validate_one_shot_jobs(copy.deepcopy(jobs), "test.yaml") == tuple(jobs.items())


def test_one_shot_jobs_is_v2_only_and_wired_into_validate_definition(jobs):
    v1 = _base_doc(jobs, schema_version=1)
    with pytest.raises(DefinitionError, match="require schema_version 2"):
        validate_definition(v1, source="mediafixture.yaml")

    accepted = validate_definition(_base_doc(jobs), source="mediafixture.yaml")
    assert dict(accepted.one_shot_jobs)["timeout_seconds"] == 3600
    without = validate_definition(_base_doc(), source="mediafixture.yaml")
    assert without.one_shot_jobs == ()
    assert accepted.to_api_dict() == without.to_api_dict()

    bad = copy.deepcopy(jobs)
    bad["timeout_seconds"] = 0
    with pytest.raises(DefinitionError, match="timeout_seconds"):
        validate_definition(_base_doc(bad), source="mediafixture.yaml")


def test_definition_digest_changes_when_one_shot_jobs_changes(definition):
    changed_jobs = copy.deepcopy(dict(definition.one_shot_jobs))
    changed_jobs["timeout_seconds"] = 1800
    changed = replace(definition, one_shot_jobs=tuple(changed_jobs.items()))
    assert changed.to_api_dict() == definition.to_api_dict()
    assert changed.to_spec() == definition.to_spec()
    assert changed.definition_digest != definition.definition_digest


def test_startup_definitions_still_load_with_manifest_section():
    from backend.engines.definitions import startup_check
    from backend.engines.registry import ENGINE_REGISTRY

    assert startup_check.verify_engine_definitions() == len(ENGINE_REGISTRY)
    loaded = load_default_engine_definitions().get(ENGINE_ID)
    assert loaded is not None and loaded.one_shot_jobs
    assert default_manifest_registry().engine(ENGINE_ID) is not None


def test_1catrt_gpu_profiles_and_executable(jobs):
    assert jobs["timeout_seconds"] == 3600
    assert jobs["executable"] == {"kind": "native_artifact", "name": "server_binary_path"}
    assert jobs["gpu_profiles"] == {
        "v100_tp4": {
            "label": "4× V100 TP4",
            "devices": [0, 1, 2, 3],
            "flags": [],
            "safety_floor_mib": 1024,
        },
        "v100_tp2": {
            "label": "2× V100 TP2",
            "devices": [0, 1],
            "flags": ["--compact"],
            "safety_floor_mib": 1024,
        },
    }


def test_1catrt_video_kind_exposes_exact_bindings_bounds_and_preset(jobs):
    video = jobs["kinds"]["video"]
    assert video["label"] == "Video"
    assert video["subcommand"] == ["video"]
    assert video["scan"] == {"argv": ["video", "--help"]}
    assert video["prompt_binding"] == {
        "flag": "--prompt",
        "label": "Prompt",
        "max_length": 4000,
    }
    assert video["bindings"] == {
        "model": {"flag": "--model", "source": "model_path", "required": True},
        "lora": {"flag": "--lora", "source": "lora_path", "optional": True},
        "output": {"flag": "--out", "mode": "file", "artifact": "output.mp4"},
        "references": {"flag": "--ref-image", "max": 9},
    }
    assert video["parameters"] == {
        "aspect_ratio": {
            "type": "enum",
            "label": "Aspect ratio",
            "flag": "--aspect-ratio",
            "choices": ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "9:21"],
            "default": "16:9",
        },
        "megapixels": {
            "type": "number",
            "label": "Megapixels",
            "flag": "--megapixels",
            "min": 0.2,
            "max": 1.5,
            "step": 0.05,
            "default": 0.5,
        },
        "duration": {
            "type": "integer",
            "label": "Duration",
            "flag": "--duration",
            "min": 3,
            "max": 15,
            "default": 5,
        },
        "steps": {
            "type": "integer",
            "label": "Denoising steps",
            "flag": "--steps",
            "min": 1,
            "max": 50,
            "default": 8,
        },
        "sol_vae": {
            "type": "boolean",
            "label": "Sol VAE decoder",
            "flag": "--sol-vae",
            "default": True,
        },
    }
    assert merge_parameter_defaults(video["parameters"]) == {
        "aspect_ratio": "16:9",
        "megapixels": 0.5,
        "duration": 5,
        "steps": 8,
        "sol_vae": True,
    }
    assert list(video["presets"]) == [VIDEO_PRESET]
    preset = video["presets"][VIDEO_PRESET]
    assert preset["label"] == "MiniMax H3 Ref2VA · Turbo 8"
    assert preset["model_path"] == "{data_dir}/models/MiniMax-H3-Ref2VA"
    # The Turbo 8-step LoRA is auto-loaded from the model directory's loras/.
    assert "lora_path" not in preset
    assert preset["allowed_gpu_profiles"] == ["v100_tp4", "v100_tp2"]
    assert preset["defaults"] == {}
    assert set(preset["allowed_gpu_profiles"]) <= set(jobs["gpu_profiles"])


def test_1catrt_image_kind_exposes_exact_bindings_bounds_and_preset(jobs):
    image = jobs["kinds"]["image"]
    assert image["label"] == "Image"
    assert image["subcommand"] == ["image"]
    assert image["scan"] == {"argv": ["image", "--help"]}
    assert image["prompt_binding"] == {
        "flag": "--prompt",
        "label": "Prompt",
        "max_length": 4000,
    }
    assert image["bindings"] == {
        "model": {"flag": "--model", "source": "model_path", "required": True},
        "output": {
            "flag": "--out",
            "mode": "directory",
            "artifact": "output.png",
            "pattern": "*.png",
        },
    }
    assert image["parameters"] == {
        "size": {
            "type": "enum",
            "label": "Size",
            "flag": "--size",
            "choices": ["1024x1024", "1344x768", "768x1344", "1280x720", "1920x1080"],
            "default": "1024x1024",
        },
        "seed": {
            "type": "integer",
            "label": "Seed",
            "flag": "--seed",
            "min": 0,
            "max": 4294967295,
            "default": 42,
        },
        "literal_prompt": {
            "type": "boolean",
            "label": "Literal prompt",
            "flag": "--literal-prompt",
            "default": False,
        },
        "nvfp4_dit": {
            "type": "boolean",
            "label": "NVFP4 diffusion checkpoint",
            "description": (
                "Select the NVFP4 diffusion checkpoint (experimental). "
                "Leave off for the INT8 model directory."
            ),
            "flag": "--nvfp4-dit",
            "default": False,
        },
        "nvfp4_text": {
            "type": "boolean",
            "label": "NVFP4 AWQ text encoder",
            "description": (
                "Select the NVFP4 AWQ text encoder (experimental). "
                "Leave off for the INT8 model directory."
            ),
            "flag": "--nvfp4-text",
            "default": False,
        },
    }
    assert merge_parameter_defaults(image["parameters"]) == {
        "size": "1024x1024",
        "seed": 42,
        "literal_prompt": False,
        "nvfp4_dit": False,
        "nvfp4_text": False,
    }
    assert list(image["presets"]) == [IMAGE_PRESET, "minimax_h3_image_nvfp4"]
    preset = image["presets"][IMAGE_PRESET]
    assert preset["label"] == "MiniMax H3 Image"
    assert preset["model_path"] == "{data_dir}/models/MiniMax-H3-Image"
    assert preset["allowed_gpu_profiles"] == ["v100_tp4", "v100_tp2"]
    assert preset["defaults"] == {}
    assert "lora_path" not in preset
    nvfp4 = image["presets"]["minimax_h3_image_nvfp4"]
    assert nvfp4["label"] == "MiniMax H3 Image · NVFP4"
    assert nvfp4["model_path"] == "{data_dir}/models/MiniMax-H3-Image-NVFP4"
    assert nvfp4["allowed_gpu_profiles"] == ["v100_tp4", "v100_tp2"]
    assert nvfp4["defaults"] == {"nvfp4_dit": True, "nvfp4_text": True}
    assert "lora_path" not in nvfp4


def test_1catrt_stages_and_progress_rules(jobs):
    video = jobs["kinds"]["video"]
    image = jobs["kinds"]["image"]
    assert video["stages"] == {
        "loading": "Loading model",
        "encoding": "Encoding prompt",
        "denoise": "Denoising",
        "sol_vae_decode": "Decoding latents",
        "muxing": "Muxing audio and video",
        "postprocessing": "Verifying output",
    }
    assert image["stages"] == {
        "loading": "Loading model",
        "encoding": "Encoding prompt",
        "denoise": "Denoising",
        "saving": "Saving PNG",
        "postprocessing": "Verifying output",
    }
    expected_timings = {
        "video": [
            "load_ms",
            "encode_ms",
            "denoise_ms",
            "steps_ms",
            "video_decode_ms",
            "audio_decode_ms",
            "mux_ms",
            "total_ms",
        ],
        "image": [
            "load_ms",
            "encode_ms",
            "denoise_ms",
            "steps_ms",
            "decode_ms",
            "render_ms",
            "with_png_ms",
        ],
    }
    for kind_id, kind in (("video", video), ("image", image)):
        rules = kind["progress"]["rules"]
        assert rules
        compiled = []
        for rule in rules:
            assert set(rule) == {"stage", "regex"}
            assert rule["stage"] in kind["stages"] or rule["stage"] == "postprocessing"
            compiled.append(re.compile(rule["regex"]))
        for field in expected_timings[kind_id]:
            assert any(f'"{field}"' in rule["regex"] for rule in rules), field
            # The upstream field is emitted as a JSON object key.
            sample = json.dumps({field: 1})
            assert any(re.search(rule["regex"], sample) for rule in rules), field
        named = [pattern for pattern in compiled if "step" in pattern.groupindex]
        assert named
        for pattern in named:
            assert "total_steps" in pattern.groupindex
            match = pattern.search("denoise step 3/8")
            assert match is not None
            assert match.groupdict() == {"step": "3", "total_steps": "8"}
        # Upstream's final JSON line carries several phase timings; stage order
        # in ``stages`` is the contract the runner uses to advance monotonically.
        assert "postprocessing" in kind["stages"]


def test_1catrt_readiness_probes_match_upstream_output(jobs):
    probes = jobs["readiness"]["probes"]
    assert [probe["id"] for probe in probes] == ["version", "doctor"]
    version, doctor = probes
    assert version["argv"] == ["--version"]
    assert re.search(version["expect_regex"], (FIXTURES / "onecat_version.txt").read_text("utf-8"))
    assert not re.search(version["expect_regex"], "onecat 2.0.9")
    assert doctor["argv"] == ["doctor", "--json"]
    payload = json.loads((FIXTURES / "onecat_doctor.json").read_text("utf-8"))
    for path, expected in doctor["json_expect"].items():
        actual = _json_path(payload, path)
        if isinstance(expected, list):
            assert actual in expected
        else:
            assert actual == expected
    assert doctor["json_expect"]["abi_version"] == [20400, 20401]
    assert doctor["json_expect"]["healthy"] is True


def test_manifest_flag_helpers_cover_parameter_io_and_profile_flags(jobs):
    assert set(required_kind_flags(jobs["kinds"]["video"])) == {
        "--prompt",
        "--model",
        "--lora",
        "--out",
        "--ref-image",
        "--aspect-ratio",
        "--megapixels",
        "--duration",
        "--steps",
        "--sol-vae",
    }
    assert set(required_kind_flags(jobs["kinds"]["image"])) == {
        "--prompt",
        "--model",
        "--out",
        "--size",
        "--seed",
        "--literal-prompt",
        "--nvfp4-dit",
        "--nvfp4-text",
    }
    assert set(required_manifest_flags(jobs, "video")) == set(
        required_kind_flags(jobs["kinds"]["video"])
    ) | {"--compact"}
    assert set(required_manifest_flags(jobs, "image")) == set(
        required_kind_flags(jobs["kinds"]["image"])
    ) | {"--compact"}
    assert parameter_flag("some_key") == "--some-key"
    assert parameter_flag("key", {"flag": "--explicit"}) == "--explicit"


# ---------------------------------------------------------------------------
# Schema rejection: unknown keys, malformed shapes, bad bounds/choices/profiles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("extra", True, "one_shot_jobs has unknown keys"),
        ("executable.shell", True, "executable has unknown keys"),
        ("readiness.timeout_seconds", 5, "readiness has unknown keys"),
        ("readiness.probes.0.label", "Version", "probe has unknown keys"),
        ("gpu_profiles.v100_tp4.environment", {}, "gpu profile has unknown keys"),
        ("kinds.video.enabled", True, "kind has unknown keys"),
        ("kinds.video.scan.cwd", "/tmp", "scan has unknown keys"),
        ("kinds.video.prompt_binding.placeholder", "x", "prompt_binding has unknown keys"),
        ("kinds.video.bindings.model.value", "x", "bindings.model has unknown keys"),
        ("kinds.video.bindings.lora.required", True, "bindings.lora has unknown keys"),
        ("kinds.video.bindings.output.overwrite", True, "bindings.output has unknown keys"),
        ("kinds.video.bindings.references.min", 1, "bindings.references has unknown keys"),
        ("kinds.video.parameters.steps.unit", "count", "parameter 'steps' has unknown keys"),
        ("kinds.video.progress.rules.0.message", "x", "progress rule has unknown keys"),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.priority",
            1,
            "preset has unknown keys",
        ),
    ],
)
def test_unknown_manifest_keys_rejected(jobs, path, value, match):
    candidate = copy.deepcopy(jobs)
    _set_path(candidate, path, value)
    _reject(candidate, match)


@pytest.mark.parametrize("value", [0, -5, True, "3600", float("nan")])
def test_invalid_timeout_rejected(jobs, value):
    candidate = copy.deepcopy(jobs)
    candidate["timeout_seconds"] = value
    _reject(candidate, "timeout_seconds")


def test_timeout_defaults_to_3600(jobs):
    candidate = copy.deepcopy(jobs)
    del candidate["timeout_seconds"]
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    assert normalized["timeout_seconds"] == 3600


@pytest.mark.parametrize(
    "value,match",
    [
        (None, "executable must be a mapping"),
        ({"kind": "native_artifact"}, "executable.name"),
        ({"kind": "magic", "name": "onecat"}, "executable.kind"),
        ({"kind": "native_artifact", "name": ""}, "executable.name"),
        ({"kind": "venv_console_script"}, "executable.name"),
    ],
)
def test_invalid_executable_shapes_rejected(jobs, value, match):
    candidate = copy.deepcopy(jobs)
    candidate["executable"] = value
    _reject(candidate, match)


def test_executable_venv_kinds_accepted(jobs):
    for value in (
        {"kind": "venv_python"},
        {"kind": "venv_console_script", "name": "onecat"},
        {"kind": "venv_python", "name": "python"},
    ):
        candidate = copy.deepcopy(jobs)
        candidate["executable"] = value
        normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
        assert normalized["executable"] == value


def test_readiness_probe_validation(jobs):
    candidate = copy.deepcopy(jobs)
    candidate["readiness"] = {}
    _reject(candidate, "readiness.probes")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"] = []
    _reject(candidate, "non-empty list")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][1]["id"] = "version"
    _reject(candidate, "duplicate readiness probe id")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][0]["expect_regex"] = "["
    _reject(candidate, "not a valid regex")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][0]["argv"] = []
    _reject(candidate, "must not be empty")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][1]["json_expect"] = {}
    _reject(candidate, "non-empty mapping")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][1]["json_expect"] = {"backend..arch": "sm70"}
    _reject(candidate, "invalid dotted path")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][1]["json_expect"] = {"abi_version": [20401, {"bad": 1}]}
    _reject(candidate, "scalar or non-empty list")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][1]["json_expect"] = {"abi_version": []}
    _reject(candidate, "scalar or non-empty list")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][0]["id"] = "Bad Id"
    _reject(candidate, "lower-case token")

    candidate = copy.deepcopy(jobs)
    candidate["readiness"]["probes"][1]["json_expect"]["backend.arch_name"] = "sm70"
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    assert normalized["readiness"]["probes"][1]["json_expect"] == {
        "abi_version": [20400, 20401],
        "healthy": True,
        "backend.arch_name": "sm70",
    }


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("gpu_profiles", {}, "gpu_profiles must be a non-empty mapping"),
        ("gpu_profiles.v100_tp4.label", "", "gpu profile label"),
        ("gpu_profiles.v100_tp4.devices", [], "non-empty list"),
        ("gpu_profiles.v100_tp4.devices", [0, 0], "duplicates"),
        ("gpu_profiles.v100_tp4.devices", [-1], "integer >= 0"),
        ("gpu_profiles.v100_tp4.devices", [0, True], "integer >= 0"),
        ("gpu_profiles.v100_tp4.flags", "--compact", "flags must be a list"),
        ("gpu_profiles.v100_tp4.flags", [1], "non-empty string"),
        ("gpu_profiles.v100_tp4.safety_floor_mib", 0, "positive number"),
        ("gpu_profiles.v100_tp4.safety_floor_mib", "1024", "positive number"),
    ],
)
def test_invalid_gpu_profiles_rejected(jobs, path, value, match):
    candidate = copy.deepcopy(jobs)
    _set_path(candidate, path, value)
    _reject(candidate, match)


def test_gpu_profile_id_and_kind_id_must_be_tokens(jobs):
    candidate = copy.deepcopy(jobs)
    candidate["gpu_profiles"]["Bad Profile"] = copy.deepcopy(candidate["gpu_profiles"]["v100_tp4"])
    _reject(candidate, "gpu profile id")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["Bad Kind"] = copy.deepcopy(candidate["kinds"]["video"])
    _reject(candidate, "kind id")


def test_gpu_profile_defaults_are_normalized(jobs):
    candidate = copy.deepcopy(jobs)
    del candidate["gpu_profiles"]["v100_tp4"]["flags"]
    del candidate["gpu_profiles"]["v100_tp4"]["safety_floor_mib"]
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    assert normalized["gpu_profiles"]["v100_tp4"] == {
        "label": "4× V100 TP4",
        "devices": [0, 1, 2, 3],
        "flags": [],
        "safety_floor_mib": 1024,
    }


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("aspect_ratio.default", "5:4", "must be one of its choices"),
        ("aspect_ratio.choices", [], "choices must be a non-empty list"),
        ("aspect_ratio.choices", ["16:9", "16:9", "1:1", "21:9"], "choices contains duplicates"),
        ("aspect_ratio.choices", ["16:9", None], "non-null scalar"),
        ("aspect_ratio.min", 1, "has unknown keys"),
        ("aspect_ratio.default", 16, "must be one of its choices"),
        ("duration.default", 5.5, "default must be an integer"),
        ("duration.default", 16, "default must be within"),
        ("duration.default", True, "default must be an integer"),
        ("duration.min", 20, "min must be <= max"),
        ("duration.min", 3.5, "requires integer 'min' and 'max'"),
        ("duration.max", None, "requires integer 'min' and 'max'"),
        ("steps.step", 0, "step must be a positive integer"),
        ("steps.step", 1.5, "step must be a positive integer"),
        ("megapixels.default", 2.0, "default must be within"),
        ("megapixels.default", "0.5", "default must be a finite number"),
        ("megapixels.min", 2.0, "min must be <= max"),
        ("megapixels.step", -0.05, "step must be a positive number"),
        ("megapixels.step", 0, "step must be a positive number"),
        ("sol_vae.default", "true", "default must be a boolean"),
        ("sol_vae.default", 1, "default must be a boolean"),
        ("sol_vae.choices", [True], "has unknown keys"),
        ("steps.type", "float", "not a known kind"),
        ("steps.flag", "denoise-steps", "long CLI flag"),
    ],
)
def test_invalid_parameter_schemas_rejected(jobs, path, value, match):
    candidate = copy.deepcopy(jobs)
    _set_path(candidate, f"kinds.video.parameters.{path}", value)
    _reject(candidate, match)


def test_parameter_schema_requires_default_and_supports_string_and_explicit_flag(jobs):
    candidate = copy.deepcopy(jobs)
    _del_path(candidate, "kinds.video.parameters.steps.default")
    _reject(candidate, "requires 'default'")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["parameters"]["caption"] = {
        "type": "string",
        "label": "Caption",
        "default": "studio",
    }
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    assert normalized["kinds"]["video"]["parameters"]["caption"] == {
        "type": "string",
        "label": "Caption",
        "flag": "--caption",
        "default": "studio",
    }
    assert normalized["kinds"]["video"]["parameters"]["caption"]["flag"] == "--caption"

    candidate["kinds"]["video"]["parameters"]["caption"]["default"] = 7
    _reject(candidate, "default must be a string")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["parameters"]["steps"]["flag"] = "--denoise-steps"
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    assert normalized["kinds"]["video"]["parameters"]["steps"]["flag"] == "--denoise-steps"
    assert parameter_flag("steps", normalized["kinds"]["video"]["parameters"]["steps"]) == (
        "--denoise-steps"
    )
    assert "--denoise-steps" in required_kind_flags(normalized["kinds"]["video"])


@pytest.mark.parametrize(
    "artifact",
    [
        "../escape.mp4",
        "sub/output.mp4",
        "sub\\output.mp4",
        "/etc/x",
        ".",
        "..",
        "",
        ".hidden",
        "bad name.mp4",
    ],
)
def test_unsafe_output_artifact_rejected(jobs, artifact):
    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["bindings"]["output"]["artifact"] = artifact
    _reject(candidate, "artifact")


def test_output_binding_modes_and_reference_limits(jobs):
    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["bindings"]["output"]["mode"] = "symlink"
    _reject(candidate, "bindings.output.mode")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["bindings"]["output"]["pattern"] = "*.mp4"
    _reject(candidate, "only valid when mode is 'directory'")

    for pattern in ("../*.png", "sub/*.png", "sub\\*.png", "*.pn\ng", ""):
        candidate = copy.deepcopy(jobs)
        candidate["kinds"]["image"]["bindings"]["output"]["pattern"] = pattern
        _reject(candidate, "pattern")

    for maximum in (0, 10, 1.5, True):
        candidate = copy.deepcopy(jobs)
        candidate["kinds"]["video"]["bindings"]["references"]["max"] = maximum
        _reject(candidate, "between 1 and 9")


def test_binding_sources_and_required_bindings(jobs):
    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["bindings"]["model"]["source"] = "hf_local_path"
    _reject(candidate, "must be 'model_path'")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["bindings"]["lora"]["source"] = "model_path"
    _reject(candidate, "must be 'lora_path'")

    candidate = copy.deepcopy(jobs)
    del candidate["kinds"]["video"]["bindings"]["model"]
    _reject(candidate, "bindings requires 'model'")

    candidate = copy.deepcopy(jobs)
    del candidate["kinds"]["video"]["bindings"]["output"]
    _reject(candidate, "bindings requires 'output'")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["bindings"]["mystery"] = {"flag": "--x"}
    _reject(candidate, "bindings has unknown keys")

    # A LoRA path on a kind without a lora binding is a declaration error.
    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["image"]["presets"][IMAGE_PRESET]["lora_path"] = "/models/Lora"
    _reject(candidate, "no 'bindings.lora'")


def test_parameter_flags_must_be_unique_within_a_kind(jobs):
    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["parameters"]["aspect_ratio"]["flag"] = "--model"
    _reject(candidate, "is bound by both")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["parameters"]["aspect_ratio"]["flag"] = "--steps"
    _reject(candidate, "is bound by both")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["prompt_binding"]["flag"] = "--out"
    _reject(candidate, "is bound by both")


def test_stage_and_progress_validation(jobs):
    candidate = copy.deepcopy(jobs)
    del candidate["kinds"]["video"]["stages"]
    _reject(candidate, "stages must be a non-empty mapping")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["stages"] = {}
    _reject(candidate, "non-empty mapping")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["stages"]["loading"] = ""
    _reject(candidate, "stages.loading")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["stages"]["Bad Stage"] = "Bad"
    _reject(candidate, "lower-case token")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["progress"]["rules"][0]["stage"] = "warmup"
    _reject(candidate, "not declared in stages")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["progress"]["rules"][0]["regex"] = "["
    _reject(candidate, "not a valid regex")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["progress"]["rules"] = "loading:*"
    _reject(candidate, "rules must be a list")

    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["progress"]["rules"] = ["loading:*"]
    _reject(candidate, "progress rule must be a mapping")


def test_postprocessing_rule_and_optional_progress_are_supported(jobs):
    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["progress"]["rules"].append(
        {"stage": "postprocessing", "regex": r"verify done"}
    )
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    assert normalized["kinds"]["video"]["progress"]["rules"][-1] == {
        "stage": "postprocessing",
        "regex": r"verify done",
    }

    candidate = copy.deepcopy(jobs)
    del candidate["kinds"]["video"]["progress"]
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    assert normalized["kinds"]["video"]["progress"] == {"rules": []}


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("kinds.video.presets", {}, "presets must be a non-empty mapping"),
        ("kinds.video.presets.Bad Preset", {"label": "X"}, "preset id"),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.model_path",
            "models/MiniMax-H3-Ref2VA",
            "absolute path",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.lora_path",
            "/models/../LoRA",
            "must not contain '..'",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.lora_path",
            "Minimax-h3-Turbo",
            "absolute path",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.allowed_gpu_profiles",
            ["v100_tp9"],
            "unknown profile",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.allowed_gpu_profiles",
            [],
            "non-empty list",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.allowed_gpu_profiles",
            ["v100_tp4", "v100_tp4"],
            "duplicate",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.defaults",
            ["steps"],
            "defaults must be a mapping",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.defaults",
            {"temperature": 0.7},
            "unknown parameter",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.defaults",
            {"duration": "5"},
            "must be an integer",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.defaults",
            {"megapixels": 3.0},
            "must be within",
        ),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.defaults",
            {"aspect_ratio": "5:4"},
            "must be one of",
        ),
    ],
)
def test_invalid_presets_and_defaults_rejected(jobs, path, value, match):
    candidate = copy.deepcopy(jobs)
    if path == "kinds.video.presets.Bad Preset":
        candidate["kinds"]["video"]["presets"]["Bad Preset"] = {
            "label": "Bad",
            "model_path": "/models/X",
            "allowed_gpu_profiles": ["v100_tp4"],
        }
        _reject(candidate, match)
        return
    _set_path(candidate, path, value)
    _reject(candidate, match)


def test_presets_require_label_model_path_and_profiles(jobs):
    for path, match in (
        ("kinds.video.presets.minimax_h3_ref2va_turbo8.label", "preset.label"),
        ("kinds.video.presets.minimax_h3_ref2va_turbo8.model_path", "preset.model_path"),
        (
            "kinds.video.presets.minimax_h3_ref2va_turbo8.allowed_gpu_profiles",
            "non-empty list",
        ),
    ):
        candidate = copy.deepcopy(jobs)
        _del_path(candidate, path)
        _reject(candidate, match)


def test_preset_defaults_are_validated_and_merge_over_kind_parameters(jobs):
    candidate = copy.deepcopy(jobs)
    candidate["kinds"]["video"]["presets"][VIDEO_PRESET]["defaults"] = {
        "steps": 12,
        "megapixels": 1.0,
        "sol_vae": False,
    }
    normalized = dict(validate_one_shot_jobs(candidate, "test.yaml"))
    video = normalized["kinds"]["video"]
    assert video["presets"][VIDEO_PRESET]["defaults"] == {
        "steps": 12,
        "megapixels": 1.0,
        "sol_vae": False,
    }
    assert merge_parameter_defaults(
        video["parameters"], video["presets"][VIDEO_PRESET]["defaults"]
    ) == {
        "aspect_ratio": "16:9",
        "megapixels": 1.0,
        "duration": 5,
        "steps": 12,
        "sol_vae": False,
    }


def test_merge_parameter_defaults_rejects_unknown_type_and_bounds(jobs):
    parameters = jobs["kinds"]["video"]["parameters"]
    assert merge_parameter_defaults(parameters, None) == merge_parameter_defaults(parameters)
    with pytest.raises(DefinitionError, match="unknown parameter"):
        merge_parameter_defaults(parameters, {"temperature": 0.7})
    with pytest.raises(DefinitionError, match="must be an integer"):
        merge_parameter_defaults(parameters, {"duration": 5.5})
    with pytest.raises(DefinitionError, match="must be within"):
        merge_parameter_defaults(parameters, {"duration": 16})
    with pytest.raises(DefinitionError, match="must be one of"):
        merge_parameter_defaults(parameters, {"aspect_ratio": "5:4"})
    with pytest.raises(DefinitionError, match="must be a boolean"):
        merge_parameter_defaults(parameters, {"sol_vae": 1})

    string_parameters = {
        "caption": {"type": "string", "label": "Caption", "flag": "--caption", "default": "a"}
    }
    assert merge_parameter_defaults(string_parameters, {"caption": "b"}) == {"caption": "b"}
    with pytest.raises(DefinitionError, match="must be a string"):
        merge_parameter_defaults(string_parameters, {"caption": 2})


# ---------------------------------------------------------------------------
# Generic clap parser and capability flag coverage
# ---------------------------------------------------------------------------


def _parse_help(name):
    return parse_clap_help_to_sections((FIXTURES / name).read_text(encoding="utf-8"), ENGINE_ID)


def _by_key(sections):
    return {param["key"]: param for section in sections for param in section["params"]}


def test_clap_parser_reads_video_help_defaults_flags_and_choices(jobs):
    sections = _parse_help("onecat_video_help.txt")
    assert [(section["id"], section["label"]) for section in sections] == [("options", "Options")]
    params = _by_key(sections)
    for expected in (
        "model",
        "prompt",
        "size",
        "aspect_ratio",
        "megapixels",
        "duration",
        "steps",
        "shift_video",
        "shift_audio",
        "seed",
        "ref_image",
        "ref_video",
        "ref_audio",
        "ref_image_size",
        "compact",
        "low_vram",
        "dit",
        "lora",
        "no_lora",
        "sol_vae",
        "out",
        "help",
    ):
        assert expected in params, expected

    aspect = params["aspect_ratio"]
    assert aspect["value_kind"] == "enum"
    assert [option["value"] for option in aspect["options"]] == [
        "21:9",
        "16:9",
        "4:3",
        "1:1",
        "3:4",
        "9:16",
        "9:21",
    ]
    assert aspect["default"] == "16:9"
    assert params["megapixels"]["scalar_type"] == "float"
    assert params["megapixels"]["default"] == 0.5
    assert params["duration"]["scalar_type"] == "int"
    assert params["duration"]["default"] == 5
    assert params["steps"]["scalar_type"] == "int"
    assert params["steps"]["default"] == 8
    assert params["sol_vae"]["value_kind"] == "flag"
    assert params["sol_vae"]["default"] is True
    assert params["compact"]["default"] is False
    assert params["no_lora"]["value_kind"] == "flag"
    assert params["ref_image"]["value_kind"] == "repeatable"
    assert params["ref_image"]["multiple"] is True
    assert params["ref_video"]["multiple"] is True
    assert params["ref_audio"]["multiple"] is True
    assert params["lora"]["value_kind"] == "scalar"
    assert params["help"]["flags"] == ["-h", "--help"]
    assert params["help"]["primary_flag"] == "--help"
    assert params["ref_image_size"]["default"] == "match"

    required = required_manifest_flags(jobs, "video")
    assert missing_advertised_flags(required, sections) == ()
    advertised = set(clap_help_flags(sections))
    assert set(required) <= advertised


def test_clap_parser_reads_image_help_repeatable_flags_and_choices(jobs):
    sections = _parse_help("onecat_image_help.txt")
    params = _by_key(sections)
    assert params["prompt"]["value_kind"] == "repeatable"
    assert params["prompt"]["multiple"] is True
    assert params["literal_prompt"]["value_kind"] == "flag"
    assert params["literal_prompt"]["default"] is False
    assert params["compact"]["default"] is False
    size = params["size"]
    assert size["value_kind"] == "enum"
    assert [option["value"] for option in size["options"]] == [
        "1024x1024",
        "1344x768",
        "768x1344",
        "1280x720",
        "1920x1080",
    ]
    assert size["default"] == "1024x1024"
    assert params["seed"]["default"] == 42
    assert params["seed"]["scalar_type"] == "int"
    assert params["min_generation_area"]["default"] == 4194304
    assert params["repeat"]["default"] == 1
    assert params["out"]["value_kind"] == "scalar"

    required = required_manifest_flags(jobs, "image")
    assert missing_advertised_flags(required, sections) == ()
    advertised = set(clap_help_flags(sections))
    assert set(required) <= advertised


def test_clap_usage_block_is_ignored_including_wrapped_flags():
    text = "\n".join(
        [
            "Demo tool",
            "",
            "Usage: demo [OPTIONS] --model <MODEL>",
            "       --out <OUT>",
            "       --ghost <GHOST>",
            "",
            "Options:",
            "      --model <MODEL>",
            "          Model path",
            "      --out <OUT>",
            "          Output path",
            "  -h, --help",
            "          Print help",
        ]
    )
    params = _by_key(parse_clap_help_to_sections(text))
    assert set(params) == {"model", "out", "help"}
    assert "--ghost" not in clap_help_flags(parse_clap_help_to_sections(text))


def test_clap_parser_handles_same_line_descriptions_and_short_alias():
    text = "\n".join(
        [
            "Usage: demo [OPTIONS]",
            "",
            "Options:",
            "  -m, --model <MODEL>  Model path",
            "  -v, --verbose        Verbose output [default: false]",
            "      --steps <STEPS>  Steps [possible values: 1, 2, 4] [default: 4]",
        ]
    )
    params = _by_key(parse_clap_help_to_sections(text))
    assert params["model"]["flags"] == ["-m", "--model"]
    assert params["model"]["primary_flag"] == "--model"
    assert params["verbose"]["value_kind"] == "flag"
    assert params["verbose"]["default"] is False
    assert params["steps"]["value_kind"] == "enum"
    assert [option["value"] for option in params["steps"]["options"]] == ["1", "2", "4"]
    assert params["steps"]["default"] == 4


def test_clap_parser_is_generic_not_engine_specific():
    text = "\n".join(
        [
            "Usage: widget [OPTIONS]",
            "",
            "Options:",
            "      --frobnicate <N>",
            "          Frobnicate count [default: 7]",
            "      --include <PATH>",
            "          Repeat this flag for each input path",
            "      --turbo",
            "          Turbo mode [default: true]",
        ]
    )
    params = _by_key(parse_clap_help_to_sections(text, engine="anything"))
    assert params["frobnicate"]["key"] == "frobnicate"
    assert params["frobnicate"]["default"] == 7
    assert params["frobnicate"]["scalar_type"] == "int"
    assert params["include"]["value_kind"] == "repeatable"
    assert params["include"]["multiple"] is True
    assert params["turbo"]["default"] is True
    assert "widget" not in params


def test_clap_parser_also_reads_existing_onecat_serve_help():
    sections = parse_clap_help_to_sections(
        (FIXTURES / "onecatrt_serve_help.txt").read_text(encoding="utf-8"), ENGINE_ID
    )
    long_flags = [flag for flag in clap_help_flags(sections) if flag.startswith("--")]
    assert len(long_flags) == 46
    params = _by_key(sections)
    assert params["port"]["default"] == 18000
    assert params["port"]["scalar_type"] == "int"
    assert params["lora"]["value_kind"] == "repeatable"
    assert params["help"]["reserved"] is True


def test_missing_advertised_flag_is_detectable(jobs):
    sections = _parse_help("onecat_video_help.txt")
    required = required_manifest_flags(jobs, "video")
    assert missing_advertised_flags(required, sections) == ()

    without_sol_vae = [
        {
            **section,
            "params": [param for param in section["params"] if param["key"] != "sol_vae"],
        }
        for section in sections
    ]
    assert missing_advertised_flags(required, without_sol_vae) == ("--sol-vae",)

    without_compact = [
        {
            **section,
            "params": [param for param in section["params"] if param["key"] != "compact"],
        }
        for section in sections
    ]
    assert missing_advertised_flags(required, without_compact) == ("--compact",)
