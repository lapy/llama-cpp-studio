"""Manifest-driven media capability probes and safe command construction."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import pytest

from backend.engines.scan.clap_help import parse_clap_help_to_sections
from backend.media.assets import MediaAssetStore
from backend.media.capabilities import CapabilityProbe, CommandOutput, scan_sections_for
from backend.media.command import (
    CommandBuildError,
    MediaParamValidationError,
    build_job_command,
    missing_advertised_flags,
    resolve_reference_paths,
    validate_job_request,
)
from backend.media.manifest import default_manifest_registry

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "param_scans"
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _preset(kind: str):
    return next(item for item in default_manifest_registry().all_presets() if item.kind_id == kind)


def _binary(tmp_path: Path) -> str:
    path = tmp_path / "onecat"
    path.write_bytes(b"fake binary")
    # Capability probes reuse the launch resolver, which requires an executable
    # file on POSIX hosts (Windows ignores the permission bits).
    path.chmod(0o755)
    return str(path)


def _section_map() -> dict[str, list[dict]]:
    return {
        "video": parse_clap_help_to_sections(
            (FIXTURES / "onecat_video_help.txt").read_text(encoding="utf-8")
        ),
        "image": parse_clap_help_to_sections(
            (FIXTURES / "onecat_image_help.txt").read_text(encoding="utf-8")
        ),
    }


def _fake_runner(*, doctor_abi: int = 20401, drop_video_flag: str = "", version_text: str = ""):
    calls: list[list[str]] = []
    envs: list[dict[str, str]] = []

    def run(argv, *, timeout_s, env=None):
        del timeout_s
        calls.append(list(argv))
        envs.append(dict(env or {}))
        args = list(argv[1:])
        if args == ["--version"]:
            return CommandOutput(
                0, version_text or (FIXTURES / "onecat_version.txt").read_text(encoding="utf-8"), ""
            )
        if args == ["doctor", "--json"]:
            document = json.loads((FIXTURES / "onecat_doctor.json").read_text(encoding="utf-8"))
            document["abi_version"] = doctor_abi
            return CommandOutput(0, json.dumps(document), "")
        if args == ["video", "--help"]:
            text = (FIXTURES / "onecat_video_help.txt").read_text(encoding="utf-8")
            if drop_video_flag:
                text = "\n".join(line for line in text.splitlines() if drop_video_flag not in line)
            return CommandOutput(0, text, "")
        if args == ["image", "--help"]:
            return CommandOutput(
                0, (FIXTURES / "onecat_image_help.txt").read_text(encoding="utf-8"), ""
            )
        return CommandOutput(2, "", "unexpected probe")

    run.calls = calls  # type: ignore[attr-defined]
    run.envs = envs  # type: ignore[attr-defined]
    return run


@pytest.mark.asyncio
async def test_capability_probe_verifies_version_abi_and_all_manifest_flags(tmp_path):
    runner = _fake_runner()
    probe = CapabilityProbe(
        default_manifest_registry(),
        command_runner=runner,
        active_row_getter=lambda _engine: {
            "version": "2.1.0",
            "server_binary_path": _binary(tmp_path),
        },
    )
    report = await probe.get("1catrt")
    assert report.ready is True
    assert report.error is None
    assert report.binary_path == _binary(tmp_path)
    # Doctor and help probes see the union of the one-shot GPU profiles' devices.
    assert runner.envs[0]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert all(env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3" for env in runner.envs)
    check_ids = [item["id"] for item in report.checks]
    assert check_ids == ["version", "doctor", "help:video", "help:image"]
    assert all(item["status"] == "ok" for item in report.checks)
    assert set(report.scans) == {"video", "image"}
    assert (
        next(item["detail"] for item in report.checks if item["id"] == "doctor")
        == "JSON expectations matched"
    )
    assert "--sol-vae" in [
        param["primary_flag"]
        for section in report.scans["video"]["sections"]
        for param in section["params"]
    ]
    # The probe result is cached until forced; force re-runs the probes.
    cached = await probe.get("1catrt")
    assert cached is report
    refreshed = await probe.get("1catrt", force=True)
    assert refreshed.ready is True


@pytest.mark.asyncio
@pytest.mark.parametrize("doctor_abi", [20400, 20401])
async def test_capability_probe_accepts_official_and_post_release_main_abis(tmp_path, doctor_abi):
    probe = CapabilityProbe(
        default_manifest_registry(),
        command_runner=_fake_runner(doctor_abi=doctor_abi),
        active_row_getter=lambda _engine: {
            "version": "2.1.0",
            "server_binary_path": _binary(tmp_path),
        },
    )
    report = await probe.get("1catrt")
    assert report.ready is True
    doctor = next(item for item in report.checks if item["id"] == "doctor")
    assert doctor["status"] == "ok"


@pytest.mark.asyncio
async def test_abi_mismatch_disables_handler_with_concrete_reason(tmp_path):
    probe = CapabilityProbe(
        default_manifest_registry(),
        command_runner=_fake_runner(doctor_abi=20302),
        active_row_getter=lambda _engine: {
            "version": "2.1.0",
            "server_binary_path": _binary(tmp_path),
        },
    )
    report = await probe.get("1catrt")
    assert report.ready is False
    doctor = next(item for item in report.checks if item["id"] == "doctor")
    assert doctor["status"] == "failed"
    assert "abi_version" in doctor["detail"]
    assert "20401" in doctor["detail"]
    assert report.error == doctor["detail"]


@pytest.mark.asyncio
async def test_removed_cli_flag_fails_help_capability(tmp_path):
    probe = CapabilityProbe(
        default_manifest_registry(),
        command_runner=_fake_runner(drop_video_flag="--sol-vae"),
        active_row_getter=lambda _engine: {
            "version": "2.1.0",
            "server_binary_path": _binary(tmp_path),
        },
    )
    report = await probe.get("1catrt")
    assert report.ready is False
    video_help = next(item for item in report.checks if item["id"] == "help:video")
    assert video_help["status"] == "failed"
    assert "--sol-vae" in video_help["detail"]
    image_help = next(item for item in report.checks if item["id"] == "help:image")
    assert image_help["status"] == "ok"


@pytest.mark.asyncio
async def test_bad_version_regex_and_missing_install_fail_gracefully(tmp_path):
    bad_version = CapabilityProbe(
        default_manifest_registry(),
        command_runner=_fake_runner(version_text="1CatRT 2.0.0\n"),
        active_row_getter=lambda _engine: {
            "version": "2.1.0",
            "server_binary_path": _binary(tmp_path),
        },
    )
    report = await bad_version.get("1catrt")
    assert report.ready is False
    assert next(item for item in report.checks if item["id"] == "version")["status"] == "failed"

    missing = CapabilityProbe(
        default_manifest_registry(),
        command_runner=_fake_runner(),
        active_row_getter=lambda _engine: {},
    )
    report = await missing.get("1catrt")
    assert report.ready is False
    assert report.checks[0]["id"] == "active_install"
    assert "no active installed version" in report.error
    assert report.scans == {}


def test_validation_enforces_manifest_bounds_before_command_build(tmp_path):
    selection = _preset("video")
    resolved, prompt = validate_job_request(
        selection,
        prompt="A teapot",
        supplied_params={
            "aspect_ratio": "21:9",
            "megapixels": 1.5,
            "duration": 15,
            "steps": 50,
            "sol_vae": False,
        },
        ref_asset_ids=[],
    )
    assert resolved == {
        "aspect_ratio": "21:9",
        "megapixels": 1.5,
        "duration": 15,
        "steps": 50,
        "sol_vae": False,
    }
    assert prompt == "A teapot"

    invalid_values = {
        "aspect_ratio": ["5:4", "wide"],
        "megapixels": [0.1, 1.6, "0.5", True],
        "duration": [2, 16, "5", True, 5.5],
        "steps": [0, 51, "8", True],
        "sol_vae": ["yes", 1],
    }
    for key, values in invalid_values.items():
        for value in values:
            with pytest.raises(MediaParamValidationError) as excinfo:
                validate_job_request(
                    selection, prompt="A teapot", supplied_params={key: value}, ref_asset_ids=[]
                )
            assert any(item["loc"] == [key] for item in excinfo.value.errors), (key, value)

    for bad in (
        {"unknown": 1},
        {"prompt": "overridden"},
    ):
        with pytest.raises(MediaParamValidationError):
            validate_job_request(
                selection, prompt="A teapot", supplied_params=bad, ref_asset_ids=[]
            )
    with pytest.raises(MediaParamValidationError):
        validate_job_request(selection, prompt="x" * 4001, supplied_params={}, ref_asset_ids=[])
    with pytest.raises(MediaParamValidationError):
        validate_job_request(selection, prompt="   ", supplied_params={}, ref_asset_ids=[])
    with pytest.raises(MediaParamValidationError):
        validate_job_request(
            selection,
            prompt="A teapot",
            supplied_params={},
            ref_asset_ids=["a" * 32] * 10,
        )


def test_build_command_video_tp4_matches_declared_flags_and_preset(tmp_path):
    selection = _preset("video")
    profile = selection.engine.gpu_profile("v100_tp4")
    resolved, prompt = validate_job_request(
        selection, prompt="A train at dusk", supplied_params={"steps": 3}, ref_asset_ids=[]
    )
    cmd = build_job_command(
        selection,
        gpu_profile=profile,
        resolved_params={"prompt": prompt, **resolved},
        ref_paths=[],
        job_dir=str(tmp_path),
        executable="/opt/onecat",
        scan_sections=_section_map()["video"],
    )
    argv = cmd.argv
    assert argv[:2] == ["/opt/onecat", "video"]
    from backend.paths import studio_data_dir

    assert argv[argv.index("--model") + 1] == os.path.join(
        studio_data_dir(), "models", "MiniMax-H3-Ref2VA"
    )
    assert argv[argv.index("--prompt") + 1] == "A train at dusk"
    assert argv[argv.index("--aspect-ratio") + 1] == "16:9"
    assert argv[argv.index("--megapixels") + 1] == "0.5"
    assert argv[argv.index("--duration") + 1] == "5"
    assert argv[argv.index("--steps") + 1] == "3"
    assert argv[argv.index("--out") + 1] == str(tmp_path / "output.mp4")
    # The default Turbo LoRA is auto-loaded from the declared model directory.
    assert "--lora" not in argv
    assert "--sol-vae" in argv
    assert "--compact" not in argv
    assert "--ref-image" not in argv
    assert cmd.output_mode == "file"
    assert cmd.artifact_path == str(tmp_path / "output.mp4")
    doc = cmd.request_document
    assert doc["argv"] == argv
    assert doc["gpu_profile"] == "v100_tp4"
    assert doc["gpu_devices"] == [0, 1, 2, 3]
    assert doc["params"]["steps"] == 3


def test_build_command_tp2_references_sol_vae_false_and_asset_containment(tmp_path):
    selection = _preset("video")
    profile = selection.engine.gpu_profile("v100_tp2")
    store = MediaAssetStore(tmp_path / "media")
    asset = store.save_upload(PNG_1X1)
    ref_paths = resolve_reference_paths(selection, [asset["asset_id"]], store)
    resolved, prompt = validate_job_request(
        selection,
        prompt="A cat on a beach",
        supplied_params={"sol_vae": False, "duration": 8},
        ref_asset_ids=[asset["asset_id"]],
    )
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    cmd = build_job_command(
        selection,
        gpu_profile=profile,
        resolved_params={"prompt": prompt, **resolved},
        ref_paths=ref_paths,
        job_dir=str(job_dir),
        executable="/opt/onecat",
        scan_sections=_section_map()["video"],
    )
    argv = cmd.argv
    assert "--compact" in argv
    assert argv[argv.index("--ref-image") + 1] == str(store.resolve(asset["asset_id"]))
    assert "--lora" not in argv
    assert "--sol-vae" not in argv  # false boolean flags are omitted
    assert argv[argv.index("--duration") + 1] == "8"

    with pytest.raises(MediaParamValidationError):
        resolve_reference_paths(selection, ["../outside.png"], store)
    with pytest.raises(MediaParamValidationError):
        resolve_reference_paths(selection, ["0" * 32], store)


def test_build_command_image_uses_directory_output_and_declared_defaults(tmp_path):
    selection = _preset("image")
    profile = selection.engine.gpu_profile("v100_tp4")
    resolved, prompt = validate_job_request(
        selection, prompt="A cat", supplied_params={}, ref_asset_ids=[]
    )
    cmd = build_job_command(
        selection,
        gpu_profile=profile,
        resolved_params={"prompt": prompt, **resolved},
        ref_paths=[],
        job_dir=str(tmp_path),
        executable="/opt/onecat",
        scan_sections=_section_map()["image"],
    )
    argv = cmd.argv
    assert argv[:2] == ["/opt/onecat", "image"]
    assert argv[argv.index("--size") + 1] == "1024x1024"
    assert argv[argv.index("--seed") + 1] == "42"
    assert argv[argv.index("--out") + 1] == str(tmp_path / "_output")
    assert "--literal-prompt" not in argv
    assert cmd.output_mode == "directory"
    assert cmd.artifact_path == str(tmp_path / "output.png")
    assert (tmp_path / "_output").is_dir()
    assert not any(
        flag in argv
        for flag in ("--ref-image", "--compact", "--sol-vae", "--nvfp4-dit", "--nvfp4-text")
    )


def test_build_command_image_nvfp4_emits_variant_flags(tmp_path):
    selection = next(
        item
        for item in default_manifest_registry().all_presets()
        if item.preset_id == "minimax_h3_image_nvfp4"
    )
    resolved, prompt = validate_job_request(
        selection, prompt="A cat", supplied_params={}, ref_asset_ids=[]
    )
    assert resolved["nvfp4_dit"] is True
    assert resolved["nvfp4_text"] is True
    assert selection.model_path.endswith("MiniMax-H3-Image-NVFP4")
    cmd = build_job_command(
        selection,
        gpu_profile=selection.engine.gpu_profile("v100_tp4"),
        resolved_params={"prompt": prompt, **resolved},
        ref_paths=[],
        job_dir=str(tmp_path),
        executable="/opt/onecat",
        scan_sections=_section_map()["image"],
    )
    argv = cmd.argv
    assert argv[:2] == ["/opt/onecat", "image"]
    assert "--nvfp4-dit" in argv
    assert "--nvfp4-text" in argv
    assert argv[argv.index("--size") + 1] == "1024x1024"
    assert argv[argv.index("--out") + 1] == str(tmp_path / "_output")
    assert "--literal-prompt" not in argv


def test_missing_manifest_flag_is_reported_before_build(tmp_path):
    selection = _preset("video")
    profile = selection.engine.gpu_profile("v100_tp4")
    sections = _section_map()["video"]
    removed = [
        {
            **section,
            "params": [param for param in section["params"] if param["key"] != "sol_vae"],
        }
        for section in sections
    ]
    assert missing_advertised_flags(selection, profile, sections) == []
    assert "--sol-vae" in missing_advertised_flags(selection, profile, removed)


def test_command_builder_refuses_unadvertised_or_unsafe_paths(tmp_path):
    selection = _preset("video")
    profile = selection.engine.gpu_profile("v100_tp4")
    resolved, prompt = validate_job_request(
        selection, prompt="A cat", supplied_params={}, ref_asset_ids=[]
    )
    sections = _section_map()["video"]
    # Remove an advertised flag; the builder refuses instead of silently omitting it.
    removed = [
        {**section, "params": [param for param in section["params"] if param["key"] != "duration"]}
        for section in sections
    ]
    with pytest.raises(CommandBuildError, match="does not advertise required flags"):
        build_job_command(
            selection,
            gpu_profile=profile,
            resolved_params={"prompt": prompt, **resolved},
            ref_paths=[],
            job_dir=str(tmp_path),
            executable="/opt/onecat",
            scan_sections=removed,
        )
    # A profile flag not in help is rejected.
    bad_profile = {**profile, "flags": ["--not-in-help"]}
    with pytest.raises(CommandBuildError, match="does not advertise"):
        build_job_command(
            selection,
            gpu_profile=bad_profile,
            resolved_params={"prompt": prompt, **resolved},
            ref_paths=[],
            job_dir=str(tmp_path),
            executable="/opt/onecat",
            scan_sections=sections,
        )
