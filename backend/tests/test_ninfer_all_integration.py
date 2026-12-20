"""NInfer-All engine onboarding: definition, catalog, format and launch wiring."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.engines.adapters import get_native_installer
from backend.engines.definitions.loader import load_default_engine_definitions
from backend.engines.definitions.primitive_vocabulary import INSTALL_PRIMITIVES
from backend.engines.python.release_archive import (
    ReleaseArchiveInstaller,
    build_release_archive_plan,
)
from backend.engines.scan.ninfer_help import parse_ninfer_serve_help_to_sections
from backend.model_catalog.manifest import (
    ManifestCatalogConfig,
    ManifestCatalogProvider,
    find_manifest_provider,
)
from backend.models.config import default_engine_for_format
from backend.models.schema import normalize_model_record
from backend.proxy import launch_spec, profile_launch

ENGINE_ID = "ninfer_all"


def _definition():
    definition = load_default_engine_definitions().get(ENGINE_ID)
    assert definition is not None
    return definition


def test_ninfer_all_definition_is_yaml_owned():
    definition = _definition()
    assert definition.id == ENGINE_ID
    assert definition.repository_source == "NInfer-All"
    assert definition.native_host == "release_archive"
    assert definition.install_kind == "prebuilt"
    assert definition.runtime_kind == "ninfer"
    assert definition.scanner_kind == "ninfer_help"
    assert definition.artifact_formats == ("ninfer",)
    assert definition.active_path_fields == ("server_binary_path",)
    assert definition.ui_kind == "ninfer"
    profile = definition.profile("")
    assert profile["executable"] == {"kind": "native_artifact", "name": "server_binary_path"}
    assert profile["model_binding"] == {"mode": "positional", "source": "local_path"}
    # ninfer-serve validates the request's `model` field against its public
    # name; Studio's proxy id is that name, so the launch binds it explicitly.
    assert profile["alias_binding"] == {"flag": "--model-id"}
    # Studio-managed launch surface: logging, structured request metadata and
    # the GPU-selection-derived device list.
    assert [
        (entry["flag"], entry.get("value") or entry.get("value_from"))
        for entry in profile["managed_args"]
    ] == [
        ("--log-level", "info"),
        ("--request-log-jsonl", "request_log"),
        ("--request-log-max-mib", "64"),
        ("--request-log-keep", "2"),
        ("--devices", "selected_cuda_devices"),
    ]
    assert {entry["key"] for entry in profile["companion_args"]} == {
        "config",
        "ngram_table",
        "loop_adapter",
        "draft_model",
    }
    release = dict(definition.release_assets)
    assert release["repository"] == "iamwavecut/ninfer-all"
    assert release["archive_format"] == "tar.zst"
    assert "ninfer-linux-x64-cuda12.9-13.4-*.tar.zst.001" == release["asset_pattern"]
    assert dict(definition.catalog)["providers"] == ["ninfer_all"]
    assert "archive.download_parts" in INSTALL_PRIMITIVES
    assert {name for name, _steps in definition.recipes} == {
        "release",
        "remove",
        "remove_version",
    }
    assert dict(definition.launch_policy)["input_modality_params"] == {"image": "vision"}


def test_ninfer_vision_flag_adds_image_input_capability():
    from backend.proxy.commands import model_capabilities
    from backend.proxy.studio.compat import lmstudio_models, ollama_show

    model = {
        "id": "ninfer_all--nemochonk-nano",
        "name": "nemochonk-nano",
        "display_name": "NemoChonk Nano 95B-A7B Preview MXFP4",
        "tasks": ["text-generation"],
        "pipeline_tag": "text-generation",
        "input_modalities": ["text"],
        "output_modalities": ["text"],
    }
    enabled = model_capabilities(
        ENGINE_ID,
        model=model,
        config={"engine": ENGINE_ID, "vision": True, "max_context": 262144},
    )
    assert enabled == {
        "in": ["text", "image"],
        "out": ["text"],
        "context": 262144,
        "disableAuto": True,
    }
    row = {"id": "nemochonk-nano", "engine": ENGINE_ID, "capabilities": enabled}
    assert "vision" in ollama_show(row)["capabilities"]
    assert lmstudio_models([row])["models"][0]["type"] == "vlm"
    # The saved flag may round-trip as a string from the form.
    as_string = model_capabilities(
        ENGINE_ID, model=model, config={"engine": ENGINE_ID, "vision": "true"}
    )
    assert as_string["in"] == ["text", "image"]
    # Without the flag no image input is advertised for this engine.
    for config in (
        {"engine": ENGINE_ID},
        {"engine": ENGINE_ID, "vision": False},
        {"engine": ENGINE_ID, "vision": "false"},
    ):
        assert "image" not in model_capabilities(ENGINE_ID, model=model, config=config)["in"]


def test_release_archive_host_is_selected_by_declared_native_host():
    installer = get_native_installer(ENGINE_ID)
    assert isinstance(installer, ReleaseArchiveInstaller)
    assert installer.engine_id == ENGINE_ID


def test_manifest_catalog_bundles_dependencies_and_configs():
    config = find_manifest_provider(ENGINE_ID)
    assert config is not None
    assert config.engine_id == ENGINE_ID
    provider = ManifestCatalogProvider(config)
    items = provider.items()
    assert len(items) == 67
    assert provider.status["entries"] == 76
    for item in items:
        variants = item["install_variants"]
        assert len(variants) == 1, item["provider_item_id"]
        assert [entry["role"] for entry in variants[0]["files"]].count("model") == 1
    by_key = {item["provider_item_id"]: item for item in items}

    plain = by_key["qwen38-27b"]
    assert plain["artifact_format"] == "ninfer"
    assert plain["package_kind"] == "single_file"
    assert plain["compatible_engines"] == [ENGINE_ID]
    plain_files = plain["install_variants"][0]["files"]
    assert [entry["role"] for entry in plain_files] == ["model"]
    assert plain_files[0]["filename"] == "qwen3_8_27b.ninfer"
    assert plain_files[0]["sha256"] in json.dumps(plain_files)

    table_model = by_key["qwen4-35b-a3b-q3_k"]
    table_files = table_model["install_variants"][0]["files"]
    roles = [entry["role"] for entry in table_files]
    assert roles[:2] == ["model", "ngram_table"]
    assert "config" in roles
    table = next(entry for entry in table_files if entry["role"] == "ngram_table")
    assert table["filename"] == "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"
    assert table["repository"].startswith("WaveCut/")

    adapter = by_key["looped-qwen38-27b"]
    adapter_roles = [entry["role"] for entry in adapter["install_variants"][0]["files"]]
    assert adapter_roles == ["model", "loop_adapter", "config"]
    assert "qwen38-27b" in adapter["install_variants"][0]["dependencies"]

    # Supporting artifacts are bundled with their users, never listed as
    # standalone models.
    assert "qwen4-35b-a3b-ngram-bf16" not in by_key
    assert "qwen38-27b-dspine" not in by_key

    hits = asyncio.run(provider.search("qwen4 q3_k", 20, {"artifact_format": "ninfer"}))
    assert [item["provider_item_id"] for item in hits] == ["qwen4-35b-a3b-q3_k"]


def test_catalog_service_exposes_ninfer_provider_and_engine_filter():
    from backend.model_catalog.service import ModelCatalogService

    service = ModelCatalogService()
    result = asyncio.run(service.search(filters={"engine": ENGINE_ID}, page_size=100))
    assert result["total"] >= 67
    assert result["provider_status"]["ninfer_all"]["available"] is True
    assert all(item["artifact_format"] == "ninfer" for item in result["items"])
    assert all(item["compatible_engines"] == [ENGINE_ID] for item in result["items"])
    assert ModelCatalogService._provider_ids({"provider": ENGINE_ID}) == [ENGINE_ID]
    assert ENGINE_ID in ModelCatalogService._provider_ids({})


def test_ninfer_format_maps_to_engine_and_normalizes_as_single_file():
    assert default_engine_for_format("ninfer") == ENGINE_ID
    record = normalize_model_record(
        {
            "id": "ninfer-demo",
            "format": "ninfer",
            "display_name": "Demo",
            "tasks": ["text-generation"],
            "local_path": "/models/demo.ninfer",
            "files": [
                {"filename": "demo.ninfer", "role": "model", "size": 10},
                {"filename": "table.ninfer", "role": "ngram_table", "size": 5},
            ],
            "artifact": {"format": "ninfer", "package_kind": "single_file"},
        }
    )
    assert record["artifact"]["format"] == "ninfer"
    assert record["artifact"]["package_kind"] == "single_file"
    assert record["compatible_engines"] == [ENGINE_ID]
    assert [entry["role"] for entry in record["files"]] == ["model", "ngram_table"]


def test_ninfer_profile_compiles_model_path_companions_and_port(monkeypatch, tmp_path):
    executable = tmp_path / "install" / "bin" / "ninfer-serve"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(
        launch_spec,
        "_active_row",
        lambda engine: {
            "version": "2026-12-19.10",
            "install_dir": str(tmp_path / "install"),
            "server_binary_path": str(executable),
        },
    )
    model = {
        "id": "ninfer-demo",
        "local_path": str(tmp_path / "demo.ninfer"),
        "artifact": {
            "format": "ninfer",
            "path": str(tmp_path / "demo.ninfer"),
            "companions": {
                "config": str(tmp_path / "demo.ini"),
                "ngram_table": str(tmp_path / "table.ninfer"),
                "loop_adapter": str(tmp_path / "adapter.ninfer"),
            },
        },
    }
    spec = profile_launch.compile_profile_launch(model, {}, "model-stable", ENGINE_ID)
    assert spec.executable == str(executable)
    from backend.paths import studio_data_dir

    expected_request_log = os.path.join(
        studio_data_dir(), "logs", f"{ENGINE_ID}-requests", "model-stable.jsonl"
    )
    assert os.path.isdir(os.path.dirname(expected_request_log))
    assert spec.argv == [
        str(tmp_path / "demo.ninfer"),
        "--config",
        str(tmp_path / "demo.ini"),
        "--ngram-table",
        str(tmp_path / "table.ninfer"),
        "--loop-adapter",
        str(tmp_path / "adapter.ninfer"),
        "--port",
        launch_spec.PORT_PLACEHOLDER,
        # The engine announces the Studio proxy model id as its public name, so
        # requests rewritten to that id (the proxy's `use_model_name`) match.
        "--model-id",
        "model-stable",
        # Studio-managed logging / request-metadata arguments follow.
        "--log-level",
        "info",
        "--request-log-jsonl",
        expected_request_log,
        "--request-log-max-mib",
        "64",
        "--request-log-keep",
        "2",
    ]
    # The proxy rewrites the request's `model` to that same stable id.
    assert launch_spec._use_model_name(model, {}, "model-stable", ENGINE_ID) == "model-stable"
    from backend.engines.caches import cache_slug

    assert spec.env.set["XDG_CACHE_HOME"] == str(
        tmp_path / "install" / "caches" / cache_slug("XDG_CACHE_HOME")
    )


def _patch_ninfer_launch(
    monkeypatch, tmp_path, *, param_flags=(), gpu_uuids=("GPU-a", "GPU-b", "GPU-c")
):
    """Point the launch at a fake executable and a scanned parameter index."""
    from backend.proxy import commands as proxy_commands

    executable = tmp_path / "install" / "bin" / "ninfer-serve"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(
        launch_spec,
        "_active_row",
        lambda engine: {
            "version": "2026-12-19.10",
            "install_dir": str(tmp_path / "install"),
            "server_binary_path": str(executable),
        },
    )
    index = {
        flag.lstrip("-").replace("-", "_"): {"flags": [flag], "primary_flag": flag}
        for flag in param_flags
    }
    monkeypatch.setattr(proxy_commands, "_active_engine_param_index", lambda engine: index)
    monkeypatch.setattr(
        "backend.services.model_metadata.get_startup_gpu_list",
        lambda: {
            "vendor": "nvidia",
            "cpu_only_mode": False,
            "gpus": [
                {"index": index, "uuid": uuid, "name": f"GPU {index}"}
                for index, uuid in enumerate(gpu_uuids)
            ],
        },
    )
    return executable


def test_ninfer_gpu_selection_owns_devices_and_replaces_saved_settings(monkeypatch, tmp_path):
    """Selecting GPUs maps to --devices 0..N-1, overriding saved device settings."""
    from backend.paths import studio_data_dir

    _patch_ninfer_launch(
        monkeypatch,
        tmp_path,
        param_flags=(
            "--device",
            "--devices",
            "--log-level",
            "--log-colours",
            "--request-log-jsonl",
            "--request-log-max-mib",
            "--request-log-keep",
            "--max-context",
        ),
    )
    model = {"id": "ninfer-demo", "local_path": str(tmp_path / "demo.ninfer")}
    saved = {
        "gpu_mode": "selected",
        "gpu_devices": ["GPU-a", "GPU-b", "GPU-c"],
        "device": "2",  # mutually exclusive with --devices
        "devices": "0,1",  # stale list from the previous selection
        "log_level": "off",
        "log_colours": "on",
        "request_log_jsonl": "/tmp/user-requests.jsonl",
        "request_log_max_mib": "1",
        "request_log_keep": "9",
        "max_context": "4096",
    }

    spec = profile_launch.compile_profile_launch(model, saved, "model-stable", ENGINE_ID)
    argv = spec.argv

    # Selection wins: the visible indices are emitted, the saved list is gone.
    assert argv[argv.index("--devices") + 1] == "0,1,2"
    assert "--device" not in argv
    # Studio-managed logging and request metadata replace the saved values...
    assert argv[argv.index("--log-level") + 1] == "info"
    assert argv.count("--log-level") == 1
    assert argv[argv.index("--request-log-jsonl") + 1] == os.path.join(
        studio_data_dir(), "logs", f"{ENGINE_ID}-requests", "model-stable.jsonl"
    )
    assert argv[argv.index("--request-log-max-mib") + 1] == "64"
    assert argv[argv.index("--request-log-keep") + 1] == "2"
    assert "/tmp/user-requests.jsonl" not in argv
    # ...while ordinary user parameters are untouched.
    assert argv[argv.index("--log-colours") + 1] == "on"
    assert argv[argv.index("--max-context") + 1] == "4096"

    # One selected GPU still produces a complete device list (--devices 0), and
    # a saved --device value is dropped because the two flags are exclusive.
    single = {**saved, "gpu_devices": ["GPU-a"], "devices": "0,1,2", "device": "3"}
    single_argv = profile_launch.compile_profile_launch(
        model, single, "model-stable", ENGINE_ID
    ).argv
    assert single_argv[single_argv.index("--devices") + 1] == "0"
    assert "--device" not in single_argv


def test_ninfer_inherited_gpu_visibility_keeps_manual_devices(monkeypatch, tmp_path):
    """Without an explicit GPU selection, saved device settings remain the user's."""
    _patch_ninfer_launch(
        monkeypatch, tmp_path, param_flags=("--devices", "--log-level", "--max-context")
    )
    model = {"id": "ninfer-demo", "local_path": str(tmp_path / "demo.ninfer")}
    spec = profile_launch.compile_profile_launch(
        model,
        {"gpu_mode": "inherit", "devices": "0,2", "log_level": "debug", "max_context": "4096"},
        "model-stable",
        ENGINE_ID,
    )
    argv = spec.argv
    assert argv[argv.index("--devices") + 1] == "0,2"
    # Logging stays Studio-managed regardless of GPU selection.
    assert argv[argv.index("--log-level") + 1] == "info"
    assert "debug" not in argv


def test_ninfer_studio_managed_flags_reject_custom_argument_overrides(monkeypatch, tmp_path):
    _patch_ninfer_launch(monkeypatch, tmp_path)
    model = {"id": "ninfer-demo", "local_path": str(tmp_path / "demo.ninfer")}
    with pytest.raises(launch_spec.LaunchCompileError) as excinfo:
        profile_launch.compile_profile_launch(
            model, {"custom_args": "--log-level debug"}, "model-stable", ENGINE_ID
        )
    assert excinfo.value.field == "--log-level"
    with pytest.raises(launch_spec.LaunchCompileError) as excinfo:
        profile_launch.compile_profile_launch(
            model,
            {
                "gpu_mode": "selected",
                "gpu_devices": ["GPU-a"],
                "custom_args": "--device 0",
            },
            "model-stable",
            ENGINE_ID,
        )
    assert excinfo.value.field == "--device"


NINFER_HELP_SAMPLE = """
usage: ninfer-serve <model.ninfer> [options]

Serves the OpenAI Responses/Chat Completions and Anthropic Messages APIs.

MODEL & CONTEXT
  --max-context N               logical context ceiling of each request (default
                                8192)
  --model-id ID                 public model name instead of the artifact's
                                metadata.name
  --devices A,B,...             one pipeline stage per listed device, 2..8;

NETWORK & LIMITS
  --host H                      listen address (default 127.0.0.1)
  --port N                      listen port (default 8080)
  --config FILE                 read options from an INI or flat JSON launch file

NGRAM TABLES
  --ngram-table PATH            Qwen3.8-Flash-Next's n-gram table or DeepSeek-V4.1's
  --loop-adapter PATH           A loop adapter overlay (docs/looped-qwen.md),
                                an artifact that runs with its base model
  --response-store-max-records N
                                retained Responses objects (default 1024)
"""


def test_ninfer_help_parser_keeps_sections_and_companion_options():
    sections = parse_ninfer_serve_help_to_sections(NINFER_HELP_SAMPLE, ENGINE_ID)
    by_id = {section["id"]: section for section in sections}
    assert set(by_id) == {"model_context", "network_limits", "ngram_tables"}
    model_keys = {param["key"]: param for param in by_id["model_context"]["params"]}
    assert model_keys["max_context"]["primary_flag"] == "--max-context"
    assert model_keys["max_context"]["default"] == 8192
    assert model_keys["model_id"]["reserved"] is True
    network_keys = {param["key"]: param for param in by_id["network_limits"]["params"]}
    assert network_keys["port"]["reserved"] is True
    assert network_keys["port"]["primary_flag"] == "--port"
    assert network_keys["config"]["primary_flag"] == "--config"
    ngram_keys = {param["key"]: param for param in by_id["ngram_tables"]["params"]}
    assert ngram_keys["ngram_table"]["primary_flag"] == "--ngram-table"
    assert ngram_keys["loop_adapter"]["primary_flag"] == "--loop-adapter"
    assert ngram_keys["response_store_max_records"]["default"] == 1024


NINFER_OWNED_HELP_SAMPLE = """
usage: ninfer-serve <model.ninfer> [options]

MODEL & CONTEXT
  --model-id ID                 public model name
  --device N                    CUDA device index
  --devices A,B,...             pipeline stages
  --config FILE                 read options
  --ngram-table PATH            table
  --loop-adapter PATH           adapter
  --draft-model PATH            draft
  --max-context N               ceiling

NETWORK & LIMITS
  --host H                      listen address
  --port N                      listen port

LOGGING
  --log-level L                 verbosity
  --log-colours on|off          colours
  --request-log-jsonl FILE      request metadata
  --request-log-max-mib N       rotation
  --request-log-keep N          kept
"""


def test_ninfer_help_parser_reserves_only_studio_owned_options():
    from backend.engines.scan.ninfer_help import STUDIO_OWNED_KEYS

    sections = parse_ninfer_serve_help_to_sections(NINFER_OWNED_HELP_SAMPLE, ENGINE_ID)
    params = {param["key"]: param for section in sections for param in section["params"]}
    reserved = {key for key, param in params.items() if param["reserved"]}
    assert reserved == set(STUDIO_OWNED_KEYS) | {"port"}
    # GPU device selection is still editable when GPUs are only inherited; the
    # launch profile drops a saved value while an explicit selection applies.
    assert params["device"]["reserved"] is False
    assert params["devices"]["reserved"] is False
    assert params["max_context"]["reserved"] is False
    assert params["log_colours"]["reserved"] is False


def _fake_release(tag="2026-12-19.10"):
    base = "https://github.com/iamwavecut/ninfer-all/releases/download"
    name = "ninfer-linux-x64-cuda12.9-13.4-30d5c900cb36"
    checksums = {
        1: "1" * 64,
        2: "2" * 64,
    }
    assets = []
    for index in (1, 2):
        assets.append(
            {
                "name": f"{name}.tar.zst.{index:03d}",
                "browser_download_url": f"{base}/{tag}/{name}.tar.zst.{index:03d}",
                "size": 10 * index,
            }
        )
    assets.append(
        {
            "name": f"SHA256SUMS-{name}.txt",
            "browser_download_url": f"{base}/{tag}/SHA256SUMS-{name}.txt",
            "size": 200,
        }
    )
    checksum_text = "".join(
        f"{digest}  {name}.tar.zst.{index:03d}\n" for index, digest in checksums.items()
    )
    return (
        {
            "tag_name": tag,
            "html_url": f"https://github.com/iamwavecut/ninfer-all/releases/tag/{tag}",
            "assets": assets,
        },
        checksum_text,
    )


def test_release_archive_plan_verifies_split_parts_and_checksums(tmp_path):
    release, checksum_text = _fake_release()
    policy = dict(_definition().release_assets)
    plan = build_release_archive_plan(release, policy, str(tmp_path), checksum_text)
    assert plan["tag"] == "2026-12-19.10"
    assert plan["archive_name"].endswith(".tar.zst")
    assert plan["archive_path"] == str(tmp_path / plan["archive_name"])
    assert [part["name"] for part in plan["parts"]] == [
        "ninfer-linux-x64-cuda12.9-13.4-30d5c900cb36.tar.zst.001",
        "ninfer-linux-x64-cuda12.9-13.4-30d5c900cb36.tar.zst.002",
    ]
    assert [part["sha256"] for part in plan["parts"]] == ["1" * 64, "2" * 64]
    assert plan["parts"][1]["path"].endswith(
        ".downloads/ninfer-linux-x64-cuda12.9-13.4-30d5c900cb36.tar.zst.002"
    )
    with pytest.raises(RuntimeError, match="Checksum manifest"):
        build_release_archive_plan(release, policy, str(tmp_path), "bad manifest")


def test_release_archive_resolver_uses_policy_and_tag(monkeypatch, tmp_path):
    release, checksum_text = _fake_release()

    async def fake_release(repository, tag=None):
        assert repository == "iamwavecut/ninfer-all"
        assert tag == "2026-12-19.10"
        return release

    async def fake_text(url):
        assert url.endswith("SHA256SUMS-ninfer-linux-x64-cuda12.9-13.4-30d5c900cb36.txt")
        return checksum_text

    monkeypatch.setattr("backend.engines.python.release_archive.fetch_github_release", fake_release)
    monkeypatch.setattr("backend.engines.python.release_archive._fetch_text", fake_text)
    installer = ReleaseArchiveInstaller(_definition(), install_root=str(tmp_path / "root"))
    outputs = asyncio.run(
        installer._resolve_release_assets(
            SimpleNamespace(with_={}),
            {},
            {
                "input.install_dir": str(tmp_path / "install"),
                "input.requested_version": "2026-12-19.10",
            },
        )
    )
    assert outputs["release_tag"] == "2026-12-19.10"
    assert outputs["archive_path"].endswith(".tar.zst")
    assert len(outputs["release_plan"]["parts"]) == 2


async def test_release_recipe_installs_and_publishes_the_server_binary(monkeypatch, tmp_path):
    """End-to-end release recipe: locate_binary's output reaches publish.install.

    Regression for a live install failure ("step did not produce declared
    outputs ['server']"): the recipe declared ``produces: [server]`` on its
    ``artifact.locate`` step and publish.install reads
    ``server_binary_path_from: server``, but the shared primitive emits the key
    named by ``with.label`` (default ``binary``). Without ``label: server`` the
    install failed after the archive had been downloaded and extracted.
    """
    from backend.data_store import DataStore
    from backend.engines.python import native as native_mod

    store = DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(native_mod, "get_store", lambda: store)
    activations: list = []

    async def fake_activate(engine_id, version_name, *, covered_by=None, row=None):
        activations.append(
            {"engine_id": engine_id, "version": version_name, "row": dict(row or {})}
        )

    monkeypatch.setattr(native_mod, "activate_engine_version", fake_activate)

    tag = "2026-12-19.10"
    stem = "ninfer-linux-x64-cuda12.9-13.4-30d5c900cb36"
    part_name = f"{stem}.tar.zst.001"
    archive_bytes = b"fake zstd ignores this payload and cats TAR_SOURCE"
    digest = hashlib.sha256(archive_bytes).hexdigest()
    release = {
        "tag_name": tag,
        "html_url": f"https://github.com/iamwavecut/ninfer-all/releases/tag/{tag}",
        "assets": [
            {
                "name": part_name,
                "browser_download_url": f"https://example.invalid/{part_name}",
                "size": len(archive_bytes),
            },
            {
                "name": f"SHA256SUMS-{stem}.txt",
                "browser_download_url": f"https://example.invalid/SHA256SUMS-{stem}.txt",
                "size": 100,
            },
        ],
    }
    checksum_text = f"{digest}  {part_name}\n"

    async def fake_release(repository, tag=None):
        assert repository == "iamwavecut/ninfer-all"
        return release

    async def fake_text(url):
        assert url.endswith(f"SHA256SUMS-{stem}.txt")
        return checksum_text

    monkeypatch.setattr("backend.engines.python.release_archive.fetch_github_release", fake_release)
    monkeypatch.setattr("backend.engines.python.release_archive._fetch_text", fake_text)

    # A real tarball, decompressed by a fake zstd that just cats TAR_SOURCE.
    tar_payload = tmp_path / "payload.tar"
    staged = tmp_path / "staging" / "ninfer-all" / "bin" / "ninfer-serve"
    staged.parent.mkdir(parents=True)
    staged.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    with tarfile.open(tar_payload, "w") as archive:
        archive.add(staged.parent.parent, arcname="ninfer-all")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_zstd = fake_bin / "zstd"
    fake_zstd.write_text('#!/bin/sh\nexec cat "$TAR_SOURCE"\n', encoding="utf-8")
    fake_zstd.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("TAR_SOURCE", str(tar_payload))

    installer = ReleaseArchiveInstaller(
        _definition(),
        install_root=str(tmp_path / "ninfer-all"),
        log_path=str(tmp_path / "ninfer-all.log"),
    )

    async def fake_download(url, dest):
        assert url.endswith(part_name)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(archive_bytes)

    installer._download_file = fake_download

    await installer.install_release(version=tag)

    rows = store.get_engine_versions(ENGINE_ID)
    assert len(rows) == 1
    row = rows[0]
    assert row["version"] == tag
    assert row["install_type"] == "release"
    assert row["install_dir"] == str(tmp_path / "ninfer-all" / tag)
    server_path = Path(row["server_binary_path"])
    assert server_path.name == "ninfer-serve"
    assert server_path.is_file()
    assert server_path == Path(row["install_dir"]) / "ninfer-all" / "bin" / "ninfer-serve"
    assert os.access(server_path, os.X_OK)
    assert len(activations) == 1
    assert activations[0]["engine_id"] == ENGINE_ID
    assert activations[0]["row"]["server_binary_path"] == str(server_path)


def test_archive_download_parts_joins_and_verifies(tmp_path):
    from backend.engines.definitions.plan import PlannedStep
    from backend.engines.definitions.primitives import run_shared_primitive
    from backend.engines.definitions.executor import PrimitiveExecutionError

    payloads = {"https://example.test/a": b"hello ", "https://example.test/b": b"world"}
    archive_path = tmp_path / "archive.tar.zst"
    parts = []
    for index, (url, data) in enumerate(payloads.items(), 1):
        parts.append(
            {
                "name": f"archive.tar.zst.{index:03d}",
                "url": url,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
                "path": str(tmp_path / ".downloads" / f"archive.tar.zst.{index:03d}"),
            }
        )

    class FakeInstaller:
        async def _download_file(self, url, dest):
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(payloads[url])

        async def _update_progress_task(self, progress, message):
            return None

    step = PlannedStep(
        id="download",
        primitive="archive.download_parts",
        run=(),
        with_={"plan_from": "release_plan"},
        when=None,
        requires=("release_plan",),
        produces=(),
        timeout_s=None,
        accepted_exit_codes=(),
    )
    plan = {"archive_path": str(archive_path), "parts": parts}
    asyncio.run(
        run_shared_primitive(
            FakeInstaller(), "archive.download_parts", step, {"release_plan": plan}, {}
        )
    )
    assert archive_path.read_bytes() == b"hello world"
    assert not Path(parts[0]["path"]).exists()

    bad_parts = [dict(parts[0], sha256="0" * 64)]
    with pytest.raises(PrimitiveExecutionError, match="Checksum mismatch"):
        asyncio.run(
            run_shared_primitive(
                FakeInstaller(),
                "archive.download_parts",
                step,
                {"release_plan": {"archive_path": str(tmp_path / "bad.bin"), "parts": bad_parts}},
                {},
            )
        )


def test_zstd_archive_extraction_streams_through_shared_primitive(monkeypatch, tmp_path):
    from backend.engines.definitions.plan import PlannedStep
    from backend.engines.definitions.primitives import run_shared_primitive

    payload = tmp_path / "payload.tar"
    source_file = tmp_path / "ninfer-serve"
    source_file.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    with tarfile.open(payload, "w") as archive:
        archive.add(source_file, arcname="release/bin/ninfer-serve")
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_zstd = fake_bin / "zstd"
    fake_zstd.write_text('#!/bin/sh\nexec cat "$TAR_SOURCE"\n', encoding="utf-8")
    fake_zstd.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("TAR_SOURCE", str(payload))
    archive_path = tmp_path / "release.tar.zst"
    archive_path.write_bytes(b"decompressed by the fake zstd")
    destination = tmp_path / "out"

    class FakeInstaller:
        async def _update_progress_task(self, progress, message):
            return None

    step = PlannedStep(
        id="extract",
        primitive="archive.extract_tar",
        run=(),
        with_={"archive_from": "archive_path", "dest_from": "destination"},
        when=None,
        requires=("archive_path", "destination"),
        produces=(),
        timeout_s=None,
        accepted_exit_codes=(),
    )
    asyncio.run(
        run_shared_primitive(
            FakeInstaller(),
            "archive.extract_tar",
            step,
            {"archive_path": str(archive_path), "destination": str(destination)},
            {},
        )
    )
    extracted = destination / "release" / "bin" / "ninfer-serve"
    assert extracted.read_text(encoding="utf-8") == "#!/bin/sh\nexit 0\n"


def _tiny_manifest(tmp_path):
    payloads = {
        "demo.ninfer": b"model-bytes",
        "table.ninfer": b"table-bytes",
        "demo.ini": b"max-context = 4096\n",
    }
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "demo.ini").write_bytes(payloads["demo.ini"])
    rows = []
    for key, kind, filename, needs, config, title in [
        ("demo", "model", "demo.ninfer", "demo-table", "demo.ini", "Demo NInfer"),
        ("demo-table", "table", "table.ninfer", "-", "-", "Demo table"),
    ]:
        data = payloads[filename]
        repo = "org/demo-ninfer"
        rows.append(
            "|".join(
                [
                    key,
                    kind,
                    repo,
                    "main",
                    filename,
                    str(len(data)),
                    hashlib.sha256(data).hexdigest(),
                    needs,
                    config,
                    title,
                ]
            )
        )
    manifest = tmp_path / "model-catalog.txt"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return ManifestCatalogConfig(
        engine_id=ENGINE_ID,
        provider_id="fixture_catalog",
        format="ninfer",
        manifest_path=str(manifest),
        configs_dir=str(configs),
        label="Fixture catalog",
    )


def test_manifest_install_downloads_verifies_and_records_companions(monkeypatch, tmp_path):
    from backend.model_catalog import manifest_install
    from backend.data_store import get_store

    config = _tiny_manifest(tmp_path)
    monkeypatch.setattr(manifest_install, "find_manifest_provider", lambda pid: config)
    payloads = {
        "demo.ninfer": b"model-bytes",
        "table.ninfer": b"table-bytes",
    }

    async def fake_download(url, dest, *, task_id, expected_size, expected_sha256, on_bytes=None):
        filename = url.rsplit("/", 1)[-1]
        data = payloads[filename]
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(data)
        if on_bytes:
            on_bytes(len(data))

    monkeypatch.setattr(manifest_install, "_download_to_file", fake_download)
    record = asyncio.run(
        manifest_install.install_manifest_variant(
            "ninfer-test-task", "fixture_catalog", "demo", "demo"
        )
    )
    assert record["format"] == "ninfer"
    assert record["compatible_engines"] == [ENGINE_ID]
    assert record["config"]["engine"] == ENGINE_ID
    assert record["artifact"]["catalog_provider"] == "fixture_catalog"
    assert record["artifact"]["catalog_key"] == "demo"
    assert record["local_path"] == record["artifact"]["path"]
    companions = record["artifact"]["companions"]
    assert set(companions) == {"config", "ngram_table"}
    assert Path(record["artifact"]["path"]).read_bytes() == b"model-bytes"
    assert Path(companions["ngram_table"]).read_bytes() == b"table-bytes"
    assert "max-context = 4096" in Path(companions["config"]).read_text(encoding="utf-8")
    assert get_store().get_model(record["id"]) is not None
    # Shared blobs are content-addressed under the provider's managed root.
    assert str(Path(record["artifact"]["path"])).startswith(
        manifest_install.manifest_storage_root("fixture_catalog")
    )

    executable = tmp_path / "install" / "bin" / "ninfer-serve"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(
        launch_spec,
        "_active_row",
        lambda engine: {
            "version": "2026-12-19.10",
            "install_dir": str(tmp_path / "install"),
            "server_binary_path": str(executable),
        },
    )
    compiled = launch_spec.compile_model_runtime(record)
    assert compiled.launch.engine_id == ENGINE_ID
    assert compiled.launch.argv[0] == record["local_path"]
    assert "--ngram-table" in compiled.launch.argv
    assert companions["ngram_table"] in compiled.launch.argv

    # Deletion removes unreferenced managed files but keeps shared blobs
    # while another model still references them.
    assert manifest_install.cleanup_manifest_model(get_store(), record) is True
    assert not Path(record["artifact"]["path"]).exists()
