"""1CatRT (Rust SM70 successor to 1Cat-vLLM): definition, release, launch, scan.

Upstream renamed 1Cat-vLLM -> 1CatRT and rewrote ``main`` as a pure-Rust engine.
v2.0.0 ships prebuilt ``onecat`` archives instead of Python wheels; the legacy
Python line stays on branch ``release/v1.6``. These pins cover the new engine
end to end at the definition/host/profile layers, and the legacy engine's
filtered release lookup.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.engines.adapters import get_native_installer
from backend.engines.capabilities import capabilities_for
from backend.engines.definitions import load_default_engine_definitions, materialize_plan
from backend.engines.python.release_archive import (
    ReleaseArchiveInstaller,
    build_release_archive_plan,
)
from backend.engines.scan import scanner as scanner_mod
from backend.engines.scan.onecat_help import (
    STUDIO_OWNED_KEYS,
    parse_onecat_serve_help_to_sections,
)
from backend.proxy import launch_spec, profile_launch

ENGINE_ID = "1catrt"
LEGACY_ENGINE_ID = "1cat_vllm"
HELP_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "param_scans" / "onecatrt_serve_help.txt"
)


def _definition():
    definition = load_default_engine_definitions().get(ENGINE_ID)
    assert definition is not None
    return definition


def test_onecatrt_definition_is_yaml_owned():
    definition = _definition()
    assert definition.id == ENGINE_ID
    assert definition.label == "1CatRT"
    assert definition.repository_source == "1CatRT"
    assert definition.native_host == "release_archive"
    assert definition.install_kind == "prebuilt"
    assert definition.runtime_kind == "onecat_rt"
    assert definition.scanner_kind == "onecat_help"
    assert set(definition.artifact_formats) == {"safetensors", "gguf"}
    assert set(definition.package_kinds) == {
        "hf_snapshot",
        "single_file",
        "sharded_bundle",
        "media_bundle",
    }
    assert definition.active_path_fields == ("server_binary_path",)
    assert definition.ui_kind == "rust_native"
    assert dict(definition.discovery)["cuda_env"] == "12.8"
    profile = definition.profile("")
    assert profile["executable"] == {"kind": "native_artifact", "name": "server_binary_path"}
    assert profile["argv_prefix"] == ["serve"]
    assert profile["model_binding"] == {
        "mode": "flag",
        "flag": "--model",
        "source": "hf_local_path",
    }
    assert profile["port_binding"] == {"flag": "--port"}
    assert profile["alias_binding"] == {"flag": "--served-name"}
    assert [
        (entry["flag"], entry.get("value") or entry.get("value_from"))
        for entry in profile["managed_args"]
    ] == [("--host", "127.0.0.1"), ("--devices", "selected_cuda_devices")]
    assert profile["env"]["caches"] == [
        "XDG_CACHE_HOME",
        "CUDA_CACHE_PATH",
        "ONECAT_CACHE_DIR",
    ]
    release = dict(definition.release_assets)
    assert release["repository"] == "1CatAI/1CatRT"
    assert release["archive_format"] == "tar.gz"
    assert release["asset_pattern"] == "1catrt-*-linux-x86_64-sm70.tar.gz"
    assert release["checksum_pattern"] == "{stem}.tar.gz.sha256"
    assert dict(definition.launch_policy)["gpu_archs"] == ("sm70",)
    assert dict(definition.launch_policy)["runtime_context_key"] == "max_context"
    assert dict(definition.lifecycle)["update_source"] == {
        "kind": "github_releases",
        "repo": "1CatAI/1CatRT",
        "timeout": 30,
    }
    assert {name for name, _steps in definition.recipes} == {
        "release",
        "source",
        "sync",
        "remove",
        "remove_version",
    }
    lifecycle = dict(definition.lifecycle)
    assert lifecycle["build_env"] == "cuda"
    assert lifecycle["build_rust"] is True
    assert lifecycle["build_env_vars"] == {
        "CARGO_BUILD_JOBS": "8",
        "MAX_JOBS": "8",
        "ONECAT_RELEASE_BUILD": "1",
    }
    assert profile["env"]["cuda"] == "12.8"


def test_onecatrt_uses_the_declared_release_archive_host():
    installer = get_native_installer(ENGINE_ID)
    assert isinstance(installer, ReleaseArchiveInstaller)
    assert installer.engine_id == ENGINE_ID


def test_onecatrt_sync_uses_the_sync_executor_checkout_primitive():
    sync = materialize_plan(_definition(), "sync")
    checkout = sync.by_id("sync_checkout")
    assert checkout.primitive == "vcs.sync"


def test_onecatrt_source_and_sync_share_the_progress_bands():
    for recipe in ("source", "sync"):
        steps = {step.id: step for step in materialize_plan(_definition(), recipe).steps}
        assert steps["configure_sm70"].with_["progress"] == 20
        assert steps["build_sm70"].with_["stage"] == "native_cmake_build"
        assert steps["build_onecat"].with_["stage"] == "native_rust_build"
        assert steps["install_cuda_library"].with_["stage"] == "native_install_artifact"
        cache = steps["layer_ccache"]
        assert cache.primitive == "env.compose_ccache"
        assert cache.with_["build_inside_checkout"] is True


def test_legacy_definition_tracks_the_archived_python_line():
    legacy = load_default_engine_definitions().get(LEGACY_ENGINE_ID)
    assert legacy is not None
    lifecycle = dict(legacy.lifecycle)
    assert lifecycle["update_source"] == {
        "kind": "github_releases",
        "repo": "1CatAI/1CatRT",
        "tag_prefix": "v1.",
    }
    assert lifecycle["default_repo_url"] == "https://github.com/1CatAI/1CatRT.git"
    assert lifecycle["default_branch"] == "release/v1.6"
    assert dict(legacy.settings_defaults) == {
        "source_repo": "https://github.com/1CatAI/1CatRT.git",
        "source_branch": "release/v1.6",
        "release_version": "",
    }
    assert dict(legacy.upstream) == {"repository_url": "https://github.com/1CatAI/1CatRT.git"}
    step = materialize_plan(legacy, "release").by_id("resolve_release")
    options = dict(step.with_)
    assert options["repository"] == "1CatAI/1CatRT"
    assert options["tag_prefix"] == "v1."


def _legacy_release_payload():
    return [
        {"tag_name": "v2.0.0", "draft": False, "prerelease": False},
        {"tag_name": "v1.6.1", "draft": False, "prerelease": False},
        {"tag_name": "v1.6.0", "draft": False, "prerelease": False},
    ]


def test_tag_prefixed_release_lookup_skips_the_rust_generation(monkeypatch):
    from backend.engines.python import release_assets

    captured: dict = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return _legacy_release_payload()

    class _Client:
        def __init__(self, *args, **kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            captured["url"] = url
            captured["params"] = kwargs.get("params")
            return _Response()

    monkeypatch.setattr(release_assets.httpx, "AsyncClient", _Client)
    release = asyncio.run(
        release_assets.fetch_github_release("1CatAI/1CatRT", None, tag_prefix="v1.")
    )
    assert release["tag_name"] == "v1.6.1"
    assert captured["url"].endswith("/repos/1CatAI/1CatRT/releases")
    assert captured["params"] == {"per_page": 100}


def test_tag_prefixed_release_lookup_rejects_no_match(monkeypatch):
    from backend.engines.python import release_assets

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return [{"tag_name": "v2.0.0", "draft": False, "prerelease": False}]

    class _Client:
        def __init__(self, *args, **kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            return _Response()

    monkeypatch.setattr(release_assets.httpx, "AsyncClient", _Client)
    with pytest.raises(RuntimeError, match="tag prefix"):
        asyncio.run(release_assets.fetch_github_release("1CatAI/1CatRT", None, tag_prefix="v9."))


def _release_payload(tag: str = "v2.0.0", archive_name: str | None = None) -> dict:
    version = tag.lstrip("v")
    base = f"https://github.com/1CatAI/1CatRT/releases/download/{tag}"
    archive_name = archive_name or f"1catrt-{version}-linux-x86_64-sm70.tar.gz"
    names = [
        archive_name,
        f"{archive_name}.sha256",
        f"1catrt-{version}-linux-x86_64-sm70-thin.tar.gz",
        f"1catrt-{version}-linux-x86_64-sm70-thin.tar.gz.sha256",
        f"1catrt_{version}_amd64.deb",
        "SHA256SUMS",
    ]
    return {
        "tag_name": tag,
        "html_url": f"https://github.com/1CatAI/1CatRT/releases/tag/{tag}",
        "assets": [
            {
                "name": name,
                "browser_download_url": f"{base}/{name}",
                "size": 100 + index,
            }
            for index, name in enumerate(names)
        ],
    }


def test_release_archive_plan_selects_the_cuda_bundle_not_thin(tmp_path):
    release = _release_payload()
    policy = dict(_definition().release_assets)
    archive_name = "1catrt-2.0.0-linux-x86_64-sm70.tar.gz"
    digest = "a" * 64
    plan = build_release_archive_plan(release, policy, str(tmp_path), f"{digest}  {archive_name}\n")
    assert plan["tag"] == "v2.0.0"
    assert plan["asset_name"] == archive_name
    assert plan["archive_name"] == archive_name
    assert plan["checksum_name"] == f"{archive_name}.sha256"
    assert [part["name"] for part in plan["parts"]] == [archive_name]
    assert plan["parts"][0]["sha256"] == digest
    assert plan["parts"][0]["url"].endswith(f"/{archive_name}")
    with pytest.raises(RuntimeError, match="Checksum manifest"):
        build_release_archive_plan(release, policy, str(tmp_path), "bad manifest")


async def test_release_recipe_installs_and_publishes_the_onecat_binary(monkeypatch, tmp_path):
    """End-to-end release recipe over a real tar.gz: locate_binary -> publish.install."""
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

    tag = "v2.0.0"
    archive_name = "1catrt-2.0.0-linux-x86_64-sm70.tar.gz"
    staged = tmp_path / "staging" / "1catrt-2.0.0-linux-x86_64-sm70"
    binary = staged / "bin" / "onecat"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)
    library = staged / "lib" / "lib1cat_sm70.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"fake-sm70-library")
    archive_path = tmp_path / archive_name
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(staged, arcname=staged.name)
    archive_bytes = archive_path.read_bytes()
    digest = hashlib.sha256(archive_bytes).hexdigest()
    release = _release_payload(tag, archive_name)
    for asset in release["assets"]:
        if asset["name"] == archive_name:
            asset["size"] = len(archive_bytes)

    async def fake_release(repository, tag=None, **kwargs):
        assert repository == "1CatAI/1CatRT"
        return release

    async def fake_text(url):
        assert url.endswith(f"{archive_name}.sha256")
        return f"{digest}  {archive_name}\n"

    monkeypatch.setattr("backend.engines.python.release_archive.fetch_github_release", fake_release)
    monkeypatch.setattr("backend.engines.python.release_archive._fetch_text", fake_text)

    installer = ReleaseArchiveInstaller(
        _definition(),
        install_root=str(tmp_path / "1catrt"),
        log_path=str(tmp_path / "1catrt.log"),
    )

    async def fake_download(url, dest):
        assert url.endswith(archive_name)
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(archive_bytes)

    installer._download_file = fake_download

    await installer.install_release(version=tag)

    rows = store.get_engine_versions(ENGINE_ID)
    assert len(rows) == 1
    row = rows[0]
    assert row["version"] == tag
    assert row["install_type"] == "release"
    assert row["install_dir"] == str(tmp_path / "1catrt" / tag)
    server_path = Path(row["server_binary_path"])
    assert server_path.name == "onecat"
    assert server_path.is_file()
    assert server_path == Path(row["install_dir"]) / staged.name / "bin" / "onecat"
    assert os.access(server_path, os.X_OK)
    # The archive layout is kept intact so the binary's $ORIGIN/../lib RPATH
    # finds lib1cat_sm70.so (and the bundled CUDA libraries).
    assert (server_path.parent.parent / "lib" / "lib1cat_sm70.so").is_file()
    assert len(activations) == 1
    assert activations[0]["engine_id"] == ENGINE_ID
    assert activations[0]["row"]["server_binary_path"] == str(server_path)


def _patch_launch(monkeypatch, tmp_path, param_flags=()):
    from backend.proxy import commands as proxy_commands

    executable = tmp_path / "install" / "1catrt-2.0.0-linux-x86_64-sm70" / "bin" / "onecat"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(
        launch_spec,
        "_active_row",
        lambda engine: {
            "version": "v2.0.0",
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
                for index, uuid in enumerate(("GPU-a", "GPU-b", "GPU-c"))
            ],
        },
    )
    return executable


def test_onecatrt_profile_compiles_model_path_alias_and_managed_host(monkeypatch, tmp_path):
    executable = _patch_launch(monkeypatch, tmp_path)
    local_path = str(tmp_path / "models" / "demo")
    model = {
        "id": "onecat-demo",
        "huggingface_id": "org/demo",
        "local_path": local_path,
    }
    spec = profile_launch.compile_profile_launch(model, {}, "model-stable", ENGINE_ID)
    assert spec.executable == str(executable)
    assert spec.argv == [
        "serve",
        "--model",
        local_path,
        "--port",
        launch_spec.PORT_PLACEHOLDER,
        "--served-name",
        "model-stable",
        "--host",
        "127.0.0.1",
    ]
    # local_path binding means the proxy rewrites requests to its stable id,
    # which is exactly what --served-name announces.
    assert launch_spec._use_model_name(model, {}, "model-stable", ENGINE_ID) == "model-stable"
    install = tmp_path / "install"
    from backend.engines.caches import cache_slug

    for name in ("XDG_CACHE_HOME", "CUDA_CACHE_PATH", "ONECAT_CACHE_DIR"):
        assert spec.env.set[name] == str(install / "caches" / cache_slug(name))
        assert os.path.isdir(install / "caches" / cache_slug(name))


def test_onecatrt_requires_a_local_model_path(monkeypatch, tmp_path):
    _patch_launch(monkeypatch, tmp_path)
    with pytest.raises(launch_spec.LaunchCompileError) as excinfo:
        profile_launch.compile_profile_launch(
            {"huggingface_id": "org/demo"}, {}, "model-stable", ENGINE_ID
        )
    assert excinfo.value.field == "model"


def test_onecatrt_profile_resolves_cached_hf_safetensors_and_gguf(monkeypatch, tmp_path):
    _patch_launch(monkeypatch, tmp_path)
    import backend.models.hub as hub

    snapshot = tmp_path / "hub" / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    safetensors = snapshot / "model.safetensors"
    safetensors.write_bytes(b"st")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"gguf")

    def cached_path(hf_id, filename):
        if filename == "model.safetensors":
            return str(safetensors)
        if filename == "model.gguf":
            return str(gguf)
        return None

    monkeypatch.setattr(hub, "resolve_cached_model_path", cached_path)

    st_model = {
        "id": "onecat-hf-st",
        "huggingface_id": "org/model",
        "files": [{"filename": "model.safetensors", "role": "weight"}],
    }
    argv = profile_launch.compile_profile_launch(st_model, {}, "model-stable", ENGINE_ID).argv
    assert argv[argv.index("--model") + 1] == str(snapshot)

    gguf_model = {
        "id": "onecat-hf-gguf",
        "huggingface_id": "org/model",
        "files": [{"filename": "model.gguf", "role": "weight"}],
    }
    argv = profile_launch.compile_profile_launch(gguf_model, {}, "model-stable", ENGINE_ID).argv
    assert argv[argv.index("--model") + 1] == str(gguf)


def test_onecatrt_gpu_selection_owns_devices_and_replaces_saved_settings(monkeypatch, tmp_path):
    executable = _patch_launch(
        monkeypatch, tmp_path, param_flags=("--devices", "--max-context", "--tp")
    )
    assert executable.name == "onecat"
    model = {"id": "onecat-demo", "local_path": str(tmp_path / "demo")}
    saved = {
        "gpu_mode": "selected",
        "gpu_devices": ["GPU-a", "GPU-b", "GPU-c"],
        "devices": "0,1",
        "max_context": "4096",
    }
    argv = profile_launch.compile_profile_launch(model, saved, "model-stable", ENGINE_ID).argv
    assert argv[argv.index("--devices") + 1] == "0,1,2"
    assert argv.count("--devices") == 1
    assert argv[argv.index("--max-context") + 1] == "4096"

    single = {**saved, "gpu_devices": ["GPU-a"], "devices": "0,1,2"}
    single_argv = profile_launch.compile_profile_launch(
        model, single, "model-stable", ENGINE_ID
    ).argv
    assert single_argv[single_argv.index("--devices") + 1] == "0"


def test_onecatrt_inherited_gpu_visibility_keeps_manual_devices(monkeypatch, tmp_path):
    _patch_launch(monkeypatch, tmp_path, param_flags=("--devices", "--max-context"))
    model = {"id": "onecat-demo", "local_path": str(tmp_path / "demo")}
    argv = profile_launch.compile_profile_launch(
        model,
        {"gpu_mode": "inherit", "devices": "0,2", "max_context": "4096"},
        "model-stable",
        ENGINE_ID,
    ).argv
    assert argv[argv.index("--devices") + 1] == "0,2"
    assert argv[argv.index("--max-context") + 1] == "4096"


def test_onecatrt_rejects_custom_argument_overrides_of_owned_flags(monkeypatch, tmp_path):
    _patch_launch(monkeypatch, tmp_path)
    model = {"id": "onecat-demo", "local_path": str(tmp_path / "demo")}
    with pytest.raises(launch_spec.LaunchCompileError) as excinfo:
        profile_launch.compile_profile_launch(
            model, {"custom_args": "--host 0.0.0.0"}, "model-stable", ENGINE_ID
        )
    assert excinfo.value.field == "--host"
    with pytest.raises(launch_spec.LaunchCompileError) as excinfo:
        profile_launch.compile_profile_launch(
            model,
            {
                "gpu_mode": "selected",
                "gpu_devices": ["GPU-a"],
                "custom_args": "--devices 0",
            },
            "model-stable",
            ENGINE_ID,
        )
    assert excinfo.value.field == "--devices"


def test_onecatrt_help_parser_reads_clap_options_defaults_and_owned_flags():
    text = HELP_FIXTURE.read_text(encoding="utf-8")
    sections = parse_onecat_serve_help_to_sections(text, ENGINE_ID)
    assert [section["id"] for section in sections] == ["options"]
    params = [param for section in sections for param in section["params"]]
    assert len(params) == 46
    by_key = {param["key"]: param for param in params}

    assert by_key["model"]["primary_flag"] == "--model"
    assert by_key["served_name"]["primary_flag"] == "--served-name"
    assert by_key["served_name"]["reserved"] is True
    assert by_key["host"]["default"] == "0.0.0.0"
    assert by_key["host"]["reserved"] is True
    assert by_key["port"]["default"] == 18000
    assert by_key["port"]["scalar_type"] == "int"
    assert by_key["port"]["reserved"] is True
    assert by_key["api_key"]["reserved"] is True
    assert by_key["help"]["reserved"] is True
    assert by_key["tp"]["scalar_type"] == "int"
    assert by_key["max_concurrency"]["scalar_type"] == "int"
    assert by_key["gpu_memory_util"]["scalar_type"] == "float"
    assert by_key["hicache_gb"]["default"] == 0.0
    assert by_key["schedule_conservativeness"]["default"] == 1.0
    assert by_key["prefix_state_vram_ratio"]["default"] == 0.5
    assert by_key["kv_codec"]["default"] == "fp16"
    assert by_key["schedule_policy"]["default"] == "lpm"
    # Conditional prose defaults ("auto-detected", "7 with DFlash2 ...") must
    # not become literal catalog defaults.
    assert by_key["tp"]["default"] is None
    assert by_key["mtp_steps"]["default"] is None
    assert by_key["lora"]["value_kind"] == "repeatable"
    # GPU selection owns --devices only while it is active; inherited
    # visibility lets the saved setting remain editable.
    assert by_key["devices"]["reserved"] is False
    assert by_key["max_context"]["reserved"] is False
    reserved = {key for key, param in by_key.items() if param.get("reserved")}
    assert reserved == set(STUDIO_OWNED_KEYS) | {"help"}


def test_onecatrt_definition_scan_runs_the_declared_probe(monkeypatch, tmp_path):
    executable = tmp_path / "install" / "bin" / "onecat"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    calls: list = []

    def fake_run(argv, **_kwargs):
        calls.append(list(argv))
        return HELP_FIXTURE.read_text(encoding="utf-8"), None

    monkeypatch.setattr(scanner_mod, "_run_help_argv", fake_run)
    entry = scanner_mod.scan_definition_engine_version(
        ENGINE_ID,
        {
            "version": "v2.0.0",
            "install_dir": str(tmp_path / "install"),
            "server_binary_path": str(executable),
        },
    )
    assert entry["scan_error"] is None, entry
    assert entry["binary_path"] == str(executable)
    assert calls == [[str(executable), "serve", "--help"]]
    keys = {param["key"] for section in entry["sections"] for param in section["params"]}
    assert {"model", "served_name", "port", "tp", "max_context", "devices"} <= keys


def test_onecatrt_declares_vllm_compatible_token_counting_and_usage():
    caps = capabilities_for(ENGINE_ID)
    assert caps.family == "vllm"
    assert caps.count_adapter == "vllm_tokenize"
    assert "openai.chat" in caps.protocols
    assert "openai.responses" in caps.protocols
    assert "openai.embeddings" in caps.protocols


def test_onecatrt_declares_source_install_capability():
    from backend.routes.engine_versions import build_definition_lifecycle

    lifecycle = build_definition_lifecycle(_definition())
    assert lifecycle.supports_source_install is True
    assert lifecycle.version_setting_key == "release_version"


async def test_onecatrt_source_recipe_builds_cmake_cargo_and_publishes(monkeypatch, tmp_path):
    """The source recipe drives CMake -> Cargo -> publish over shared primitives."""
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

    async def fake_ensure_rust(*args, **kwargs):
        return None

    monkeypatch.setattr("backend.engines.python.rust_toolchain.ensure_rust", fake_ensure_rust)

    installer = ReleaseArchiveInstaller(
        _definition(),
        install_root=str(tmp_path / "1catrt"),
        log_path=str(tmp_path / "1catrt.log"),
    )

    async def fake_compose_build_env():
        return {
            "PATH": "/fake/bin",
            "ONECAT_RELEASE_BUILD": "1",
            "CARGO_BUILD_JOBS": "8",
        }

    installer._compose_build_env = fake_compose_build_env
    commands: list = []

    async def fake_run(argv, *, stage, cwd=None, env=None, **kwargs):
        commands.append(
            {
                "argv": list(argv),
                "stage": stage,
                "cwd": cwd,
                "env": dict(env or {}),
                "options": dict(kwargs),
            }
        )
        if list(argv[:2]) == ["git", "clone"]:
            checkout = Path(argv[-1])
            (checkout / ".git").mkdir(parents=True, exist_ok=True)
        elif list(argv[:2]) == ["cargo", "build"]:
            checkout = Path(cwd or "")
            binary = checkout / "crates" / "target" / "release" / "onecat"
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            binary.chmod(0o755)
            library = checkout / "build" / "cpp" / "lib1cat_sm70.so"
            library.parent.mkdir(parents=True, exist_ok=True)
            library.write_bytes(b"sm70")
        elif argv and argv[0] == "install":
            destination = Path(cwd or "") / argv[-1]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"sm70")
        return ["ok"]

    installer._run_build_command = fake_run

    async def fake_git_head(_checkout):
        return "abc123"

    installer._git_head = fake_git_head

    await installer.install_from_source(repo_url="https://example.test/OneCatRT.git", branch="main")

    rows = store.get_engine_versions(ENGINE_ID)
    assert len(rows) == 1
    row = rows[0]
    assert row["install_type"] == "source"
    assert row["source_repo"] == "https://example.test/OneCatRT.git"
    assert row["source_branch"] == "main"
    assert row["source_commit"] == "abc123"
    server = Path(row["server_binary_path"])
    assert server == (
        Path(row["install_dir"]) / "source" / "crates" / "target" / "release" / "onecat"
    )
    assert server.is_file()
    assert os.access(server, os.X_OK)
    assert (server.parent / "lib1cat_sm70.so").is_file()
    assert activations and activations[0]["engine_id"] == ENGINE_ID

    argvs = [entry["argv"] for entry in commands]
    checkout = str(Path(row["install_dir"]) / "source")
    assert [
        "git",
        "clone",
        "--depth",
        "1",
        "--branch",
        "main",
        "https://example.test/OneCatRT.git",
        checkout,
    ] in argvs
    configure = next(argv for argv in argvs if argv[:2] == ["cmake", "-S"])
    assert configure[2:4] == ["csrc/sm70", "-B"]
    assert "CMAKE_CUDA_ARCHITECTURES=70" in " ".join(configure)
    cmake_build = next(argv for argv in argvs if argv[:2] == ["cmake", "--build"])
    assert cmake_build[2:4] == ["build/cpp", "-j"]
    cargo = next(argv for argv in argvs if argv[0] == "cargo")
    assert cargo == [
        "cargo",
        "build",
        "--manifest-path",
        "crates/Cargo.toml",
        "--release",
        "--locked",
        "--bin",
        "onecat",
    ]
    cargo_options = next(
        command["options"] for command in commands if command["argv"][0] == "cargo"
    )
    assert cargo_options == {
        "base_message": "Compiling Rust library",
        "progress_window": (48, 90),
    }
    cmake_build_command = next(
        command for command in commands if command["argv"][:2] == ["cmake", "--build"]
    )
    assert cmake_build_command["stage"] == "native_cmake_build"
    assert cmake_build_command["options"]["progress"] == 30
    install_library = next(argv for argv in argvs if argv[0] == "install")
    assert install_library[-2:] == [
        "build/cpp/lib1cat_sm70.so",
        "crates/target/release/lib1cat_sm70.so",
    ]
    for command in commands:
        if command["argv"][0] in {"cmake", "cargo"}:
            assert command["cwd"] == checkout
            assert command["env"]["ONECAT_RELEASE_BUILD"] == "1"


@pytest.mark.asyncio
async def test_native_cmake_configure_forwards_ccache_launchers(tmp_path):
    installer = ReleaseArchiveInstaller(
        _definition(),
        install_root=str(tmp_path / "1catrt"),
        log_path=str(tmp_path / "1catrt.log"),
    )
    captured = {}

    async def fake_run(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["env"] = dict(kwargs.get("env") or {})

    installer._run_build_command = fake_run
    step = SimpleNamespace(
        with_={
            "argv": ["cmake", "-S", "csrc/sm70", "-B", "build/cpp"],
            "env_from": "build_env",
            "stage": "configure",
        }
    )
    env = {
        "CMAKE_CXX_COMPILER_LAUNCHER": "/usr/bin/ccache",
        "CMAKE_CUDA_COMPILER_LAUNCHER": "/usr/bin/ccache",
    }
    await installer._cmake_configure(step, {}, {"build_env": env})
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache" in captured["argv"]
    assert "-DCMAKE_CUDA_COMPILER_LAUNCHER=/usr/bin/ccache" in captured["argv"]
    assert captured["env"] == env

    explicit = SimpleNamespace(
        with_={
            "argv": [
                "cmake",
                "-S",
                "csrc/sm70",
                "-DCMAKE_CUDA_COMPILER_LAUNCHER=/custom/ccache",
            ],
            "env_from": "build_env",
            "stage": "configure",
        }
    )
    await installer._cmake_configure(explicit, {}, {"build_env": env})
    cuda_args = [
        token for token in captured["argv"] if token.startswith("-DCMAKE_CUDA_COMPILER_LAUNCHER=")
    ]
    assert cuda_args == ["-DCMAKE_CUDA_COMPILER_LAUNCHER=/custom/ccache"]


async def test_native_build_env_pins_cuda_host_compiler_and_build_vars(monkeypatch, tmp_path):
    installer = ReleaseArchiveInstaller(
        _definition(),
        install_root=str(tmp_path / "1catrt"),
        log_path=str(tmp_path / "1catrt.log"),
    )
    installer._install_dir = str(tmp_path / "install")

    import backend.cuda_host_compiler as host_compiler
    import backend.cuda_installer as cuda_installer

    class FakeCudaInstaller:
        def get_cuda_env(self, version=None):
            return {
                "CUDA_HOME": "/opt/cuda-12.8",
                "PATH": "/opt/cuda-12.8/bin",
                "LD_LIBRARY_PATH": "/opt/cuda-12.8/lib64",
            }

    async def fake_compose_rust_env(host, env, managed_root, **kwargs):
        return env

    monkeypatch.setattr(cuda_installer, "get_cuda_installer", lambda: FakeCudaInstaller())
    monkeypatch.setattr(
        host_compiler,
        "cuda12_runtime_host_compiler_env",
        lambda root, version=None: {"CUDAHOSTCXX": "/usr/bin/g++-14"},
    )
    monkeypatch.setattr(
        "backend.engines.python.rust_toolchain.compose_rust_env", fake_compose_rust_env
    )
    env = await installer._compose_build_env()
    assert env["CUDA_HOME"] == "/opt/cuda-12.8"
    assert env["CUDAHOSTCXX"] == "/usr/bin/g++-14"
    assert env["ONECAT_RELEASE_BUILD"] == "1"
    assert env["CARGO_BUILD_JOBS"] == "8"
    assert env["ONECAT_CACHE_DIR"] == str(tmp_path / "install" / "caches" / "onecat-cache-dir")
