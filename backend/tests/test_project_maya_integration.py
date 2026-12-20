"""Project Maya onboarding: definition, launch, discovery, setup, and import."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.engines.definitions import PrimitiveExecutionError, make_engine_runner
from backend.engines.definitions.loader import load_default_engine_definitions
from backend.engines.definitions.plan import materialize_plan
from backend.engines.definitions.primitives import run_shared_primitive

ENGINE_ID = "maya"


def _definition():
    definition = load_default_engine_definitions().get(ENGINE_ID)
    assert definition is not None
    return definition


def test_maya_definition_declares_source_setup_and_config_launch():
    definition = _definition()
    assert definition.install_kind == "python_venv"
    assert definition.runtime_kind == "maya"
    assert definition.scanner_kind == "maya_help"
    assert definition.active_path_fields == ("venv_path",)
    assert definition.artifact_formats == ("maya",)
    assert definition.model_import == (
        ("display_name_field", "model_name"),
        ("format", "maya"),
        ("id_prefix", "maya"),
        ("input_modalities", ["text"]),
        ("kind", "json_config"),
        ("reject_nonempty_fields", ["api_key"]),
        ("task", "text-generation"),
    )
    lifecycle = dict(definition.lifecycle)
    assert lifecycle["version_file"] == "source/VERSION"
    assert lifecycle["default_repo_url"] == "https://github.com/mw00/project-maya.git"
    assert lifecycle["release_from_source"] is True
    assert lifecycle["status"]["binary"] == "venv_python"
    assert lifecycle["build_env"] == "cuda"
    build_env_vars = dict(lifecycle["build_env_vars"])
    assert build_env_vars["CUDAHOSTCXX"] == "/usr/bin/g++-12"
    assert build_env_vars["NVCC_PREPEND_FLAGS"].startswith("-ccbin /usr/bin/g++-12")
    assert "glibc_c23_math_compat.h" in build_env_vars["NVCC_PREPEND_FLAGS"]
    profile = definition.profile("")
    assert profile["executable"] == {"kind": "venv_python", "name": "python"}
    assert profile["argv_prefix"][:5] == [
        "-u",
        "{install_dir}/source/serve/server.py",
        "--engine",
        "maya",
        "--host",
    ]
    assert profile["model_binding"] == {
        "mode": "flag",
        "flag": "--config",
        "source": "local_path",
    }
    assert profile["port_binding"] == {"flag": "--port"}
    assert dict(definition.discovery)["probe_argv_prefix"] == [
        "{install_dir}/source/serve/server.py",
        "--help",
    ]
    assert dict(definition.discovery)["parser"] == "maya_help"


def test_maya_source_plan_runs_setup_through_the_created_venv():
    definition = _definition()
    plan = materialize_plan(definition, "source")
    assert [step.id for step in plan.steps] == [
        "compose_env",
        "checkout",
        "seal_checkout",
        "create_venv",
        "run_setup",
        "locate_config",
        "capture_commit",
        "publish",
    ]
    setup = plan.by_id("run_setup")
    assert setup.with_["interpreter_from"] == "venv_python"
    assert setup.with_["script_from"] == "checkout"
    assert setup.with_["script_subpath"] == "maya.py"
    assert setup.with_["args"] == ["--setup", "--yes", "--plain", "--no-start"]
    assert setup.with_["args_from"] == "input.setting.maya_setup_args"
    assert setup.with_["require_args"] is True
    assert setup.with_["env_from"] == "build_env"
    locate = plan.by_id("locate_config")
    assert locate.with_["filename"] == "maya-*.json"
    publish = plan.by_id("publish")
    assert publish.with_ == {
        "artifact_from": "maya_config",
        "artifact_field": "config_path",
    }


def test_maya_profile_launches_upstream_http_server_with_the_config(monkeypatch, tmp_path):
    from backend.proxy import commands, launch_spec, profile_launch

    install_dir = tmp_path / "install"
    venv_dir = install_dir / "venv"
    python_dir = venv_dir / "bin"
    python_dir.mkdir(parents=True)
    python = python_dir / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    server = install_dir / "source" / "serve" / "server.py"
    server.parent.mkdir(parents=True)
    server.write_text("# upstream server\n", encoding="utf-8")
    config = tmp_path / "maya-demo.json"
    config.write_text('{"model_name": "Demo"}', encoding="utf-8")
    active = {
        "version": "1.2.33",
        "install_dir": str(install_dir),
        "venv_path": str(venv_dir),
    }
    monkeypatch.setattr(launch_spec, "_active_row", lambda engine: active)
    monkeypatch.setattr(commands, "_active_engine_param_index", lambda engine: {})
    model = {"id": "maya-demo", "local_path": str(config)}

    spec = profile_launch.compile_profile_launch(model, {}, "maya-demo", ENGINE_ID)

    assert spec.executable == str(python)
    assert spec.argv == [
        "-u",
        str(server),
        "--engine",
        "maya",
        "--host",
        "127.0.0.1",
        "--config",
        str(config),
        "--port",
        launch_spec.PORT_PLACEHOLDER,
    ]
    assert "model" in spec.file_identities
    with pytest.raises(launch_spec.LaunchCompileError) as excinfo:
        profile_launch.compile_profile_launch({}, {}, "maya-demo", ENGINE_ID)
    assert excinfo.value.field == "model"


def test_maya_rejects_custom_argument_overrides_of_owned_flags(monkeypatch, tmp_path):
    from backend.proxy import commands, launch_spec, profile_launch

    install_dir = tmp_path / "install"
    python_dir = install_dir / "venv" / "bin"
    python_dir.mkdir(parents=True)
    python = python_dir / "python"
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    config = tmp_path / "maya-demo.json"
    config.write_text('{"model_name": "Demo"}', encoding="utf-8")
    active = {
        "version": "1.2.33",
        "install_dir": str(install_dir),
        "venv_path": str(install_dir / "venv"),
    }
    monkeypatch.setattr(launch_spec, "_active_row", lambda engine: active)
    monkeypatch.setattr(commands, "_active_engine_param_index", lambda engine: {})
    model = {"id": "maya-demo", "local_path": str(config)}

    for flag, value in (
        ("--engine", "mock"),
        ("--config", "/tmp/other.json"),
        ("--host", "0.0.0.0"),
        ("--port", "9999"),
    ):
        with pytest.raises(launch_spec.LaunchCompileError) as excinfo:
            profile_launch.compile_profile_launch(
                model,
                {"custom_args": f"{flag} {value}"},
                "maya-demo",
                ENGINE_ID,
            )
        assert excinfo.value.field == flag


def test_maya_declares_a_definition_driven_argparse_help_discovery():
    from backend.engines.scan.help_parsers import parse_lmdeploy_api_server_help
    from backend.engines.scan.scanner import DEFINITION_HELP_PARSERS

    text = """usage: server.py [-h] [--engine {mock,maya}] [--config CONFIG] [--port PORT]

options:
  -h, --help            show this help message and exit
  --engine {mock,maya}  engine implementation
  --config CONFIG       Maya engine config JSON
  --port PORT           listen port
"""
    sections = DEFINITION_HELP_PARSERS["maya_help"](text, ENGINE_ID)
    params = [param for section in sections for param in section.get("params", ())]
    keys = {param["key"] for param in params}
    assert {"config", "port"} <= keys
    assert {param["primary_flag"] for param in params} >= {"--config", "--port"}
    assert parse_lmdeploy_api_server_help(text)


@pytest.mark.asyncio
async def test_exec_run_logged_uses_produced_interpreter_and_dynamic_args(tmp_path):
    class Installer:
        engine_id = "fixture"

        def __init__(self):
            self.calls = []

        async def _run_logged(self, argv, stage, **kwargs):
            self.calls.append((list(argv), stage, kwargs))
            return 0

    installer = Installer()
    checkout = str(tmp_path / "source")
    requirement = {
        "venv_python": "/venv/bin/python",
        "checkout": checkout,
        "build_env": {"PATH": "/venv/bin"},
        "input.setting.maya_setup_args": "--backend cuda --gguf-dir '/tmp/my models'",
    }
    runner = make_engine_runner(installer, {})
    step = SimpleNamespace(
        id="setup",
        primitive="exec.run_logged",
        with_={
            "interpreter_from": "venv_python",
            "script_from": "checkout",
            "script_subpath": "maya.py",
            "args": ["--setup", "--yes"],
            "args_from": "input.setting.maya_setup_args",
            "require_args": True,
            "cwd_from": "checkout",
            "env_from": "build_env",
            "stage": "install_source",
            "error": "setup failed ({code})",
        },
        accepted_exit_codes=(),
    )
    outputs = await runner("exec.run_logged", step, requirement, requirement)
    assert outputs == {}
    argv, stage, kwargs = installer.calls[0]
    assert argv == [
        "/venv/bin/python",
        os.path.join(checkout, "maya.py"),
        "--setup",
        "--yes",
        "--backend",
        "cuda",
        "--gguf-dir",
        "/tmp/my models",
    ]
    assert stage == "install_source"
    assert kwargs["cwd"] == checkout
    assert kwargs["env"] == {"PATH": "/venv/bin"}


@pytest.mark.asyncio
async def test_empty_setup_args_fail_before_spawning(tmp_path):
    class Installer:
        engine_id = "fixture"

        async def _run_logged(self, argv, stage, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("empty setup args must not spawn a process")

    step = SimpleNamespace(
        id="setup",
        primitive="exec.run_logged",
        with_={
            "interpreter": "/venv/bin/python",
            "script": "maya.py",
            "args_from": "input.setting.maya_setup_args",
            "require_args": True,
            "empty_args_error": "configure maya_setup_args first",
        },
        accepted_exit_codes=(),
    )
    with pytest.raises(PrimitiveExecutionError, match="configure maya_setup_args first"):
        await run_shared_primitive(
            Installer(),
            "exec.run_logged",
            step,
            {"input.setting.maya_setup_args": ""},
            {},
        )


@pytest.mark.asyncio
async def test_artifact_locate_accepts_a_filename_glob(tmp_path):
    class Installer:
        engine_id = "fixture"

    (tmp_path / "maya-a.json").write_text("{}", encoding="utf-8")
    expected = tmp_path / "maya-b.json"
    expected.write_text("{}", encoding="utf-8")
    step = SimpleNamespace(
        id="locate",
        primitive="artifact.locate",
        with_={
            "root_from": "root",
            "filename": "maya-*.json",
            "label": "config",
            "error": "missing {path}",
        },
        accepted_exit_codes=(),
    )
    outputs = await run_shared_primitive(
        Installer(),
        "artifact.locate",
        step,
        {"root": str(tmp_path)},
        {},
    )
    assert outputs == {"config": str(expected)}


def test_maya_local_config_import_registers_a_prepared_model(monkeypatch, tmp_path):
    from backend import data_store
    from backend.models.prepared_import import import_prepared_json_model

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    config = tmp_path / "maya-demo.json"
    config.write_text('{"model_name": "Maya Demo", "exe": "/opt/maya"}', encoding="utf-8")

    result = import_prepared_json_model(ENGINE_ID, str(config))
    model = result["model"]
    assert result["model_id"] == model["id"]
    assert model["local_path"] == os.path.realpath(config)
    assert model["format"] == "maya"
    assert model["artifact"]["package_kind"] == "prepared_bundle"
    assert model["artifact"]["path"] == os.path.realpath(config)
    assert model["compatible_engines"] == [ENGINE_ID]
    assert model["config"]["engine"] == ENGINE_ID
    assert model["display_name"] == "Maya Demo"

    again = import_prepared_json_model(ENGINE_ID, str(config))
    assert again["model_id"] == result["model_id"]
    assert len(store.list_models()) == 1

    config.write_text('{"model_name": "Maya Demo", "api_key": "not-for-studio"}', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported 'api_key'"):
        import_prepared_json_model(ENGINE_ID, str(config))


def test_maya_import_is_exposed_through_the_shared_catalog_route(client, monkeypatch, tmp_path):
    from backend import data_store

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    config = tmp_path / "maya-demo.json"
    config.write_text('{"model_name": "Maya Route Demo"}', encoding="utf-8")

    response = client.post(
        "/api/model-catalog/import",
        json={"engine_id": ENGINE_ID, "source_path": str(config)},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["model"]["format"] == "maya"
    assert payload["model"]["local_path"] == os.path.realpath(config)


def test_maya_source_version_comes_from_the_declared_upstream_version_file(tmp_path):
    from backend.engines.python.generic import GenericVenvInstaller

    install_dir = tmp_path / "install"
    source = install_dir / "source"
    source.mkdir(parents=True)
    (source / "VERSION").write_text("1.2.33\n", encoding="utf-8")
    installer = GenericVenvInstaller(
        _definition(),
        base_dir=str(install_dir),
        log_path=str(tmp_path / "maya.log"),
    )
    assert installer._detect_installed_version() == "1.2.33"


@pytest.mark.asyncio
async def test_maya_source_recipe_wires_settings_into_sealed_setup(tmp_path, monkeypatch):
    from backend import data_store
    from backend.engines.build_workspace import BuildWorkspace
    from backend.engines.python import generic

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    store.update_engine_build_settings(
        ENGINE_ID,
        {"maya_setup_args": "--model demo --gguf-dir '/models/My Model'"},
    )

    prepared = tmp_path / "prepared-source"
    (prepared / "serve").mkdir(parents=True)
    (prepared / "maya.py").write_text("# upstream setup entry\n", encoding="utf-8")
    (prepared / "VERSION").write_text("1.2.33\n", encoding="utf-8")
    (prepared / "serve" / "server.py").write_text("# upstream server\n", encoding="utf-8")

    class FakeWorkspace:
        checkout_dir = str(prepared)
        _held = False

        def acquire(self):
            return None

        def sync_git(self, repo_url, branch):
            return "deadbeef"

        def seal_installed_source(self, destination, venv_path):
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            shutil.copytree(prepared, destination)
            return destination

    monkeypatch.setattr(
        BuildWorkspace,
        "open",
        staticmethod(lambda *args, **kwargs: FakeWorkspace()),
    )

    async def fake_activate(*args, **kwargs):
        return None

    monkeypatch.setattr(generic, "activate_engine_version", fake_activate)

    install_dir = tmp_path / "project-maya" / "pending"
    installer = generic.GenericVenvInstaller(
        _definition(),
        base_dir=str(install_dir),
        log_path=str(tmp_path / "maya.log"),
    )

    def fake_ensure_venv():
        (install_dir / "venv" / "bin").mkdir(parents=True, exist_ok=True)
        (install_dir / "venv" / "bin" / "python").write_text("", encoding="utf-8")

    async def fake_compose_build_env():
        return {"VIRTUAL_ENV": str(install_dir / "venv"), "PATH": str(install_dir / "venv" / "bin")}

    async def fake_update_progress(*args, **kwargs):
        return None

    async def fake_git_head(path):
        return "deadbeef"

    calls = []

    async def fake_run_logged(argv, operation, *, cwd=None, env=None, append=True):
        calls.append((list(argv), operation, cwd, env))
        (Path(cwd) / "maya-demo.json").write_text(
            json.dumps({"model_name": "Maya Demo"}), encoding="utf-8"
        )
        return 0

    monkeypatch.setattr(installer, "_ensure_venv", fake_ensure_venv)
    monkeypatch.setattr(installer, "_compose_build_env", fake_compose_build_env)
    monkeypatch.setattr(installer, "_update_progress_task", fake_update_progress)
    monkeypatch.setattr(installer, "_git_head", fake_git_head)
    monkeypatch.setattr(installer, "_run_logged", fake_run_logged)

    execution = await installer._execute_source_plan(
        repo_url="https://example.invalid/project-maya.git",
        branch="main",
        reuse=False,
        clone_dir=str(install_dir / "source"),
        pending_version="pending",
        existing_version=None,
        workspace_holder={},
    )

    assert execution.status == "completed", execution.failed_step
    assert len(calls) == 1
    argv, stage, cwd, env = calls[0]
    assert argv == [
        installer._venv_python(),
        str(install_dir / "source" / "maya.py"),
        "--setup",
        "--yes",
        "--plain",
        "--no-start",
        "--model",
        "demo",
        "--gguf-dir",
        "/models/My Model",
    ]
    assert stage == "install_source"
    assert cwd == str(install_dir / "source")
    assert env["VIRTUAL_ENV"] == str(install_dir / "venv")
    rows = store.get_engine_versions(ENGINE_ID)
    assert len(rows) == 1
    assert rows[0]["config_path"] == str(install_dir / "source" / "maya-demo.json")
    assert rows[0]["source_commit"] == "deadbeef"
    assert rows[0]["build_status"] == "ready"
