"""Generic install-settings schema and installer log-tail surface pins.

Both capabilities are engine-generic on ``/api/engines/{engine_id}``:

* ``GET .../settings/schema`` is SERVER-AUTHORITATIVE: the declared
  install-settings defaults own field order, type and group. Engines without
  settings defaults fall back to empty ``build_options`` (generic cmake) or
  ``none`` (release-only), so the frontend never has to infer the surface.
* ``GET .../logs`` tails the installer log through ``read_log_tail`` and is
  available exactly when the lifecycle record has an installer handle.

The pins below cover the shipped engine families (venv, native/cmake,
audio.cpp, release-only), the 404/405 contracts, descriptor advertisement and
the OpenAPI paths. No real install/build subprocess runs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from backend.routes import engine_versions as ev
from backend.tests.venv_fixtures import LMDeployInstaller
from backend.venv_install_settings import default_install_settings, install_settings_fields

SCHEMA_PATH = "/api/engines/{engine_id}/settings/schema"
LOGS_PATH = "/api/engines/{engine_id}/logs"

# Engine families whose lifecycle record has no installer handle.
NON_INSTALLER_ENGINES = ("llama_cpp", "ik_llama", "audio_cpp", "unsloth_llama")

# Engines whose record resolves the shared venv installer machinery.
INSTALLER_ENGINES = (
    "1cat_vllm",
    "lmdeploy",
    "revolta",
    "sglang",
    "sglang_sxm2",
    "sglang_v100",
    "vllm",
)


# ── fixtures ──────────────────────────────────────────────────────────


@pytest.fixture()
def store(monkeypatch, tmp_path):
    """Isolate settings persistence (never the process-wide data root)."""
    from backend import data_store

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    return store


@pytest.fixture()
def installer(monkeypatch, tmp_path):
    """A real venv installer whose log lives under tmp_path (no subprocess)."""
    import backend.main  # noqa: F401 — populates LIFECYCLE without a lifespan

    lmdeploy = LMDeployInstaller(
        log_path=str(tmp_path / "logs" / "lmdeploy-install.log"),
        base_dir=str(tmp_path / "lmdeploy"),
    )
    monkeypatch.setitem(
        ev.LIFECYCLE,
        "lmdeploy",
        replace(ev.LIFECYCLE["lmdeploy"], get_installer=lambda: lmdeploy),
    )
    return lmdeploy


def _log_file(installer) -> Path:
    path = Path(installer.log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ── settings schema: venv engine ──────────────────────────────────────


def test_venv_schema_kind_and_declaration_order(client):
    defaults = default_install_settings("lmdeploy")

    response = client.get(SCHEMA_PATH.format(engine_id="lmdeploy"))

    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == "lmdeploy"
    assert body["kind"] == "install_settings"
    # Exactly the declared keys, in the defaults mapping's declaration order.
    assert [field["key"] for field in body["fields"]] == list(defaults)
    assert all(field["default"] == defaults[field["key"]] for field in body["fields"])


def test_venv_schema_types_and_groups_are_server_authoritative(client):
    body = client.get(SCHEMA_PATH.format(engine_id="lmdeploy")).json()
    fields = {field["key"]: field for field in body["fields"]}

    assert fields["compat_sm70"] == {
        "key": "compat_sm70",
        "type": "boolean",
        "default": False,
        "group": "Compatibility",
    }
    assert fields["compat_torch_spec"]["type"] == "string"
    assert fields["compat_torch_spec"]["group"] == "Compatibility"
    assert fields["compat_torch_index_url"]["group"] == "Compatibility"
    assert fields["pip_version"]["group"] == "Version"
    assert fields["source_branch"]["group"] == "Source"
    assert fields["source_repo"]["group"] == "Source"
    assert all(set(field) == {"key", "type", "default", "group"} for field in body["fields"])


def test_schema_derives_type_and_group_from_the_defaults_mapping(monkeypatch):
    from backend import venv_install_settings as vis

    monkeypatch.setattr(vis, "_ENGINE_DEFAULTS", dict(vis._ENGINE_DEFAULTS))
    vis.register_engine_install_settings(
        "schemacraft",
        {
            "source_repo": "https://github.com/acme/schemacraft.git",
            "source_branch": "main",
            "version": "",
            "compat_sm70": False,
            "attempts": 3,
            "ratio": 1.5,
            "note": None,
        },
    )

    assert install_settings_fields("schemacraft") == [
        {
            "key": "source_repo",
            "type": "string",
            "default": "https://github.com/acme/schemacraft.git",
            "group": "Source",
        },
        {"key": "source_branch", "type": "string", "default": "main", "group": "Source"},
        {"key": "version", "type": "string", "default": "", "group": "Version"},
        {"key": "compat_sm70", "type": "boolean", "default": False, "group": "Compatibility"},
        {"key": "attempts", "type": "number", "default": 3, "group": "Install"},
        {"key": "ratio", "type": "number", "default": 1.5, "group": "Install"},
        {"key": "note", "type": "string", "default": None, "group": "Install"},
    ]
    # No declared defaults at all -> the caller picks the fallback kind.
    assert install_settings_fields("not-an-engine") is None


def test_settings_round_trip_does_not_change_the_schema(client, store):
    before = client.get(SCHEMA_PATH.format(engine_id="lmdeploy")).json()

    saved = client.put(
        "/api/engines/lmdeploy/build-settings",
        json={"source_branch": "schema-logs-test"},
    )
    assert saved.status_code == 200
    assert saved.json()["source_branch"] == "schema-logs-test"
    assert client.get("/api/engines/lmdeploy/build-settings").json() == saved.json()

    # The schema is declaration-derived, not store-derived.
    assert client.get(SCHEMA_PATH.format(engine_id="lmdeploy")).json() == before


# ── settings schema: cmake / release-only fallbacks ───────────────────


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama", "audio_cpp"])
def test_cmake_engines_expose_an_empty_build_options_schema(client, engine_id):
    response = client.get(SCHEMA_PATH.format(engine_id=engine_id))

    assert response.status_code == 200
    assert response.json() == {"engine": engine_id, "kind": "build_options", "fields": []}


def test_release_only_engine_exposes_no_settings_surface(client):
    response = client.get(SCHEMA_PATH.format(engine_id="unsloth_llama"))

    assert response.status_code == 200
    assert response.json() == {"engine": "unsloth_llama", "kind": "none", "fields": []}


# ── log tail: installer-backed engines ────────────────────────────────


def test_venv_logs_returns_the_installer_tail(client, installer):
    content = "".join(chr(ord("a") + index % 26) for index in range(12_000))
    _log_file(installer).write_text(content, encoding="utf-8")

    response = client.get(LOGS_PATH.format(engine_id="lmdeploy"), params={"max_bytes": 4096})

    assert response.status_code == 200
    assert response.json() == {
        "engine": "lmdeploy",
        "log_path": installer.log_path,
        "text": content[-4096:],
        "max_bytes": 4096,
    }


def test_venv_logs_defaults_to_16384_bytes(client, installer):
    content = "x" * 5000
    _log_file(installer).write_text(content, encoding="utf-8")

    response = client.get(LOGS_PATH.format(engine_id="lmdeploy"))

    assert response.status_code == 200
    body = response.json()
    assert body["max_bytes"] == 16384
    assert body["text"] == content


def test_missing_log_file_is_an_empty_tail(client, installer):
    path = _log_file(installer)
    path.unlink(missing_ok=True)

    response = client.get(LOGS_PATH.format(engine_id="lmdeploy"))

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == ""
    assert body["log_path"] == installer.log_path
    assert body["engine"] == "lmdeploy"


def test_log_read_failure_is_a_short_500(client, monkeypatch, installer):
    def boom(max_bytes: int) -> str:
        raise PermissionError("log is unreadable")

    monkeypatch.setattr(installer, "read_log_tail", boom)

    response = client.get(LOGS_PATH.format(engine_id="lmdeploy"))

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to read installer log: log is unreadable"}


@pytest.mark.parametrize("max_bytes", [255, 262145])
def test_logs_rejects_out_of_range_max_bytes(client, max_bytes):
    response = client.get(LOGS_PATH.format(engine_id="lmdeploy"), params={"max_bytes": max_bytes})

    assert response.status_code == 422


# ── log tail: engines without an installer handle ─────────────────────


@pytest.mark.parametrize("engine_id", NON_INSTALLER_ENGINES)
def test_non_installer_engines_answer_logs_405(client, engine_id):
    response = client.get(LOGS_PATH.format(engine_id=engine_id))

    assert response.status_code == 405
    assert response.json() == {"detail": f"logs is not available for engine '{engine_id}'"}


@pytest.mark.parametrize("engine_id", NON_INSTALLER_ENGINES)
def test_non_installer_engines_do_not_advertise_logs(engine_id):
    import backend.main  # noqa: F401 — populates LIFECYCLE without a lifespan

    assert ev.LIFECYCLE[engine_id].get_installer is None
    assert "logs" not in ev.generic_verb_names(ev.LIFECYCLE[engine_id])


# ── routing, descriptor and OpenAPI ───────────────────────────────────


@pytest.mark.parametrize("suffix", ["settings/schema", "logs"])
def test_unknown_engine_is_404_for_both_capabilities(client, suffix):
    response = client.get(f"/api/engines/nope/{suffix}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Unknown engine: nope"}


def test_schema_and_logs_coexist_with_status(client, monkeypatch, installer):
    # Status is registered next to the new paths; none of them may shadow the
    # others. Stub the venv probe so no subprocess runs.
    monkeypatch.setattr(installer, "status", lambda: {"engine": "lmdeploy", "installed": False})
    _log_file(installer).write_text("one install line", encoding="utf-8")

    schema = client.get(SCHEMA_PATH.format(engine_id="lmdeploy"))
    status = client.get("/api/engines/lmdeploy/status")
    logs = client.get(LOGS_PATH.format(engine_id="lmdeploy"))

    assert schema.status_code == 200
    assert schema.json()["kind"] == "install_settings"
    assert status.status_code == 200
    assert status.json() == {"engine": "lmdeploy", "installed": False}
    assert logs.status_code == 200
    assert logs.json()["text"] == "one install line"


def test_descriptor_advertises_logs_exactly_for_installer_backed_engines(client):
    engines = {entry["id"]: entry for entry in client.get("/api/engines").json()["engines"]}

    for engine_id in INSTALLER_ENGINES:
        assert "logs" in engines[engine_id]["generic_verbs"]
        assert engines[engine_id]["logs"] is True
    for engine_id in NON_INSTALLER_ENGINES:
        assert "logs" not in engines[engine_id]["generic_verbs"]
        assert engines[engine_id]["logs"] is False


def test_openapi_documents_settings_schema_and_logs(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert SCHEMA_PATH in paths
    assert LOGS_PATH in paths
    parameters = paths[LOGS_PATH]["get"]["parameters"]
    max_bytes = next(parameter for parameter in parameters if parameter["name"] == "max_bytes")
    assert max_bytes["schema"]["default"] == 16384
    assert max_bytes["schema"]["minimum"] == 256
    assert max_bytes["schema"]["maximum"] == 262144
