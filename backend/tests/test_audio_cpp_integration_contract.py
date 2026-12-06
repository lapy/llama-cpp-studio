"""Composer / activation-gate / endpoint behavior for the audio.cpp contract.

Uses the captured v0.9.1 ``--list-loaders --json`` payload from
``audio_profile_fixtures`` as the engine-observation source and the minimal
OpenAPI 3.1 fixture as the mandatory upstream contract. There is no v0 registry
contract: every supported version composes the OpenAPI-derived v1 descriptor or
fails explicitly.
"""

import importlib.util
import re
from pathlib import Path

import pytest

from backend.engines.audio_cpp.integration import (
    DYNAMIC_CONTRACT_SCHEMA,
    compose_model_contract,
    compose_version_contract,
)
from backend.engines.audio_cpp.integration.constants import (
    NATIVE_AUDIO_BASE,
    STUDIO_OWNED_FLAGS,
    TASKS_RUN_ALIAS,
    is_native_api_path,
)
from backend.tests.audio_profile_fixtures import (
    FAKE_OPENAPI_CONTRACT,
    V091_LIST_LOADERS_JSON,
)


def _caps_from_loaders(payload: dict) -> dict:
    """Capabilities shape persisted by the version scan for the JSON payload."""
    from backend.engines.scan.help_parsers import parse_audio_cpp_loaders_json

    return parse_audio_cpp_loaders_json(payload)


def _compose(capabilities: dict | None = None) -> dict:
    return compose_version_contract(
        capabilities if capabilities is not None else _caps_from_loaders(V091_LIST_LOADERS_JSON),
        upstream={"openapi": FAKE_OPENAPI_CONTRACT, "schema": "audio-cpp.openapi/3.1"},
        version="v0.9.8",
    )


class TestSharedContractHelpers:
    def test_tasks_run_alias_is_the_studio_proxy_path(self):
        assert TASKS_RUN_ALIAS == "/audioapi/v1/tasks/run"

    def test_native_path_validation(self):
        assert NATIVE_AUDIO_BASE == "/v1/audio"
        assert is_native_api_path("/v1/audio/speech") is True
        assert is_native_api_path("/v1/audio/whatever-new") is True
        # Any safe /v1 path is native: audio.cpp owns its /v1 API and the proxy
        # routes by prefix, not by a Studio table.
        assert is_native_api_path("/v1/anything-new") is True
        assert is_native_api_path("/v1/recipes") is True
        assert is_native_api_path("/v1/experimental/widgets") is True
        assert is_native_api_path("/audioapi/v1/tasks/run") is False
        assert is_native_api_path("/health") is False
        assert is_native_api_path("/v1/../etc/passwd") is False
        assert is_native_api_path("/v1/audio/speech?x=1") is False
        assert is_native_api_path("/v1/audio/speech#fragment") is False
        assert is_native_api_path("/v1//speech") is False
        assert is_native_api_path("/v1/") is False

    def test_studio_owned_flags_cover_runtime_injection(self):
        for flag in ("--host", "--port", "--model", "--backend", "--config"):
            assert flag in STUDIO_OWNED_FLAGS


class TestComposer:
    def test_version_descriptor_from_v091_capture(self):
        descriptor = _compose()

        assert descriptor["schema"] == DYNAMIC_CONTRACT_SCHEMA
        assert descriptor["operation_source"] == "upstream"
        assert descriptor["execution"] == "generic"
        routing = descriptor["family_routing"]
        assert routing["omnivoice"]["api_endpoint"] == "/v1/audio/speech"
        assert routing["omnivoice"]["operation_id"] == "speech"
        assert routing["omnivoice"]["request_defaults_key"] == "task_defaults"
        assert routing["omnivoice"]["instructions_policy"] == "soft_tags"
        assert routing["qwen3_asr"]["operation_id"] == "transcriptions"
        assert descriptor["drift_warnings"] == []
        # Generic execution: engine-declared tasks route through tasks_run.
        assert descriptor["task_routing"]["tts"] == "tasks_run"
        assert descriptor["task_routing"]["asr"] == "tasks_run"
        assert descriptor["generic_studio_path"] == TASKS_RUN_ALIAS
        assert len(descriptor["descriptor_fingerprint"]) == 64

    def test_unknown_family_endpoint_becomes_drift_warning(self):
        caps = _caps_from_loaders(
            {
                "loaders": [
                    {
                        "family": "future_family",
                        "tasks": [{"id": "tts"}],
                        "api_endpoints": ["/v1/future/route"],
                    }
                ],
            }
        )
        descriptor = _compose(caps)
        assert any("/v1/future/route" in warning for warning in descriptor["drift_warnings"])
        # The route is not invented from a Studio table.
        assert "/v1/future/route" not in {op["native_path"] for op in descriptor["operations"]}

    def test_model_contract_always_targets_tasks_run(self):
        descriptor = _compose()
        for task, family in (("tts", "omnivoice"), ("asr", "qwen3_asr"), ("vc", "unknown")):
            composed = compose_model_contract(
                descriptor,
                family=family,
                task=task,
                inspection={"preferred_api_endpoint": "/v1/audio/speech"},
                family_endpoints=["/v1/audio/transcriptions"],
            )
            assert composed["operation_id"] == "tasks_run"
            assert composed["api_endpoint"] == "/v1/tasks/run"
            assert composed["studio_path"] == TASKS_RUN_ALIAS
            assert composed["request_defaults_key"] == "task_defaults"
            assert composed["body_shape"] == "tasks-run"
            assert composed["endpoint_provenance"] == "upstream-generic"

    def test_model_contract_declared_option_policy(self):
        composed = compose_model_contract(
            None,
            task="tts",
            declared_option_keys=["instructions", "temperature"],
        )
        assert composed["instructions_policy"] == "openai_instruct"
        assert composed["instructions_policy_source"] == "engine_options"
        composed = compose_model_contract(None, task="tts", declared_option_keys=[])
        assert composed["instructions_policy"] == "none"
        assert composed["instructions_policy_source"] == "unreported"


class TestActivationGate:
    def test_old_build_is_rejected(self, tmp_path):
        from fastapi import HTTPException

        from backend import data_store
        from backend.engines.audio_cpp.activation import assert_activation_supported

        store = data_store.DataStore(config_dir=str(tmp_path / "config"))
        old = tmp_path / "audiocpp_cli_old"
        old.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        old.chmod(0o755)
        row = {
            "version": "v-old",
            "cli_binary_path": str(old),
            "server_binary_path": str(old),
        }
        store.add_engine_version("audio_cpp", dict(row))
        with pytest.raises(HTTPException) as excinfo:
            assert_activation_supported(store, row)
        assert excinfo.value.status_code == 400
        assert "v0.9.1" in str(excinfo.value.detail)

    def test_json_capable_build_with_contract_passes(self, tmp_path):
        from backend import data_store
        from backend.engines.audio_cpp.activation import assert_activation_supported
        from backend.tests.audio_profile_fixtures import fake_audio_binaries

        store = data_store.DataStore(config_dir=str(tmp_path / "config"))
        server, cli = fake_audio_binaries(tmp_path)
        row = {
            "version": "v-new",
            "cli_binary_path": cli,
            "server_binary_path": server,
        }
        store.add_engine_version("audio_cpp", dict(row))
        assert_activation_supported(store, row)  # no exception

    def test_json_capable_build_without_openapi_is_rejected(self, tmp_path):
        from fastapi import HTTPException

        from backend import data_store
        from backend.engines.audio_cpp.activation import assert_activation_supported
        from backend.tests.audio_profile_fixtures import write_fake_v091_cli

        store = data_store.DataStore(config_dir=str(tmp_path / "config"))
        binaries = tmp_path / "binaries"
        binaries.mkdir()
        cli = write_fake_v091_cli(binaries / "audiocpp_cli")
        server = binaries / "audiocpp_server"
        server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        server.chmod(0o755)
        row = {
            "version": "v-0.9.5",
            "cli_binary_path": str(cli),
            "server_binary_path": str(server),
        }
        store.add_engine_version("audio_cpp", dict(row))
        with pytest.raises(HTTPException) as excinfo:
            assert_activation_supported(store, row)
        detail = str(excinfo.value.detail)
        assert excinfo.value.status_code == 400
        assert "OpenAPI 3.1" in detail
        assert "POST /v1/tasks/run" in detail
        assert "v0.9.8+" in detail


class TestContractEndpoint:
    def test_409_without_active_contract(self, client, monkeypatch, tmp_path):
        from backend import data_store

        store = data_store.DataStore(config_dir=str(tmp_path / "config"))
        monkeypatch.setattr(data_store, "_store", store)
        r = client.get("/api/engines/audio_cpp/audio/contract")
        assert r.status_code == 409
        assert "requires v0.9.8+" in r.json()["detail"]

    def test_returns_composed_descriptor(self, client, monkeypatch, tmp_path):
        from backend import data_store
        from backend.engines.params import upsert_version_entry
        from backend.tests.audio_profile_fixtures import fake_audio_binaries

        store = data_store.DataStore(config_dir=str(tmp_path / "config"))
        monkeypatch.setattr(data_store, "_store", store)
        server, cli = fake_audio_binaries(tmp_path)
        store.add_engine_version(
            "audio_cpp",
            {
                "version": "v-live",
                "server_binary_path": server,
                "cli_binary_path": cli,
            },
        )
        store.set_active_engine_version("audio_cpp", "v-live")
        caps = _caps_from_loaders(V091_LIST_LOADERS_JSON)
        descriptor = compose_version_contract(
            caps,
            upstream={"openapi": FAKE_OPENAPI_CONTRACT, "schema": "audio-cpp.openapi/3.1"},
            version="v-live",
        )
        upsert_version_entry(
            store,
            "audio_cpp",
            "v-live",
            {
                "contract": descriptor,
                "contract_fingerprint": "c" * 64,
                "contract_changed": False,
                "capabilities": caps,
            },
        )
        r = client.get("/api/engines/audio_cpp/audio/contract")
        assert r.status_code == 200
        data = r.json()
        assert data["schema"] == DYNAMIC_CONTRACT_SCHEMA
        assert data["execution"] == "generic"
        assert data["engine_version"] == "v-live"
        assert data["contract_fingerprint"] == "c" * 64
        assert data["family_routing"]["omnivoice"]["operation_id"] == "speech"
        assert data["generic_studio_path"] == TASKS_RUN_ALIAS
        ids = {op["id"] for op in data["operations"]}
        assert "tasks_run" in ids
        assert "speech" in ids


class TestNoInternalOperationTable:
    """The strict v1 OpenAPI descriptor is the only operation source."""

    _REMOVED_MODULE = "backend.engines.audio_cpp.integration.contract_registry"
    _REMOVED_SYMBOLS = (
        "contract_registry",
        "operation_for_native_path",
        "operation_for_studio_path",
        "operation_for_task",
        "operation_by_id",
        "resolve_operation",
        "registry_descriptor",
        "defaults_key_for",
        "DEFAULTS_KEYS",
        "CONTRACT_SCHEMA",
        "OPERATIONS",
    )

    def test_registry_module_is_gone(self):
        assert importlib.util.find_spec(self._REMOVED_MODULE) is None

    def test_constants_module_has_no_operation_table(self):
        from backend.engines.audio_cpp.integration import constants

        for name in (*self._REMOVED_SYMBOLS, "Operation", "operations"):
            assert not hasattr(constants, name), name
        assert not set(constants.__all__) & set(self._REMOVED_SYMBOLS)

    def test_backend_sources_have_no_operation_table(self):
        """No module, helper, or table may reintroduce a Studio-owned operation map."""
        backend_root = Path(__file__).resolve().parents[1]
        self_path = Path(__file__).resolve()
        removed = re.compile(
            r"\b(?:" + "|".join(re.escape(name) for name in self._REMOVED_SYMBOLS) + r")\b"
        )
        offenders = []
        for source in sorted(backend_root.rglob("*.py")):
            if source.resolve() == self_path:
                continue
            match = removed.search(source.read_text(encoding="utf-8"))
            if match:
                offenders.append(f"{source.relative_to(backend_root)}: {match.group(0)}")
        assert offenders == []
