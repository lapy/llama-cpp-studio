"""CI smoke: activate fixture + speech/ASR through Studio proxy proxy paths.

Does not require a live Studio proxy process.
"""

from __future__ import annotations

from backend import data_store
import backend.proxy.commands as swap_config
from backend.audio.request_policy import build_request_policy
from backend.engines.scan.scanner import compute_audio_cpp_capability_delta
from backend.tests.audio_profile_fixtures import fake_audio_binaries


def test_activate_fixture_persists_capability_delta_shape():
    previous = {
        "capabilities": {"families": ["omnivoice"], "tasks": ["tts"]},
    }
    current = {
        "capabilities": {
            "families": ["omnivoice", "qwen3_asr"],
            "tasks": ["tts", "asr"],
        },
    }
    delta = compute_audio_cpp_capability_delta(previous, current)
    assert delta["added_families"] == ["qwen3_asr"]
    assert delta["added_tasks"] == ["asr"]
    assert delta["removed_families"] == []
    assert delta["removed_tasks"] == []


def test_activate_api_fixture_exposes_delta_and_affected_models(client, monkeypatch, tmp_path):
    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    server_path, cli_path = fake_audio_binaries(tmp_path)
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "smoke-v1",
            "server_binary_path": server_path,
            "cli_binary_path": cli_path,
            "repository_source": "audio.cpp",
        },
    )
    store.add_model(
        {
            "id": "audio-omnivoice-smoke",
            "name": "OmniVoice Smoke",
            "family": "omnivoice",
            "compatible_engines": ["audio_cpp"],
            "config": {
                "engine": "audio_cpp",
                "engines": {
                    "audio_cpp": {"family": "omnivoice", "task": "tts"},
                },
            },
        }
    )

    from backend.engines.params import upsert_version_entry

    upsert_version_entry(
        store,
        "audio_cpp",
        "smoke-v1",
        {
            "contract_fingerprint": "0" * 64,
            "contract_changed": False,
            "capabilities": {"families": ["old"], "tasks": ["tts"]},
        },
    )

    def fake_scan(store_obj, engine, row):
        entry = {
            "contract_fingerprint": "s" * 64,
            "previous_contract_fingerprint": "0" * 64,
            "contract_changed": True,
            "capabilities": {
                "families": ["omnivoice", "qwen3_asr"],
                "tasks": ["tts", "asr"],
                "discovery_source": "json",
            },
            "capability_delta": {
                "added_families": ["omnivoice", "qwen3_asr"],
                "removed_families": ["old"],
                "added_tasks": ["asr"],
                "removed_tasks": [],
            },
        }
        upsert_version_entry(store_obj, "audio_cpp", "smoke-v1", entry)
        return entry

    monkeypatch.setattr(
        "backend.engines.scan.scanner.scan_engine_version",
        fake_scan,
    )
    monkeypatch.setattr(
        "backend.proxy.control.mark_runtime_changed",
        lambda: None,
    )

    class FakeSwap:
        async def start_proxy(self):
            return None

    monkeypatch.setattr(
        "backend.proxy.control.get_proxy_controller",
        lambda: FakeSwap(),
    )

    r = client.post(
        "/api/engines/audio_cpp/versions/smoke-v1/activate",
        json={"background": False},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["capability_delta"]["added_tasks"] == ["asr"]
    assert any(m["id"] == "audio-omnivoice-smoke" for m in data["affected_models"])

    status = client.get("/api/engines/audio_cpp/status")
    assert status.status_code == 200
    body = status.json()
    assert body["contract_changed"] is True
    assert "omnivoice" in body["families"]
    assert "asr" in body["tasks"]


def test_speech_model_routes_through_the_generic_task_route():
    policy = build_request_policy(
        task="tts",
        family="omnivoice",
        inspection={"family": "omnivoice", "tasks": [{"task": "tts"}]},
    )
    # OpenAPI-capable audio.cpp executes every task through tasks_run; the
    # specialized inspect endpoint is metadata, not a request target.
    assert policy["api_endpoint"] == "/v1/tasks/run"
    assert policy["studio_path"] == "/audioapi/v1/tasks/run"
    assert policy["operation_id"] == "tasks_run"
    assert policy["request_defaults_key"] == "task_defaults"

    filters, _aliases = swap_config.request_filters_and_aliases(
        stable_id="audio-omnivoice-smoke",
        config={
            "engine": "audio_cpp",
            "family": "omnivoice",
            "task": "tts",
            "task_defaults": {"instructions": "warm narrator"},
        },
    )
    assert filters["setParams"]["instructions?"] == "warm narrator"
    assert policy["api_endpoint"].startswith("/v1/tasks/")


def test_asr_model_routes_through_the_generic_task_route():
    policy = build_request_policy(
        task="asr",
        family="qwen3_asr",
        inspection={"family": "qwen3_asr", "tasks": [{"task": "asr"}]},
    )
    assert policy["api_endpoint"] == "/v1/tasks/run"
    assert policy["request_defaults_key"] == "task_defaults"

    filters, _aliases = swap_config.request_filters_and_aliases(
        stable_id="audio-asr-smoke",
        config={
            "engine": "audio_cpp",
            "family": "qwen3_asr",
            "task": "asr",
            "task_defaults": {"language": "en"},
        },
    )
    assert filters["setParams"]["language?"] == "en"


def test_smoke_generic_tasks_use_native_proxy_audioapi_route():
    """Generic tasks advertise both the native path and the Studio proxy alias."""
    policy = build_request_policy(
        task="vad",
        family="silero_vad",
        inspection={"family": "silero_vad", "tasks": [{"task": "vad"}]},
    )
    assert policy["api_endpoint"] == "/v1/tasks/run"
    assert policy["studio_path"] == "/audioapi/v1/tasks/run"
    assert policy["api_endpoint"] != "/v1/audio/speech"
    assert policy["api_endpoint"] != "/v1/audio/transcriptions"
