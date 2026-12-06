"""Engine-scoped audio extension surface (contract + community voices).

The historical ``/api/audio-cpp`` HTTP prefix is retired. The implementation
library (``backend.engines.audio_cpp.service``) stays importable; the router in
``backend/routes/engine_audio_extensions.py`` serves four operations under
``/api/engines/{engine_id}/audio/...`` with the same feature gate, engine
context, payloads and statuses.

Pins:

* payload/status equality with the still-callable library functions for the
  contract and all three community-voice paths (including error statuses);
* each request runs with the engine from the PATH, so two declarations use
  their own active version rows;
* unknown/non-audio engines answer the generic 404 before the gate;
* ``AUDIO_CPP_ENABLED`` off answers the unchanged gate 404 body;
* the retired prefix answers 404 for every old path and is absent from
  ``/openapi.json`` and from the mounted route table;
* the declared-extension drift guard validates the new mounted routes.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import pytest
from fastapi import HTTPException

ENGINE = "audio_cpp"
PREFIX = f"/api/engines/{ENGINE}/audio"
OTHER_AUDIO_ENGINE = "audio_alt"
FLAG_OFF_DETAIL = "The audio.cpp integration is disabled by AUDIO_CPP_ENABLED"

# Every path the retired router served (12 method+path operations over 10
# paths: build-settings and community-voices have two methods each).
RETIRED_PREFIX = "/api/audio-cpp"
RETIRED_PATHS = (
    "",
    "/status",
    "/contract",
    "/build-options",
    "/build-settings",
    "/build-source",
    "/update",
    "/check-updates",
    "/cancel",
    "/community-voices",
    "/community-voices/install",
)

EXTENSION_ROUTES = (
    ("get", "/contract"),
    ("get", "/community-voices"),
    ("post", "/community-voices/install"),
    ("delete", "/community-voices"),
)


# ── fixtures ─────────────────────────────────────────────────────────


@pytest.fixture()
def store(monkeypatch, tmp_path):
    from backend import data_store

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    return store


@pytest.fixture(autouse=True)
def isolate_voice_data(tmp_path, monkeypatch):
    from backend import reference_audio

    monkeypatch.setattr(reference_audio, "_data_root", lambda: str(tmp_path / "data"))


# ── helpers ──────────────────────────────────────────────────────────


def _seed_active_version(store, engine: str, version: str, **overrides) -> dict:
    row = {
        "version": version,
        "repository_source": "audio.cpp",
        **overrides,
    }
    store.add_engine_version(engine, row)
    store.set_active_engine_version(engine, version)
    return row


def _seed_contract(store, engine: str, version: str, marker: str) -> dict:
    from backend.engines.audio_cpp.integration import compose_version_contract
    from backend.engines.params import upsert_version_entry
    from backend.tests.audio_profile_fixtures import FAKE_OPENAPI_CONTRACT

    # Seed a real OpenAPI-derived v1 descriptor: the contract endpoint only
    # serves the strict schema, never a hand-written marker contract.
    descriptor = compose_version_contract(
        {},
        upstream={"openapi": FAKE_OPENAPI_CONTRACT, "schema": "audio-cpp.openapi/3.1"},
        source_path=marker,
        version=version,
    )
    upsert_version_entry(
        store,
        engine,
        version,
        {
            "contract": descriptor,
            "contract_fingerprint": marker,
            "contract_changed": False,
            "scanned_at": "2026-12-06T00:00:00Z",
        },
    )
    return descriptor


def _checkout(tmp_path):
    """A minimal active checkout with one demo voice and its transcript."""
    source = tmp_path / "audio.cpp" / "webui" / "native" / "demo_voices"
    source.mkdir(parents=True)
    (source / "demo_1_man.wav").write_bytes(b"RIFF....WAVE")
    (source / "prompt_text").write_bytes(b"demo_1_man|hello there\n")
    return tmp_path / "audio.cpp"


async def _library_result(
    fn: Callable[..., Any],
    *args: Any,
    engine: str = ENGINE,
) -> Tuple[int, Dict[str, Any]]:
    """Run the library function under *engine*'s context and normalize errors."""
    from backend.engines.audio_cpp import service as audio

    token = audio.set_engine_context(engine)
    try:
        try:
            return 200, await fn(*args)
        except HTTPException as exc:
            return exc.status_code, {"detail": exc.detail}
    finally:
        audio.reset_engine_context(token)


async def _assert_matches_library(
    client,
    method: str,
    url: str,
    fn: Callable[..., Any],
    *args: Any,
    normalize: Callable[[Dict[str, Any]], Dict[str, Any]] | None = None,
) -> Any:
    response = getattr(client, method)(url)
    status, body = await _library_result(fn, *args)
    actual = response.json()
    assert response.status_code == status, (url, response.text)
    if normalize is not None:
        actual, body = normalize(actual), normalize(body)
    assert actual == body
    return response


def _without_voice_timestamps(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the stat-derived ``modified_at`` install/rewrite timestamps.

    The HTTP call and the direct library call each copy the checkout, so the
    library's ``modified_at`` necessarily differs between the two runs; every
    other field is pinned byte-for-byte by the equality assertion.
    """
    return {
        **payload,
        "items": [
            {key: value for key, value in item.items() if key != "modified_at"}
            for item in payload.get("items", [])
        ],
    }


# ── payload/status equality with the implementation library ─────────


@pytest.mark.asyncio
async def test_contract_matches_the_library(client, store):
    from backend.engines.audio_cpp import service as audio
    from backend.engines.audio_cpp.integration import DYNAMIC_CONTRACT_SCHEMA

    _seed_active_version(store, ENGINE, "v-contract")
    _seed_contract(store, ENGINE, "v-contract", "descriptor-v1")

    response = await _assert_matches_library(
        client,
        "get",
        f"{PREFIX}/contract",
        audio.get_integration_contract,
    )

    body = response.json()
    assert body["engine_version"] == "v-contract"
    assert body["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert body["operation_source"] == "upstream"
    assert body["execution"] == "generic"
    assert body["spec_source"] == "descriptor-v1"
    assert body["contract_fingerprint"] == "descriptor-v1"


@pytest.mark.asyncio
async def test_contract_without_active_version_matches_the_library(client, store):
    from backend.engines.audio_cpp import service as audio

    response = await _assert_matches_library(
        client,
        "get",
        f"{PREFIX}/contract",
        audio.get_integration_contract,
    )

    assert response.status_code == 409
    assert "requires v0.9.8+" in response.json()["detail"]


@pytest.mark.asyncio
async def test_community_voices_listing_matches_the_library(client, store):
    from backend.engines.audio_cpp import service as audio

    response = await _assert_matches_library(
        client,
        "get",
        f"{PREFIX}/community-voices",
        audio.get_community_voices,
    )

    body = response.json()
    assert body["installed"] is False
    assert body["items"] == []
    assert body["source"]["repository"] == "https://github.com/0xShug0/audio.cpp"


@pytest.mark.asyncio
async def test_community_voices_install_matches_the_library(client, store, monkeypatch, tmp_path):
    from backend.engines.audio_cpp import service as audio

    checkout = _checkout(tmp_path)
    _seed_active_version(store, ENGINE, "v-voices", source_path=str(checkout))
    monkeypatch.setattr("backend.proxy.control.mark_runtime_changed", lambda: None)

    response = await _assert_matches_library(
        client,
        "post",
        f"{PREFIX}/community-voices/install",
        audio.install_community_voices,
        normalize=_without_voice_timestamps,
    )

    body = response.json()
    assert body["installed"] is True
    assert [item["id"] for item in body["items"]] == ["demo_1_man"]
    assert body["items"][0]["reference_text"] == "hello there"


@pytest.mark.asyncio
async def test_community_voices_install_error_matches_the_library(client, store, monkeypatch):
    from backend.engines.audio_cpp import service as audio

    _seed_active_version(store, ENGINE, "v-no-checkout")
    monkeypatch.setattr("backend.proxy.control.mark_runtime_changed", lambda: None)

    response = await _assert_matches_library(
        client,
        "post",
        f"{PREFIX}/community-voices/install",
        audio.install_community_voices,
    )

    assert response.status_code == 502
    assert "No demo voices found" in response.json()["detail"]


@pytest.mark.asyncio
async def test_community_voices_remove_matches_the_library(client, store, monkeypatch, tmp_path):
    from backend.audio.community_voices import install_community_voices
    from backend.engines.audio_cpp import service as audio

    checkout = _checkout(tmp_path)
    _seed_active_version(store, ENGINE, "v-voices", source_path=str(checkout))
    await install_community_voices(source_root=str(checkout))
    monkeypatch.setattr("backend.proxy.control.mark_runtime_changed", lambda: None)

    response = await _assert_matches_library(
        client,
        "delete",
        f"{PREFIX}/community-voices",
        audio.remove_community_voices,
    )

    assert response.status_code == 200
    assert response.json()["installed"] is False


# ── engine context isolation ────────────────────────────────────────


def test_each_engine_uses_its_own_active_row(client, store, monkeypatch, tmp_path):
    from backend.engines.audio_cpp.integration import DYNAMIC_CONTRACT_SCHEMA
    from backend.routes import engine_audio_extensions

    monkeypatch.setattr(
        engine_audio_extensions,
        "audio_engine_ids",
        lambda: (ENGINE, OTHER_AUDIO_ENGINE),
    )
    _seed_active_version(store, ENGINE, "v-one")
    _seed_active_version(store, OTHER_AUDIO_ENGINE, "v-two")
    _seed_contract(store, ENGINE, "v-one", "marker-one")
    _seed_contract(store, OTHER_AUDIO_ENGINE, "v-two", "marker-two")

    first = client.get(f"/api/engines/{ENGINE}/audio/contract")
    second = client.get(f"/api/engines/{OTHER_AUDIO_ENGINE}/audio/contract")

    assert first.status_code == second.status_code == 200
    assert first.json()["engine_version"] == "v-one"
    assert second.json()["engine_version"] == "v-two"
    assert first.json()["schema"] == second.json()["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert first.json()["spec_source"] == "marker-one"
    assert second.json()["spec_source"] == "marker-two"


def test_community_voices_read_the_path_engine_active_row(client, store, monkeypatch, tmp_path):
    from backend.routes import engine_audio_extensions

    monkeypatch.setattr(
        engine_audio_extensions,
        "audio_engine_ids",
        lambda: (ENGINE, OTHER_AUDIO_ENGINE),
    )
    _seed_active_version(store, ENGINE, "v-one", source_path=str(tmp_path / "one"))
    _seed_active_version(store, OTHER_AUDIO_ENGINE, "v-two", source_path=str(tmp_path / "two"))

    observed = []

    def fake_status(*, source_root=""):
        observed.append(source_root)
        return {"source_root": source_root}

    monkeypatch.setattr("backend.audio.community_voices.library_status", fake_status)

    first = client.get(f"/api/engines/{ENGINE}/audio/community-voices")
    second = client.get(f"/api/engines/{OTHER_AUDIO_ENGINE}/audio/community-voices")

    assert first.json() == {"source_root": str(tmp_path / "one")}
    assert second.json() == {"source_root": str(tmp_path / "two")}
    assert observed == [str(tmp_path / "one"), str(tmp_path / "two")]


# ── unknown / non-audio engines ──────────────────────────────────────


@pytest.mark.parametrize("engine_id", ["llama_cpp", "not-an-engine"])
@pytest.mark.parametrize(("method", "suffix"), EXTENSION_ROUTES)
def test_unknown_or_non_audio_engine_answers_404(client, engine_id, method, suffix):
    response = getattr(client, method)(f"/api/engines/{engine_id}/audio{suffix}")
    assert response.status_code == 404
    assert response.json() == {"detail": f"Unknown engine: {engine_id}"}


# ── feature gate ────────────────────────────────────────────────────


@pytest.mark.parametrize(("method", "suffix"), EXTENSION_ROUTES)
def test_flag_off_answers_the_unchanged_gate_404(client, monkeypatch, method, suffix):
    monkeypatch.setenv("AUDIO_CPP_ENABLED", "false")
    response = getattr(client, method)(f"{PREFIX}{suffix}")
    assert response.status_code == 404
    assert response.json() == {"detail": FLAG_OFF_DETAIL}


# ── route table / OpenAPI / drift guard ─────────────────────────────


def test_new_extension_routes_are_documented(client):
    paths = client.get("/openapi.json").json()["paths"]
    for method, suffix in EXTENSION_ROUTES:
        path = f"/api/engines/{{engine_id}}/audio{suffix}"
        assert path in paths, path
        assert method in paths[path], (path, method)


def test_retired_audio_prefix_is_404_and_absent_from_openapi(client):
    from backend.main import app

    paths = client.get("/openapi.json").json()["paths"]
    assert [path for path in paths if path.startswith(RETIRED_PREFIX)] == []

    mounted = [
        str(getattr(route, "path", ""))
        for route in app.routes
        if str(getattr(route, "path", "")).startswith(RETIRED_PREFIX)
    ]
    assert mounted == []

    # Path-level absence for every retired route. The SPA catch-all (when a
    # production bundle is present) may answer a non-GET method with 405 rather
    # than 404, so GET is the portable probe; the route-table assertion above
    # proves no method survived.
    for suffix in RETIRED_PATHS:
        response = client.get(f"{RETIRED_PREFIX}{suffix}")
        assert response.status_code == 404, (suffix, response.status_code)


def test_declared_extensions_are_served_by_the_mounted_surfaces():
    from backend.engines.definitions.extensions import assert_extensions_served
    from backend.routes import engine_audio_extensions, engine_lifecycle

    prefixes = ("/{engine_id}/audio", "/{engine_id}")
    audio_routes = list(engine_audio_extensions.router.routes)
    routes = [*audio_routes, *engine_lifecycle.router.routes]
    assert_extensions_served(ENGINE, routes, prefixes=prefixes)

    # A drifted declaration still fails import/startup: dropping the contract
    # route must make the shared guard reject the declared surface.
    missing_contract = [
        route
        for route in audio_routes
        if getattr(route, "path", "") != "/{engine_id}/audio/contract"
    ]
    with pytest.raises(RuntimeError, match="not served"):
        assert_extensions_served(
            ENGINE,
            [*missing_contract, *engine_lifecycle.router.routes],
            prefixes=prefixes,
        )
