"""Compatibility floor/ceiling for OpenAPI-capable audio.cpp versions.

Covers the dependency-free version parser, the supported/unsupported/unknown
boundaries, and the API fields the backend surfaces (status, contract, and the
version rows the Engines UI reads). The OpenAPI 3.1 contract seam is covered by
``test_audio_cpp_openapi_contract.py``.
"""

from __future__ import annotations

import stat

import pytest

from backend.engines.audio_cpp.compatibility import (
    MINIMUM_ENGINE_VERSION,
    VALIDATED_ENGINE_VERSION,
    compatibility_fields,
    engine_compatibility,
    parse_engine_version,
)
from backend.engines.audio_cpp.integration import DYNAMIC_CONTRACT_SCHEMA


def _install_temp_store(monkeypatch, tmp_path):
    from backend import data_store

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    return store


@pytest.fixture
def store(client, monkeypatch, tmp_path):
    """An isolated store, matching the pattern in test_audio_cpp_versions_api."""
    return _install_temp_store(monkeypatch, tmp_path)


def _executable(path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def _add_audio_version(store, tmp_path, version: str, **overrides):
    binaries = tmp_path / "binaries" / version.replace("/", "-")
    binaries.mkdir(parents=True, exist_ok=True)
    server = _executable(binaries / "audiocpp_server", "#!/bin/sh\nexit 0\n")
    cli = _executable(binaries / "audiocpp_cli", "#!/bin/sh\nexit 0\n")
    store.update_engine_build_settings(
        "audio_cpp",
        {
            "tracking_ref": "main",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "backend": "cpu",
        },
    )
    row = {
        "version": version,
        "server_binary_path": server,
        "cli_binary_path": cli,
        "repository_source": "audio.cpp",
        **overrides,
    }
    store.add_engine_version("audio_cpp", row)
    store.set_active_engine_version("audio_cpp", version)
    return row


# ---------------------------------------------------------------------------
# Version parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("v0.9.5", "0.9.5"),
        ("release-0.9.4", "0.9.4"),
        ("0.9.3", "0.9.3"),
        ("V0.9.2", "0.9.2"),
        (" release-0.5.1 ", "0.5.1"),
        ("v0.9.5-cuda", "0.9.5"),
        ("release-0.9.4+local", "0.9.4"),
        ("v0.2.0-windows-prebuilt", "0.2.0"),
        ("release-0.9", "0.9.0"),
    ],
)
def test_parse_engine_version_spellings(raw, expected):
    assert parse_engine_version(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "main",
        "master",
        "source-main-1730000000",
        "linux-cpu-local",
        "a" * 40,
        "deadbeef",
        "release-",
        "v0.9.5.1",
        "release-0.9.4.1",
    ],
)
def test_parse_engine_version_rejects_non_releases(raw):
    assert parse_engine_version(raw) is None


# ---------------------------------------------------------------------------
# Ceiling boundaries
# ---------------------------------------------------------------------------


def test_validated_floor_is_pinned():
    # Changing the floor is a compatibility decision: update this pin, the
    # durable matrix, and the release the OpenAPI seam was actually exercised on.
    assert VALIDATED_ENGINE_VERSION == "0.9.8"
    assert MINIMUM_ENGINE_VERSION == "0.9.8"


def test_openapi_capable_floor_is_supported():
    for raw in ("v0.9.8", "release-0.9.8", "0.9.8", "v0.9.8-cuda"):
        compat = engine_compatibility(raw)
        assert compat["supported"] is True, raw
        assert compat["status"] == "supported"
        assert compat["validated_through"] == VALIDATED_ENGINE_VERSION
        assert VALIDATED_ENGINE_VERSION in compat["note"]


def test_engine_newer_than_the_ceiling_is_unsupported():
    for raw in ("v0.9.9", "release-0.9.9", "v0.10.0", "v0.10.0-cuda"):
        compat = engine_compatibility(raw)
        assert compat["supported"] is False, raw
        assert compat["status"] == "unsupported"
        assert VALIDATED_ENGINE_VERSION in compat["note"]


def test_engine_older_than_openapi_floor_is_unsupported():
    for raw in ("release-0.5.1", "v0.9.5", "release-0.9.4", "v0.9.1"):
        compat = engine_compatibility(raw)
        assert compat["supported"] is False, raw
        assert compat["status"] == "unsupported"
        assert "OpenAPI" in compat["note"]
        assert MINIMUM_ENGINE_VERSION in compat["note"]


def test_unknown_engine_is_neither_supported_nor_unsupported():
    for raw in ("main", "source-main-1730000000", "a" * 40, None, ""):
        compat = engine_compatibility(raw)
        assert compat["supported"] is None, raw
        assert compat["status"] == "unknown", raw
        assert compat["validated_through"] == VALIDATED_ENGINE_VERSION
        assert compat["note"]


def test_compatibility_fields_are_api_shaped():
    fields = compatibility_fields("v0.10.0")
    assert fields["validated_through"] == VALIDATED_ENGINE_VERSION
    assert fields["engine_supported"] is False
    assert VALIDATED_ENGINE_VERSION in fields["engine_compat_note"]
    assert "engine_version" not in fields


# ---------------------------------------------------------------------------
# Backend surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "expected_supported"),
    [
        ("v0.9.8", True),
        ("release-0.9.5", False),
        ("v0.9.3", False),
        ("v0.10.0", False),
        ("source-main-1730000000", None),
    ],
)
def test_status_reports_engine_compatibility(client, store, tmp_path, version, expected_supported):
    _add_audio_version(store, tmp_path, version)

    r = client.get("/api/engines/audio_cpp/status")
    assert r.status_code == 200
    data = r.json()
    assert data["engine_version"] == version
    assert data["validated_through"] == VALIDATED_ENGINE_VERSION
    assert data["engine_supported"] is expected_supported
    assert data["engine_compat_note"]
    assert data["upstream_contract_available"] is False


def test_status_without_active_engine_is_unknown(client, store, monkeypatch):
    monkeypatch.setattr(
        "backend.engines.audio_cpp.tracking.resolve_bootstrap_tracking_ref",
        lambda: "main",
    )

    r = client.get("/api/engines/audio_cpp/status")
    assert r.status_code == 200
    data = r.json()
    assert data["installed"] is False
    assert data["active"] is None
    assert data["engine_version"] is None
    assert data["validated_through"] == VALIDATED_ENGINE_VERSION
    assert data["engine_supported"] is None
    assert "unknown" in data["engine_compat_note"].lower()


def test_contract_reports_engine_compatibility(client, store, tmp_path, monkeypatch):
    _add_audio_version(store, tmp_path, "v0.10.0")
    descriptor = {
        "schema": DYNAMIC_CONTRACT_SCHEMA,
        "operation_source": "upstream",
        "execution": "generic",
        "operations": [],
        "task_routing": {},
        "families": [],
        "family_routing": {},
        "drift_warnings": [],
        "upstream_contract": True,
        "upstream_openapi": {"schema": "3.1.0"},
        "descriptor_fingerprint": "a" * 64,
    }
    monkeypatch.setattr(
        "backend.engines.audio_cpp.service.get_version_entry",
        lambda *_args, **_kwargs: {
            "contract": descriptor,
            "contract_fingerprint": "f" * 64,
            "contract_changed": False,
            "scanned_at": "2026-11-21T00:00:00Z",
        },
    )

    r = client.get("/api/engines/audio_cpp/audio/contract")
    assert r.status_code == 200
    data = r.json()
    assert data["engine_version"] == "v0.10.0"
    assert data["validated_through"] == VALIDATED_ENGINE_VERSION
    assert data["engine_supported"] is False
    assert VALIDATED_ENGINE_VERSION in data["engine_compat_note"]
    assert data["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert data["contract_fingerprint"] == "f" * 64


def test_contract_without_active_engine_still_returns_409(client, store):
    r = client.get("/api/engines/audio_cpp/audio/contract")
    assert r.status_code == 409
    assert "requires v0.9.8+" in r.json()["detail"]


def test_version_rows_expose_engine_compatibility(client, store, tmp_path):
    _add_audio_version(store, tmp_path, "v0.10.0")

    r = client.get("/api/engine-versions")
    assert r.status_code == 200
    row = next(item for item in r.json() if item["id"] == "audio_cpp:v0.10.0")
    assert row["engine_version"] == "v0.10.0"
    assert row["validated_through"] == VALIDATED_ENGINE_VERSION
    assert row["engine_supported"] is False
    assert VALIDATED_ENGINE_VERSION in row["engine_compat_note"]
