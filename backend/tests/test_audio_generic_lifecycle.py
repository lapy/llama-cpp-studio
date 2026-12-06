"""Generic ``/api/engines/{engine_id}`` audio.cpp lifecycle pins.

Audio.cpp's HTTP surface is the generic engine lifecycle
(``routes/engine_lifecycle.py``) backed by the record
``backend/engines/audio_cpp/generic_lifecycle.py`` registers, plus the typed
extension router (``routes/engine_audio_extensions.py``) for contract and
community voices. The implementation library remains
``backend/engines/audio_cpp/service.py``; the retired legacy prefix is pinned absent in
``test_engine_audio_extensions.py``.

The pins below cover:

* the ``GET /api/engines`` descriptor advertises the record and exactly the
  verbs it serves (no engine-wide ``remove``, no ``scan``);
* every served verb answers on the generic surface — status, check-updates,
  build-settings (GET+PUT), build-options, install (accept + error),
  install-source and cancel (accept + error). Every network and build seam is
  stubbed, so the payloads are deterministic;
* version list/actions ride the relaxed registered-engine gate: list rows are
  the shared rows, and activate/delete/sync/retry/build-config reach the same
  audio/shared implementations;
* ``AUDIO_CPP_ENABLED`` off fails every generic verb closed (404), with the
  descriptor disabled;
* the engine-wide ``remove`` audio does not serve answers 405 instead of a
  faked success.
"""

from __future__ import annotations

import pytest

from backend.tests.audio_profile_fixtures import fake_audio_binaries

AUDIO_ENGINE = "audio_cpp"
GENERIC_PREFIX = f"/api/engines/{AUDIO_ENGINE}"
FLAG_OFF_DETAIL = "The audio.cpp integration is disabled by AUDIO_CPP_ENABLED"

# The exact generic-surface verbs the audio record serves, in descriptor order.
SERVED_VERBS = [
    "check-updates",
    "status",
    "build-settings",
    "build-options",
    "install",
    "install-source",
    "cancel",
]

# One request per served verb, used by the feature-gate pins.
SERVED_VERB_REQUESTS = [
    ("get", f"{GENERIC_PREFIX}/status", {}),
    ("get", f"{GENERIC_PREFIX}/check-updates", {}),
    ("get", f"{GENERIC_PREFIX}/build-settings", {}),
    ("put", f"{GENERIC_PREFIX}/build-settings", {"json": {}}),
    ("get", f"{GENERIC_PREFIX}/build-options", {}),
    ("post", f"{GENERIC_PREFIX}/install", {"json": {}}),
    ("post", f"{GENERIC_PREFIX}/install-source", {"json": {}}),
    ("post", f"{GENERIC_PREFIX}/cancel", {"json": {}}),
]


# ── fixtures ──────────────────────────────────────────────────────────


@pytest.fixture()
def store(monkeypatch, tmp_path):
    from backend import data_store

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    return store


@pytest.fixture()
def audio_store(store):
    """Store with tracking settings persisted (no GitHub bootstrap lookup)."""
    store.update_engine_build_settings(
        AUDIO_ENGINE,
        {
            "tracking_ref": "main",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
        },
    )
    return store


def _audio_row(version: str = "source-release-0.2", **overrides):
    row = {
        "version": version,
        "type": "source",
        "install_type": "source",
        "source_ref": "release-0.2",
        "source_ref_type": "release",
        "source_branch": "release-0.2",
        "source_commit": "1" * 40,
        "source_repo": "https://example.test/audio.cpp.git",
        "repository_source": "audio.cpp",
        "build_status": "ready",
        "build_config": {"backend": "cpu", "cuda": False},
    }
    row.update(overrides)
    return row


def _stub_audio_build(monkeypatch, payloads=None):
    """Stub the GitHub tip lookup and the build spawn (no network, no task)."""
    from backend.engines.audio_cpp import service as audio

    calls = payloads if payloads is not None else []

    async def fake_latest(ref, repository_url=None):
        return {
            "sha": "a" * 40,
            "html_url": "https://example.test/commit/aaaa",
            "ref": ref,
            "repository": "0xShug0/audio.cpp",
        }

    async def fake_schedule(payload):
        calls.append(payload)
        return {
            "message": "Building audio.cpp main",
            "task_id": "build-1",
            "status": "started",
            "version_name": "source-main-1",
            "source_ref": payload.get("source_ref"),
        }

    monkeypatch.setattr(audio, "_latest_upstream", fake_latest)
    monkeypatch.setattr(audio, "_schedule_build", fake_schedule)
    return calls


# ── descriptor / registration ────────────────────────────────────────


def test_descriptor_advertises_exactly_the_served_verbs(client):
    engines = {entry["id"]: entry for entry in client.get("/api/engines").json()["engines"]}
    audio = engines[AUDIO_ENGINE]

    assert audio["generic_lifecycle"] is True
    assert audio["generic_verbs"] == SERVED_VERBS
    assert "remove" not in audio["generic_verbs"]
    assert "scan" not in audio["generic_verbs"]
    assert audio["prefer_source_install"] is False
    assert audio["build_options"] is True
    assert audio["version_actions"] == [
        "activate",
        "delete",
        "sync",
        "retry",
        "build-config",
    ]
    # The llama-family binary verify probe does not apply to audio.cpp.
    assert "verify" not in audio["version_actions"]


def test_registration_is_idempotent_and_flag_gated(monkeypatch):
    from backend.engines.audio_cpp import generic_lifecycle
    from backend.routes import engine_versions as ev

    # Isolate the registry: registration must create one record for audio.cpp.
    monkeypatch.setattr(ev, "LIFECYCLE", {})
    assert generic_lifecycle.register_audio_lifecycle() == [AUDIO_ENGINE]

    record = ev.LIFECYCLE[AUDIO_ENGINE]
    # Verb overrides only: no installer / update source to fall back to.
    assert record.get_installer is None
    assert record.update_source is None
    assert set(record.verbs) == {
        "status",
        "check_updates",
        "get_build_settings",
        "save_build_settings",
        "install",
        "install_source",
        "cancel",
        "build_options",
    }
    assert ev.generic_verb_names(record) == SERVED_VERBS

    # A second registration (startup/lifespan) keeps the ONE record.
    assert generic_lifecycle.register_audio_lifecycle() == []
    assert ev.LIFECYCLE[AUDIO_ENGINE] is record

    # A process booted with the kill switch off registers nothing at all.
    monkeypatch.setattr(ev, "LIFECYCLE", {})
    monkeypatch.setenv("AUDIO_CPP_ENABLED", "false")
    assert generic_lifecycle.register_audio_lifecycle() == []
    assert ev.LIFECYCLE == {}


# ── generic-surface payloads ─────────────────────────────────────────


def test_status_payload(client, audio_store, tmp_path):
    server, cli = fake_audio_binaries(tmp_path)
    audio_store.add_engine_version(
        AUDIO_ENGINE,
        _audio_row(
            server_binary_path=server,
            cli_binary_path=cli,
            source_commit="2" * 40,
        ),
    )
    audio_store.set_active_engine_version(AUDIO_ENGINE, "source-release-0.2")

    response = client.get(f"{GENERIC_PREFIX}/status")

    body = response.json()
    assert body["active"]["version"] == "source-release-0.2"
    assert body["runnable"] is True


def test_check_updates_payload(client, audio_store, monkeypatch):
    from backend.engines.audio_cpp import service as audio

    seen_refs = []

    async def fake_latest(ref, repository_url=None):
        seen_refs.append((ref, repository_url))
        return {
            "sha": "f" * 40,
            "html_url": "https://example.test/commit/ffff",
            "ref": ref,
            "repository": "0xShug0/audio.cpp",
        }

    monkeypatch.setattr(audio, "_latest_upstream", fake_latest)

    response = client.get(f"{GENERIC_PREFIX}/check-updates")

    body = response.json()
    assert body["tracking_ref"] == "main"
    assert body["update_channel"] == "branch"
    assert body["latest_version"] == "f" * 40
    # The generic verb runs the audio flow once with the stored repo/ref.
    assert seen_refs == [("main", "https://github.com/0xShug0/audio.cpp.git")]


def test_build_settings_round_trip(client, audio_store):
    first = client.get(f"{GENERIC_PREFIX}/build-settings")
    assert first.status_code == 200

    saved = client.put(
        f"{GENERIC_PREFIX}/build-settings",
        json={"tracking_ref": "release-0.3", "cuda": True, "jobs": 4},
    )
    assert saved.status_code == 200
    assert saved.json()["tracking_ref"] == "release-0.3"
    assert saved.json()["cuda"] is True
    assert saved.json()["backend"] == "cuda"
    assert saved.json()["jobs"] == 4

    persisted = client.get(f"{GENERIC_PREFIX}/build-settings")
    assert persisted.status_code == 200
    assert persisted.json() == saved.json()


def test_build_settings_validation_error(client, audio_store):
    response = client.put(f"{GENERIC_PREFIX}/build-settings", json={"vulkan": True})
    assert response.status_code == 422
    assert "vulkan" in response.json()["detail"]


def test_build_options_serve_the_audio_catalog(client, audio_store):
    response = client.get(f"{GENERIC_PREFIX}/build-options")
    assert response.status_code == 200

    body = response.json()
    # The audio catalog, not the shared llama-family CMake catalog.
    assert body["engine"] == AUDIO_ENGINE
    assert "supported_backends" in body
    assert body["defaults"]["backend"] == "cpu"
    assert any(category["id"] == "backends" for category in body["categories"])


def test_install_accept(client, audio_store, monkeypatch):
    calls = _stub_audio_build(monkeypatch)

    response = client.post(f"{GENERIC_PREFIX}/install", json={})

    assert response.status_code == 200
    assert response.json()["task_id"] == "build-1"
    assert len(calls) == 1
    assert calls[0]["source_ref"] == "main"


def test_install_error_mapping(client, audio_store, monkeypatch):
    from fastapi import HTTPException

    from backend.engines.audio_cpp import service as audio

    async def failing_latest(ref, repository_url=None):
        raise HTTPException(status_code=502, detail="GitHub request failed: boom")

    monkeypatch.setattr(audio, "_latest_upstream", failing_latest)

    response = client.post(f"{GENERIC_PREFIX}/install", json={})

    assert response.status_code == 502
    assert response.json() == {"detail": "GitHub request failed: boom"}


def test_install_source_accept(client, audio_store, monkeypatch):
    calls = _stub_audio_build(monkeypatch)

    response = client.post(
        f"{GENERIC_PREFIX}/install-source",
        json={"source_ref": "main"},
    )

    assert response.status_code == 200
    assert len(calls) == 1
    assert calls[0]["source_ref"] == "main"


def test_cancel_accept_and_error_mapping(client, audio_store):
    missing = client.post(f"{GENERIC_PREFIX}/cancel", json={})
    assert missing.status_code == 400
    assert missing.json() == {"detail": "task_id is required"}

    unknown = client.post(f"{GENERIC_PREFIX}/cancel", json={"task_id": "not-a-build"})
    assert unknown.status_code == 200
    assert unknown.json() == {"ok": False, "message": "Unknown build task."}


def test_engine_wide_remove_is_not_served(client):
    from backend.routes import engine_versions as ev

    response = client.post(f"{GENERIC_PREFIX}/remove", json={})
    assert response.status_code == 405
    assert response.json() == {"detail": "remove is not available for engine 'audio_cpp'"}
    assert "remove" not in ev.generic_verb_names(ev.LIFECYCLE[AUDIO_ENGINE])


# ── version list / actions ───────────────────────────────────────────


def test_version_list_is_the_shared_audio_rows(client, store, monkeypatch):
    # No on-disk orphan discovery: this test pins the stored rows only, so a
    # leftover build directory from another test can never add a row.
    import backend.engines.llama_cpp.build_service as lv

    monkeypatch.setattr(lv, "collect_orphan_engine_rows", lambda _store: [])

    store.add_engine_version(AUDIO_ENGINE, _audio_row("source-release-0.2"))
    store.add_engine_version(AUDIO_ENGINE, _audio_row("source-release-0.3"))
    store.set_active_engine_version(AUDIO_ENGINE, "source-release-0.3")

    canonical = client.get("/api/engine-versions").json()
    generic = client.get(f"{GENERIC_PREFIX}/versions")

    assert generic.status_code == 200
    rows = generic.json()
    assert [row["id"] for row in rows] == [
        f"{AUDIO_ENGINE}:source-release-0.2",
        f"{AUDIO_ENGINE}:source-release-0.3",
    ]
    assert rows == [
        row for row in canonical if str(row.get("id", "")).startswith(f"{AUDIO_ENGINE}:")
    ]
    assert [row["is_active"] for row in rows] == [False, True]
    assert {row["repository_source"] for row in rows} == {"audio.cpp"}


def test_version_activate_delegates(client, store, monkeypatch):
    import backend.engines.activation as activation

    calls = []

    async def fake_activate(engine, version, **kwargs):
        calls.append((engine, version, dict(kwargs.get("payload") or {})))
        return {"message": f"Activated {engine} version {version}"}

    monkeypatch.setattr(activation, "activate_engine_version", fake_activate)
    store.add_engine_version(AUDIO_ENGINE, _audio_row())

    response = client.post(
        f"{GENERIC_PREFIX}/versions/{AUDIO_ENGINE}:source-release-0.2/activate",
        json={"background": False},
    )

    assert response.status_code == 200
    assert response.json() == {"message": "Activated audio_cpp version source-release-0.2"}
    assert calls == [
        (
            AUDIO_ENGINE,
            "source-release-0.2",
            {"version_id": "audio_cpp:source-release-0.2", "background": False},
        )
    ]


def test_version_delete_forwards_the_path_and_flags(client, store, monkeypatch):
    import backend.engines.llama_cpp.build_service as lv

    calls = []

    async def fake_remove(
        store_arg, entry, engine, version_str, registered, *, retire_references=False
    ):
        calls.append((engine, version_str, registered, retire_references))
        return {"message": f"Deleted version {version_str}"}

    monkeypatch.setattr(lv, "_remove_engine_version", fake_remove)
    store.add_engine_version(AUDIO_ENGINE, _audio_row())

    response = client.delete(
        f"{GENERIC_PREFIX}/versions/source-release-0.2",
        params={"retire_launch_references": "true"},
    )

    assert response.status_code == 200
    assert response.json() == {"message": "Deleted version source-release-0.2"}
    assert calls == [(AUDIO_ENGINE, "source-release-0.2", True, True)]


def test_version_sync_delegates_to_the_audio_scheduler(client, store, monkeypatch):
    from backend.engines.audio_cpp import service as audio

    calls = []

    async def fake_sync(version_entry, branch, build_config):
        calls.append((version_entry.get("version"), branch, build_config.backend))
        return {
            "message": "syncing",
            "task_id": "sync-1",
            "status": "started",
            "sync": True,
            "source_ref": branch,
        }

    monkeypatch.setattr(audio, "schedule_audio_cpp_sync", fake_sync)
    store.add_engine_version(AUDIO_ENGINE, _audio_row())

    response = client.post(f"{GENERIC_PREFIX}/versions/source-release-0.2/sync", json={})

    assert response.status_code == 200
    assert response.json()["task_id"] == "sync-1"
    assert calls == [("source-release-0.2", "release-0.2", "cpu")]


def test_version_retry_delegates_to_the_audio_scheduler(client, store, monkeypatch):
    from backend.engines.audio_cpp import service as audio

    calls = []

    async def fake_retry(version_entry):
        calls.append(version_entry.get("version"))
        return {
            "message": "Retrying audio.cpp source-release-0.2",
            "task_id": "retry-1",
            "status": "started",
            "retry": True,
        }

    monkeypatch.setattr(audio, "schedule_audio_cpp_retry", fake_retry)
    store.add_engine_version(
        AUDIO_ENGINE,
        _audio_row(build_status="failed", build_error="cmake died"),
    )

    response = client.post(f"{GENERIC_PREFIX}/versions/source-release-0.2/retry", json={})

    assert response.status_code == 200
    assert response.json() == {
        "message": "Retrying audio.cpp source-release-0.2",
        "task_id": "retry-1",
        "status": "started",
        "retry": True,
    }
    assert calls == ["source-release-0.2"]


def test_version_build_config_is_persisted(client, store):
    store.add_engine_version(AUDIO_ENGINE, _audio_row())

    response = client.put(
        f"{GENERIC_PREFIX}/versions/source-release-0.2/build-config",
        json={"build_config": {"cuda": True, "backend": "cuda"}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["version_id"] == "audio_cpp:source-release-0.2"
    assert body["engine"] == AUDIO_ENGINE
    stored = store.get_engine_versions(AUDIO_ENGINE)[0]["build_config"]
    assert stored["cuda"] is True
    assert stored["backend"] == "cuda"


# ── feature gate ─────────────────────────────────────────────────────


def test_flag_off_fails_every_served_verb_closed(client, monkeypatch):
    from backend.routes import engine_versions as ev

    monkeypatch.setenv("AUDIO_CPP_ENABLED", "false")

    # The import-time record is present; each verb re-checks the kill switch
    # per request exactly like the retired router's dependency did.
    assert AUDIO_ENGINE in ev.LIFECYCLE
    for method, path, kwargs in SERVED_VERB_REQUESTS:
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 404, (path, response.status_code)
        assert response.json() == {"detail": FLAG_OFF_DETAIL}


def test_flag_off_at_startup_hides_the_descriptor_and_generic_surface(client, monkeypatch):
    from backend.routes import engine_versions as ev

    monkeypatch.setenv("AUDIO_CPP_ENABLED", "false")
    # Registration is import-time: deleting the record emulates a process that
    # booted with the flag off (it would never have been created).
    monkeypatch.delitem(ev.LIFECYCLE, AUDIO_ENGINE, raising=False)

    for method, path, kwargs in SERVED_VERB_REQUESTS:
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 404, (path, response.status_code)
        assert response.json() == {"detail": f"Unknown engine: {AUDIO_ENGINE}"}

    engines = {entry["id"]: entry for entry in client.get("/api/engines").json()["engines"]}
    audio = engines[AUDIO_ENGINE]
    # The descriptor is absent (no generic_lifecycle/generic_verbs) and marked
    # disabled, exactly like the kill switch behaved before the record existed.
    assert audio["enabled"] is False
    assert "generic_lifecycle" not in audio
    assert "generic_verbs" not in audio
