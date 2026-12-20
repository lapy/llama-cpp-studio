"""Native llama-family engines on the generic /api/engines/{engine_id} router.

The verb overrides registered in ``backend/engines/llama_cpp/build_service.py`` back the generic
engine-scoped routes, so these tests pin the generic surface directly: the
same legacy route functions run, and the envelope contracts (error statuses,
detail shapes, the response_model filtering on check-updates, and the
path-authoritative engine identity) are asserted here. The llama-named HTTP
prefix is unmounted; ``backend/engines/llama_cpp/build_service.py`` stays an importable library.

Unsloth is generic-only: its legacy route module is deleted and the declared
``release_assets`` host supplies check-updates/install/cancel through
``release_assets_lifecycle_verbs``. Those payloads and error statuses are
pinned here. Verbs the native engines genuinely lack (per-engine status,
engine-wide remove, Unsloth build settings / source builds) answer 405 — the
capability contract is pinned here rather than faked with invented bodies.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from backend.engines.definitions.loader import load_default_engine_definitions
from backend.engines.python import release_host
from backend.operations.action_recovery import ActionAdmissionError
from backend.routes import engine_versions as ev
from backend.engines.llama_cpp import build_service as lv
from backend.services.upstream_versions import UpstreamRequestError


def test_native_registration_shape():
    import backend.main  # noqa: F401

    assert set(ev.LIFECYCLE["llama_cpp"].verbs) == {
        "check_updates",
        "get_build_settings",
        "save_build_settings",
        "install",
        "install_source",
        "cancel",
    }
    assert set(ev.LIFECYCLE["ik_llama"].verbs) == set(ev.LIFECYCLE["llama_cpp"].verbs)
    # Unsloth is generic-only: the record comes from its declared
    # native_host and has no legacy prefix / installer handle.
    assert ev.LIFECYCLE["unsloth_llama"].url_prefix == "/api/unsloth_llama"
    assert set(ev.LIFECYCLE["unsloth_llama"].verbs) == {"check_updates", "install", "cancel"}
    for engine_id in ("llama_cpp", "ik_llama", "unsloth_llama"):
        assert ev.LIFECYCLE[engine_id].get_installer is None
        assert ev.LIFECYCLE[engine_id].update_source is None


# ── check-updates ─────────────────────────────────────────────────────


UPSTREAM_FULL = {
    "latest_release": {
        "tag_name": "b9999",
        "published_at": "2026-01-01T00:00:00Z",
        "html_url": "https://github.com/x/y/releases/tag/b9999",
    },
    "latest_commit": {"sha": "a" * 40, "html_url": "https://github.com/x/y/commit/aaaa"},
    "latest_version": "b9999",  # extra key the legacy response_model drops
}


@pytest.mark.parametrize(
    "engine_id,expected_source",
    [
        ("llama_cpp", None),
        ("ik_llama", "ik_llama"),
    ],
)
def test_check_updates_filters_via_the_response_model(
    client, monkeypatch, engine_id, expected_source
):
    seen = []

    async def fake(source):
        seen.append(source)
        return dict(UPSTREAM_FULL)

    monkeypatch.setattr(lv, "check_engine_updates", fake)
    response = client.get(f"/api/engines/{engine_id}/check-updates")

    assert response.status_code == 200
    body = response.json()
    # The engine path selects the update source; no ``source`` query exists.
    assert seen == [expected_source]
    # response_model filtering is byte-replicated on the generic surface.
    assert body["latest_release"] == UPSTREAM_FULL["latest_release"]
    assert body["latest_commit"] == {"sha": "a" * 40, "commit_date": None, "message": None}
    assert "latest_version" not in body


def test_check_updates_maps_upstream_auth_failure_to_429(client, monkeypatch):
    async def boom(source):
        raise UpstreamRequestError(403, "github said no")

    monkeypatch.setattr(lv, "check_engine_updates", boom)
    response = client.get("/api/engines/llama_cpp/check-updates")

    assert response.status_code == 429
    assert response.json() == {"detail": "GitHub API rate limit exceeded. Please try again later."}


def test_check_updates_maps_unexpected_failure_to_500(client, monkeypatch):
    async def boom(source):
        raise ValueError("kaboom")

    monkeypatch.setattr(lv, "check_engine_updates", boom)
    response = client.get("/api/engines/ik_llama/check-updates")

    assert response.status_code == 500
    assert response.json() == {"detail": "Update check failed: kaboom"}


# ── build-settings ────────────────────────────────────────────────────


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_build_settings_get_returns_the_full_shape(client, engine_id):
    response = client.get(f"/api/engines/{engine_id}/build-settings")

    assert response.status_code == 200
    body = response.json()
    assert body["build_type"] == "Release"
    assert body["cuda"] is False
    assert body["blas"] is False


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_build_settings_put_persists_and_returns(client, engine_id):
    payload = {"tracking_ref": "refs/tags/b1234", "repository_url": "https://example/fork"}
    response = client.put(f"/api/engines/{engine_id}/build-settings", json=payload)
    assert response.status_code == 200
    assert response.json()["tracking_ref"] == "refs/tags/b1234"
    assert response.json()["repository_url"] == "https://example/fork"

    stored = client.get(f"/api/engines/{engine_id}/build-settings").json()
    assert stored["tracking_ref"] == "refs/tags/b1234"
    assert stored["repository_url"] == "https://example/fork"


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_build_settings_missing_body_is_rejected(client, engine_id):
    """The native override keeps the required-body guard on the generic envelope."""
    response = client.put(f"/api/engines/{engine_id}/build-settings")

    assert response.status_code == 422
    assert response.json() == {
        "detail": [{"type": "missing", "loc": ["body"], "msg": "Field required", "input": None}]
    }


def test_build_settings_save_preserves_unknown_stored_options(client):
    from backend.engines.llama_cpp.build_service import get_store

    store = get_store()
    existing = store.get_engine_build_settings("llama_cpp") or {}
    store.replace_engine_build_settings(
        "llama_cpp", {**existing, "fork_specific_option": "keep-me"}
    )

    response = client.put(
        "/api/engines/llama_cpp/build-settings", json={"cuda": True, "build_type": "Debug"}
    )
    assert response.status_code == 200
    stored = store.get_engine_build_settings("llama_cpp")
    assert stored["fork_specific_option"] == "keep-me"
    assert stored["cuda"] is True
    assert stored["build_type"] == "Debug"


# ── install / install-source ──────────────────────────────────────────


@pytest.fixture
def captured_builds(monkeypatch):
    captured = []

    async def fake_ref(engine):
        return ("v1.2.3", "tag")

    async def fake_build(**kwargs):
        captured.append(kwargs)
        return {"task_id": "t-9", "status": "scheduled"}

    monkeypatch.setattr(lv, "resolve_build_ref", fake_ref)
    monkeypatch.setattr(lv, "_schedule_source_build", fake_build)
    return captured


_EXPECTED_SOURCE = {"llama_cpp": "llama.cpp", "ik_llama": "ik_llama.cpp"}
_OTHER_ENGINE = {"llama_cpp": "ik_llama", "ik_llama": "llama_cpp"}


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_builds_the_path_engine(client, captured_builds, engine_id):
    body = {"engine": engine_id, "version_suffix": "x"}
    response = client.post(f"/api/engines/{engine_id}/install", json=body)

    assert response.status_code == 200, response.text
    assert response.json() == {"task_id": "t-9", "status": "scheduled"}
    assert len(captured_builds) == 1
    captured = captured_builds[0]
    assert captured["repository_source"] == _EXPECTED_SOURCE[engine_id]
    assert captured["version_suffix"] == "x"
    assert captured["auto_activate"] is True


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_missing_body_is_rejected(client, captured_builds, engine_id):
    """The generic envelope accepts an absent body; the native override refuses it."""
    response = client.post(f"/api/engines/{engine_id}/install")

    assert response.status_code == 422
    assert response.json() == {
        "detail": [{"type": "missing", "loc": ["body"], "msg": "Field required", "input": None}]
    }
    assert captured_builds == []


# ── path-derived engine identity (generic surface) ────────────────────
# The generic router derives the build target from the URL PATH; a
# conflicting body field is rejected, and an absent one never falls back to
# the legacy llama.cpp default.


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_derives_target_from_path(client, captured_builds, engine_id):
    response = client.post(f"/api/engines/{engine_id}/install", json={})

    assert response.status_code == 200
    assert len(captured_builds) == 1
    # Absent body engine: the PATH selects the repository source.
    assert captured_builds[0]["repository_source"] == _EXPECTED_SOURCE[engine_id]


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_body_identity_conflict(client, captured_builds, engine_id):
    other = _OTHER_ENGINE[engine_id]
    response = client.post(f"/api/engines/{engine_id}/install", json={"engine": other})
    assert response.status_code == 400
    assert response.json() == {
        "detail": (
            f"Engine identity conflict: path engine '{engine_id}' "
            f"does not accept body engine '{other}'"
        )
    }
    assert captured_builds == []


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_source_generic_derives_repository_source(client, captured_builds, engine_id):
    response = client.post(
        f"/api/engines/{engine_id}/install-source", json={"commit_sha": "deadbeef"}
    )
    assert response.status_code == 200
    # Absent repository_source: the generic surface derives it from the path.
    assert captured_builds[0]["repository_source"] == _EXPECTED_SOURCE[engine_id]


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_source_repository_source_conflict(client, captured_builds, engine_id):
    other_source = _EXPECTED_SOURCE[_OTHER_ENGINE[engine_id]]
    response = client.post(
        f"/api/engines/{engine_id}/install-source",
        json={"commit_sha": "deadbeef", "repository_source": other_source},
    )
    assert response.status_code == 400
    assert response.json() == {
        "detail": (
            f"Engine identity conflict: path engine '{engine_id}' "
            f"does not accept body repository_source '{other_source}'"
        )
    }
    assert captured_builds == []


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_source_passes_the_source_request_through(client, captured_builds, engine_id):
    body = {
        "commit_sha": "deadbeef",
        # Consistent body+path: the declared source for THIS engine.
        "repository_source": _EXPECTED_SOURCE[engine_id],
        "auto_activate": True,
    }
    response = client.post(f"/api/engines/{engine_id}/install-source", json=body)

    assert response.status_code == 200, response.text
    assert response.json() == {"task_id": "t-9", "status": "scheduled"}
    assert len(captured_builds) == 1
    captured = captured_builds[0]
    assert captured["source_ref"] == "deadbeef"
    assert captured["repository_source"] == _EXPECTED_SOURCE[engine_id]
    assert captured["auto_activate"] is True


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_install_source_requires_commit_sha(client, captured_builds, engine_id):
    body = {"repository_source": _EXPECTED_SOURCE[engine_id]}  # missing commit_sha
    response = client.post(f"/api/engines/{engine_id}/install-source", json=body)

    assert response.status_code == 400
    assert response.json() == {"detail": "commit_sha is required"}
    assert captured_builds == []


# ── cancel ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama"])
def test_cancel_is_engine_scoped(client, monkeypatch, engine_id):
    calls = []

    class FakeBuildTaskManager:
        @staticmethod
        def cancel(task_id):
            calls.append(task_id)
            return {"ok": True, "terminated": True, "task_id": task_id}

    monkeypatch.setattr(lv, "BuildTaskManager", FakeBuildTaskManager)

    response = client.post(f"/api/engines/{engine_id}/cancel", json={"task_id": "t1"})
    assert response.status_code == 200
    assert response.json() == {"ok": True, "terminated": True, "task_id": "t1"}
    assert calls == ["t1"]

    missing = client.post(f"/api/engines/{engine_id}/cancel", json={})
    assert missing.status_code == 400
    assert missing.json() == {"detail": "task_id is required"}
    assert calls == ["t1"]


# ── unsloth (native_host: release_assets, generic-only) ───────────────


class StubReleaseHost:
    def __init__(self, *, latest="b7777", install_error=None):
        self.latest = latest
        self.install_error = install_error
        self.installed_with = None
        self.cancelled = []

    async def latest_published_tag(self):
        if isinstance(self.latest, Exception):
            raise self.latest
        return self.latest

    async def install_release(self, tag_name=None):
        if self.install_error is not None:
            raise self.install_error
        self.installed_with = tag_name
        return {"task_id": "u-1", "tag": tag_name, "message": "install started"}

    def cancel_task(self, task_id):
        self.cancelled.append(task_id)
        return {"ok": True, "task_id": task_id}


class ActiveVersionStore:
    def __init__(self, active):
        self.active = active

    def get_active_engine_version(self, engine_id):
        return self.active


def _use_stub_release_host(monkeypatch, stub):
    """Rebuild unsloth's generic record around a stubbed release host.

    The record is created at import from the singleton installer; this injects
    the stub through the same ``release_assets_lifecycle_verbs`` factory the
    startup wiring uses, so requests still run the production callables.
    """
    monkeypatch.setattr(release_host, "get_release_installer", lambda *_: stub)
    definition = load_default_engine_definitions().definitions["unsloth_llama"]
    monkeypatch.setitem(
        ev.LIFECYCLE,
        "unsloth_llama",
        replace(
            ev.LIFECYCLE["unsloth_llama"],
            verbs=release_host.release_assets_lifecycle_verbs(definition),
        ),
    )
    return stub


def test_unsloth_check_updates_generic_only(client, monkeypatch):
    _use_stub_release_host(monkeypatch, StubReleaseHost())
    monkeypatch.setattr(
        release_host,
        "get_store",
        lambda: ActiveVersionStore({"version": "b7000", "source_ref": "b7000"}),
    )
    response = client.get("/api/engines/unsloth_llama/check-updates")
    assert response.status_code == 200
    release_url = "https://github.com/unslothai/llama.cpp/releases/tag/b7777"
    assert response.json() == {
        "latest_version": "b7777",
        "current_version": "b7000",
        "update_available": True,
        "url": release_url,
        "release_url": release_url,
    }


def test_unsloth_check_updates_failure_maps_to_500(client, monkeypatch):
    _use_stub_release_host(monkeypatch, StubReleaseHost(latest=ValueError("nope")))
    response = client.get("/api/engines/unsloth_llama/check-updates")
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to check unsloth_llama updates: nope"}


@pytest.mark.parametrize(
    "body,expected_tag",
    [
        ({"tag_name": "b7777"}, "b7777"),
        ({"version": "b7000"}, "b7000"),
        ({}, None),
    ],
)
def test_unsloth_install_generic_only(client, monkeypatch, body, expected_tag):
    stub = _use_stub_release_host(monkeypatch, StubReleaseHost())
    response = client.post("/api/engines/unsloth_llama/install", json=body)
    assert response.status_code == 200
    assert response.json() == {
        "task_id": "u-1",
        "tag": expected_tag,
        "message": "install started",
    }
    assert stub.installed_with == expected_tag


@pytest.mark.parametrize(
    "error,detail",
    [
        (RuntimeError("another operation is running"), "another operation is running"),
        (
            ActionAdmissionError({"message": "confirm the prior operation"}),
            {"message": "confirm the prior operation"},
        ),
    ],
)
def test_unsloth_install_conflict_maps_to_409(client, monkeypatch, error, detail):
    _use_stub_release_host(monkeypatch, StubReleaseHost(install_error=error))
    response = client.post("/api/engines/unsloth_llama/install", json={})
    assert response.status_code == 409
    assert response.json() == {"detail": detail}


def test_unsloth_cancel_generic_only(client, monkeypatch):
    stub = _use_stub_release_host(monkeypatch, StubReleaseHost())
    response = client.post("/api/engines/unsloth_llama/cancel", json={"task_id": "u-9"})
    assert response.status_code == 200
    assert response.json() == {"ok": True, "task_id": "u-9"}
    assert stub.cancelled == ["u-9"]

    missing = client.post("/api/engines/unsloth_llama/cancel", json={})
    assert missing.status_code == 400
    assert missing.json() == {"detail": "task_id is required"}


# ── capability contract (405) ─────────────────────────────────────────


@pytest.mark.parametrize(
    "engine_id,verb,method",
    [
        ("llama_cpp", "status", "get"),
        ("ik_llama", "status", "get"),
        ("unsloth_llama", "status", "get"),
        ("unsloth_llama", "build-settings", "get"),
        ("unsloth_llama", "install-source", "post"),
    ],
)
def test_unsupported_verb_405(client, engine_id, verb, method):
    url = f"/api/engines/{engine_id}/{verb}"
    response = client.post(url, json={}) if method == "post" else client.get(url)
    assert response.status_code == 405
    assert response.json() == {"detail": f"{verb} is not available for engine '{engine_id}'"}


@pytest.mark.parametrize("engine_id", ["llama_cpp", "ik_llama", "unsloth_llama"])
def test_unsupported_remove_405(client, engine_id):
    response = client.post(f"/api/engines/{engine_id}/remove", json={})
    assert response.status_code == 405
    assert response.json() == {"detail": f"remove is not available for engine '{engine_id}'"}
