"""API coverage for audio.cpp tracking, update/sync, and status."""

from __future__ import annotations

import asyncio

import pytest

from backend.tests.audio_profile_fixtures import fake_audio_binaries

from backend.engines.audio_cpp.manager import AudioCppBuildConfig


def _install_temp_store(monkeypatch, tmp_path):
    from backend import data_store

    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    return store


@pytest.fixture
def store(client, monkeypatch, tmp_path):
    return _install_temp_store(monkeypatch, tmp_path)


@pytest.fixture(autouse=True)
def _openapi_capable_releases(monkeypatch):
    """Keep release-update tests offline: assume releases publish OpenAPI."""
    from backend.engines.audio_cpp import service as routes

    routes._OPENAPI_RELEASE_CACHE.clear()
    monkeypatch.setattr(routes, "_release_has_openapi", lambda *args: True)


@pytest.mark.asyncio
async def test_retry_refuses_a_changed_definition(store, monkeypatch, tmp_path):
    from fastapi import HTTPException

    from backend.engines.audio_cpp import service as routes

    store.record_install_snapshot(
        "audio_cpp",
        definition_digest="stale-digest",
        resolved_inputs={"version": "v1"},
        version="v1",
    )

    class Manager:
        engine_id = "audio_cpp"
        builds_dir = str(tmp_path / "builds")

    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_audio_cpp_manager", lambda: Manager())
    with pytest.raises(HTTPException) as raised:
        await routes.schedule_audio_cpp_retry({"version": "v1", "source_ref": "main"})
    assert raised.value.status_code == 400
    assert "definition changed" in str(raised.value.detail)


@pytest.mark.asyncio
async def test_failed_audio_build_records_a_pending_snapshot(store, monkeypatch, tmp_path):
    """The audio source route runs the recipe directly; it must still associate
    the pending version with the definition before execution so a failed build
    cannot be retried after the definition changed."""
    from types import SimpleNamespace

    from backend.engines.audio_cpp.installer import AudioCppInstaller as RealInstaller
    from backend.engines.audio_cpp import service as routes

    class FakeInstaller(RealInstaller):
        def __init__(self, install_root=None):
            super().__init__(install_root=install_root)

        async def execute_operation(self, *args, **kwargs):
            raise RuntimeError("compile failed")

        def _release_active_workspace(self):
            pass

    class PM:
        def fail_task(self, *args, **kwargs):
            pass

        async def send_notification(self, *args, **kwargs):
            pass

    manager = SimpleNamespace(builds_dir=str(tmp_path / "builds"), engine_id="audio_cpp")
    monkeypatch.setattr(routes, "get_store", lambda: store)
    monkeypatch.setattr(routes, "get_audio_cpp_manager", lambda: manager)
    monkeypatch.setattr(routes, "get_progress_manager", lambda: PM())
    monkeypatch.setattr("backend.engines.audio_cpp.installer.AudioCppInstaller", FakeInstaller)

    await routes._build_task(
        task_id="build-test",
        version_name="source-main-abc",
        source_ref="main",
        source_ref_type="branch",
        repository_url="https://example.test/audio.cpp.git",
        build_config=AudioCppBuildConfig(),
        auto_activate=False,
    )

    snaps = store.list_install_snapshots("audio_cpp")
    assert snaps, "a failed audio build must leave a pending snapshot"
    assert snaps[-1]["version"] == "source-main-abc"
    assert snaps[-1]["resolved_inputs"]["source_ref"] == "main"
    assert snaps[-1]["resolved_inputs"]["source_repo"] == "https://example.test/audio.cpp.git"


def test_build_settings_round_trip_preserves_tracking_ref(client, store, monkeypatch):
    monkeypatch.setattr(
        "backend.engines.audio_cpp.tracking.resolve_bootstrap_tracking_ref",
        lambda: "release-bootstrap",
    )
    r = client.get("/api/engines/audio_cpp/build-settings")
    assert r.status_code == 200
    body = r.json()
    assert body["tracking_ref"] == "release-bootstrap"
    assert "backend" in body

    r = client.put(
        "/api/engines/audio_cpp/build-settings",
        json={
            "tracking_ref": "release-0.3",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "cuda": True,
            "jobs": 4,
        },
    )
    assert r.status_code == 200
    saved = r.json()
    assert saved["tracking_ref"] == "release-0.3"
    assert saved["cuda"] is True
    assert saved["backend"] == "cuda"
    assert saved["jobs"] == 4

    r = client.get("/api/engines/audio_cpp/build-settings")
    assert r.json()["tracking_ref"] == "release-0.3"
    assert r.json()["cuda"] is True
    assert r.json()["backend"] == "cuda"


def test_build_settings_reject_an_unsupported_backend(client, store):
    r = client.put("/api/engines/audio_cpp/build-settings", json={"vulkan": True})
    assert r.status_code == 422
    assert "vulkan" in r.json()["detail"]


def test_build_settings_reject_a_conflicting_combination(client, store):
    r = client.put("/api/engines/audio_cpp/build-settings", json={"cuda": True, "hip": True})
    assert r.status_code == 422
    assert "mutually exclusive" in r.json()["detail"]


def test_build_settings_accept_a_complete_frontends_configuration(client, store):
    r = client.put(
        "/api/engines/audio_cpp/build-settings",
        json={
            "build_server_frontends": True,
            "server_frontend_modules": "audio_decode;mp3_encode",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["build_server_frontends"] is True
    assert body["server_frontends_dir"] == "external/audio.cpp-server-frontends"


def test_check_updates_uses_stored_tracking_ref(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {
            "tracking_ref": "my-branch",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "backend": "cpu",
        },
    )
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-my-branch-aaaa",
            "source_commit": "aaaa1111bbbb2222cccc3333dddd4444eeee5555",
            "repository_source": "audio.cpp",
            "server_binary_path": "/tmp/audiocpp_server",
            "cli_binary_path": "/tmp/audiocpp_cli",
        },
    )
    store.set_active_engine_version("audio_cpp", "source-my-branch-aaaa")

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        assert ref == "my-branch"
        assert repository_url == "https://github.com/0xShug0/audio.cpp.git"
        return {
            "sha": "ffff1111bbbb2222cccc3333dddd4444eeee5555",
            "html_url": "https://example.test/commit/ffff",
            "ref": ref,
            "repository": "0xShug0/audio.cpp",
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(
        routes,
        "resolve_latest_github_release",
        lambda: {
            "tag_name": "release-0.5.1",
            "html_url": "https://github.com/0xShug0/audio.cpp/releases/tag/release-0.5.1",
        },
    )

    r = client.get("/api/engines/audio_cpp/check-updates")
    assert r.status_code == 200
    data = r.json()
    assert data["tracking_ref"] == "my-branch"
    assert data["repository_url"] == "https://github.com/0xShug0/audio.cpp.git"
    assert data["update_available"] is True
    assert data["latest_version"].startswith("ffff")
    assert data["update_channel"] == "branch"
    assert data["latest_release"] is None


def test_check_updates_falls_back_to_main_for_a_pre_openapi_release(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {
            "tracking_ref": "v0.9.7",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "backend": "cpu",
        },
    )
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-main-old",
            "source_commit": "old1111",
            "repository_source": "audio.cpp",
            "server_binary_path": "/tmp/audiocpp_server",
            "cli_binary_path": "/tmp/audiocpp_cli",
        },
    )
    store.set_active_engine_version("audio_cpp", "source-main-old")

    from backend.engines.audio_cpp import service as routes

    monkeypatch.setattr(
        routes,
        "resolve_latest_github_release",
        lambda: {"tag_name": "v0.9.7", "name": "v0.9.7"},
    )
    monkeypatch.setattr(routes, "_release_has_openapi", lambda *args: False)

    async def fake_latest(ref: str, repository_url: str | None = None):
        assert ref == "main"
        return {"sha": "main2222", "ref": "main", "html_url": "https://example/main"}

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    r = client.get("/api/engines/audio_cpp/check-updates")
    assert r.status_code == 200
    body = r.json()
    assert body["update_channel"] == "branch"
    assert body["latest_release"] is None
    assert body["latest_version"] == "main2222"
    assert body["release_skipped"]["tag"] == "v0.9.7"


def test_check_updates_uses_fork_repository_url(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {
            "tracking_ref": "feature/catalog",
            "repository_url": "https://github.com/lapy/audio.cpp.git",
            "backend": "cpu",
        },
    )

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        assert ref == "feature/catalog"
        assert repository_url == "https://github.com/lapy/audio.cpp.git"
        return {
            "sha": "abcd1111bbbb2222cccc3333dddd4444eeee5555",
            "html_url": "https://github.com/lapy/audio.cpp/commit/abcd",
            "ref": ref,
            "repository": "lapy/audio.cpp",
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(routes, "resolve_latest_github_release", lambda: None)
    r = client.get("/api/engines/audio_cpp/check-updates")
    assert r.status_code == 200
    assert r.json()["repository_url"].endswith("lapy/audio.cpp.git")


@pytest.mark.asyncio
async def test_explicit_branch_check_is_not_overridden_by_active_release(store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "release-0.4", "backend": "cpu"},
    )
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-release-0.4",
            "source_ref": "release-0.4",
            "source_ref_type": "release",
            "source_commit": "1" * 40,
            "repository_source": "audio.cpp",
        },
    )
    store.set_active_engine_version("audio_cpp", "source-release-0.4")

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        assert ref == "main"
        return {"sha": "2" * 40, "ref": ref}

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(
        routes,
        "resolve_latest_github_release",
        lambda: pytest.fail("branch checks must not query the releases API"),
    )

    # The generic `check-updates` verb has no `ref` query parameter; this pins
    # the implementation library directly so an explicit branch channel is
    # still covered after the legacy HTTP prefix was retired.
    token = routes.set_engine_context("audio_cpp")
    try:
        payload = await routes.check_updates(ref="main")
    finally:
        routes.reset_engine_context(token)
    assert payload["update_channel"] == "branch"
    assert payload["latest_release"] is None


def test_check_updates_detects_newer_release_tag(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {
            "tracking_ref": "release-0.4",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "backend": "cpu",
        },
    )
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-release-0.4",
            "source_ref": "release-0.4",
            "source_ref_type": "release",
            "source_branch": "release-0.4",
            "source_commit": "1111111111111111111111111111111111111111",
            "repository_source": "audio.cpp",
        },
    )
    store.set_active_engine_version("audio_cpp", "source-release-0.4")

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        assert ref == "release-0.5.1"
        return {
            "sha": "2222222222222222222222222222222222222222",
            "html_url": "https://example.test/commit/2222",
            "ref": ref,
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(
        routes,
        "resolve_latest_github_release",
        lambda: {
            "tag_name": "release-0.5.1",
            "html_url": "https://github.com/0xShug0/audio.cpp/releases/tag/release-0.5.1",
            "target_commitish": "main",
        },
    )

    r = client.get("/api/engines/audio_cpp/check-updates")
    assert r.status_code == 200
    data = r.json()
    assert data["update_available"] is True
    assert data["latest_version"] == "release-0.5.1"
    assert data["update_channel"] == "release"
    assert data["latest_release"]["tag_name"] == "release-0.5.1"


def test_github_api_repo_slug_parses_https_and_ssh():
    from backend.engines.audio_cpp.service import _github_api_repo_slug

    assert _github_api_repo_slug("https://github.com/lapy/audio.cpp.git") == "lapy/audio.cpp"
    assert _github_api_repo_slug("git@github.com:0xShug0/audio.cpp.git") == "0xShug0/audio.cpp"
    assert _github_api_repo_slug("https://gitlab.com/org/audio.cpp.git") is None


def test_update_prefers_in_place_sync_when_branch_matches(client, store, monkeypatch, tmp_path):
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "release-0.3", "backend": "cpu"},
    )
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-release-0.3-old",
            "source_path": str(source_dir),
            "source_ref": "release-0.3",
            "source_ref_type": "release",
            "source_branch": "release-0.3",
            "source_commit": "1111111111111111111111111111111111111111",
            "repository_source": "audio.cpp",
            "server_binary_path": str(tmp_path / "server"),
            "cli_binary_path": str(tmp_path / "cli"),
        },
    )
    store.set_active_engine_version("audio_cpp", "source-release-0.3-old")

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        return {"sha": "2222222222222222222222222222222222222222", "ref": ref}

    called = {}

    async def fake_sync(version_entry, branch, build_config):
        called["mode"] = "sync"
        called["branch"] = branch
        called["version"] = version_entry.get("version")
        assert isinstance(build_config, AudioCppBuildConfig)
        return {
            "message": "syncing",
            "task_id": "sync-1",
            "status": "started",
            "sync": True,
            "source_ref": branch,
            "source_ref_type": "release",
            "version_name": version_entry.get("version"),
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(routes, "schedule_audio_cpp_sync", fake_sync)
    # Latest published release still matches the tracked tag → in-place sync
    monkeypatch.setattr(routes, "resolve_latest_release_tag", lambda: "release-0.3")

    r = client.post("/api/engines/audio_cpp/install", json={})
    assert r.status_code == 200
    assert r.json()["sync"] is True
    assert called["mode"] == "sync"
    assert called["branch"] == "release-0.3"


def test_update_advances_release_tracking_to_latest_tag(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "release-0.4", "backend": "cpu"},
    )

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        assert ref == "release-0.5.1"
        return {"sha": "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcd", "ref": ref}

    called = {}

    async def fake_schedule(payload):
        called["payload"] = payload
        return {
            "message": "building",
            "task_id": "build-1",
            "status": "started",
            "version_name": "source-release-0.5.1-abcdabcd",
            "source_ref": payload.get("source_ref"),
            "source_ref_type": payload.get("source_ref_type"),
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(routes, "_schedule_build", fake_schedule)
    monkeypatch.setattr(routes, "resolve_latest_release_tag", lambda: "release-0.5.1")

    r = client.post("/api/engines/audio_cpp/install", json={})
    assert r.status_code == 200
    assert called["payload"]["source_ref"] == "release-0.5.1"
    assert called["payload"]["source_ref_type"] == "release"
    saved = store.get_engine_build_settings("audio_cpp")
    assert saved["tracking_ref"] == "release-0.5.1"


def test_update_from_release_flag_uses_latest_tag(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "main", "backend": "cpu"},
    )

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        assert ref == "release-0.5.1"
        return {"sha": "ffff1111bbbb2222cccc3333dddd4444eeee5555", "ref": ref}

    called = {}

    async def fake_schedule(payload):
        called["payload"] = payload
        return {
            "message": "building",
            "task_id": "build-1",
            "status": "started",
            "source_ref": payload.get("source_ref"),
            "source_ref_type": payload.get("source_ref_type"),
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(routes, "_schedule_build", fake_schedule)
    monkeypatch.setattr(routes, "resolve_latest_release_tag", lambda: "release-0.5.1")

    r = client.post("/api/engines/audio_cpp/install", json={"from_release": True})
    assert r.status_code == 200
    assert called["payload"]["source_ref"] == "release-0.5.1"
    assert called["payload"]["source_ref_type"] == "release"


def test_update_from_release_installs_prebuilt_when_host_cuda_is_new_enough(
    client, store, monkeypatch
):
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "main", "backend": "cuda", "cuda": True},
    )

    from backend.engines.audio_cpp.prebuilt import PrebuiltPlan
    from backend.engines.audio_cpp import service as routes

    plan = PrebuiltPlan(
        asset_name="audio-v0.9.1-bin-ubuntu-x64-cuda12.8-colab.tar.gz",
        url="https://example.test/audio.tar.gz",
        backend="cuda",
        package_cuda="12.8",
        host_cuda="13.0",
        architectures=(75, 80, 86, 89, 90),
        portable=False,
        reason="host CUDA 13.0 is newer than package CUDA 12.8",
    )
    called = {}

    async def fake_latest(ref: str, repository_url: str | None = None):
        return {"sha": "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcd", "ref": ref}

    async def fake_choose(tag: str):
        called["tag"] = tag
        return plan, ""

    async def fake_prebuilt(payload, chosen):
        called["prebuilt"] = chosen
        called["payload"] = payload
        return {
            "message": "Installing audio.cpp v0.9.1",
            "status": "started",
            "prebuilt": True,
            "source_ref": payload.get("source_ref"),
            "prebuilt_reason": chosen.reason,
        }

    async def fake_build(payload):
        called["built"] = payload
        return {"status": "started"}

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(routes, "resolve_latest_release_tag", lambda: "v0.9.1")
    monkeypatch.setattr(
        "backend.engines.audio_cpp.prebuilt.choose_release_prebuilt",
        fake_choose,
    )
    monkeypatch.setattr(routes, "_schedule_prebuilt", fake_prebuilt)
    monkeypatch.setattr(routes, "_schedule_build", fake_build)

    r = client.post("/api/engines/audio_cpp/install", json={"from_release": True})
    assert r.status_code == 200
    assert r.json()["prebuilt"] is True
    assert called["tag"] == "v0.9.1"
    assert called["prebuilt"].package_cuda == "12.8"
    assert "built" not in called


def test_uncovered_gpu_source_builds_the_release_tag_with_cuda(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "main", "backend": "cpu", "cuda": False},
    )

    from backend.engines.audio_cpp.prebuilt import HostTarget
    from backend.engines.audio_cpp import service as routes

    called = {}

    async def fake_latest(ref: str, repository_url: str | None = None):
        return {"sha": "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcd", "ref": ref}

    async def fake_choose(tag: str):
        return None, (
            "No published CUDA prebuilt covers this GPU, so this release will be built from source."
        )

    async def fake_host():
        return HostTarget(
            cuda=(12, 8),
            sms=(70,),
            has_nvidia=True,
            linux_x64=True,
        )

    async def fake_build(payload):
        called["payload"] = payload
        return {
            "status": "started",
            "prebuilt": False,
            "source_ref": payload.get("source_ref"),
            "source_ref_type": payload.get("source_ref_type"),
            "version_name": routes.release_version_name(payload["source_ref"]),
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(routes, "resolve_latest_release_tag", lambda: "v0.9.1")
    monkeypatch.setattr(
        "backend.engines.audio_cpp.prebuilt.choose_release_prebuilt",
        fake_choose,
    )
    monkeypatch.setattr(
        "backend.engines.audio_cpp.prebuilt.detect_host_target",
        fake_host,
    )
    monkeypatch.setattr(routes, "_schedule_build", fake_build)
    monkeypatch.setattr(routes, "_schedule_prebuilt", lambda *_a, **_k: None)

    r = client.post("/api/engines/audio_cpp/install", json={"from_release": True})
    assert r.status_code == 200
    body = r.json()
    assert body["prebuilt"] is False
    assert "covers this GPU" in body["prebuilt_skipped"]
    assert called["payload"]["source_ref"] == "v0.9.1"
    assert called["payload"]["source_ref_type"] == "release"
    assert called["payload"]["build_config"]["cuda"] is True
    assert body["version_name"] == "v0.9.1"


@pytest.mark.asyncio
async def test_source_build_of_a_release_registers_like_the_prebuilt(monkeypatch, tmp_path):
    store = _install_temp_store(monkeypatch, tmp_path)
    from backend.engines.audio_cpp.manager import AudioCppManager
    from backend.engines.audio_cpp.prebuilt import PrebuiltPlan
    from backend.engines.audio_cpp import service as routes

    manager = AudioCppManager(str(tmp_path / "audio-cpp"))

    class Supervisor:
        async def fence_effect_started(self, task_id):
            return None

        def spawn(self, task_id, coro):
            coro.close()

    monkeypatch.setattr(routes, "get_audio_cpp_manager", lambda: manager)
    monkeypatch.setattr(routes, "get_supervisor", lambda: Supervisor())

    from backend.operations.progress import get_progress_manager

    source = await routes._schedule_build(
        {
            "source_ref": "v0.9.1",
            "source_ref_type": "release",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "build_config": {"cuda": True},
            "auto_activate": False,
        }
    )
    get_progress_manager().complete_task(source["task_id"], "test")
    plan = PrebuiltPlan(
        asset_name="audio-v0.9.1-bin-ubuntu-x64-cuda12.8-colab.tar.gz",
        url="https://example.test/audio.tar.gz",
        backend="cuda",
        package_cuda="12.8",
        host_cuda="12.8",
        architectures=(75, 80, 86, 89, 90),
        portable=False,
        reason="host CUDA 12.8 matches package CUDA 12.8",
    )
    prebuilt = await routes._schedule_prebuilt(
        {
            "source_ref": "v0.9.2",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "build_config": {},
            "auto_activate": False,
        },
        plan,
    )

    assert source["version_name"] == routes.release_version_name("v0.9.1") == "v0.9.1"
    assert prebuilt["version_name"] == routes.release_version_name("v0.9.2") == "v0.9.2"
    rows = {row["version"]: row for row in store.get_engine_versions("audio_cpp")}
    assert rows["v0.9.1"]["install_type"] == "release"
    assert rows["v0.9.1"]["type"] == "release"
    assert rows["v0.9.1"]["source_ref"] == "v0.9.1"
    assert rows["v0.9.1"]["source_ref_type"] == "release"
    assert rows["v0.9.1"]["source_branch"] == "v0.9.1"
    assert rows["v0.9.2"]["install_type"] == rows["v0.9.1"]["install_type"]
    assert rows["v0.9.2"]["type"] == rows["v0.9.1"]["type"]
    assert rows["v0.9.2"]["source_ref_type"] == "release"
    assert rows["v0.9.2"]["build_config"]["prebuilt"] is True
    assert rows["v0.9.2"]["build_config"]["release_tag"] == "v0.9.2"


def test_update_rebuilds_branch_install_when_no_matching_checkout(client, store, monkeypatch):
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "release-0.3", "backend": "cpu"},
    )
    # Active install is a detached commit — cannot sync
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-deadbeef",
            "source_ref": "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
            "source_ref_type": "commit",
            "source_branch": None,
            "source_commit": "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
            "repository_source": "audio.cpp",
        },
    )
    store.set_active_engine_version("audio_cpp", "source-deadbeef")

    from backend.engines.audio_cpp import service as routes

    async def fake_latest(ref: str, repository_url: str | None = None):
        return {"sha": "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcd", "ref": ref}

    called = {}

    async def fake_schedule(payload):
        called["payload"] = payload
        return {
            "message": "building",
            "task_id": "build-1",
            "status": "started",
            "version_name": "source-release-0.3-abcdabcd",
            "source_ref": payload.get("source_ref"),
            "source_ref_type": payload.get("source_ref_type"),
        }

    monkeypatch.setattr(routes, "_latest_upstream", fake_latest)
    monkeypatch.setattr(routes, "_schedule_build", fake_schedule)
    monkeypatch.setattr(routes, "resolve_latest_release_tag", lambda: "release-0.3")

    r = client.post("/api/engines/audio_cpp/install", json={})
    assert r.status_code == 200
    assert r.json().get("sync") is not True
    assert called["payload"]["source_ref"] == "release-0.3"
    assert called["payload"]["source_ref_type"] == "release"
    assert called["payload"]["auto_activate"] is True


def test_status_exposes_tracking_and_contract_fields(client, store, monkeypatch, tmp_path):
    server = tmp_path / "audiocpp_server"
    cli = tmp_path / "audiocpp_cli"
    server.write_text("x")
    cli.write_text("x")
    store.update_engine_build_settings(
        "audio_cpp",
        {"tracking_ref": "main", "repository_url": "https://example.test/audio.cpp.git"},
    )
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "v1",
            "source_commit": "abc",
            "server_binary_path": str(server),
            "cli_binary_path": str(cli),
            "model_manager_path": str(tmp_path / "missing.py"),
            "repository_source": "audio.cpp",
        },
    )
    store.set_active_engine_version("audio_cpp", "v1")

    monkeypatch.setattr(
        "backend.engines.audio_cpp.service.get_version_entry",
        lambda *a, **k: {
            "contract_fingerprint": "f" * 64,
            "contract_changed": True,
            "previous_contract_fingerprint": "0" * 64,
            "capabilities": {
                "families": ["qwen3_tts"],
                "tasks": ["tts"],
            },
        },
    )
    monkeypatch.setattr(
        "backend.engines.audio_cpp.tracking.resolve_bootstrap_tracking_ref",
        lambda: "main",
    )

    r = client.get("/api/engines/audio_cpp/status")
    assert r.status_code == 200
    data = r.json()
    assert data["tracking_ref"] == "main"
    assert data["contract_fingerprint"] == "f" * 64
    assert data["contract_changed"] is True
    assert "qwen3_tts" in data["families"]
    assert "tts" in data["tasks"]
    assert "capability_delta" in data
    assert "affected_models" in data
    assert "compatibility_commit" not in data
    assert "compatibility_verified" not in data


def test_activate_returns_capability_delta(client, store, monkeypatch, tmp_path):
    server_path, cli_path = fake_audio_binaries(tmp_path)
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "v2",
            "server_binary_path": server_path,
            "cli_binary_path": cli_path,
            "repository_source": "audio.cpp",
        },
    )
    store.add_model(
        {
            "id": "audio-cpp--demo",
            "name": "Demo",
            "compatible_engines": ["audio_cpp"],
            "config": {"engine": "audio_cpp", "engines": {"audio_cpp": {"family": "demo"}}},
        }
    )

    monkeypatch.setattr(
        "backend.engines.params.get_version_entry",
        lambda *a, **k: {"capabilities": {"families": ["old_fam"], "tasks": ["tts"]}},
    )

    def fake_scan(store_obj, engine, row):
        return {
            "contract_fingerprint": "a" * 64,
            "contract_changed": True,
            "capabilities": {"families": ["old_fam", "new_fam"], "tasks": ["tts", "asr"]},
        }

    profile_calls = []

    def fake_profile(store_obj, row, model, force=False):
        profile_calls.append({"id": model.get("id"), "force": force})
        return {"fingerprint": "fp-demo", "scan_error": None, "sections": []}

    monkeypatch.setattr(
        "backend.engines.scan.scanner.scan_engine_version",
        fake_scan,
    )
    monkeypatch.setattr(
        "backend.engines.scan.scanner.scan_audio_cpp_model_profile",
        fake_profile,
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
        "/api/engines/audio_cpp/versions/v2/activate",
        json={"background": False},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["capability_delta"]["added_families"] == ["new_fam"]
    assert data["capability_delta"]["added_tasks"] == ["asr"]
    assert data["contract_changed"] is True
    assert profile_calls == [{"id": "audio-cpp--demo", "force": True}]
    assert data["profiles_rescanned"] == [
        {
            "id": "audio-cpp--demo",
            "ok": True,
            "scan_error": None,
            "fingerprint": "fp-demo",
        }
    ]


@pytest.mark.asyncio
async def test_activate_audio_cpp_runs_in_background_and_reports_progress(
    store, monkeypatch, tmp_path
):
    """API activation returns an operation immediately; result arrives on the task."""
    server_path, cli_path = fake_audio_binaries(tmp_path)
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "v-async",
            "server_binary_path": server_path,
            "cli_binary_path": cli_path,
            "repository_source": "audio.cpp",
        },
    )

    from backend.operations.progress import get_progress_manager

    monkeypatch.setattr(
        "backend.engines.params.get_version_entry",
        lambda *a, **k: {"capabilities": {"families": ["old_fam"], "tasks": ["tts"]}},
    )

    def fake_scan(store_obj, engine, row):
        return {
            "contract_fingerprint": "b" * 64,
            "contract_changed": False,
            "capabilities": {"families": ["old_fam"], "tasks": ["tts"]},
        }

    monkeypatch.setattr("backend.engines.scan.scanner.scan_engine_version", fake_scan)
    monkeypatch.setattr("backend.proxy.control.mark_runtime_changed", lambda: None)

    class FakeSwap:
        async def start_proxy(self):
            return None

    monkeypatch.setattr(
        "backend.proxy.control.get_proxy_controller",
        lambda: FakeSwap(),
    )

    import httpx

    from backend.main import app

    # Serve the request on this test's loop. A plain TestClient runs each
    # request on a fresh portal loop that is closed with the response, which
    # abandons the background activation task it spawned. On the shared loop
    # the task keeps running while this test polls for its outcome.
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        r = await http.post(
            "/api/engines/audio_cpp/versions/v-async/activate",
        )
    assert r.status_code == 200
    data = r.json()
    assert data["background"] is True
    operation_id = data["operation_id"]
    assert operation_id
    # The active switch happens synchronously, before the scan finishes.
    assert store.get_active_engine_version("audio_cpp")["version"] == "v-async"

    pm = get_progress_manager()
    for _ in range(600):
        task = pm.get_task(operation_id)
        if task and task.get("status") in {"completed", "failed"}:
            break
        await asyncio.sleep(0.05)
    task = pm.get_task(operation_id)
    assert task is not None
    assert task["status"] == "completed", task


def test_audio_cpp_activate_route_uses_the_rich_audio_path(client, store, monkeypatch, tmp_path):
    """Engines UI uses the engine-scoped activate route; it must hit the rich audio path."""
    server = tmp_path / "audiocpp_server"
    cli = tmp_path / "audiocpp_cli"
    server.write_text("x")
    cli.write_text("x")
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "v-rich",
            "server_binary_path": str(server),
            "cli_binary_path": str(cli),
            "repository_source": "audio.cpp",
        },
    )

    called = {}

    async def fake_activate(engine, version, **_kwargs):
        called["engine"] = engine
        called["version"] = version
        return {
            "message": f"Activated audio.cpp version {version}",
            "capability_delta": {
                "added_families": ["demo"],
                "removed_families": [],
                "added_tasks": [],
                "removed_tasks": [],
            },
            "contract_changed": False,
            "affected_models": [],
        }

    monkeypatch.setattr(
        "backend.engines.activation.activate_engine_version",
        fake_activate,
    )

    r = client.post(
        "/api/engines/audio_cpp/versions/v-rich/activate",
    )
    assert r.status_code == 200, r.text
    assert called["engine"] == "audio_cpp"
    assert called["version"] == "v-rich"
    assert r.json()["capability_delta"]["added_families"] == ["demo"]


def _audio_sync_binaries(tmp_path):
    server = tmp_path / "audiocpp_server"
    cli = tmp_path / "audiocpp_cli"
    server.write_text("x")
    cli.write_text("x")
    return str(server), str(cli)


def _stub_sync_host(monkeypatch, tmp_path, *, source_dir, build_dir):
    """Fast step stubs for the native-host sync flow (no git/toolchain)."""
    from backend.engines.audio_cpp import manager as audio_manager_module
    from backend.engines.audio_cpp.installer import AudioCppInstaller

    fake_audio_binaries(build_dir)

    class FakeManager:
        builds_dir = str(tmp_path / "builds")

    async def fake_inspect(self, step, requirements, context):
        return {"checkout_work": str(source_dir), "build_work": str(build_dir)}

    async def fake_sync(self, step, requirements, context):
        return {}

    async def fake_configure(self, step, requirements, context):
        return {"build_env": {}}

    async def fake_build(self, step, requirements, context):
        return {}

    async def fake_validate(self, step, requirements, context):
        return {}

    monkeypatch.setattr(audio_manager_module, "get_audio_cpp_manager", lambda: FakeManager())
    from backend.engines.audio_cpp import service as routes

    monkeypatch.setattr(routes, "get_audio_cpp_manager", lambda: FakeManager())
    monkeypatch.setattr(AudioCppInstaller, "_inspect_sync_target", fake_inspect)
    monkeypatch.setattr(AudioCppInstaller, "_sync_checkout", fake_sync)
    monkeypatch.setattr(AudioCppInstaller, "_configure_source", fake_configure)
    monkeypatch.setattr(AudioCppInstaller, "_build_source_tree", fake_build)
    monkeypatch.setattr(AudioCppInstaller, "_validate_binary", fake_validate)
    return FakeManager


@pytest.mark.asyncio
async def test_sync_task_defers_scan_to_activate_for_active_version(monkeypatch, tmp_path):
    """Rebuild of the active install must not open two parameter-scan tray cards."""
    store = _install_temp_store(monkeypatch, tmp_path)
    server, cli = _audio_sync_binaries(tmp_path)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-main",
            "server_binary_path": server,
            "cli_binary_path": cli,
            "source_path": str(source_dir),
            "repository_source": "audio.cpp",
            "source_repo": "https://github.com/0xShug0/audio.cpp.git",
        },
    )
    store.set_active_engine_version("audio_cpp", "source-main")

    from backend.engines.audio_cpp import service as routes
    from backend.operations.progress import get_progress_manager

    scans = []
    activates = []

    _stub_sync_host(monkeypatch, tmp_path, source_dir=source_dir, build_dir=build_dir)

    def fake_scan(*_a, **_k):
        scans.append("scan")
        return {}

    async def fake_activate(version: str, payload=None, **_kwargs):
        activates.append(version)
        return {}

    monkeypatch.setattr("backend.engines.scan.scanner.scan_engine_version", fake_scan)
    monkeypatch.setattr(routes, "_activate", fake_activate)
    monkeypatch.setattr("backend.proxy.control.mark_runtime_changed", lambda: None)

    pm = get_progress_manager()
    task_id = "build_sync_audio_once"
    pm.create_task("build", "audio sync", {"engine": "audio_cpp"}, task_id=task_id)
    await routes._sync_task(
        task_id=task_id,
        version_name="source-main",
        branch="main",
        build_config=AudioCppBuildConfig(),
    )
    assert activates == ["source-main"]
    assert scans == []


@pytest.mark.asyncio
async def test_sync_task_scans_inactive_version_without_activating(monkeypatch, tmp_path):
    store = _install_temp_store(monkeypatch, tmp_path)
    server, cli = _audio_sync_binaries(tmp_path)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-main",
            "server_binary_path": server,
            "cli_binary_path": cli,
            "source_path": str(source_dir),
            "repository_source": "audio.cpp",
            "source_repo": "https://github.com/0xShug0/audio.cpp.git",
        },
    )
    store.add_engine_version(
        "audio_cpp",
        {
            "version": "source-other",
            "server_binary_path": server,
            "cli_binary_path": cli,
            "repository_source": "audio.cpp",
        },
    )
    store.set_active_engine_version("audio_cpp", "source-other")

    from backend.engines.audio_cpp import service as routes
    from backend.operations.progress import get_progress_manager

    scans = []
    activates = []

    _stub_sync_host(monkeypatch, tmp_path, source_dir=source_dir, build_dir=build_dir)

    def fake_scan(*_a, **_k):
        scans.append("scan")
        return {}

    async def fake_activate(version: str, payload=None, **_kwargs):
        activates.append(version)
        return {}

    monkeypatch.setattr("backend.engines.scan.scanner.scan_engine_version", fake_scan)
    monkeypatch.setattr(routes, "_activate", fake_activate)
    monkeypatch.setattr("backend.proxy.control.mark_runtime_changed", lambda: None)

    pm = get_progress_manager()
    task_id = "build_sync_audio_inactive"
    pm.create_task("build", "audio sync", {"engine": "audio_cpp"}, task_id=task_id)
    await routes._sync_task(
        task_id=task_id,
        version_name="source-main",
        branch="main",
        build_config=AudioCppBuildConfig(),
    )
    assert activates == []
    assert scans == ["scan"]


@pytest.mark.asyncio
async def test_auto_activate_runs_while_the_build_still_holds_the_engine(monkeypatch, tmp_path):
    """A finished compile must activate under the build lock, not fail with 409."""
    store = _install_temp_store(monkeypatch, tmp_path)
    install_dir = str(tmp_path / "builds" / "source-v0.9.1-cf124a67")

    from backend.operations.action_recovery import CUDA_TOOLKIT_KEY, engine_installation_key
    from backend.operations.progress import get_progress_manager
    from backend.engines.audio_cpp import service as routes
    from backend.engines.audio_cpp import manager as audio_manager_module
    from backend.engines.audio_cpp.installer import AudioCppInstaller

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    fake_audio_binaries(build_dir)

    class FakeManager:
        builds_dir = str(tmp_path / "builds")

    async def fake_checkout(self, step, requirements, context):
        return {"checkout_work": str(source_dir), "build_work": str(build_dir)}

    async def fake_configure(self, step, requirements, context):
        return {"build_env": {}}

    async def fake_build(self, step, requirements, context):
        return {}

    async def fake_validate(self, step, requirements, context):
        return {}

    monkeypatch.setattr(routes, "get_audio_cpp_manager", lambda: FakeManager())
    monkeypatch.setattr(audio_manager_module, "get_audio_cpp_manager", lambda: FakeManager())
    monkeypatch.setattr(AudioCppInstaller, "_checkout_source", fake_checkout)
    monkeypatch.setattr(AudioCppInstaller, "_configure_source", fake_configure)
    monkeypatch.setattr(AudioCppInstaller, "_build_source_tree", fake_build)
    monkeypatch.setattr(AudioCppInstaller, "_validate_binary", fake_validate)

    class FakeSwap:
        async def start_proxy(self):
            return None

    monkeypatch.setattr("backend.engines.scan.scanner.scan_engine_version", lambda *_a, **_k: {})
    monkeypatch.setattr(
        "backend.engines.scan.scanner.scan_audio_cpp_model_profile",
        lambda *_a, **_k: {},
    )
    monkeypatch.setattr("backend.proxy.control.mark_runtime_changed", lambda: None)
    monkeypatch.setattr(
        "backend.proxy.control.get_proxy_controller",
        lambda: FakeSwap(),
    )

    task_id = "build_audio_cpp_source-v0.9.1-cf124a67_1791476791"
    version_name = "source-v0.9.1-cf124a67"
    pm = get_progress_manager()
    pm.create_task(
        "build",
        "Build audio.cpp v0.9.1",
        {
            "engine": "audio_cpp",
            "resource_key": engine_installation_key("audio_cpp", install_dir),
            "depends_on": CUDA_TOOLKIT_KEY,
        },
        task_id=task_id,
    )
    await routes._build_task(
        task_id=task_id,
        version_name=version_name,
        source_ref="v0.9.1",
        source_ref_type="release",
        repository_url="https://github.com/0xShug0/audio.cpp.git",
        build_config=AudioCppBuildConfig(),
        auto_activate=True,
    )

    active = store.get_active_engine_version("audio_cpp")
    assert active is not None
    assert active.get("version") == version_name
    saved = next(
        row for row in store.get_engine_versions("audio_cpp") if row.get("version") == version_name
    )
    assert saved.get("build_status") == "ready"
    assert saved.get("install_type") == "release"
    assert saved.get("type") == "release"
    assert saved.get("source_ref") == "v0.9.1"
    assert saved.get("source_branch") == "v0.9.1"
    assert saved.get("build_config", {}).get("prebuilt") is False
    assert saved.get("build_config", {}).get("release_tag") == "v0.9.1"
    assert pm.get_task(task_id)["status"] == "completed"
    assert [row for row in store.list_operations() if row.get("kind") == "activate"] == []
