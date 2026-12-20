"""Generic /api/engines/{engine_id} lifecycle surface behavior pins.

The legacy per-engine compatibility prefixes (``/api/lmdeploy``,
``/api/vllm``, ``/api/1cat-vllm``, ``/api/sglang…``, ``/api/unsloth-llama``)
are deleted: the generic
``/api/engines/{engine_id}/{verb}`` router is the ONLY per-engine lifecycle
surface, and it runs the shared ``lifecycle_*`` callables over the
``EngineLifecycle`` records (``routes/engine_versions.py``). The pins below
exercise that one implementation per verb against stub installers — status
(and its fallback), check-updates (and its per-engine error status),
install dispatch (release vs ``prefer_source_install``), install-source,
remove, cancel and build-settings — so a regression fails HERE.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.routes import engine_lifecycle
from backend.routes import engine_versions as ev


# Engines whose lifecycle is the shared python-venv installer machinery.
VENV_ENGINES = ("1cat_vllm", "maya", "sglang", "sglang_sxm2", "sglang_v100", "vllm")

# The complete lifecycle registry: the converted python-venv engines, the
# native llama family (verb overrides, no installer machinery), ReVolta
# (definition-owned, generic-only) and audio.cpp (record delegating to its
# flag-gated extension router; pinned in
# tests/test_audio_generic_lifecycle.py).
EXPECTED_LIFECYCLE = {
    "1cat_vllm",
    "audio_cpp",
    "ik_llama",
    "llama_cpp",
    "lmdeploy",
    "maya",
    "ninfer_all",
    "1catrt",
    "revolta",
    "sglang",
    "sglang_sxm2",
    "sglang_v100",
    "unsloth_llama",
    "vllm",
}

PYPI_PAYLOAD = {"info": {"version": "9.9.9"}, "releases": {"9.9.8": [], "9.9.9": []}}
COMMIT_PAYLOAD = {"sha": "f" * 40, "html_url": "https://github.com/x/y/commit/ffff"}
RELEASES_PAYLOAD = [
    {"tag_name": "v2.0.0", "prerelease": False, "name": "rust generation"},
    {"tag_name": "v1.6.1", "prerelease": False, "name": "legacy python"},
    {"tag_name": "v1.6.0", "prerelease": False, "name": "legacy python"},
]

PAYLOADS = {
    "vllm": PYPI_PAYLOAD,
    "sglang": PYPI_PAYLOAD,
    "sglang_v100": COMMIT_PAYLOAD,
    "sglang_sxm2": COMMIT_PAYLOAD,
    "1cat_vllm": RELEASES_PAYLOAD,
    "maya": COMMIT_PAYLOAD,
}

# What each record's declared update source derives from PAYLOADS.
LATEST_VERSION = {
    "vllm": "9.9.9",
    "sglang": "9.9.9",
    "sglang_v100": "f" * 12,
    "sglang_sxm2": "f" * 12,
    # The legacy engine declares tag_prefix v1.: the v2 Rust generation is
    # not offered as an update to the Python installer.
    "1cat_vllm": "1.6.1",
    "maya": "f" * 12,
}

# Declared source-install defaults (the definitions' settings_defaults).
DEFAULT_SOURCE_REPO = {
    "vllm": "https://github.com/vllm-project/vllm.git",
    "sglang": "https://github.com/sgl-project/sglang.git",
    "sglang_v100": "https://github.com/haohervchb/sglang-V100.git",
    "sglang_sxm2": "https://github.com/dg1kjd/sglang-sxm2.git",
    "1cat_vllm": "https://github.com/1CatAI/1CatRT.git",
    "maya": "https://github.com/mw00/project-maya.git",
}

DEFAULT_SOURCE_BRANCH = {"1cat_vllm": "release/v1.6"}

# The SM70 SGLang forks declare ``prefer_source_install``: plain ``install``
# must schedule a source build instead of a release install.
PREFER_SOURCE = {"maya", "sglang_v100", "sglang_sxm2"}


class StubInstaller:
    def __init__(self, engine_id: str):
        self.engine_id = engine_id
        self.calls: list[tuple[str, dict]] = []

    def status(self):
        return {"engine": self.engine_id, "installed": True, "version": "9.9.9"}

    async def install_release(self, **kwargs):
        self.calls.append(("release", kwargs))
        return {"message": f"{self.engine_id} installation started", "task_id": "t-1"}

    async def install_from_source(self, **kwargs):
        self.calls.append(("source", kwargs))
        return {
            "message": f"{self.engine_id} source installation started",
            "task_id": "t-2",
            "repo": kwargs.get("repo_url"),
            "branch": kwargs.get("branch"),
        }

    async def remove(self, **kwargs):
        self.calls.append(("remove", kwargs))
        return {"message": f"{self.engine_id} removal started", "task_id": "t-3"}

    def cancel_task(self, task_id):
        self.calls.append(("cancel", {"task_id": task_id}))
        return {
            "ok": True,
            "terminated": False,
            "message": "Cancellation was requested. Termination has not been verified.",
            "task_id": task_id,
        }


def _stub(monkeypatch, engine_id: str) -> StubInstaller:
    from dataclasses import replace

    stub = StubInstaller(engine_id)
    # Every engine's lifecycle record is built from its definition; inject the
    # stub at that one seam so the generic router dispatches into it.
    monkeypatch.setitem(
        ev.LIFECYCLE,
        engine_id,
        replace(ev.LIFECYCLE[engine_id], get_installer=lambda: stub),
    )
    return stub


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


def _fake_httpx(payload):
    class _FakeClient:
        def __init__(self, *args, **kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            if isinstance(payload, Exception):
                raise payload
            return _FakeResponse(payload)

    return SimpleNamespace(AsyncClient=_FakeClient)


def test_registry_covers_venv_and_native_engines():
    # Importing the app runs the definition-derived registrations and the
    # native/route registrations, populating LIFECYCLE without a lifespan.
    import backend.main  # noqa: F401

    assert EXPECTED_LIFECYCLE <= set(ev.LIFECYCLE)
    # No fixture engine may leak in from another test.
    assert set(ev.LIFECYCLE) <= EXPECTED_LIFECYCLE
    for engine_id in VENV_ENGINES:
        assert ev.LIFECYCLE[engine_id].verbs == {}  # venv runs the shared machinery
    assert ev.LIFECYCLE["sglang_v100"].update_source.kind == "github_commit"
    assert ev.LIFECYCLE["sglang_v100"].prefer_source_install is True
    assert ev.LIFECYCLE["sglang_sxm2"].update_source.kind == "github_commit"
    assert ev.LIFECYCLE["sglang_sxm2"].prefer_source_install is True
    assert ev.LIFECYCLE["1cat_vllm"].update_source.kind == "github_releases"
    assert ev.LIFECYCLE["1cat_vllm"].update_source.tag_prefix == "v1."
    assert ev.LIFECYCLE["1cat_vllm"].update_source.repo == "1CatAI/1CatRT"
    assert ev.LIFECYCLE["1cat_vllm"].version_setting_key == "release_version"
    assert ev.LIFECYCLE["1catrt"].update_source.repo == "1CatAI/1CatRT"
    for engine in ("lmdeploy", "vllm", "sglang"):
        assert ev.LIFECYCLE[engine].update_source.kind == "pypi"
    # The per-engine status fallback overlays the factory shipped (matrix §3)
    # ride on the records, so the generic surface emits them too.
    assert set(ev.LIFECYCLE["lmdeploy"].status_fallback) == {
        "installed_at",
        "removed_at",
        "log_path",
    }
    assert set(ev.LIFECYCLE["1cat_vllm"].status_fallback) == {
        "installed_at",
        "removed_at",
        "log_path",
        "release_tag",
    }
    assert ev.LIFECYCLE["vllm"].status_fallback is None


def test_generic_router_imports_no_engine_id_literals():
    # The delegation must dispatch on the registry, not on engine ids.
    import inspect

    source = inspect.getsource(engine_lifecycle)
    for needle in ("lmdeploy", "1cat_vllm", "sglang_v100", '"vllm"', '"sglang"'):
        assert needle not in source


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_status_serves_the_installer_probe(client, monkeypatch, engine_id):
    stub = _stub(monkeypatch, engine_id)
    response = client.get(f"/api/engines/{engine_id}/status")
    assert response.status_code == 200
    assert response.json() == stub.status()


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_status_falls_back_to_the_recorded_shape(client, monkeypatch, engine_id):
    def boom():
        raise RuntimeError("installer exploded")

    stub = _stub(monkeypatch, engine_id)
    monkeypatch.setattr(stub, "status", boom)
    response = client.get(f"/api/engines/{engine_id}/status")
    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == engine_id
    assert body["installed"] is False
    assert body["last_error"] == "installer exploded"
    for key in ev.LIFECYCLE[engine_id].status_fallback or {}:
        assert key in body


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_check_updates_uses_the_declared_update_source(client, monkeypatch, engine_id):
    monkeypatch.setattr(ev, "httpx", _fake_httpx(PAYLOADS[engine_id]))
    response = client.get(f"/api/engines/{engine_id}/check-updates")
    assert response.status_code == 200
    assert response.json()["latest_version"] == LATEST_VERSION[engine_id]


def test_check_updates_failure_status_keeps_the_declared_error_status(client, monkeypatch):
    # The per-engine divergence the matrix preserves: 502 (vllm) vs 500 (1cat).
    monkeypatch.setattr(ev, "httpx", _fake_httpx(RuntimeError("upstream down")))
    for engine_id, expected in (("vllm", 502), ("1cat_vllm", 500)):
        response = client.get(f"/api/engines/{engine_id}/check-updates")
        assert response.status_code == expected
        assert response.json() == {"detail": f"Failed to check {engine_id} updates: upstream down"}


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_install_dispatches_exactly_one_install_kind(client, monkeypatch, engine_id):
    stub = _stub(monkeypatch, engine_id)
    response = client.post(f"/api/engines/{engine_id}/install", json={})
    assert response.status_code == 200
    if engine_id in PREFER_SOURCE:
        # ``prefer_source_install`` short-circuits the release path.
        assert stub.calls == [
            ("source", {"repo_url": DEFAULT_SOURCE_REPO[engine_id], "branch": "main"})
        ]
        assert response.json()["task_id"] == "t-2"
        assert response.json()["repo"] == DEFAULT_SOURCE_REPO[engine_id]
    else:
        assert stub.calls == [("release", {"version": None, "force_reinstall": False})]
        assert response.json() == {
            "message": f"{engine_id} installation started",
            "task_id": "t-1",
        }


@pytest.mark.parametrize("engine_id", sorted(PREFER_SOURCE))
def test_install_honors_an_explicit_fork_over_the_default(client, monkeypatch, engine_id):
    stub = _stub(monkeypatch, engine_id)
    response = client.post(
        f"/api/engines/{engine_id}/install",
        json={"source_repo": "https://github.com/third-party/fork.git", "source_branch": "sm70"},
    )
    assert response.status_code == 200
    assert stub.calls == [
        ("source", {"repo_url": "https://github.com/third-party/fork.git", "branch": "sm70"})
    ]


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_install_source_always_schedules_a_source_build(client, monkeypatch, engine_id):
    stub = _stub(monkeypatch, engine_id)
    branch = DEFAULT_SOURCE_BRANCH.get(engine_id, "main")
    response = client.post(
        f"/api/engines/{engine_id}/install-source", json={"repo_url": "https://x/y"}
    )
    assert response.status_code == 200
    assert stub.calls == [("source", {"repo_url": "https://x/y", "branch": branch})]
    body = response.json()
    assert body["task_id"] == "t-2"
    assert body["repo"] == "https://x/y"
    assert body["branch"] == branch


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_remove_forwards_the_launch_reference_confirmation(client, monkeypatch, engine_id):
    stub = _stub(monkeypatch, engine_id)
    response = client.post(
        f"/api/engines/{engine_id}/remove", json={"retire_launch_references": True}
    )
    assert response.status_code == 200
    assert response.json()["task_id"] == "t-3"
    assert stub.calls == [("remove", {"retire_references": True})]


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_remove_defaults_to_keeping_launch_references(client, monkeypatch, engine_id):
    stub = _stub(monkeypatch, engine_id)
    response = client.post(f"/api/engines/{engine_id}/remove", json={})
    assert response.status_code == 200
    assert stub.calls == [("remove", {"retire_references": False})]


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_cancel_delegates_to_the_installer(client, monkeypatch, engine_id):
    stub = _stub(monkeypatch, engine_id)
    response = client.post(f"/api/engines/{engine_id}/cancel", json={"task_id": "t-9"})
    assert response.status_code == 200
    assert stub.calls == [("cancel", {"task_id": "t-9"})]
    assert response.json() == {
        "ok": True,
        "terminated": False,
        "message": "Cancellation was requested. Termination has not been verified.",
        "task_id": "t-9",
    }


def test_cancel_missing_task_id_is_400(client, monkeypatch):
    _stub(monkeypatch, "vllm")
    response = client.post("/api/engines/vllm/cancel", json={})
    assert response.status_code == 400
    assert response.json() == {"detail": "task_id is required"}


@pytest.mark.parametrize("engine_id", sorted(VENV_ENGINES))
def test_build_settings_round_trip(client, engine_id):
    initial = client.get(f"/api/engines/{engine_id}/build-settings")
    assert initial.status_code == 200
    assert "source_repo" in initial.json()

    saved = client.put(f"/api/engines/{engine_id}/build-settings", json={"source_branch": "dev-x"})
    assert saved.status_code == 200
    assert saved.json()["source_branch"] == "dev-x"

    persisted = client.get(f"/api/engines/{engine_id}/build-settings")
    assert persisted.json() == saved.json()


@pytest.mark.parametrize(
    ("method", "engine_id", "verb"),
    [
        ("get", "nope", "status"),
        ("post", "nope", "install"),
    ],
)
def test_unknown_engines_404(client, method, engine_id, verb):
    # Unregistered engines 404. The native llama family is registered and
    # answers 405 for its unimplemented verbs (pinned in
    # tests/test_native_engine_lifecycle.py); audio registers a generic record
    # delegating to its legacy router (pinned in
    # tests/test_audio_generic_lifecycle.py).
    response = getattr(client, method)(f"/api/engines/{engine_id}/{verb}")
    assert response.status_code == 404
    assert response.json() == {"detail": f"Unknown engine: {engine_id}"}


def test_openapi_documents_typed_contracts(client):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    for verb in (
        "check-updates",
        "status",
        "build-settings",
        "install",
        "install-source",
        "remove",
        "cancel",
    ):
        assert f"/api/engines/{{engine_id}}/{verb}" in paths

    def ref(path, method):
        schema = paths[path][method]["responses"]["200"]["content"]["application/json"]["schema"]
        return schema.get("$ref", "")

    assert ref("/api/engines/{engine_id}/status", "get").endswith("VenvEngineStatus")
    assert ref("/api/engines/{engine_id}/install", "post").endswith("InstallAccepted")
    assert ref("/api/engines/{engine_id}/cancel", "post").endswith("CancelAccepted")


def test_openapi_no_longer_publishes_the_deleted_legacy_prefixes(client):
    # The per-engine lifecycle surface is generic-only: the deleted
    # compatibility prefixes must not be documented anywhere, for any verb or
    # version-scoped sub-path.
    paths = client.get("/openapi.json").json()["paths"]
    for legacy_prefix in (
        "/api/lmdeploy",
        "/api/vllm",
        "/api/1cat-vllm",
        "/api/sglang",
        "/api/sglang-v100",
        "/api/sglang-sxm2",
        "/api/unsloth-llama",
    ):
        published = sorted(path for path in paths if path.startswith(legacy_prefix))
        assert published == [], (legacy_prefix, published)

    # ...while the generic surface documents every lifecycle verb.
    for verb in (
        "check-updates",
        "status",
        "build-settings",
        "install",
        "install-source",
        "remove",
        "cancel",
    ):
        assert f"/api/engines/{{engine_id}}/{verb}" in paths
