"""Engine-scoped generic version routes delegate to the shared implementation.

The version-scoped family now lives only under
``/api/engines/{engine_id}/versions...``; the cross-engine list is
``/api/engine-versions``. Every route DELEGATES to the shared version
implementation in ``backend/engines/llama_cpp/build_service.py`` (kept as an importable library
after its HTTP prefix was unmounted), so the bodies and statuses pinned below
are that implementation's contract. Engine-scoped reads are the matching
subset of the canonical list, byte for byte.

The ONE added contract is engine ownership:

* the engine in the path must be registered in ``LIFECYCLE`` (404 otherwise);
* a version registered to a DIFFERENT engine is refused with **400** and the
  detail ``Version '<id>' does not belong to engine '<engine>'``. 400 (not
  404) was chosen because the generic router already answers engine identity
  conflicts with 400 (``Engine identity conflict: ...``), so a caller fixes
  the same class of mistake the same way.

Tests never touch the network: build/scan/activate/delete seams are stubbed at
the boundary the delegated implementation already owns.
"""

from __future__ import annotations

import pytest


# ── fixtures / row builders ───────────────────────────────────────────


def _install_store(monkeypatch, tmp_path, name: str = "config"):
    from backend import data_store

    store = data_store.DataStore(config_dir=str(tmp_path / name))
    monkeypatch.setattr(data_store, "_store", store)
    return store


@pytest.fixture()
def store(monkeypatch, tmp_path):
    return _install_store(monkeypatch, tmp_path)


def _llama_row(version: str = "source-main", **overrides):
    row = {
        "version": version,
        "type": "source",
        "install_type": "source",
        "binary_path": None,
        "source_ref": "main",
        "source_ref_type": "branch",
        "source_branch": "main",
        "source_repo": "https://example.test/llama.cpp.git",
        "build_config": {"enable_cuda": False, "build_type": "Release"},
        "repository_source": "llama.cpp",
        "build_status": "ready",
        "installed_at": "2026-01-01T00:00:00Z",
    }
    row.update(overrides)
    return row


# ── GET /{engine_id}/versions ─────────────────────────────────────────


def test_versions_list_is_engine_filtered_and_row_identical(client, store):
    store.add_engine_version("llama_cpp", _llama_row("v1"))
    store.add_engine_version(
        "llama_cpp", _llama_row("v2", build_status="failed", build_error="cmake died")
    )
    store.add_engine_version("ik_llama", _llama_row("v9", repository_source="ik_llama.cpp"))
    store.add_engine_version(
        "lmdeploy",
        {
            "version": "1.0.0",
            "type": "pip",
            "install_type": "pip",
            "venv_path": "/opt/venv",
        },
    )

    listed = client.get("/api/engine-versions")
    assert listed.status_code == 200
    canonical_rows = {row["id"]: row for row in listed.json()}
    assert {
        "llama_cpp:v1",
        "llama_cpp:v2",
        "ik_llama:v9",
        "lmdeploy:1.0.0",
    } <= set(canonical_rows)

    generic = client.get("/api/engines/llama_cpp/versions")
    assert generic.status_code == 200
    rows = generic.json()
    assert [row["id"] for row in rows] == [
        row["id"] for row in listed.json() if row["id"].startswith("llama_cpp:")
    ]
    # Same item shape, byte for byte: the shared list builder is reused and
    # only the engine partition filter is applied.
    assert rows == [canonical_rows[row["id"]] for row in rows]

    assert {row["id"] for row in client.get("/api/engines/ik_llama/versions").json()} == {
        "ik_llama:v9"
    }
    assert {row["id"] for row in client.get("/api/engines/lmdeploy/versions").json()} == {
        "lmdeploy:1.0.0"
    }
    # A registered engine with no versions is an empty collection, not a 404.
    assert client.get("/api/engines/vllm/versions").json() == []


def test_ownership_rule_prefers_id_prefix_then_declared_repository_source():
    from backend.routes.engine_lifecycle import _engine_owns_version_row

    # The engine:version id prefix is authoritative when present.
    assert _engine_owns_version_row("llama_cpp", {"id": "llama_cpp:v1"})
    assert not _engine_owns_version_row("ik_llama", {"id": "llama_cpp:v1"})
    # Without a prefix, the definition-declared repository_source decides.
    assert _engine_owns_version_row("llama_cpp", {"repository_source": "llama.cpp"})
    assert _engine_owns_version_row("vllm", {"repository_source": "vLLM"})
    assert not _engine_owns_version_row("llama_cpp", {"repository_source": "vLLM"})
    # A row with neither identity fact is claimed by no engine.
    assert not _engine_owns_version_row("llama_cpp", {})
    assert not _engine_owns_version_row("llama_cpp", {"repository_source": ""})


# ── membership / ownership validation ─────────────────────────────────


UNKNOWN_ENGINE_CASES = [
    ("get", "/api/engines/nope/versions", {}),
    ("post", "/api/engines/nope/versions/v1/activate", {"json": {}}),
    ("delete", "/api/engines/nope/versions/v1", {}),
    ("post", "/api/engines/nope/versions/v1/sync", {"json": {}}),
    ("post", "/api/engines/nope/versions/v1/retry", {"json": {}}),
    ("get", "/api/engines/nope/versions/v1/verify", {}),
    (
        "put",
        "/api/engines/nope/versions/v1/build-config",
        {"json": {"build_config": {}}},
    ),
    ("get", "/api/engines/nope/build-options", {}),
    ("post", "/api/engines/nope/scan-params", {"json": {}}),
]


@pytest.mark.parametrize(("method", "path", "kwargs"), UNKNOWN_ENGINE_CASES)
def test_unknown_engine_404(client, method, path, kwargs):
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 404
    assert response.json() == {"detail": "Unknown engine: nope"}


def test_registered_engine_without_lifecycle_uses_the_version_store(client):
    # audio.cpp keeps its own flag-gated lifecycle router but still stores
    # versions in the shared store: version reads accept any registered engine.
    response = client.get("/api/engines/audio_cpp/versions")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_build_capabilities_returns_the_host_probe(client, monkeypatch):
    from backend.engines.llama_cpp import build_service

    payload = {
        "cuda": {"available": True, "recommended": True, "reason": "sm_86"},
        "openblas": {"available": False, "recommended": False, "reason": "missing"},
    }

    async def fake_detect():
        return payload

    monkeypatch.setattr(build_service, "detect_build_capabilities", fake_detect)
    response = client.get("/api/engines/llama_cpp/build-capabilities")

    assert response.status_code == 200
    assert response.json() == payload


def test_scan_params_accepts_registered_engine_without_lifecycle(client, monkeypatch):
    from backend.engines.llama_cpp import build_service

    async def fake_scan(payload):
        return {"engine": payload.get("engine"), "sections": []}

    monkeypatch.setattr(build_service, "scan_engine_params_route", fake_scan)
    response = client.post("/api/engines/audio_cpp/scan-params", json={})
    assert response.status_code == 200
    assert response.json()["engine"] == "audio_cpp"


MISMATCH_CASES = [
    ("post", "/api/engines/ik_llama/versions/{version}/activate", {"json": {}}),
    ("delete", "/api/engines/ik_llama/versions/{version}", {}),
    ("post", "/api/engines/ik_llama/versions/{version}/sync", {"json": {}}),
    ("post", "/api/engines/ik_llama/versions/{version}/retry", {"json": {}}),
    ("get", "/api/engines/ik_llama/versions/{version}/verify", {}),
    (
        "put",
        "/api/engines/ik_llama/versions/{version}/build-config",
        {"json": {"build_config": {}}},
    ),
]


@pytest.mark.parametrize("version_id", ["llama_cpp:source-main", "source-main"])
@pytest.mark.parametrize(("method", "path", "kwargs"), MISMATCH_CASES)
def test_version_registered_to_another_engine_is_refused(
    client, store, method, path, kwargs, version_id
):
    """Mismatch is 400 (documented above), before the delegate edits anything."""
    store.add_engine_version("llama_cpp", _llama_row())

    response = getattr(client, method)(path.format(version=version_id), **kwargs)

    assert response.status_code == 400
    assert response.json() == {
        "detail": f"Version '{version_id}' does not belong to engine 'ik_llama'"
    }
    # The refused request had no side effects on the owning engine's row.
    assert store.get_engine_versions("llama_cpp")[0]["version"] == "source-main"


def test_matching_engine_prefix_is_accepted(client, store, monkeypatch):
    import backend.engines.llama_cpp.build_service as lv

    seen = []

    class FakeManager:
        def verify_installation(self, version):
            seen.append(version)
            return {"llama-server": True}

        def get_all_commands(self, version):
            return {"llama-server": "/bin/llama-server"}

    monkeypatch.setattr(lv, "llama_manager", FakeManager())
    store.add_engine_version("llama_cpp", _llama_row())

    prefixed = client.get("/api/engines/llama_cpp/versions/llama_cpp:source-main/verify")
    bare = client.get("/api/engines/llama_cpp/versions/source-main/verify")

    assert prefixed.status_code == bare.status_code == 200
    assert prefixed.json() == bare.json()
    assert seen == ["source-main", "source-main"]


# ── activate ──────────────────────────────────────────────────────────


def test_activate_forwards_the_path_version(client, store, monkeypatch):
    import backend.engines.activation as activation

    calls = []

    async def fake_activate(engine, version, **kwargs):
        calls.append((engine, version, dict(kwargs.get("payload") or {})))
        return {"message": f"Activated {engine} version {version}"}

    monkeypatch.setattr(activation, "activate_engine_version", fake_activate)
    store.add_engine_version("llama_cpp", _llama_row())

    response = client.post(
        "/api/engines/llama_cpp/versions/llama_cpp:source-main/activate",
        json={"background": False},
    )

    assert response.status_code == 200
    assert response.json() == {"message": "Activated llama_cpp version source-main"}
    # The path resolves the engine/version and the legacy-shaped body rides
    # along (extra fields such as ``background`` are preserved).
    assert calls == [
        (
            "llama_cpp",
            "source-main",
            {"version_id": "llama_cpp:source-main", "background": False},
        )
    ]


def test_activate_unknown_version_404(client, store):
    response = client.post("/api/engines/llama_cpp/versions/missing/activate")
    assert response.status_code == 404
    assert response.json() == {"detail": "Version not found"}


def test_activate_body_version_conflict_is_refused(client, store, monkeypatch):
    import backend.engines.activation as activation

    async def fake_activate(engine, version, **kwargs):  # pragma: no cover - guard
        raise AssertionError("must not be reached")

    monkeypatch.setattr(activation, "activate_engine_version", fake_activate)
    store.add_engine_version("llama_cpp", _llama_row())
    store.add_engine_version("llama_cpp", _llama_row("other"))

    response = client.post(
        "/api/engines/llama_cpp/versions/source-main/activate",
        json={"version_id": "llama_cpp:other"},
    )
    assert response.status_code == 400
    assert "Version identity conflict" in response.json()["detail"]


# ── delete ────────────────────────────────────────────────────────────


def test_delete_forwards_retire_query_param(client, store, monkeypatch):
    import backend.engines.llama_cpp.build_service as lv

    calls = []

    async def fake_remove(
        store_arg, entry, engine, version_str, registered, *, retire_references=False
    ):
        calls.append((engine, version_str, registered, retire_references))
        return {"message": f"Deleted version {version_str}"}

    monkeypatch.setattr(lv, "_remove_engine_version", fake_remove)
    monkeypatch.setattr(lv, "resolve_install_dir", lambda *_args, **_kwargs: None)
    params = {"retire_launch_references": "true"}

    store.add_engine_version("llama_cpp", _llama_row())
    response = client.delete("/api/engines/llama_cpp/versions/llama_cpp:source-main", params=params)

    assert response.status_code == 200, response.text
    assert response.json() == {"message": "Deleted version source-main"}
    # retire_launch_references was parsed from the query string and forwarded
    # into the removal exactly like the legacy route did.
    assert calls == [("llama_cpp", "source-main", True, True)]


def test_delete_forwards_confirm_query_params(client, store, monkeypatch):
    """The confirm pair is part of the engine-scoped route's query contract.

    Stubbed at the shared route entry so the assertion is about parameter
    forwarding (a matching pair is also what turns into retire_references in
    the delegated implementation, which the retire-forwarding test above pins).
    """
    import backend.engines.llama_cpp.build_service as lv

    calls = []

    async def fake_delete(
        version_id,
        confirm_operation_id=None,
        confirm_state=None,
        retire_launch_references=False,
    ):
        calls.append((version_id, confirm_operation_id, confirm_state, retire_launch_references))
        return {"message": "deleted"}

    monkeypatch.setattr(lv, "delete_version", fake_delete)
    store.add_engine_version("llama_cpp", _llama_row())

    response = client.delete(
        "/api/engines/llama_cpp/versions/llama_cpp:source-main",
        params={
            "confirm_operation_id": "op-1",
            "confirm_state": "state-1",
            "retire_launch_references": "true",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"message": "deleted"}
    assert calls == [("llama_cpp:source-main", "op-1", "state-1", True)]


def test_delete_delegates_for_real_row(client, store, monkeypatch):
    import backend.engines.llama_cpp.build_service as lv

    # No on-disk target: the shared removal recipe only forgets the row.
    monkeypatch.setattr(lv, "resolve_install_dir", lambda *_args, **_kwargs: None)
    store.add_engine_version("llama_cpp", _llama_row())

    response = client.delete("/api/engines/llama_cpp/versions/source-main")

    assert response.status_code == 200, response.text
    assert response.json() == {"message": "Deleted version source-main"}
    assert store.get_engine_versions("llama_cpp") == []


# ── sync ──────────────────────────────────────────────────────────────


def test_sync_schedules_the_path_version(client, store, monkeypatch):
    import backend.engines.llama_cpp.build_service as lv

    calls = []

    async def fake_sync(**kwargs):
        calls.append(kwargs)
        return {
            "message": "Syncing source-main from main",
            "task_id": "t-sync",
            "status": "started",
        }

    monkeypatch.setattr(lv, "_schedule_source_sync", fake_sync)
    store.add_engine_version("llama_cpp", _llama_row())

    response = client.post("/api/engines/llama_cpp/versions/llama_cpp:source-main/sync")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "message": "Syncing source-main from main",
        "task_id": "t-sync",
        "status": "started",
    }
    assert len(calls) == 1
    assert calls[0]["branch"] == "main"
    assert calls[0]["engine"] == "llama_cpp"


# ── retry ─────────────────────────────────────────────────────────────


def test_retry_schedules_the_path_version(client, store, monkeypatch):
    import backend.engines.llama_cpp.build_service as lv

    calls = []

    async def fake_rebuild(version_entry, engine):
        calls.append((engine, version_entry.get("version")))
        return {
            "message": "Retrying source-main",
            "task_id": "t-retry",
            "status": "started",
            "retry": True,
        }

    monkeypatch.setattr(lv, "_schedule_native_rebuild", fake_rebuild)
    store.add_engine_version(
        "llama_cpp", _llama_row(build_status="failed", build_error="cmake died")
    )

    response = client.post("/api/engines/llama_cpp/versions/llama_cpp:source-main/retry")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "message": "Retrying source-main",
        "task_id": "t-retry",
        "status": "started",
        "retry": True,
    }
    assert calls == [("llama_cpp", "source-main")]


# ── verify ────────────────────────────────────────────────────────────


def test_verify_strips_the_engine_prefix(client, store, monkeypatch):
    import backend.engines.llama_cpp.build_service as lv

    seen = []

    class FakeManager:
        def verify_installation(self, version):
            seen.append(("verify", version))
            return {"llama-server": True, "llama-cli": False}

        def get_all_commands(self, version):
            seen.append(("commands", version))
            return {"llama-server": "/bin/llama-server"}

    monkeypatch.setattr(lv, "llama_manager", FakeManager())
    store.add_engine_version("llama_cpp", _llama_row())

    response = client.get("/api/engines/llama_cpp/versions/llama_cpp:source-main/verify")

    assert response.status_code == 200
    assert response.json() == {
        "version": "source-main",
        "verification": {"llama-server": True, "llama-cli": False},
        "commands": {"llama-server": "/bin/llama-server"},
        "all_available": False,
    }
    # The path's engine prefix is stripped before the shared verify runs.
    assert seen == [("verify", "source-main"), ("commands", "source-main")]


def test_verify_absent_version_is_a_probe_not_a_lookup(client, monkeypatch):
    """Verify is a probe: the shared implementation answers 200 for an unknown name."""
    import backend.engines.llama_cpp.build_service as lv

    class FakeManager:
        def verify_installation(self, version):
            return {"llama-server": False, "llama-cli": False}

        def get_all_commands(self, version):
            return {"llama-server": None, "llama-cli": None}

    monkeypatch.setattr(lv, "llama_manager", FakeManager())

    response = client.get("/api/engines/llama_cpp/versions/missing/verify")

    assert response.status_code == 200
    assert response.json()["version"] == "missing"
    assert response.json()["all_available"] is False


# ── build-config ──────────────────────────────────────────────────────


def test_build_config_is_persisted_on_the_path_version(client, monkeypatch, tmp_path):
    store = _install_store(monkeypatch, tmp_path)
    store.add_engine_version(
        "llama_cpp",
        _llama_row(
            build_config={
                "enable_cuda": False,
                "build_type": "Release",
                "repository_source": "llama.cpp",
            }
        ),
    )
    body = {"build_config": {"cuda": True, "build_type": "Debug"}}
    response = client.put(
        "/api/engines/llama_cpp/versions/llama_cpp:source-main/build-config",
        json=body,
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ok"] is True
    assert payload["engine"] == "llama_cpp"
    assert payload["version_id"] == "llama_cpp:source-main"
    stored = store.get_engine_versions("llama_cpp")[0]["build_config"]
    assert stored["enable_cuda"] is True
    assert stored["build_type"] == "Debug"
    assert stored["repository_source"] == "llama.cpp"


def test_build_config_accepts_legacy_body_shape(client, store):
    store.add_engine_version("llama_cpp", _llama_row())

    response = client.put(
        "/api/engines/llama_cpp/versions/llama_cpp:source-main/build-config",
        json={
            "version_id": "llama_cpp:source-main",
            "build_config": {"cuda": True},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["version_id"] == "llama_cpp:source-main"


def test_build_config_conflicting_body_version_refused(client, store):
    store.add_engine_version("llama_cpp", _llama_row())
    store.add_engine_version("llama_cpp", _llama_row("other"))

    response = client.put(
        "/api/engines/llama_cpp/versions/source-main/build-config",
        json={"version_id": "llama_cpp:other", "build_config": {"cuda": True}},
    )

    assert response.status_code == 400
    assert "Version identity conflict" in response.json()["detail"]


# ── build-options ─────────────────────────────────────────────────────


def test_build_options_return_the_catalog_for_the_path_engine(client):
    response = client.get("/api/engines/llama_cpp/build-options")

    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == "llama_cpp"
    assert any(category["id"] == "backends" for category in body["categories"])
    assert isinstance(body["defaults"], dict)


# ── scan-params ───────────────────────────────────────────────────────


def test_scan_params_forces_the_path_engine(client, store, monkeypatch):
    import backend.engines.scan.scanner as scanner

    calls = []

    def fake_scan(store_arg, engine, row):
        calls.append((engine, row.get("version")))
        return {
            "sections": [{"id": "options", "params": [{"flags": ["--ctx-size"]}]}],
            "scan_error": None,
            "scanned_at": "2026-01-01T00:00:00Z",
        }

    monkeypatch.setattr(scanner, "scan_engine_version", fake_scan)
    store.add_engine_version("llama_cpp", _llama_row())

    # The body names a DIFFERENT engine on purpose: the path forces llama_cpp.
    response = client.post(
        "/api/engines/llama_cpp/scan-params",
        json={"engine": "ik_llama", "version": "source-main"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    body.pop("task_id")
    assert body == {
        "ok": True,
        "engine": "llama_cpp",
        "version": "source-main",
        "scan_error": None,
        "scanned_at": "2026-01-01T00:00:00Z",
        "param_count": 1,
        "profile_fingerprint": None,
        "profile_scan_error": None,
    }
    assert calls == [("llama_cpp", "source-main")]


def test_scan_params_unknown_version_404(client, store):
    store.add_engine_version("ik_llama", _llama_row("ik-main", repository_source="ik_llama.cpp"))

    response = client.post("/api/engines/llama_cpp/scan-params", json={"version": "ik-main"})

    assert response.status_code == 404
    assert response.json() == {"detail": "No matching engine version (set active or pass version)."}
