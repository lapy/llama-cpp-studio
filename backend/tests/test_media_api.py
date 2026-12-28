"""Management API tests for /api/media (assets, jobs, SSE and Range artifacts)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.media import routes as media_routes
from backend.media.assets import MediaAssetStore
from backend.media.capabilities import CapabilityReport
from backend.media.contracts import utc_now
from backend.media.events import MediaEventHub
from backend.media.manifest import default_manifest_registry
from backend.media.runner import MediaJobRunner
from backend.media.service import MediaService
from backend.media.store import MediaJobStore

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class _FakeLeases:
    def __init__(self):
        self.acquired = []
        self.prepared = []
        self.released = []

    async def acquire(self, devices, *, owner=""):
        lease = {"devices": list(devices), "owner": owner, "id": "lease-api"}
        self.acquired.append(lease)
        return lease

    async def prepare(self, lease, *, safety_floor_mib=0, **_kwargs):
        self.prepared.append({"lease": lease, "floor": safety_floor_mib})
        return {"evicted": []}

    async def release(self, lease):
        self.released.append(lease)
        return True

    def conflicts(self, devices):
        return {"evicts": [], "leased": False}


class _FakeCapabilities:
    def __init__(self, *, ready: bool = True, error: str | None = None):
        self.ready = ready
        self.error = error

    def report(self, engine_id: str, engine_label: str) -> CapabilityReport:
        return CapabilityReport(
            engine_id=engine_id,
            engine_label=engine_label,
            ready=self.ready,
            probed_at=utc_now(),
            checks=[
                {
                    "id": "binary",
                    "label": "Engine binary",
                    "status": "ok" if self.ready else "failed",
                    "detail": "ok" if self.ready else (self.error or "missing"),
                }
            ],
            binary_path="/opt/onecat",
            error=None if self.ready else (self.error or "missing"),
        )

    async def get(self, engine_id: str, *, force: bool = False):
        engine = default_manifest_registry().engine(engine_id)
        assert engine is not None
        return self.report(engine.engine_id, engine.engine_label)

    async def get_all(self, *, force: bool = False):
        return [
            self.report(engine.engine_id, engine.engine_label)
            for engine in default_manifest_registry().engines
        ]


def _service(
    tmp_path: Path, *, ready: bool = True
) -> tuple[MediaService, _FakeLeases, MediaJobStore]:
    root = tmp_path / "media"
    manifests = default_manifest_registry()
    capabilities = _FakeCapabilities(ready=ready, error="ABI mismatch (expected 20400)")
    leases = _FakeLeases()
    store = MediaJobStore(root)
    assets = MediaAssetStore(root)
    events = MediaEventHub()
    runner = MediaJobRunner(
        store=store,
        manifests=manifests,
        capabilities=capabilities,
        assets=assets,
        events=events,
        leases=leases,
    )
    service = MediaService(
        root=str(root),
        store=store,
        assets=assets,
        events=events,
        manifests=manifests,
        capabilities=capabilities,
        leases=leases,
        runner=runner,
    )
    return service, leases, store


@pytest.fixture
def media_api(tmp_path):
    service, leases, store = _service(tmp_path)
    app.dependency_overrides[media_routes.get_media_service] = lambda: service
    try:
        client = TestClient(app)
        yield client, service, store, leases
    finally:
        app.dependency_overrides.pop(media_routes.get_media_service, None)


def _video_preset():
    return next(
        item for item in default_manifest_registry().all_presets() if item.kind_id == "video"
    )


def _image_preset():
    return next(
        item for item in default_manifest_registry().all_presets() if item.kind_id == "image"
    )


def _create_video(client: TestClient, **overrides):
    selection = _video_preset()
    payload = {
        "preset_id": selection.preset_id,
        "gpu_profile": selection.allowed_gpu_profiles[0],
        "prompt": "A red ceramic teapot on a wooden table",
    }
    payload.update(overrides)
    return client.post("/api/media/jobs", json=payload)


def test_presets_and_validation_are_manifest_driven(media_api):
    client, service, _store, _leases = media_api
    response = client.get("/api/media/presets")
    assert response.status_code == 200
    payload = response.json()
    assert payload["ready"] is True
    assert payload["capabilities"][0]["engine_label"] == "1CatRT"
    assert payload["capabilities"][0]["checks"][0]["status"] == "ok"
    presets = {item["id"]: item for item in payload["presets"]}
    video = presets[_video_preset().preset_id]
    assert video["kind"] == "video"
    assert video["defaults"] == {
        "aspect_ratio": "16:9",
        "megapixels": 0.5,
        "duration": 5,
        "steps": 8,
        "sol_vae": True,
    }

    # The service capability path for list_presets does not invoke the runner.
    assert service.runner is not None
    params = {item["key"]: item for item in video["params"]}
    assert params["aspect_ratio"]["choices"] == [
        "21:9",
        "16:9",
        "4:3",
        "1:1",
        "3:4",
        "9:16",
        "9:21",
    ]
    assert params["duration"]["min"] == 3 and params["duration"]["max"] == 15
    assert params["steps"]["min"] == 1 and params["steps"]["max"] == 50
    assert params["megapixels"]["min"] == 0.2 and params["megapixels"]["max"] == 1.5
    assert video["prompt"]["max_length"] == 4000
    assert video["max_reference_images"] == 9
    assert video["output"]["mime_type"] == "video/mp4"
    assert {item["id"] for item in payload["gpu_profiles"]} == {"v100_tp4", "v100_tp2"}
    profiles = {item["id"]: item for item in payload["gpu_profiles"]}
    assert profiles["v100_tp4"]["devices"] == [0, 1, 2, 3]
    assert profiles["v100_tp2"]["devices"] == [0, 1]
    assert profiles["v100_tp2"]["flags"] == ["--compact"]
    assert profiles["v100_tp2"]["evicts"] == []

    image = presets[_image_preset().preset_id]
    assert image["kind"] == "image"
    assert image["max_reference_images"] == 0
    assert "size" in {item["key"] for item in image["params"]}


@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({"aspect_ratio": "5:4"}, "aspect_ratio"),
        ({"aspect_ratio": "16:9", "duration": 2}, "duration"),
        ({"duration": 16}, "duration"),
        ({"steps": 0}, "steps"),
        ({"steps": 51}, "steps"),
        ({"megapixels": 0.1}, "megapixels"),
        ({"megapixels": 1.6}, "megapixels"),
        ({"unknown_field": "x"}, "unknown_field"),
    ],
)
def test_invalid_video_parameters_are_rejected_before_enqueue(media_api, overrides, needle):
    client, service, store, _leases = media_api
    response = _create_video(client, **overrides)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert any(needle in str(item) for item in detail)
    assert store.list_jobs()[1] == 0


def test_ref_asset_count_and_invalid_image_refs_are_rejected(media_api):
    client, service, store, _leases = media_api
    selection = _image_preset()
    response = client.post(
        "/api/media/jobs",
        json={
            "preset_id": selection.preset_id,
            "gpu_profile": selection.allowed_gpu_profiles[0],
            "prompt": "A cup",
            "ref_asset_ids": ["a" * 32],
        },
    )
    assert response.status_code == 422
    # Pydantic enforces the universal 9-image ceiling before the manifest cap.
    response = _create_video(client, ref_asset_ids=["a" * 32] * 10)
    assert response.status_code == 422
    assert store.list_jobs()[1] == 0


def test_gpu_profile_and_preset_errors(media_api):
    client, _service, store, _leases = media_api
    response = _create_video(client, gpu_profile="unknown")
    assert response.status_code == 422
    response = _create_video(client, preset_id="missing")
    assert response.status_code == 422
    assert store.list_jobs()[1] == 0


def test_capability_failure_returns_503_and_disables_presets(tmp_path):
    service, _leases, _store = _service(tmp_path, ready=False)
    app.dependency_overrides[media_routes.get_media_service] = lambda: service
    try:
        client = TestClient(app)
        presets = client.get("/api/media/presets").json()
        assert presets["ready"] is False
        checks = presets["capabilities"][0]["checks"]
        assert checks[0]["status"] == "failed"
        assert "ABI mismatch" in checks[0]["detail"]
        response = _create_video(client)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "MEDIA_ENGINE_UNAVAILABLE"
    finally:
        app.dependency_overrides.pop(media_routes.get_media_service, None)


def test_asset_upload_dedupe_and_serving(media_api):
    client, _service, _store, _leases = media_api
    response = client.post(
        "/api/media/assets", files={"file": ("picture.png", PNG_1X1, "image/png")}
    )
    assert response.status_code == 200, response.text
    asset = response.json()
    assert asset["mime_type"] == "image/png"
    assert asset["size"] == len(PNG_1X1)
    assert asset["asset_id"] == asset["sha256"][:32]
    again = client.post(
        "/api/media/assets", files={"file": ("other-name.png", PNG_1X1, "image/png")}
    )
    assert again.status_code == 200
    assert again.json()["asset_id"] == asset["asset_id"]
    fetched = client.get(asset["url"])
    assert fetched.status_code == 200
    assert fetched.content == PNG_1X1
    assert fetched.headers["content-type"].startswith("image/png")

    # Content type and filename are not trusted: text bytes are rejected.
    bad = client.post(
        "/api/media/assets", files={"file": ("fake.png", b"not an image", "image/png")}
    )
    assert bad.status_code == 400
    assert client.get("/api/media/assets/" + "f" * 32).status_code == 404
    assert client.get("/api/media/assets/..%2F..%2Fetc").status_code in {400, 404}


def test_job_creation_flat_and_nested_params(media_api):
    client, _service, _store, _leases = media_api
    selection = _video_preset()
    flat = _create_video(
        client,
        aspect_ratio="9:16",
        duration=4,
        steps=3,
        megapixels=0.75,
        sol_vae=False,
    )
    assert flat.status_code == 202, flat.text
    job = flat.json()
    assert job["status"] == "queued"
    assert job["kind"] == "video"
    assert job["gpu_profile_label"] == "4× V100 TP4"
    assert job["params"] == {
        "prompt": "A red ceramic teapot on a wooden table",
        "ref_asset_ids": [],
        "aspect_ratio": "9:16",
        "megapixels": 0.75,
        "duration": 4,
        "steps": 3,
        "sol_vae": False,
    }
    nested = _create_video(client, params={"aspect_ratio": "1:1", "steps": 5})
    assert nested.status_code == 202, nested.text
    assert nested.json()["params"]["aspect_ratio"] == "1:1"
    assert nested.json()["params"]["steps"] == 5
    assert client.get(f"/api/media/jobs/{job['id']}").json()["params"]["duration"] == 4


def test_job_list_filters_cancel_delete_and_not_found(media_api):
    client, service, store, _leases = media_api
    invalid = client.get("/api/media/jobs/not-a-job")
    assert invalid.status_code == 404
    invalid_cancel = client.post("/api/media/jobs/not-a-job/cancel")
    assert invalid_cancel.status_code == 404

    video = _create_video(client).json()
    image = client.post(
        "/api/media/jobs",
        json={
            "preset_id": _image_preset().preset_id,
            "gpu_profile": _image_preset().allowed_gpu_profiles[0],
            "prompt": "A small red teapot",
        },
    ).json()
    all_jobs = client.get("/api/media/jobs").json()
    assert all_jobs["total"] == 2
    assert {item["kind"] for item in all_jobs["items"]} == {"video", "image"}
    videos = client.get("/api/media/jobs", params={"kind": "video"}).json()
    assert videos["total"] == 1 and videos["items"][0]["id"] == video["id"]
    assert client.get("/api/media/jobs", params={"status": "nope"}).status_code == 422

    # Active jobs cannot be deleted; queued jobs cancel and then delete cleanly.
    assert client.delete(f"/api/media/jobs/{video['id']}").status_code == 409
    cancelled = client.post(f"/api/media/jobs/{video['id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["error"] == "Cancelled by user"
    assert client.delete(f"/api/media/jobs/{video['id']}").status_code == 204
    assert client.get(f"/api/media/jobs/{video['id']}").status_code == 404
    assert client.delete(f"/api/media/jobs/{video['id']}").status_code == 404


def _completed_job(store: MediaJobStore, *, artifact: bytes = b"0123456789") -> dict:
    selection = _video_preset()
    job = store.create_job(
        selection.preset_id,
        "video",
        selection.engine.engine_id,
        selection.allowed_gpu_profiles[0],
        {"prompt": "artifact test", "ref_asset_ids": []},
    )
    job_dir = store.job_dir(job["id"])
    (job_dir / "output.mp4").write_bytes(artifact)
    (job_dir / "run.log").write_text("line one\nline two\n", encoding="utf-8")
    store.update_artifact(
        job["id"],
        "output.mp4",
        {
            "width": 64,
            "height": 48,
            "fps": 24.0,
            "duration": 0.251,
            "audio_sample_rate": 32000,
            "has_audio": True,
        },
    )
    store.set_status(job["id"], "completed")
    return store.get_job(job["id"])


def test_artifact_file_response_supports_range_and_head(media_api):
    client, _service, store, _leases = media_api
    job = _completed_job(store, artifact=b"0123456789")
    full = client.get(f"/api/media/artifacts/{job['id']}")
    assert full.status_code == 200
    assert full.content == b"0123456789"
    assert full.headers["content-type"].startswith("video/mp4")
    ranged = client.get(f"/api/media/artifacts/{job['id']}", headers={"Range": "bytes=2-5"})
    assert ranged.status_code == 206
    assert ranged.content == b"2345"
    assert ranged.headers["content-range"] == "bytes 2-5/10"
    assert ranged.headers["accept-ranges"] == "bytes"
    head = client.head(f"/api/media/artifacts/{job['id']}")
    assert head.status_code == 200
    assert head.headers["content-length"] == "10"

    queued = _create_video(client).json()
    assert client.get(f"/api/media/artifacts/{queued['id']}").status_code == 404


def test_terminal_sse_replays_snapshot_logs_and_done(media_api):
    client, _service, store, _leases = media_api
    job = _completed_job(store)
    response = client.get(f"/api/media/jobs/{job['id']}/events")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    text = response.text
    events = []
    for block in text.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if not lines:
            continue
        event = next(line.split(": ", 1)[1] for line in lines if line.startswith("event: "))
        data = next(line.split(": ", 1)[1] for line in lines if line.startswith("data: "))
        events.append((event, json.loads(data)))
    names = [name for name, _ in events]
    assert names[0] == "snapshot"
    assert "done" in names
    snapshot = dict(events)["snapshot"]
    assert snapshot["job"]["id"] == job["id"]
    assert [line["line"] for line in snapshot["logs"]] == ["line one", "line two"]
    assert snapshot["done"] is True
    done = [payload for name, payload in events if name == "done"][-1]
    assert done["status"] == "completed"
    assert done["artifact_url"] == f"/api/media/artifacts/{job['id']}"

    missing = client.get("/api/media/jobs/" + "0" * 32 + "/events")
    assert missing.status_code == 404
