"""Tests for the media API contracts, durable job store and state transitions."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.media.contracts import (
    MediaAssetResponse,
    MediaCapabilities,
    MediaCapabilityCheck,
    MediaGpuProfile,
    MediaJobCreate,
    MediaJobListResponse,
    MediaJobResponse,
    MediaParamSpec,
    MediaPreset,
    MediaPresetsResponse,
    MediaProgress,
    normalize_progress,
    utc_now,
)
from backend.media.store import (
    INTERRUPTED_ERROR,
    InvalidJobIdError,
    JobActiveError,
    JobNotFoundError,
    MediaJobStore,
    MediaStoreError,
    job_to_dict,
    validate_job_id,
)

UTC_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
JOB_ID_1 = "1" * 32
JOB_ID_2 = "2" * 32
JOB_ID_3 = "3" * 32


@pytest.fixture
def store(tmp_path: Path):
    instance = MediaJobStore(tmp_path / "media")
    try:
        yield instance
    finally:
        instance.close()


def _assert_utc(value: object) -> None:
    assert isinstance(value, str) and UTC_Z.match(value), value
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert parsed.tzinfo == timezone.utc


def _create(
    store: MediaJobStore,
    *,
    kind: str = "video",
    preset_id: str = "preset-video",
    engine_id: str = "engine-generic",
    gpu_profile: str = "profile-tp4",
    params: dict | None = None,
    **kwargs,
) -> dict:
    payload = params if params is not None else {"prompt": "a cat", "steps": 8, "ref_asset_ids": []}
    return store.create_job(preset_id, kind, engine_id, gpu_profile, payload, **kwargs)


# --------------------------------------------------------------------------- #
# API contracts
# --------------------------------------------------------------------------- #


def test_media_job_create_top_level_extras_and_resolution():
    body = MediaJobCreate(
        preset_id="preset-video",
        gpu_profile="profile-tp4",
        prompt="a red fox",
        ref_asset_ids=["a" * 32, "b" * 32],
        params={"steps": 12, "seed": 42, "prompt": "ignored", "preset_id": "ignored"},
        steps=8,
        aspect_ratio="9:16",
    )
    # Explicit params win; reserved request fields are never parameter values.
    assert body.resolved_request_params() == {
        "steps": 12,
        "aspect_ratio": "9:16",
        "seed": 42,
    }
    assert body.to_param_payload() == {
        "prompt": "a red fox",
        "ref_asset_ids": ["a" * 32, "b" * 32],
        "steps": 12,
        "aspect_ratio": "9:16",
        "seed": 42,
    }
    # Defaults and top-level-only canonical keys.
    plain = MediaJobCreate(
        preset_id="preset-image",
        gpu_profile="profile-single",
        prompt="a lighthouse",
        size="1024x1024",
    )
    assert plain.ref_asset_ids == []
    assert plain.params == {}
    assert plain.resolved_request_params() == {"size": "1024x1024"}
    assert plain.to_param_payload() == {
        "prompt": "a lighthouse",
        "ref_asset_ids": [],
        "size": "1024x1024",
    }
    assert plain.model_dump()["size"] == "1024x1024"


def test_media_job_create_shape_validation():
    base = {"preset_id": "preset-video", "gpu_profile": "profile-tp4", "prompt": "hello"}
    assert MediaJobCreate(**base).to_param_payload() == {
        "prompt": "hello",
        "ref_asset_ids": [],
    }
    assert MediaJobCreate(**{**base, "prompt": "x" * 4000}).prompt == "x" * 4000
    assert len(MediaJobCreate(**base, ref_asset_ids=["a" * 32] * 9).ref_asset_ids) == 9

    bad_bodies = [
        {**base, "prompt": ""},
        {**base, "prompt": "x" * 4001},
        {**base, "preset_id": ""},
        {**base, "preset_id": "p" * 129},
        {**base, "gpu_profile": ""},
        {**base, "gpu_profile": "g" * 129},
        {**base, "ref_asset_ids": ["a" * 32] * 10},
        {**base, "ref_asset_ids": [""]},
        {**base, "ref_asset_ids": "not-a-list"},
        {**base, "params": ["not", "a", "mapping"]},
        {"preset_id": "preset-video", "gpu_profile": "profile-tp4"},
    ]
    for body in bad_bodies:
        with pytest.raises(ValidationError):
            MediaJobCreate(**body)


def test_media_preset_and_presets_response_models_round_trip():
    preset = MediaPreset.model_validate(
        {
            "id": "engine_ref2va_turbo",
            "label": "Reference to video - Turbo",
            "description": "One-shot video preset",
            "kind": "video",
            "kind_label": "Video",
            "engine_id": "engine-generic",
            "engine_label": "Generic engine",
            "subcommand": ["video"],
            "defaults": {"steps": 8},
            "params": [
                {
                    "key": "steps",
                    "label": "Steps",
                    "type": "integer",
                    "default": 8,
                    "min": 1,
                    "max": 50,
                    "step": 1,
                    "description": "Denoising steps",
                    "placeholder": "8",
                },
                {
                    "key": "aspect_ratio",
                    "label": "Aspect ratio",
                    "type": "enum",
                    "choices": ["16:9", "9:16", "1:1", "21:9"],
                    "default": "16:9",
                },
                {"key": "megapixels", "type": "number", "min": 0.2, "max": 1.5, "step": 0.05},
                {"key": "sol_vae", "type": "boolean", "default": True},
                {"key": "name", "type": "string", "default": "", "unit": "chars"},
            ],
            "allowed_gpu_profiles": ["tp4", "tp2"],
            "max_reference_images": 9,
            "prompt": {
                "label": "Prompt",
                "required": True,
                "max_length": 4000,
                "placeholder": "Describe the shot",
            },
            "output": {
                "mode": "file",
                "artifact": "output.mp4",
                "mime_type": "video/mp4",
                "media_kind": "video",
            },
            "stages": [
                {"id": "loading", "label": "Loading model"},
                {"id": "denoise", "label": "Denoising"},
            ],
        }
    )
    assert preset.params[0].type == "integer"
    assert preset.params[1].choices == ["16:9", "9:16", "1:1", "21:9"]
    assert preset.params[2].step == 0.05
    assert preset.params[4].unit == "chars"
    assert [stage.id for stage in preset.stages] == ["loading", "denoise"]
    assert preset.output.media_kind == "video"

    capabilities = MediaCapabilities(
        engine_id="engine-generic",
        engine_label="Generic engine",
        ready=True,
        probed_at=utc_now(),
        checks=[
            MediaCapabilityCheck(id="version", label="Version", status="ok", detail="2.1.3"),
            MediaCapabilityCheck(id="help", label="Help", status="skipped"),
        ],
        binary_path="/opt/engine/bin/engine",
        timeout=3600,
    )
    profiles = [
        MediaGpuProfile(
            id="tp4",
            label="4x GPU TP4",
            engine_id="engine-generic",
            devices=[0, 1, 2, 3],
            flags=["--compact"],
            safety_floor_mib=1024,
            evicts=["model-a"],
            leased=True,
        ),
        MediaGpuProfile(id="tp2", label="2x GPU TP2", engine_id="engine-generic", devices=[0, 1]),
    ]
    response = MediaPresetsResponse(
        ready=True, capabilities=[capabilities], presets=[preset], gpu_profiles=profiles
    )
    dumped = response.model_dump(mode="json")
    json.dumps(dumped)
    assert dumped["gpu_profiles"][1]["evicts"] == []
    assert dumped["gpu_profiles"][1]["leased"] is False
    assert dumped["gpu_profiles"][1]["safety_floor_mib"] == 0
    assert dumped["capabilities"][0]["checks"][1]["status"] == "skipped"
    assert MediaPresetsResponse.model_validate(dumped).presets[0].output.artifact == "output.mp4"

    with pytest.raises(ValidationError):
        MediaPreset(id="x", label="x", kind="video", engine_id="engine-generic")
    with pytest.raises(ValidationError):
        MediaParamSpec(key="x", type="unsupported")
    with pytest.raises(ValidationError):
        MediaPreset.model_validate(
            {
                **preset.model_dump(exclude={"output"}),
                "output": {
                    "mode": "stream",
                    "artifact": "x",
                    "mime_type": "x",
                    "media_kind": "video",
                },
            }
        )


def test_progress_and_asset_contracts():
    progress = MediaProgress(
        stage="denoise", step=2, total_steps=8, elapsed_s=1.5, message=None, fps=3.25
    )
    dumped = progress.model_dump(mode="json")
    assert dumped == {
        "stage": "denoise",
        "step": 2,
        "total_steps": 8,
        "elapsed_s": 1.5,
        "message": None,
        "fps": 3.25,
    }
    with pytest.raises(ValidationError):
        MediaProgress()  # stage is required
    with pytest.raises(ValidationError):
        MediaProgress(stage="x", step="many")

    assert normalize_progress(None) == {
        "stage": "",
        "step": None,
        "total_steps": None,
        "elapsed_s": 0.0,
        "message": None,
    }
    assert normalize_progress(progress)["fps"] == 3.25
    assert normalize_progress({"stage": "muxing", "extra": {"a": 1}})["extra"] == {"a": 1}

    asset = MediaAssetResponse(
        asset_id="a" * 32,
        url="/api/media/assets/" + "a" * 32,
        sha256="a" * 64,
        mime_type="image/png",
        size=123,
        filename="a" * 32 + ".png",
    )
    json.dumps(asset.model_dump(mode="json"))

    now = utc_now()
    _assert_utc(now)
    assert utc_now() <= utc_now()


# --------------------------------------------------------------------------- #
# Schema, creation and reads
# --------------------------------------------------------------------------- #


def test_initialize_creates_media_layout_and_schema(tmp_path: Path):
    root = tmp_path / "media"
    store = MediaJobStore(root)
    try:
        assert store.root == root.resolve()
        assert store.jobs_dir == root.resolve() / "jobs"
        assert store.assets_dir == root.resolve() / "assets"
        assert store.db_path == root.resolve() / "media_jobs.sqlite3"
        assert store.jobs_dir.is_dir()
        assert store.assets_dir.is_dir()
        assert store.db_path.is_file()
        # Explicit initialize is idempotent.
        store.initialize()
        store.initialize()
    finally:
        store.close()

    conn = sqlite3.connect(str(root / "media_jobs.sqlite3"))
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        columns = [row[1] for row in conn.execute("PRAGMA table_info(media_jobs)")]
        assert columns == [
            "id",
            "kind",
            "status",
            "preset_id",
            "engine_id",
            "gpu_profile",
            "params_json",
            "pid",
            "pgid",
            "progress_json",
            "artifact_path",
            "media_meta_json",
            "error",
            "created_at",
            "started_at",
            "finished_at",
        ]
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(media_jobs)")}
        assert {
            "idx_media_jobs_created_at",
            "idx_media_jobs_kind_created_at",
            "idx_media_jobs_status_created_at",
        } <= indexes
    finally:
        conn.close()

    # A second store on the same root is usable without losing anything.
    reopened = MediaJobStore(root)
    try:
        assert reopened.list_jobs() == ([], 0)
    finally:
        reopened.close()


def test_create_and_get_job_round_trip(store: MediaJobStore):
    params = {
        "prompt": "a \u2603 fox \u2014 cinematic",
        "ref_asset_ids": ["a" * 32],
        "aspect_ratio": "16:9",
        "megapixels": 0.5,
        "steps": 8,
        "sol_vae": True,
        "nested": {"a": [1, 2, {"b": None}]},
    }
    before = utc_now()
    job = store.create_job("preset-video", "video", "engine-generic", "profile-tp4", params)
    after = utc_now()

    assert re.fullmatch(r"[0-9a-f]{32}", job["id"])
    assert job["kind"] == "video"
    assert job["status"] == "queued"
    assert job["preset_id"] == "preset-video"
    assert job["engine_id"] == "engine-generic"
    assert job["gpu_profile"] == "profile-tp4"
    assert job["pid"] is None and job["pgid"] is None
    assert job["artifact_path"] is None and job["artifact_url"] is None
    assert job["media_meta"] is None and job["media_meta_json"] is None
    assert job["error"] is None
    assert job["started_at"] is None and job["finished_at"] is None
    assert job["events_url"] == f"/api/media/jobs/{job['id']}/events"
    assert job["progress_json"] is None
    assert job["progress"] == {
        "stage": "",
        "step": None,
        "total_steps": None,
        "elapsed_s": 0.0,
        "message": None,
    }
    _assert_utc(job["created_at"])
    assert before <= job["created_at"] <= after
    assert "gpu_profile_label" not in job  # added by the service from the manifest
    assert json.loads(job["params_json"]) == params
    assert job["params"] == params
    for column in (
        "id",
        "kind",
        "status",
        "preset_id",
        "engine_id",
        "gpu_profile",
        "params_json",
        "pid",
        "pgid",
        "progress_json",
        "artifact_path",
        "media_meta_json",
        "error",
        "created_at",
        "started_at",
        "finished_at",
    ):
        assert column in job

    fetched = store.get_job(job["id"])
    assert fetched == job
    assert fetched is not job  # defensive parse per read

    response = MediaJobResponse.model_validate(job)
    assert response.id == job["id"]
    assert response.gpu_profile_label is None
    assert response.params == params
    assert response.progress.stage == ""
    labelled = MediaJobResponse.model_validate({**job, "gpu_profile_label": "4x GPU TP4"})
    assert labelled.gpu_profile_label == "4x GPU TP4"
    json.dumps(labelled.model_dump(mode="json"))

    listing = MediaJobListResponse(
        items=[MediaJobResponse.model_validate(job)],
        total=1,
        limit=50,
        offset=0,
    )
    json.dumps(listing.model_dump(mode="json"))


def test_create_job_with_explicit_id_and_rejections(store: MediaJobStore):
    job = _create(store, job_id=JOB_ID_1)
    assert job["id"] == JOB_ID_1

    with pytest.raises(ValueError):
        _create(store, job_id=JOB_ID_1)  # duplicate primary key
    with pytest.raises(InvalidJobIdError):
        _create(store, job_id="not-a-job-id")
    with pytest.raises(ValueError):
        _create(store, job_id=JOB_ID_1.upper())
    with pytest.raises(ValueError):
        _create(store, status="bogus")
    with pytest.raises(ValueError):
        _create(store, preset_id="")
    with pytest.raises(ValueError):
        _create(store, gpu_profile="g" * 129)
    with pytest.raises(ValueError):
        _create(store, kind="")
    with pytest.raises(ValueError):
        _create(store, params=["not", "a", "mapping"])  # type: ignore[arg-type]

    # Failed creates never leave a row behind.
    items, total = store.list_jobs()
    assert [item["id"] for item in items] == [JOB_ID_1]
    assert total == 1

    generated = {_create(store)["id"] for _ in range(4)}
    assert len(generated) == 4
    assert all(re.fullmatch(r"[0-9a-f]{32}", value) for value in generated)


def test_get_job_missing_and_malformed_ids(store: MediaJobStore):
    assert store.get_job(JOB_ID_3) is None
    for bad in (
        "",
        "x",
        "../../etc/passwd",
        JOB_ID_3 + "/extra",
        "A" * 32,
        "g" * 32,
        "3" * 31,
        "3" * 33,
        "3" * 32 + "' OR 1=1 --",
    ):
        assert store.get_job(bad) is None


# --------------------------------------------------------------------------- #
# Queue claim / cancel
# --------------------------------------------------------------------------- #


def test_claim_next_queued_is_oldest_first(store: MediaJobStore):
    first = _create(store)
    second = _create(store)
    third = _create(store)

    claimed_first = store.claim_next_queued()
    assert claimed_first is not None
    assert claimed_first["id"] == first["id"]
    assert claimed_first["status"] == "evicting_gpus"
    _assert_utc(claimed_first["started_at"])
    assert claimed_first["finished_at"] is None
    assert claimed_first["params"] == first["params"]
    assert store.get_job(first["id"])["status"] == "evicting_gpus"

    claimed_second = store.claim_next_queued()
    assert claimed_second is not None and claimed_second["id"] == second["id"]
    claimed_third = store.claim_next_queued()
    assert claimed_third is not None and claimed_third["id"] == third["id"]
    assert store.claim_next_queued() is None

    # Claiming never reorders or re-claims an evicting job.
    assert [store.get_job(job["id"])["status"] for job in (first, second, third)] == [
        "evicting_gpus"
    ] * 3


def test_claim_next_queued_is_atomic_across_threads(store: MediaJobStore):
    created = [_create(store)["id"] for _ in range(16)]
    barrier = threading.Barrier(8)
    claimed: list[str] = []
    claimed_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        while True:
            job = store.claim_next_queued()
            if job is None:
                return
            with claimed_lock:
                claimed.append(job["id"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(worker) for _ in range(8)]
        for future in futures:
            future.result()

    assert len(claimed) == len(created)
    assert sorted(claimed) == sorted(created)
    assert len(set(claimed)) == len(created)
    for job_id in created:
        row = store.get_job(job_id)
        assert row is not None
        assert row["status"] == "evicting_gpus"
        _assert_utc(row["started_at"])


def test_cancel_queued_marks_only_queued_jobs(store: MediaJobStore):
    queued = _create(store)
    claimed = store.claim_next_queued()
    assert claimed is not None and claimed["id"] == queued["id"]

    # A claimed (active) job can never be cancelled by the queued-only path.
    assert store.cancel_queued(queued["id"]) is None
    assert store.get_job(queued["id"])["status"] == "evicting_gpus"

    waiting = _create(store)
    cancelled = store.cancel_queued(waiting["id"])
    assert cancelled is not None
    assert cancelled["id"] == waiting["id"]
    assert cancelled["status"] == "cancelled"
    _assert_utc(cancelled["finished_at"])
    assert cancelled["error"] is None
    assert store.get_job(waiting["id"])["status"] == "cancelled"
    assert store.cancel_queued(waiting["id"]) is None  # already terminal
    assert store.cancel_queued(JOB_ID_2) is None  # missing but valid id

    with pytest.raises(InvalidJobIdError):
        store.cancel_queued("../not-an-id")


def test_cancel_queued_cannot_race_claim_next_queued(store: MediaJobStore):
    created = [_create(store)["id"] for _ in range(12)]
    barrier = threading.Barrier(6)
    claimed: list[str] = []
    cancelled: list[str] = []
    result_lock = threading.Lock()

    def claimer() -> None:
        barrier.wait()
        while True:
            job = store.claim_next_queued()
            if job is None:
                return
            with result_lock:
                claimed.append(job["id"])

    def canceller() -> None:
        barrier.wait()
        for job_id in created:
            result = store.cancel_queued(job_id)
            if result is not None:
                with result_lock:
                    cancelled.append(result["id"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(claimer) for _ in range(3)]
        futures += [pool.submit(canceller) for _ in range(3)]
        for future in futures:
            future.result()

    # Exactly one transition wins per job: claimed XOR cancelled.
    assert set(claimed).isdisjoint(cancelled)
    assert len(claimed) + len(cancelled) == len(created)
    assert set(claimed) | set(cancelled) == set(created)
    for job_id in created:
        row = store.get_job(job_id)
        assert row is not None
        if job_id in claimed:
            assert row["status"] == "evicting_gpus"
            assert row["finished_at"] is None
        else:
            assert row["status"] == "cancelled"
            _assert_utc(row["finished_at"])


# --------------------------------------------------------------------------- #
# Updates and progress
# --------------------------------------------------------------------------- #


def test_update_job_allowlist_aliases_and_json_columns(store: MediaJobStore):
    job = _create(store)
    job_id = job["id"]

    updated = store.update_job(job_id, pid=1234, pgid=1234, error="", started_at=utc_now())
    assert updated["pid"] == 1234 and updated["pgid"] == 1234
    assert updated["error"] == ""
    _assert_utc(updated["started_at"])

    progress = {
        "stage": "denoise",
        "step": 2,
        "total_steps": 8,
        "elapsed_s": 1.25,
        "message": "step 2",
        "fps": 3.5,
    }
    updated = store.update_job(job_id, progress=progress)
    assert updated["progress_json"] is not None
    assert json.loads(updated["progress_json"]) == progress
    assert updated["progress"] == progress

    # Raw JSON strings are accepted verbatim beside mappings.
    raw_progress = '{"stage": "encoding", "step": null, "total_steps": null, "elapsed_s": 0.5}'
    updated = store.update_job(job_id, progress_json=raw_progress)
    assert updated["progress_json"] == raw_progress
    assert updated["progress"]["stage"] == "encoding"
    assert updated["progress"]["elapsed_s"] == 0.5

    media_meta = {"duration_s": 5.0, "width": 1280, "height": 720, "has_audio": True}
    updated = store.update_job(job_id, media_meta=media_meta)
    assert json.loads(updated["media_meta_json"]) == media_meta
    assert updated["media_meta"] == media_meta
    updated = store.update_job(job_id, media_meta_json="null")  # JSON null clears it
    assert updated["media_meta_json"] is None
    assert updated["media_meta"] is None
    assert updated["progress_json"] == raw_progress  # progress untouched
    updated = store.update_job(job_id, media_meta_json=None)
    assert updated["media_meta_json"] is None

    new_params = {"prompt": "new prompt", "steps": 12, "ref_asset_ids": []}
    updated = store.update_job(job_id, params=new_params)
    assert updated["params"] == new_params
    assert json.loads(updated["params_json"]) == new_params
    raw_params = '{"prompt": "raw", "steps": 3}'
    assert store.update_job(job_id, params_json=raw_params)["params_json"] == raw_params

    # No fields is a read; the row must exist.
    assert store.update_job(job_id)["id"] == job_id
    with pytest.raises(JobNotFoundError):
        store.update_job(JOB_ID_2)

    expected_params = {"prompt": "raw", "steps": 3}
    assert store.get_job(job_id)["params"] == expected_params
    before = store.get_job(job_id)
    for bad_fields in (
        {"id": JOB_ID_2},
        {"created_at": utc_now()},
        {"bogus": 1},
        {"status": "bogus"},
        {"params": {"a": 1}, "params_json": "{}"},
        {"progress": {"stage": "x"}, "progress_json": "{}"},
        {"progress_json": "not json"},
        {"progress_json": "[1, 2, 3]"},
        {"media_meta_json": '"a string"'},
        {"media_meta": {"bad": object()}},
        {"params_json": None},
        {"pid": "12"},
        {"pid": True},
        {"pgid": 1.5},
        {"error": 5},
        {"started_at": object()},
        {"kind": ""},
        {"artifact_path": "../escape.mp4"},
    ):
        with pytest.raises(ValueError):
            store.update_job(job_id, **bad_fields)
        # Failed updates are atomic and never leave partial state.
        assert store.get_job(job_id) == before

    with pytest.raises(InvalidJobIdError):
        store.update_job("../bad", error="x")
    assert store.get_job(job_id) == before


def test_status_transitions_and_finished_at(store: MediaJobStore):
    job = _create(store)
    job_id = job["id"]

    running = store.set_status(job_id, "running", pid=4321, pgid=4321)
    assert running["status"] == "running"
    assert running["finished_at"] is None
    assert running["pid"] == 4321

    completed = store.set_status(job_id, "completed")
    assert completed["status"] == "completed"
    _assert_utc(completed["finished_at"])
    first_finished_at = completed["finished_at"]

    # Re-stamping a terminal row does not move its finish time.
    restamped = store.update_job(job_id, status="failed", error="late error")
    assert restamped["status"] == "failed"
    assert restamped["error"] == "late error"
    assert restamped["finished_at"] == first_finished_at

    explicit = store.set_status(job_id, "cancelled", finished_at="2030-01-02T03:04:05.000000Z")
    assert explicit["finished_at"] == "2030-01-02T03:04:05.000000Z"

    # update_job also stamps finished_at when transitioning to a terminal status.
    other = _create(store)
    failed = store.update_job(other["id"], status="failed", error="boom")
    assert failed["status"] == "failed"
    assert failed["error"] == "boom"
    _assert_utc(failed["finished_at"])

    with pytest.raises(ValueError):
        store.set_status(other["id"], "nope")
    with pytest.raises(JobNotFoundError):
        store.set_status(JOB_ID_2, "failed")
    with pytest.raises(InvalidJobIdError):
        store.set_status("bad", "failed")


def test_set_progress_round_trip_and_defaults(store: MediaJobStore):
    job = _create(store)
    job_id = job["id"]

    updated = store.set_progress(
        job_id,
        {
            "stage": "denoise",
            "step": 3,
            "total_steps": 8,
            "elapsed_s": 2.5,
            "message": "denoising",
            "rate": 4.2,
        },
    )
    assert updated["progress"]["step"] == 3 and updated["progress"]["rate"] == 4.2
    assert json.loads(updated["progress_json"])["stage"] == "denoise"

    # Omitted standard fields take their defaults on read.
    partial = store.set_progress(job_id, {"stage": "encoding"})
    assert partial["params"] == job["params"]
    assert partial["progress"] == {
        "stage": "encoding",
        "step": None,
        "total_steps": None,
        "elapsed_s": 0.0,
        "message": None,
    }
    # Replacement, not merge: a stage change does not keep the old step.
    assert store.set_progress(job_id, {"stage": "muxing", "step": 1})["progress"]["step"] == 1

    model_progress = MediaProgress(
        stage="postprocessing", step=1, total_steps=1, elapsed_s=9.0, message="verifying"
    )
    from_model = store.set_progress(job_id, model_progress)
    assert from_model["progress"]["stage"] == "postprocessing"
    assert from_model["progress"]["elapsed_s"] == 9.0
    assert json.loads(from_model["progress_json"])["message"] == "verifying"

    with pytest.raises(ValueError):
        store.set_progress(job_id, ["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(JobNotFoundError):
        store.set_progress(JOB_ID_2, {"stage": "x"})
    with pytest.raises(InvalidJobIdError):
        store.set_progress("bad", {"stage": "x"})


# --------------------------------------------------------------------------- #
# Listing and pagination
# --------------------------------------------------------------------------- #


def test_list_jobs_filters_pagination_and_newest_first(store: MediaJobStore):
    ids: list[str] = []
    for index in range(5):
        job = _create(store, kind="video" if index < 3 else "image")
        ids.append(job["id"])
    # One video is active, one is cancelled; the others stay queued.
    store.update_job(ids[0], status="running")
    store.cancel_queued(ids[1])
    # Ensure ordering is resolved even if two timestamps collide.
    with sqlite3.connect(str(store.db_path)) as conn:
        for offset, job_id in enumerate(ids):
            conn.execute(
                "UPDATE media_jobs SET created_at = ? WHERE id = ?",
                (f"2026-01-01T00:00:0{offset}.000000Z", job_id),
            )
        conn.commit()

    everything, total = store.list_jobs()
    assert total == 5
    assert [item["id"] for item in everything] == list(reversed(ids))

    page, page_total = store.list_jobs(limit=2, offset=0)
    assert page_total == 5
    assert [item["id"] for item in page] == [ids[4], ids[3]]
    page, page_total = store.list_jobs(limit=2, offset=2)
    assert page_total == 5
    assert [item["id"] for item in page] == [ids[2], ids[1]]
    page, page_total = store.list_jobs(limit=2, offset=4)
    assert page_total == 5
    assert [item["id"] for item in page] == [ids[0]]
    assert store.list_jobs(limit=2, offset=99) == ([], 5)

    videos, video_total = store.list_jobs(kind="video")
    assert video_total == 3
    assert {item["id"] for item in videos} == set(ids[:3])
    images, image_total = store.list_jobs(kind="image")
    assert image_total == 2
    assert {item["id"] for item in images} == set(ids[3:])

    running, running_total = store.list_jobs(status="running")
    assert running_total == 1 and running[0]["id"] == ids[0]
    queued, queued_total = store.list_jobs(status="queued")
    assert queued_total == 3
    assert {item["id"] for item in queued} == {ids[2], ids[3], ids[4]}
    cancelled, cancelled_total = store.list_jobs(status="cancelled")
    assert cancelled_total == 1 and cancelled[0]["id"] == ids[1]

    combined, combined_total = store.list_jobs(kind="video", status="queued")
    assert combined_total == 1 and combined[0]["id"] == ids[2]

    assert store.list_jobs(kind="audio") == ([], 0)
    assert store.list_jobs(status="bogus") == ([], 0)
    assert store.list_jobs(kind="' OR 1=1 --") == ([], 0)
    assert store.list_jobs()[1] == 5

    for bad in (
        {"limit": 0},
        {"limit": -1},
        {"limit": True},
        {"offset": -1},
        {"offset": False},
    ):
        with pytest.raises(ValueError):
            store.list_jobs(**bad)


# --------------------------------------------------------------------------- #
# Restart sweep
# --------------------------------------------------------------------------- #


def test_mark_interrupted_on_startup(store: MediaJobStore):
    evicting = _create(store)
    claimed = store.claim_next_queued()
    assert claimed is not None and claimed["id"] == evicting["id"]
    store.update_job(evicting["id"], pid=1111, pgid=1111)

    running = _create(store)
    store.update_job(
        running["id"],
        status="running",
        pid=2222,
        pgid=2222,
        started_at="2026-01-01T00:00:01.000000Z",
    )

    postprocessing = _create(store)
    store.update_job(postprocessing["id"], status="postprocessing", pid=3333, pgid=3333)

    queued = _create(store)
    completed = _create(store)
    store.set_status(completed["id"], "completed")
    cancelled = _create(store)
    store.cancel_queued(cancelled["id"])
    failed = _create(store)
    store.set_status(failed["id"], "failed", error="engine exited 1")

    completed_before = store.get_job(completed["id"])
    cancelled_before = store.get_job(cancelled["id"])
    failed_before = store.get_job(failed["id"])
    queued_before = store.get_job(queued["id"])

    # Simulate a gateway restart: a brand-new store instance on the same root.
    reopened = MediaJobStore(store.root)
    try:
        recovered = reopened.mark_interrupted_on_startup()
    finally:
        reopened.close()

    active_ids = [evicting["id"], running["id"], postprocessing["id"]]
    assert [row["id"] for row in recovered] == active_ids  # oldest first
    for row, job_id in zip(recovered, active_ids, strict=True):
        assert row["id"] == job_id
        assert row["status"] == "failed"
        assert row["error"] == INTERRUPTED_ERROR
        _assert_utc(row["finished_at"])
        assert row["pgid"] in (1111, 2222, 3333)
        persisted = store.get_job(job_id)
        assert persisted is not None
        assert persisted["status"] == "failed"
        assert persisted["error"] == INTERRUPTED_ERROR
        assert persisted["finished_at"] == row["finished_at"]
        assert persisted["pid"] == row["pid"] and persisted["pgid"] == row["pgid"]

    recovered_by_id = {row["id"]: row for row in recovered}
    assert recovered_by_id[evicting["id"]]["pgid"] == 1111
    assert recovered_by_id[running["id"]]["pgid"] == 2222
    assert recovered_by_id[running["id"]]["started_at"] == "2026-01-01T00:00:01.000000Z"
    assert recovered_by_id[postprocessing["id"]]["pgid"] == 3333

    # Queued work stays queued and terminal rows are untouched.
    assert store.get_job(queued["id"]) == queued_before
    assert store.get_job(completed["id"]) == completed_before
    assert store.get_job(cancelled["id"]) == cancelled_before
    assert store.get_job(failed["id"]) == failed_before
    assert store.get_job(failed["id"])["error"] == "engine exited 1"

    # A second sweep finds nothing left to recover.
    assert store.mark_interrupted_on_startup() == []
    assert (
        store.get_job(evicting["id"])["finished_at"]
        == recovered_by_id[evicting["id"]]["finished_at"]
    )

    # The queued job is still claimable after startup.
    next_job = store.claim_next_queued()
    assert next_job is not None and next_job["id"] == queued["id"]
    assert store.claim_next_queued() is None


# --------------------------------------------------------------------------- #
# Job folders, paths and containment
# --------------------------------------------------------------------------- #


def test_job_paths_are_created_under_the_jobs_root(store: MediaJobStore, tmp_path: Path):
    job = _create(store)
    job_id = job["id"]
    folder = store.job_dir(job_id)
    assert folder == store.root / "jobs" / job_id
    assert folder.is_dir()
    assert store.job_dir(job_id) == folder  # idempotent

    paths = store.job_paths(job_id)
    assert paths["dir"] == folder
    assert paths["request"] == folder / "request.json"
    assert paths["log"] == folder / "run.log"
    assert paths["request_path"] == paths["request"]
    assert paths["log_path"] == paths["log"]
    assert store.request_path(job_id) == paths["request"]
    assert store.log_path(job_id) == paths["log"]

    # Writing the request and log through the returned paths stays contained.
    paths["request"].write_text('{"prompt": "a cat"}', encoding="utf-8")
    paths["log"].write_text("line one\n", encoding="utf-8")
    assert paths["request"].read_text(encoding="utf-8") == '{"prompt": "a cat"}'
    assert paths["log"].read_text(encoding="utf-8") == "line one\n"
    assert paths["request"].resolve().parent == folder.resolve()


def test_job_id_validation_rejects_traversal_and_malformed_ids(
    store: MediaJobStore, tmp_path: Path
):
    sentinel = store.root / "keep.txt"
    sentinel.write_text("do not delete", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")

    job = _create(store)
    job_id = job["id"]
    store.set_status(job_id, "completed")
    (store.job_dir(job_id) / "output.mp4").write_bytes(b"video")

    bad_ids = [
        "",
        "abc",
        "A" * 32,
        "g" * 32,
        "a" * 31,
        "a" * 33,
        "../" + "a" * 29,
        "a" * 32 + "/../../etc/passwd",
        "..\\..\\windows\\system32",
        "a" * 32 + "\x00",
        None,
        123,
    ]
    for bad in bad_ids:
        with pytest.raises((InvalidJobIdError, ValueError)):
            validate_job_id(bad)
        with pytest.raises(InvalidJobIdError):
            store.job_dir(bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidJobIdError):
            store.request_path(bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidJobIdError):
            store.log_path(bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidJobIdError):
            store.job_paths(bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidJobIdError):
            store.delete_job(bad)  # type: ignore[arg-type]

    assert validate_job_id(job_id) == job_id
    assert isinstance(InvalidJobIdError("bad"), JobNotFoundError)
    assert isinstance(InvalidJobIdError("bad"), ValueError)
    assert InvalidJobIdError.status_code == 404

    # None of the rejected calls escaped the jobs root or touched sentinels.
    assert sentinel.read_text(encoding="utf-8") == "do not delete"
    assert outside.read_text(encoding="utf-8") == "outside"
    assert (store.job_dir(job_id) / "output.mp4").read_bytes() == b"video"


def test_job_dir_rejects_symlink_escape(store: MediaJobStore, tmp_path: Path):
    outside = tmp_path / "outside-job"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    job_id = JOB_ID_1
    link = store.jobs_dir / job_id
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available in this environment")

    with pytest.raises(MediaStoreError):
        store.job_dir(job_id)
    with pytest.raises(MediaStoreError):
        store.request_path(job_id)
    assert not (outside / "request.json").exists()

    # A terminal row whose folder was replaced with a symlink: deletion removes
    # only the link and never the directory it points to.
    job = _create(store, job_id=JOB_ID_2)
    store.set_status(job["id"], "completed")
    link2 = store.jobs_dir / job["id"]
    os.symlink(outside, link2, target_is_directory=True)
    assert store.delete_job(job["id"]) is True
    assert not os.path.lexists(link2)
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "secret"


def test_artifact_paths_resolve_and_are_contained(store: MediaJobStore, tmp_path: Path):
    job = _create(store)
    job_id = job["id"]
    assert store.artifact_abs_path(job) is None
    assert store.artifact_abs_path(job_id) is None

    folder = store.job_dir(job_id)
    artifact = folder / "output.mp4"
    artifact.write_bytes(b"fake-mp4")
    meta = {"duration_s": 5.0, "width": 1280, "height": 720, "has_audio": True}

    # Absolute path inside the job folder is normalized to jobs/<id>/...
    updated = store.update_artifact(job_id, artifact, meta)
    assert updated["artifact_path"] == f"jobs/{job_id}/output.mp4"
    assert updated["artifact_url"] == f"/api/media/artifacts/{job_id}"
    assert updated["media_meta"] == meta
    assert json.loads(updated["media_meta_json"]) == meta
    assert store.artifact_abs_path(updated) == artifact.resolve()
    assert store.artifact_abs_path(job_id) == artifact.resolve()
    assert store.artifact_abs_path(updated) == store.artifact_abs_path(job_id)

    # Media-root-relative, job-id-relative and bare-name spellings agree.
    assert (
        store.update_artifact(job_id, f"jobs/{job_id}/output.mp4")["artifact_path"]
        == f"jobs/{job_id}/output.mp4"
    )
    assert (
        store.update_artifact(job_id, f"{job_id}/output.mp4")["artifact_path"]
        == f"jobs/{job_id}/output.mp4"
    )
    assert (
        store.update_artifact(job_id, "output.mp4")["artifact_path"] == f"jobs/{job_id}/output.mp4"
    )
    assert (
        store.update_artifact(job_id, artifact.as_posix())["artifact_path"]
        == f"jobs/{job_id}/output.mp4"
    )

    # media_meta only / clearing.
    assert store.update_artifact(job_id, media_meta={"width": 64})["artifact_path"] == (
        f"jobs/{job_id}/output.mp4"
    )
    cleared_meta = store.update_artifact(job_id, media_meta=None)
    assert cleared_meta["media_meta"] is None and cleared_meta["media_meta_json"] is None
    cleared = store.update_artifact(job_id, artifact_path=None)
    assert cleared["artifact_path"] is None and cleared["artifact_url"] is None
    assert store.artifact_abs_path(cleared) is None

    # Restore a valid artifact before probing traversal rejections.
    store.update_artifact(job_id, "output.mp4")

    # Containment: traversal and paths outside the jobs root are rejected.
    secret = tmp_path / "secret.txt"
    secret.write_text("secret", encoding="utf-8")
    outside_root = tmp_path / "elsewhere"
    outside_root.mkdir()
    (outside_root / "x.mp4").write_bytes(b"x")
    asset_like = store.assets_dir / "x.mp4"
    asset_like.write_bytes(b"x")
    bad_paths = [
        "../secret.txt",
        f"jobs/{job_id}/../../secret.txt",
        "jobs/../secret.txt",
        "../../secret.txt",
        str(secret),
        str(outside_root / "x.mp4"),
        str(asset_like),
        str(store.db_path),
        "\x00",
        "jobs/" + "x" * 32 + "/../../../etc/passwd",
    ]
    for bad in bad_paths:
        with pytest.raises(ValueError):
            store.update_artifact(job_id, bad)
        with pytest.raises(ValueError):
            store.update_job(job_id, artifact_path=bad)
    # Rejected updates left the stored path untouched.
    assert store.get_job(job_id)["artifact_path"] == f"jobs/{job_id}/output.mp4"
    assert store.get_job(job_id)["artifact_url"] == f"/api/media/artifacts/{job_id}"

    with pytest.raises(JobNotFoundError):
        store.update_artifact(JOB_ID_2, "output.mp4")
    with pytest.raises(InvalidJobIdError):
        store.update_artifact("../bad", "output.mp4")


def test_corrupt_stored_artifact_path_is_rejected_on_read(store: MediaJobStore):
    job = _create(store)
    job_id = job["id"]
    store.set_status(job_id, "completed")
    with sqlite3.connect(str(store.db_path)) as conn:
        conn.execute(
            "UPDATE media_jobs SET artifact_path = ? WHERE id = ?",
            ("../outside.mp4", job_id),
        )
        conn.commit()

    stored = store.get_job(job_id)
    assert stored is not None
    assert stored["artifact_path"] == "../outside.mp4"
    with pytest.raises(ValueError):
        store.artifact_abs_path(stored)
    with pytest.raises(ValueError):
        store.artifact_abs_path(job_id)

    with sqlite3.connect(str(store.db_path)) as conn:
        conn.execute(
            "UPDATE media_jobs SET artifact_path = ? WHERE id = ?",
            (f"jobs/{job_id}/../../outside.mp4", job_id),
        )
        conn.commit()
    with pytest.raises(ValueError):
        store.artifact_abs_path(store.get_job(job_id))


# --------------------------------------------------------------------------- #
# Deletion
# --------------------------------------------------------------------------- #


def test_delete_job_removes_only_its_row_and_folder(store: MediaJobStore, tmp_path: Path):
    root_sentinel = store.root / "keep.txt"
    root_sentinel.write_text("root", encoding="utf-8")
    asset_sentinel = store.assets_dir / "keep.png"
    asset_sentinel.write_bytes(b"png")
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_sentinel = outside / "keep.txt"
    outside_sentinel.write_text("outside", encoding="utf-8")

    doomed = _create(store)
    store.set_status(doomed["id"], "completed", artifact_path="output.mp4")
    doomed_folder = store.job_dir(doomed["id"])
    (doomed_folder / "request.json").write_text("{}", encoding="utf-8")
    (doomed_folder / "run.log").write_text("log\n", encoding="utf-8")
    (doomed_folder / "output.mp4").write_bytes(b"video")
    (doomed_folder / "nested").mkdir()
    (doomed_folder / "nested" / "sidecar.wav").write_bytes(b"wav")

    survivor = _create(store)
    store.set_status(survivor["id"], "completed")
    survivor_folder = store.job_dir(survivor["id"])
    (survivor_folder / "output.mp4").write_bytes(b"survivor")

    assert store.delete_job(doomed["id"]) is True
    assert store.get_job(doomed["id"]) is None
    assert not doomed_folder.exists()
    assert store.get_job(survivor["id"]) is not None
    assert (survivor_folder / "output.mp4").read_bytes() == b"survivor"
    assert root_sentinel.read_text(encoding="utf-8") == "root"
    assert asset_sentinel.read_bytes() == b"png"
    assert outside_sentinel.read_text(encoding="utf-8") == "outside"
    assert store.jobs_dir.is_dir() and store.assets_dir.is_dir()

    # Deleting again is a harmless False; invalid ids raise.
    assert store.delete_job(doomed["id"]) is False
    assert store.delete_job(JOB_ID_3) is False
    with pytest.raises(InvalidJobIdError):
        store.delete_job("../" + "a" * 29)


def test_delete_job_rejects_active_jobs(store: MediaJobStore):
    queued = _create(store)
    queued_folder = store.job_dir(queued["id"])
    (queued_folder / "request.json").write_text("{}", encoding="utf-8")
    with pytest.raises(JobActiveError) as excinfo:
        store.delete_job(queued["id"])
    assert excinfo.value.status_code == 409
    assert excinfo.value.status == "queued"
    assert store.get_job(queued["id"]) is not None
    assert (queued_folder / "request.json").exists()

    claimed = store.claim_next_queued()
    assert claimed is not None
    for phase in ("evicting_gpus", "running", "postprocessing"):
        if phase != "evicting_gpus":
            store.update_job(queued["id"], status=phase)
        with pytest.raises(JobActiveError) as excinfo:
            store.delete_job(queued["id"])
        assert excinfo.value.status == phase
        assert store.get_job(queued["id"]) is not None
        assert queued_folder.exists()

    # Terminal states are deletable: completed, failed and cancelled.
    for terminal, action in (
        ("completed", lambda job_id: store.set_status(job_id, "completed")),
        ("failed", lambda job_id: store.set_status(job_id, "failed", error="boom")),
        ("cancelled", lambda job_id: store.cancel_queued(job_id)),
    ):
        job = _create(store)
        store.job_dir(job["id"]).mkdir(exist_ok=True)
        action(job["id"])
        assert store.get_job(job["id"])["status"] == terminal
        assert store.delete_job(job["id"]) is True
        assert store.get_job(job["id"]) is None
        assert not (store.jobs_dir / job["id"]).exists()


# --------------------------------------------------------------------------- #
# Persistence across store instances
# --------------------------------------------------------------------------- #


def test_state_is_shared_across_store_instances(tmp_path: Path):
    root = tmp_path / "media"
    first = MediaJobStore(root)
    second = MediaJobStore(root)
    try:
        job = _create(first)
        assert second.get_job(job["id"]) == job

        first.update_job(job["id"], status="running", pid=999, pgid=999)
        first.set_progress(job["id"], {"stage": "denoise", "step": 2, "total_steps": 4})
        second.update_artifact(job["id"], "output.mp4", {"width": 640, "height": 360})
        second.set_status(job["id"], "completed")

        seen = first.get_job(job["id"])
        assert seen is not None
        assert seen["status"] == "completed"
        assert seen["pid"] == 999 and seen["pgid"] == 999
        assert seen["progress"]["stage"] == "denoise"
        assert seen["artifact_path"] == f"jobs/{job['id']}/output.mp4"
        assert seen["media_meta"] == {"width": 640, "height": 360}
        _assert_utc(seen["finished_at"])
        assert second.list_jobs()[1] == 1
    finally:
        first.close()
        second.close()

    # Reopening after both handles closed still sees the durable row.
    third = MediaJobStore(root)
    try:
        row = third.get_job(job["id"])
        assert row is not None and row["status"] == "completed"
        assert row["artifact_url"] == f"/api/media/artifacts/{job['id']}"
    finally:
        third.close()
