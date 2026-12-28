"""Dynamic Retry-After hints for inference starts blocked by media GPU leases."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.media.lease_retry import (
    DEFAULT_RETRY_AFTER_SECONDS,
    MAX_RETRY_AFTER_SECONDS,
    MIN_RETRY_AFTER_SECONDS,
    MediaLeaseRetryEstimator,
    TRANSITION_RETRY_AFTER_SECONDS,
)
from backend.media.manifest import default_manifest_registry
from backend.media.service import MediaService
from backend.media.store import MediaJobStore
from backend.proxy.studio.leases import (
    GpuLease,
    GpuLeaseBusyError,
    GpuLeaseManager,
    RegistryError,
)

NOW = 1_800_000_000.0
VIDEO = "minimax_h3_ref2va_turbo8"
IMAGE = "minimax_h3_image"
ENGINE = "1catrt"
PROFILE = "v100_tp4"


@pytest.fixture
def store(tmp_path: Path):
    instance = MediaJobStore(tmp_path / "media")
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def manifests():
    return default_manifest_registry()


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _video_params(duration: float = 3, megapixels: float = 0.4, steps: int = 8):
    return {
        "prompt": "A golden retriever on a beach",
        "duration": duration,
        "megapixels": megapixels,
        "steps": steps,
        "aspect_ratio": "16:9",
        "sol_vae": True,
    }


def _add_job(
    store: MediaJobStore,
    *,
    status: str = "queued",
    preset: str = VIDEO,
    profile: str = PROFILE,
    params: dict | None = None,
    elapsed: float | None = None,
    started: float | None = None,
    finished: float | None = None,
) -> dict:
    kind = "video" if preset == VIDEO else "image"
    row = store.create_job(
        preset,
        kind,
        ENGINE,
        profile,
        params if params is not None else _video_params(),
        status="queued",
    )
    updates: dict = {"status": status}
    if started is not None:
        updates["started_at"] = _iso(started)
    if finished is not None:
        updates["finished_at"] = _iso(finished)
    if elapsed is not None:
        updates["progress"] = {"stage": "running", "elapsed_s": elapsed}
    store.update_job(row["id"], **updates)
    return store.get_job(row["id"]) or row


def _lease(owner: str, *, state: str = "ready", devices=(0, 1, 2, 3)) -> GpuLease:
    return GpuLease(
        id="lease-" + owner[:8],
        owner=owner,
        selection=tuple(str(item) for item in devices),
        devices=tuple(devices),
        state=state,
    )


def _completed_video(store: MediaJobStore, *, duration: float = 68.0) -> dict:
    finished = NOW - 2000
    return _add_job(
        store,
        status="completed",
        params=_video_params(),
        started=finished - duration,
        finished=finished,
        elapsed=duration,
    )


def _running_video(
    store: MediaJobStore,
    *,
    elapsed: float = 20.0,
    params: dict | None = None,
    status: str = "running",
) -> dict:
    return _add_job(
        store,
        status=status,
        params=params,
        started=NOW - elapsed,
        elapsed=elapsed,
    )


def _estimator(store: MediaJobStore, manifests) -> MediaLeaseRetryEstimator:
    return MediaLeaseRetryEstimator(store, manifests, clock=lambda: NOW)


# --------------------------------------------------------------------------- #
# Estimator logic
# --------------------------------------------------------------------------- #


def test_running_job_uses_completed_history_and_elapsed_time(store, manifests):
    _completed_video(store)
    active = _running_video(store, elapsed=20)
    hint = _estimator(store, manifests).hint_for_lease(_lease(f"media:{active['id']}"))

    assert hint["retry_after"] == 48
    assert hint["eta_s"] == 48.0
    assert hint["job_id"] == active["id"]
    assert hint["job_status"] == "running"
    assert hint["lease_state"] == "ready"
    assert hint["elapsed_s"] == 20.0
    assert "queue_depth" not in hint


def test_queue_eta_includes_overlapping_queued_video_jobs(store, manifests):
    _completed_video(store)
    active = _running_video(store, elapsed=20)
    _add_job(store, params=_video_params())
    _add_job(store, params=_video_params())
    hint = _estimator(store, manifests).hint_for_lease(_lease(f"media:{active['id']}"))

    # 48 s left on the active video + two overlapping queued 68 s videos.
    assert hint["queue_depth"] == 2
    assert hint["queue_eta_s"] == 136.0
    assert hint["eta_s"] == 184.0
    # Individual hints stay bounded so a long queue cannot park a client for minutes.
    assert hint["retry_after"] == MAX_RETRY_AFTER_SECONDS


def test_queued_jobs_on_disjoint_devices_do_not_extend_the_hint(store, manifests):
    _completed_video(store)
    active = _running_video(store, elapsed=20)
    _add_job(store, params=_video_params())
    # The test lease is on GPU 5; queued v100_tp4 jobs use [0,1,2,3].
    hint = _estimator(store, manifests).hint_for_lease(
        _lease(f"media:{active['id']}", devices=(5,))
    )

    assert "queue_depth" not in hint
    assert "queue_eta_s" not in hint
    assert hint["retry_after"] == 48


def test_transition_phases_use_a_short_refresh_hint(store, manifests):
    _completed_video(store)
    active = _running_video(store, elapsed=0.5, status="evicting_gpus")
    for state in ("evicting", "draining"):
        hint = _estimator(store, manifests).hint_for_lease(
            _lease(f"media:{active['id']}", state=state)
        )
        assert hint["retry_after"] == TRANSITION_RETRY_AFTER_SECONDS
        assert hint["eta_s"] == TRANSITION_RETRY_AFTER_SECONDS
        assert hint["job_status"] == "evicting_gpus"


def test_overrun_falls_back_to_the_default_hint_instead_of_hot_looping(store, manifests):
    _completed_video(store)
    # The job has already exceeded its historical p90; a quick retry would just
    # meet the same lease again.
    active = _running_video(store, elapsed=100)
    hint = _estimator(store, manifests).hint_for_lease(_lease(f"media:{active['id']}"))

    assert hint["retry_after"] == DEFAULT_RETRY_AFTER_SECONDS
    assert hint["eta_s"] == float(DEFAULT_RETRY_AFTER_SECONDS)


def test_video_work_parameters_scale_the_estimate(store, manifests):
    _completed_video(store)  # 3 s / 0.4 MP / 8 steps completed in 68 s
    target = _video_params(duration=5, megapixels=0.5, steps=8)
    active = _running_video(store, elapsed=80, params=target)
    hint = _estimator(store, manifests).hint_for_lease(_lease(f"media:{active['id']}"))

    # Work units grow 3*0.4*8 -> 5*0.5*8 (x2.083): expected 141.67 s total,
    # leaving 61.67 s after 80 s elapsed.
    assert hint["retry_after"] == 62
    assert hint["eta_s"] == 61.7


def test_no_history_uses_default_and_non_media_owner_has_no_eta(store, manifests):
    active = _running_video(store, elapsed=5)
    estimator = _estimator(store, manifests)
    no_history = estimator.hint_for_lease(_lease(f"media:{active['id']}"))
    assert no_history["retry_after"] == DEFAULT_RETRY_AFTER_SECONDS

    foreign = estimator.hint_for_lease(_lease("job-1", state="evicting"))
    assert foreign == {"lease_state": "evicting"}


def test_unknown_profile_for_queued_job_is_counted_conservatively(store, manifests):
    _completed_video(store)
    active = _running_video(store, elapsed=20)
    _add_job(store, params=_video_params(), profile="removed_profile")
    hint = _estimator(store, manifests).hint_for_lease(_lease(f"media:{active['id']}"))

    assert hint["queue_depth"] == 1
    # No completed history for that profile: it is still counted, at the
    # generic default rather than silently ignored.
    assert hint["queue_eta_s"] == float(DEFAULT_RETRY_AFTER_SECONDS)


# --------------------------------------------------------------------------- #
# Lease manager normalization and response contract
# --------------------------------------------------------------------------- #


def test_lease_manager_sanitizes_and_clamps_provider_hints():
    manager = GpuLeaseManager()
    lease = _lease("media:abc", state="ready")
    manager.set_busy_hint_provider(
        lambda _lease: {
            "retry_after": 999,
            "job_id": "job-1",
            "job_status": "running",
            "eta_s": 300,
            "elapsed_s": "12.34",
            "queue_depth": "2",
            "unexpected": "ignored",
        }
    )
    hint = manager.busy_hint_for_lease(lease)
    assert hint["retry_after"] == MAX_RETRY_AFTER_SECONDS
    assert hint["job_id"] == "job-1"
    assert hint["job_status"] == "running"
    assert hint["eta_s"] == 300.0
    assert hint["elapsed_s"] == 12.3
    assert hint["queue_depth"] == 2
    assert hint["lease_state"] == "ready"
    assert "unexpected" not in hint

    manager.set_busy_hint_provider(lambda _lease: {"retry_after": 0.1})
    assert manager.busy_hint_for_lease(lease)["retry_after"] == MIN_RETRY_AFTER_SECONDS

    def broken(_lease):
        raise RuntimeError("estimator exploded")

    manager.set_busy_hint_provider(broken)
    assert manager.busy_hint_for_lease(lease) == {}

    manager.clear_busy_hint_provider(broken)
    manager.set_busy_hint_provider(lambda _lease: {"retry_after": 47})
    manager.clear_busy_hint_provider(lambda _lease: {"retry_after": 9})
    assert manager.busy_hint_for_lease(lease)["retry_after"] == 47
    manager.clear_busy_hint_provider()
    assert manager.busy_hint_for_lease(lease) == {}


def test_busy_error_uses_dynamic_retry_after_payload_and_header():
    manager = GpuLeaseManager()
    lease = _lease("media:" + "a" * 32, state="ready")
    manager.set_busy_hint_provider(
        lambda _lease: {
            "retry_after": 47,
            "job_id": "a" * 32,
            "job_status": "running",
            "eta_s": 47.0,
            "elapsed_s": 20.0,
            "queue_depth": 1,
            "queue_eta_s": 27.0,
        }
    )
    hint = manager.busy_hint_for_lease(lease)
    error = GpuLeaseBusyError.for_conflict("demo", lease, ("0",), retry_hint=hint)

    assert error.retry_after == 47
    payload = error.payload()
    detail = payload["detail"]
    assert detail["retry_after"] == 47
    assert detail["job_id"] == "a" * 32
    assert detail["job_status"] == "running"
    assert detail["eta_s"] == 47.0
    assert detail["queue_depth"] == 1
    assert detail["lease_state"] == "ready"
    assert RegistryError.response_headers(error) == [(b"retry-after", b"47")]
    assert RegistryError.response(error)[0] == 503


def test_busy_error_without_hint_keeps_the_generic_30_second_contract():
    lease = _lease("job-1", state="ready")
    error = GpuLeaseBusyError.for_conflict("demo", lease)
    assert error.retry_after == 30
    assert RegistryError.response_headers(error) == [(b"retry-after", b"30")]
    assert "job_id" not in error.payload()["detail"]


@pytest.mark.asyncio
async def test_media_service_registers_and_clears_the_lease_hint_provider(
    tmp_path, store, manifests
):
    class _Runner:
        async def start(self):
            return None

        async def stop(self):
            return None

    manager = GpuLeaseManager()
    service = MediaService(
        root=str(tmp_path / "media"),
        store=store,
        manifests=manifests,
        leases=manager,
        runner=_Runner(),
    )
    job_id = ""
    try:
        await service.startup()
        # Claiming/running jobs are created after startup: the startup sweep
        # correctly marks pre-existing active rows as interrupted.
        _completed_video(store)
        active = _running_video(store, elapsed=20)
        job_id = active["id"]
        hint = manager.busy_hint_for_lease(_lease(f"media:{active['id']}"))
        assert hint["retry_after"] == 48
        assert hint["job_id"] == active["id"]
    finally:
        await service.shutdown()
    assert manager.busy_hint_for_lease(_lease(f"media:{job_id}")) == {}
