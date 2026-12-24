"""Regression coverage for control-plane threading and loop responsiveness.

These tests are deliberately process-local: they use blocking fakes that release
the GIL (``time.sleep``) and assert that the API event loop keeps running while
the work happens. They do not claim a multi-core speedup for pure Python.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from backend import concurrency
from backend.routes.engine_versions import LIFECYCLE, lifecycle_status


class _SlowInstaller:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.calls = 0

    def status(self) -> dict:
        self.calls += 1
        time.sleep(self.seconds)
        return {"installed": False}


def _lifecycle(installer: _SlowInstaller) -> SimpleNamespace:
    return SimpleNamespace(
        engine_id="slow",
        verbs={},
        get_installer=lambda: installer,
        url_prefix="/api/slow",
    )


@pytest.mark.asyncio
async def test_independent_engine_status_probes_run_concurrently():
    installers = [_SlowInstaller(0.2) for _ in range(4)]

    started = time.perf_counter()
    results = await asyncio.gather(
        *(lifecycle_status(_lifecycle(installer)) for installer in installers)
    )
    elapsed = time.perf_counter() - started

    assert results == [{"installed": False}] * 4
    assert [installer.calls for installer in installers] == [1, 1, 1, 1]
    # Serial execution would take >= 0.8 s. Leave generous CI headroom.
    assert elapsed < 0.65


@pytest.mark.asyncio
async def test_slow_engine_status_does_not_stall_the_event_loop():
    probe = asyncio.create_task(lifecycle_status(_lifecycle(_SlowInstaller(0.35))))
    await asyncio.sleep(0.02)

    overruns = []
    started = time.perf_counter()
    while not probe.done() and time.perf_counter() - started < 2.0:
        tick = time.perf_counter()
        await asyncio.sleep(0.01)
        overruns.append(max(0.0, (time.perf_counter() - tick) - 0.01))
    result = await probe

    assert result == {"installed": False}
    assert overruns
    assert max(overruns) < 0.15


@pytest.mark.asyncio
async def test_blocking_pool_overlaps_independent_work():
    state = {"current": 0, "peak": 0}
    lock = threading.Lock()

    def work() -> bool:
        with lock:
            state["current"] += 1
            state["peak"] = max(state["peak"], state["current"])
        try:
            time.sleep(0.15)
            return True
        finally:
            with lock:
                state["current"] -= 1

    results = await asyncio.gather(*(concurrency.run_blocking(work) for _ in range(4)))

    assert results == [True] * 4
    assert state["peak"] >= 2


def test_blocking_worker_count_honours_override(monkeypatch):
    monkeypatch.setenv("STUDIO_BLOCKING_WORKERS", "3")
    assert concurrency.blocking_worker_count() == 3
    assert concurrency.effective_cpu_count() >= 1


def test_build_parallelism_respects_cpus_and_memory(monkeypatch):
    from backend.concurrency import KIB_PER_GIB
    from backend.engines.python.cmake_build import CmakeBuildHost

    host = object.__new__(CmakeBuildHost)
    monkeypatch.delenv("STUDIO_BUILD_THREADS", raising=False)
    monkeypatch.delenv("STUDIO_BUILD_JOBS", raising=False)
    monkeypatch.setattr(concurrency, "effective_cpu_count", lambda: 7)
    monkeypatch.setattr(concurrency, "_read_meminfo_available_kib", lambda: 64 * KIB_PER_GIB)
    monkeypatch.setattr(concurrency, "_read_cgroup_available_kib", lambda: 0)
    assert host.get_optimal_build_threads() == 7

    # A 20 GiB host cannot feed seven 8 GiB CUDA compile jobs; the memory
    # bound wins so the box keeps answering during the build.
    monkeypatch.setattr(concurrency, "_read_meminfo_available_kib", lambda: 20 * KIB_PER_GIB)
    assert host.get_optimal_build_threads() == 2

    monkeypatch.setenv("STUDIO_BUILD_THREADS", "6")
    assert host.get_optimal_build_threads() == 6


def test_build_job_budget_uses_cgroup_headroom_over_host_memory(monkeypatch):
    from backend.concurrency import KIB_PER_GIB

    monkeypatch.delenv("STUDIO_BUILD_JOBS", raising=False)
    monkeypatch.setattr(concurrency, "effective_cpu_count", lambda: 32)
    monkeypatch.setattr(concurrency, "_read_meminfo_available_kib", lambda: 200 * KIB_PER_GIB)
    monkeypatch.setattr(concurrency, "_read_cgroup_available_kib", lambda: 36 * KIB_PER_GIB)
    # 36 GiB of container headroom, 4.5 GiB reserve (an eighth), 8 GiB per
    # CUDA job: three jobs, not the 32 the CPU count would allow.
    assert concurrency.build_job_budget(per_job_kib=8 * KIB_PER_GIB) == 3


def test_build_job_budget_falls_back_to_cpus_without_memory_info(monkeypatch):
    monkeypatch.delenv("STUDIO_BUILD_JOBS", raising=False)
    monkeypatch.setattr(concurrency, "effective_cpu_count", lambda: 12)
    monkeypatch.setattr(concurrency, "_read_meminfo_available_kib", lambda: 0)
    monkeypatch.setattr(concurrency, "_read_cgroup_available_kib", lambda: 0)
    assert concurrency.build_job_budget() == 12


def test_build_job_budget_honours_the_override(monkeypatch):
    monkeypatch.setenv("STUDIO_BUILD_JOBS", "5")
    monkeypatch.setattr(concurrency, "effective_cpu_count", lambda: 32)
    monkeypatch.setattr(
        concurrency,
        "available_memory_kib",
        lambda: 8 * concurrency.KIB_PER_GIB,
    )
    assert concurrency.build_job_budget() == 5


def test_loop_stall_warning_is_thresholded_and_rate_limited(monkeypatch, caplog):
    from backend import ops_metrics

    monkeypatch.setattr(ops_metrics, "_last_stall_warning", 0.0)
    monkeypatch.delenv("STUDIO_LOOP_STALL_WARN_SECONDS", raising=False)
    with caplog.at_level("WARNING", logger=ops_metrics.logger.name):
        assert ops_metrics.warn_loop_stall(0.2) is False
        assert ops_metrics.warn_loop_stall(3.5) is True
        # A second stall inside the window is counted but not logged again.
        assert ops_metrics.warn_loop_stall(9.0) is False
    messages = [record.message for record in caplog.records]
    assert any("Event loop stalled for 3.5s" in message for message in messages)
    assert len(messages) == 1
    assert ops_metrics.snapshot_metrics()["event_loop_stalls"] >= 1


@pytest.mark.asyncio
async def test_loop_monitor_samples_at_four_hertz(monkeypatch):
    from backend import ops_metrics

    delays = []

    async def stop_after_first_sleep(interval):
        delays.append(interval)
        raise asyncio.CancelledError

    monkeypatch.setattr(ops_metrics.asyncio, "sleep", stop_after_first_sleep)
    with pytest.raises(asyncio.CancelledError):
        await ops_metrics.monitor_event_loop()
    assert delays == [0.25]


def test_admission_cache_tracks_the_settings_revision(tmp_path, monkeypatch):
    from backend import data_store, inference_auth
    from backend.data_store import DataStore

    store = DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    inference_auth.clear_policy_cache()

    assert inference_auth.request_identity({}) == {
        "id": "anonymous",
        "name": "Anonymous",
        "anonymous": True,
    }

    store.write_document(
        "settings.yaml",
        {"proxy": {"backend": "studio", "allow_anonymous": False}},
    )
    assert inference_auth.request_identity({}) is None


@pytest.mark.asyncio
async def test_engine_status_endpoint_overlaps_probes_and_keeps_liveness():
    """The Engines page requests every engine's status at once.

    Before the status probe moved to the blocking pool these requests
    serialized on the event loop: four 200 ms probes took ~800 ms and blocked
    every other request for the duration of each probe.
    """
    from backend.main import app

    original = LIFECYCLE["vllm"]
    LIFECYCLE["vllm"] = dataclasses.replace(original, get_installer=lambda: _SlowInstaller(0.2))
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://studio") as client:
            started = time.perf_counter()
            responses = await asyncio.gather(
                *(client.get("/api/engines/vllm/status") for _ in range(4))
            )
            elapsed = time.perf_counter() - started

            gaps = []
            status = asyncio.create_task(client.get("/api/engines/vllm/status"))
            await asyncio.sleep(0.02)
            while not status.done():
                tick = time.perf_counter()
                live = await client.get("/api/live")
                gaps.append(time.perf_counter() - tick)
                assert live.status_code == 200
                await asyncio.sleep(0.01)
            assert (await status).status_code == 200
    finally:
        LIFECYCLE["vllm"] = original

    assert [response.status_code for response in responses] == [200, 200, 200, 200]
    # Four serial 200 ms probes would need >= 0.8 s.
    assert elapsed < 0.65
    assert gaps
    assert max(gaps) < 0.15
