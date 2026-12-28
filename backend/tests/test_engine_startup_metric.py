"""Dedicated engine start-to-ready timing and its effect on back-off and latency."""

from __future__ import annotations

import asyncio
import sys
import time

import pytest

from backend.proxy.launch_spec import EnvSpec, LaunchSpec
from backend.proxy.studio.accounting import Accounting
from backend.proxy.studio.leases import GpuLeaseBusyError, GpuLeaseManager
from backend.proxy.studio.observation import finalize_observation
from backend.proxy.studio.registry import ProcessRegistry


def _spec(model: str = "demo") -> LaunchSpec:
    return LaunchSpec(
        model_id=model,
        engine_id="fake",
        engine_install_id="fake",
        executable=sys.executable,
        argv=["-c", "import time; time.sleep(60)"],
        cwd=None,
        env=EnvSpec(set={"CUDA_VISIBLE_DEVICES": "0"}),
    )


@pytest.mark.asyncio
async def test_registry_records_engine_start_to_ready_separately(monkeypatch):
    async def factory(model):
        return _spec(model), "r" * 64, None

    registry = ProcessRegistry(factory, readiness_timeout=2)

    async def slow_ready(_generation):
        await asyncio.sleep(0.06)

    monkeypatch.setattr(registry, "_wait_ready", slow_ready)

    async def terminate(generation):
        # Windows has no os.killpg; this test only needs the child reaped.
        generation.process.kill()
        await asyncio.to_thread(generation.process.wait)
        generation._terminated = True

    monkeypatch.setattr(registry, "_terminate", terminate)
    try:
        generation = await registry.acquire("demo")
        assert generation.engine_start_to_ready_ms >= 50
        assert generation.ready_monotonic >= generation.started_monotonic
        # Throughput windows start at readiness, not process spawn.
        assert generation.stats_since == generation.ready_wall
        stats = registry.engine_start_to_ready_stats("demo")
        assert stats["samples"] == 1
        assert stats["p90_ms"] == generation.engine_start_to_ready_ms

        row = registry.snapshot()[0]
        assert row["engine_start_to_ready_ms"] == generation.engine_start_to_ready_ms
        assert row["p50_engine_start_to_ready_ms"] == generation.engine_start_to_ready_ms
        assert row["p95_engine_start_to_ready_ms"] == generation.engine_start_to_ready_ms
        assert row["engine_start_to_ready_samples"] == 1

        # A warm request reuses the generation and does not add a startup sample.
        warm = await registry.acquire("demo")
        assert warm is generation
        assert registry.engine_start_to_ready_stats("demo")["samples"] == 1
        registry.release(generation)
        registry.release(warm)
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_busy_hint_includes_the_models_measured_startup_time():
    manager = GpuLeaseManager()

    async def factory(model):
        return _spec(model), "r" * 64, None

    registry = ProcessRegistry(factory, lease_manager=manager)
    registry._record_engine_start_to_ready("demo", 40_000)
    registry._record_engine_start_to_ready("demo", 60_000)
    owner = "media:" + "a" * 32
    lease = await manager.acquire([0], owner=owner)
    manager.set_busy_hint_provider(
        lambda _lease: {
            "retry_after": 48,
            "eta_s": 48,
            "job_id": "a" * 32,
            "job_status": "running",
            "lease_state": "ready",
        }
    )
    try:
        with pytest.raises(GpuLeaseBusyError) as caught:
            await registry.acquire("demo")
        error = caught.value
        detail = error.payload()["detail"]
        # p90 startup (60 s) is added to the 48 s remaining lease estimate.
        assert error.retry_after == 108
        assert detail["eta_s"] == 108.0
        assert detail["engine_start_to_ready_ms"] == 60_000.0
        assert detail["retry_after"] == 108
    finally:
        manager.release(lease)
        await registry.close()


@pytest.mark.asyncio
async def test_eviction_probe_stays_short_even_with_startup_history():
    manager = GpuLeaseManager()

    async def factory(model):
        return _spec(model), "r" * 64, None

    registry = ProcessRegistry(factory, lease_manager=manager)
    registry._record_engine_start_to_ready("demo", 60_000)
    lease = await manager.acquire([0], owner="media:" + "b" * 32)
    manager.set_busy_hint_provider(
        lambda _lease: {
            "retry_after": 5,
            "eta_s": 5,
            "job_status": "evicting_gpus",
            "lease_state": "evicting",
        }
    )
    try:
        with pytest.raises(GpuLeaseBusyError) as caught:
            await registry.acquire("demo")
        error = caught.value
        assert error.retry_after == 5
        assert "engine_start_to_ready_ms" not in error.payload()["detail"]
    finally:
        manager.release(lease)
        await registry.close()


def test_startup_excluded_from_request_latency_ttft_and_effective_rate():
    cold = finalize_observation(
        input_total=1000,
        output_total=100,
        usage_reported=True,
        usage_authoritative=True,
        first_output_ms=4000,
        last_output_ms=4800,
        terminal_ms=5000,
        ttft_ms=4000,
        latency_ms=5000,
        engine_start_to_ready_ms=3000,
        output_event_count=10,
    )
    assert cold["engine_start_to_ready_ms"] == 3000.0
    assert cold["latency_excluding_startup_ms"] == 2000.0
    assert cold["ttft_excluding_startup_ms"] == 1000.0
    # End-to-end observations remain available, unchanged.
    assert cold["ttft_ms"] == 4000
    # 100 tokens over 2 s of non-startup request time, not over 5 s.
    assert cold["request_effective_tokens_per_second"] == pytest.approx(50.0)
    # Decode rate is first-to-last output and never included startup.
    assert cold["proxy_decode_tokens_per_second"] == pytest.approx(123.75)

    warm = finalize_observation(
        input_total=1000,
        output_total=100,
        usage_reported=True,
        usage_authoritative=True,
        first_output_ms=4000,
        last_output_ms=4800,
        terminal_ms=5000,
        ttft_ms=4000,
        latency_ms=5000,
        engine_start_to_ready_ms=None,
        output_event_count=10,
    )
    assert warm["engine_start_to_ready_ms"] is None
    assert warm["latency_excluding_startup_ms"] == 5000.0
    assert warm["ttft_excluding_startup_ms"] == 4000.0
    assert warm["request_effective_tokens_per_second"] == pytest.approx(20.0)


def test_proxy_summary_reports_startup_separately_and_excludes_it_from_regular_metrics(tmp_path):
    accounting = Accounting(str(tmp_path / "accounting.sqlite3"))
    started = time.time()
    cold = {
        "id": "cold",
        "started_at": started,
        "state": "completed",
        "status": 200,
        "latency_ms": 5000,
        "latency_excluding_startup_ms": 2000,
        "ttft_ms": 4000,
        "ttft_excluding_startup_ms": 1000,
        "engine_start_to_ready_ms": 3000,
        "output_tokens": 100,
        "input_tokens": 10,
    }
    warm = {
        "id": "warm",
        "started_at": started + 0.001,
        "state": "completed",
        "status": 200,
        "latency_ms": 1000,
        "ttft_ms": 500,
        "output_tokens": 20,
        "input_tokens": 5,
    }
    accounting.finish(cold)
    accounting.finish(warm)
    accounting.flush()
    summary = accounting.summary()

    # Regular latency and TTFT percentiles use the derived non-startup values.
    assert summary["p50_latency_ms"] == 1000
    assert summary["p95_latency_ms"] == 2000
    assert summary["p50_ttft_ms"] == 500
    assert summary["p95_ttft_ms"] == 1000
    # The cold-start data point is a separate series.
    assert summary["p50_engine_start_to_ready_ms"] == 3000
    assert summary["p95_engine_start_to_ready_ms"] == 3000
    assert summary["engine_start_to_ready_samples"] == 1
