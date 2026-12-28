"""GPU lease coordinator contract: exclusivity, eviction, drain, and LLM blocking.

All probes, inventories, registries, and processes are fakes/monkeypatched;
no test touches NVML, a real GPU, a live engine, or the public network.
"""

import asyncio
import gc
import sys
import weakref
from types import SimpleNamespace

import httpx
import pytest

from backend.proxy.launch_spec import EnvSpec, LaunchSpec
from backend.proxy.studio import registry as registry_module
from backend.proxy.studio.dataplane import ResolvedModel, StudioDataPlane
from backend.proxy.studio.leases import (
    DRAIN_POLL_INTERVAL_SECONDS,
    DRAIN_TIMEOUT_SECONDS,
    GPU_LEASE_BUSY,
    GpuLeaseBusyError,
    GpuLeaseDrainError,
    GpuLeaseManager,
    get_gpu_lease_manager,
    gpu_device_sets_overlap,
    normalize_gpu_selection,
    reset_gpu_lease_manager_for_tests,
    resolve_gpu_selection,
    set_gpu_lease_manager,
)
from backend.proxy.studio.registry import Generation, ProcessRegistry, RegistryError


@pytest.fixture(autouse=True)
def _isolated_gpu_leases():
    """The coordinator is process-global; never leak a lease or waiter between tests."""
    reset_gpu_lease_manager_for_tests()
    yield
    reset_gpu_lease_manager_for_tests()


def _gpu_rows(*, free=(8192, 8192), uuids=("GPU-aaaa", "GPU-bbbb")):
    return [
        {
            "index": index,
            "uuid": uuids[index] if index < len(uuids) else "",
            "name": f"Fake GPU {index}",
            "total_mib": 16384,
            "free_mib": free[index] if index < len(free) else free[-1],
            "used_mib": 0,
        }
        for index in range(len(uuids))
    ]


def _probe_payload(*rows, error=None):
    return {
        "vendor": "nvidia" if rows else None,
        "gpus": [dict(row) for row in rows],
        "tooling": "nvml",
        "error": error,
    }


class FakeClock:
    """Deterministic monotonic clock whose sleep advances time without waiting."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    async def sleep(self, delay):
        self.sleeps.append(delay)
        self.now += delay
        await asyncio.sleep(0)


def _manager(probe, *, rows=None, **kwargs):
    rows = _gpu_rows() if rows is None else rows
    return GpuLeaseManager(
        probe=probe,
        inventory=lambda: [dict(row) for row in rows],
        **kwargs,
    )


def _spec(model="demo", devices="0"):
    values = {} if devices is None else {"CUDA_VISIBLE_DEVICES": devices}
    return LaunchSpec(
        model_id=model,
        engine_id="fake",
        engine_install_id="fake",
        executable=sys.executable,
        argv=["-c", "import time; time.sleep(60)"],
        cwd=None,
        env=EnvSpec(set=values),
    )


def _generation(model="demo", selection=("0",), *, ready=True, pid=100):
    process = SimpleNamespace(pid=pid, poll=lambda: None)
    return Generation(
        model,
        "r" * 64,
        3000 + pid,
        process,
        "fake",
        ready=ready,
        gpu_selection=selection,
    )


def test_normalize_and_resolve_cuda_selections_map_ids_uuids_and_all():
    rows = _gpu_rows()
    assert normalize_gpu_selection(None) == ()
    assert normalize_gpu_selection("") == ()
    assert normalize_gpu_selection("-1") == ()
    assert normalize_gpu_selection("0, 1") == ("0", "1")
    assert normalize_gpu_selection(["GPU-aaaa", 1]) == ("GPU-aaaa", "1")
    assert normalize_gpu_selection("0,all") == ("all",)

    by_uuid = resolve_gpu_selection("GPU-bbbb", rows)
    assert by_uuid.indices == frozenset({1})
    assert by_uuid.unresolved == frozenset()
    inherited = resolve_gpu_selection("all", rows)
    assert inherited.all_devices is True and inherited.indices == frozenset({0, 1})
    unknown = resolve_gpu_selection("GPU-missing", rows)
    assert unknown.indices == frozenset() and unknown.unresolved == frozenset({"gpu-missing"})

    assert gpu_device_sets_overlap(
        resolve_gpu_selection("0", rows), resolve_gpu_selection("GPU-aaaa", rows)
    )
    assert gpu_device_sets_overlap(
        resolve_gpu_selection("all", rows), resolve_gpu_selection("1", rows)
    )
    assert not gpu_device_sets_overlap(
        resolve_gpu_selection("0", rows), resolve_gpu_selection("1", rows)
    )
    assert not gpu_device_sets_overlap(
        resolve_gpu_selection("0", rows), resolve_gpu_selection(None, rows)
    )
    # Without inventory evidence an unknown UUID is conservatively overlapping.
    assert gpu_device_sets_overlap(
        resolve_gpu_selection("0", rows), resolve_gpu_selection("GPU-missing", rows)
    )


@pytest.mark.asyncio
async def test_acquire_is_exclusive_and_waits_for_overlapping_lease():
    manager = _manager(lambda: _probe_payload(*_gpu_rows()))
    first = await manager.acquire([0], owner="job-1")
    assert first.devices == (0,)
    assert manager.conflicts([0])["leased"] is True
    assert manager.conflicts([1])["leased"] is False

    waiter = asyncio.create_task(manager.acquire([0, 1], owner="job-2"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not waiter.done()
    snapshot = manager.snapshot()
    assert snapshot["leases"][0]["id"] == first.id
    assert [entry["owner"] for entry in snapshot["waiters"]] == ["job-2"]
    assert manager.conflicts([1])["waiting"][0]["owner"] == "job-2"

    # A non-overlapping lease still proceeds while the waiter is blocked.
    side = await manager.acquire([1], owner="job-side")
    assert side.devices == (1,)
    assert not waiter.done()
    manager.release(side)
    assert not waiter.done()

    assert bool(manager.release(first)) is True
    second = await asyncio.wait_for(waiter, timeout=1)
    assert second.owner == "job-2" and second.devices == (0, 1)
    manager.release(second)
    assert manager.conflicts("all")["leased"] is False


@pytest.mark.asyncio
async def test_cancelled_waiter_leaves_no_lease_or_waiter_behind():
    manager = _manager(lambda: _probe_payload(*_gpu_rows()))
    first = await manager.acquire([0], owner="job-1")
    waiter = asyncio.create_task(manager.acquire([0], owner="job-2"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not waiter.done()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert manager.snapshot()["waiters"] == []
    assert [lease.owner for lease in manager.active_leases()] == ["job-1"]
    assert manager.conflicts([0])["waiting"] == []

    manager.release(first)
    third = await asyncio.wait_for(manager.acquire([0], owner="job-3"), timeout=1)
    assert third.owner == "job-3"
    manager.release(third)


@pytest.mark.asyncio
async def test_uuid_and_all_lease_waits_use_the_same_overlap_mapping():
    rows = _gpu_rows()
    manager = _manager(lambda: _probe_payload(*rows), rows=rows)
    by_uuid = await manager.acquire(["GPU-bbbb"], owner="job-uuid")
    assert by_uuid.devices == (1,)

    numeric = asyncio.create_task(manager.acquire([1], owner="job-numeric"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not numeric.done()
    assert manager.conflicts("GPU-aaaa")["leased"] is False
    assert manager.conflicts("GPU-bbbb")["leased"] is True
    manager.release(by_uuid)
    numeric_lease = await asyncio.wait_for(numeric, timeout=1)
    assert numeric_lease.devices == (1,)

    all_waiter = asyncio.create_task(manager.acquire("all", owner="job-all"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not all_waiter.done()
    assert manager.is_leased("GPU-aaaa") is False
    manager.release(numeric_lease)
    all_lease = await asyncio.wait_for(all_waiter, timeout=1)
    assert all_lease.devices == (0, 1)
    assert manager.is_leased("GPU-aaaa") is True
    manager.release(all_lease)


@pytest.mark.asyncio
async def test_release_is_idempotent_and_supports_await_or_sync_call():
    manager = _manager(lambda: _probe_payload(*_gpu_rows()))
    lease = await manager.acquire("all", owner="job-all")
    assert lease.devices == (0, 1)
    assert bool(manager.release(lease)) is True
    assert not manager.release(lease)
    assert bool(manager.release(lease.id)) is False
    assert not manager.release("missing-lease")
    assert not manager.release(None)
    assert manager.active_leases() == []

    again = await manager.acquire([0], owner="job-await")
    assert await manager.release(again) is True
    assert not await manager.release(again)
    assert manager.conflicts([0])["leased"] is False


@pytest.mark.asyncio
async def test_snapshot_and_conflicts_expose_eviction_and_lease_state():
    rows = _gpu_rows()
    manager = _manager(lambda: _probe_payload(*rows), rows=rows)

    async def never_launch(model_id):
        raise AssertionError("factory must not run for resident snapshot fixtures")

    registry = ProcessRegistry(never_launch, lease_manager=manager)
    registry._active["alpha"] = _generation("alpha", ("0",), pid=101)
    registry._active["beta"] = _generation("beta", ("1",), pid=102)
    registry._starting["loading"] = _generation("loading", ("all",), ready=False, pid=103)
    registry._failed["dead"] = _generation("dead", ("0",), ready=False, pid=104)

    assert manager.profile_state([0]) == {"evicts": ["alpha", "loading"], "leased": False}
    assert manager.evicts([1]) == ["beta", "loading"]
    by_uuid = manager.conflicts("GPU-bbbb")
    assert by_uuid["devices"] == [1]
    assert by_uuid["evicts"] == ["beta", "loading"]
    assert by_uuid["leased"] is False

    lease = await manager.acquire([0], owner="job-1")
    query = manager.conflicts([0])
    assert query["leased"] is True
    assert query["evicts"] == ["alpha", "loading"]
    assert [entry["owner"] for entry in query["leases"]] == ["job-1"]
    assert [entry["id"] for entry in query["leases"]] == [lease.id]
    assert manager.is_leased("all") is True
    assert manager.is_leased("GPU-aaaa") is True
    assert manager.is_leased("GPU-bbbb") is False
    assert manager.evicts("all") == ["alpha", "beta", "loading"]

    snapshot = manager.snapshot()
    assert snapshot["leases"][0]["id"] == lease.id
    assert snapshot["leases"][0]["owner"] == "job-1"
    assert snapshot["leases"][0]["devices"] == [0]
    assert snapshot["leases"][0]["selection"] == ["0"]
    assert snapshot["leases"][0]["state"] == "acquired"
    assert snapshot["waiters"] == []
    assert snapshot["draining"] == []
    manager.release(lease)


@pytest.mark.asyncio
async def test_registry_evicts_overlapping_active_and_starting_generations(monkeypatch):
    rows = _gpu_rows()
    manager = _manager(lambda: _probe_payload(*rows), rows=rows)

    async def factory(model_id):
        raise AssertionError("factory must not run for eviction fixtures")

    registry = ProcessRegistry(factory, lease_manager=manager)
    registry._active["alpha"] = _generation("alpha", ("0",), pid=111)
    registry._active["beta"] = _generation("beta", ("1",), pid=112)
    registry._starting["loading"] = _generation("loading", ("all",), ready=False, pid=113)
    registry._failed["dead"] = _generation("dead", ("0",), ready=False, pid=114)
    stopped = []

    async def fake_stop(model_id):
        stopped.append(model_id)
        await asyncio.sleep(0)
        registry._active.pop(model_id, None)
        registry._starting.pop(model_id, None)
        return True

    monkeypatch.setattr(registry, "stop", fake_stop)
    lease = await manager.acquire([0], owner="job-1")
    assert registry.overlapping_model_ids([0]) == ["alpha", "loading"]
    assert registry.overlapping_model_ids("GPU-bbbb") == ["beta", "loading"]
    victims = await registry.evict_for_lease(lease)
    assert victims == ["alpha", "loading"]
    assert stopped == ["alpha", "loading"]
    assert set(registry._active) == {"beta"}
    assert "loading" not in registry._starting
    assert "dead" in registry._failed  # failed processes are never victims
    manager.release(lease)


@pytest.mark.asyncio
async def test_prepare_evicts_registered_registries_before_polling_the_probe():
    rows = _gpu_rows(free=(2048, 2048))
    events = []

    async def probe():
        events.append("probe")
        return _probe_payload(*rows)

    manager = _manager(probe, rows=_gpu_rows())

    class FakeRegistry:
        async def evict_for_lease(self, lease):
            await asyncio.sleep(0)
            events.append(("evict", lease.id, list(lease.selection)))
            return ["alpha", "beta"]

    fake_registry = FakeRegistry()  # registration is weak; keep the registry alive
    manager.register_registry(fake_registry)
    lease = await manager.acquire([0, 1], owner="job-1")
    summary = await manager.prepare(lease, safety_floor_mib=1024)

    assert events == [("evict", lease.id, ["0", "1"]), "probe"]
    assert summary["evicted"] == ["alpha", "beta"]
    assert summary["devices"] == [0, 1]
    assert summary["free_mib"] == {"0": 2048, "1": 2048}
    assert summary["attempts"] == 1
    assert lease.state == "ready" and lease.prepared is True
    assert manager.snapshot()["leases"][0]["state"] == "ready"
    manager.release(lease)


@pytest.mark.asyncio
async def test_prepare_polls_every_250ms_until_all_targets_are_above_floor():
    assert DRAIN_POLL_INTERVAL_SECONDS == 0.25
    assert DRAIN_TIMEOUT_SECONDS == 10.0

    clock = FakeClock()
    responses = [
        _probe_payload(
            *_gpu_rows(free=(512, 2048)),
        ),
        _probe_payload(
            *_gpu_rows(free=(1023, 2048)),
        ),
        _probe_payload(
            *_gpu_rows(free=(2048, 1024)),
        ),
    ]
    calls = []

    async def probe():
        index = min(len(calls), len(responses) - 1)
        calls.append(index)
        return responses[index]

    manager = _manager(
        probe,
        rows=_gpu_rows(),
        clock=clock,
        sleep=clock.sleep,
        probe_timeout=2.0,
    )
    lease = await manager.acquire([0, 1], owner="job-1")
    summary = await manager.prepare(lease, safety_floor_mib=1024)

    assert len(calls) == summary["attempts"] == 3
    assert clock.sleeps == [0.25, 0.25]
    assert clock.now == 0.5
    assert summary["free_mib"] == {"0": 2048, "1": 1024}
    assert summary["safety_floor_mib"] == 1024
    assert lease.state == "ready"
    manager.release(lease)


@pytest.mark.asyncio
async def test_prepare_evicts_real_registry_and_preserves_non_overlapping_resident(monkeypatch):
    rows = _gpu_rows(free=(2048, 2048))
    events = []

    async def probe():
        events.append("probe")
        return _probe_payload(*rows)

    clock = FakeClock()
    manager = GpuLeaseManager(probe=probe, inventory=lambda: rows, clock=clock, sleep=clock.sleep)

    async def factory(model_id):
        raise AssertionError("factory must not run during eviction")

    registry = ProcessRegistry(factory, lease_manager=manager)
    registry._active["alpha"] = _generation("alpha", ("0",), pid=501)
    registry._active["beta"] = _generation("beta", ("1",), pid=502)

    async def fake_stop(model_id):
        events.append(("stop", model_id))
        registry._active.pop(model_id, None)
        return True

    monkeypatch.setattr(registry, "stop", fake_stop)
    lease = await manager.acquire([0], owner="job-1")
    summary = await manager.prepare(lease, safety_floor_mib=1024)
    assert summary["evicted"] == ["alpha"]
    assert events == [("stop", "alpha"), "probe"]
    assert "alpha" not in registry._active and "beta" in registry._active
    manager.release(lease)


@pytest.mark.asyncio
async def test_prepare_timeout_raises_typed_drain_error_and_keeps_lease_active():
    clock = FakeClock()
    calls = []

    async def probe():
        calls.append(1)
        return _probe_payload(*_gpu_rows(free=(512, 8192)))

    manager = _manager(probe, clock=clock, sleep=clock.sleep)
    lease = await manager.acquire([0], owner="job-1")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=1024)

    error = caught.value
    assert error.code == "GPU_LEASE_DRAIN_FAILED"
    assert error.reason == "drain_timeout"
    assert "did not drain within 10s" in str(error)
    assert "GPU 0 has 512 MiB free" in str(error)
    assert error.detail["devices"] == [0]
    assert error.detail["free_mib"] == {"0": 512}
    assert error.detail["safety_floor_mib"] == 1024
    assert error.detail["attempts"] == 41
    assert error.detail["shortfalls"] == [{"index": 0, "free_mib": 512, "required_mib": 1024}]
    assert len(calls) == 41
    assert clock.now == 10.0
    assert clock.sleeps and all(delay == 0.25 for delay in clock.sleeps)
    # prepare() never releases the lease; the caller's finally block still owns it.
    assert manager.is_lease_active(lease) is True
    assert lease.state == "draining"
    manager.release(lease)
    assert manager.is_lease_active(lease) is False


@pytest.mark.asyncio
async def test_prepare_probe_failures_are_typed_and_never_admit():
    async def raising_probe():
        raise RuntimeError("NVML is unavailable")

    manager = _manager(raising_probe)
    lease = await manager.acquire([0], owner="job-1")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "probe_failed"
    assert "NVML is unavailable" in str(caught.value)
    assert manager.is_lease_active(lease) is True
    manager.release(lease)

    async def error_payload_probe():
        return _probe_payload(error="nvidia-smi failed")

    manager = _manager(error_payload_probe)
    lease = await manager.acquire([0], owner="job-2")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "probe_failed"
    assert "nvidia-smi failed" in str(caught.value)
    manager.release(lease)

    async def hanging_probe():
        await asyncio.sleep(30)

    manager = _manager(hanging_probe, probe_timeout=0.01, drain_timeout=0.05)
    lease = await manager.acquire([0], owner="job-3")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "probe_failed"
    assert "timed out" in str(caught.value)
    manager.release(lease)


@pytest.mark.asyncio
async def test_prepare_missing_target_device_and_unmapped_uuid_are_typed_errors():
    rows = _gpu_rows()

    async def only_gpu0_probe():
        return _probe_payload(rows[0])

    manager = _manager(only_gpu0_probe, rows=rows)
    lease = await manager.acquire([0, 1], owner="job-1")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "device_missing"
    assert caught.value.detail["missing"] == ["1"]
    assert caught.value.detail["devices"] == [0]
    manager.release(lease)

    manager = _manager(only_gpu0_probe, rows=rows)
    lease = await manager.acquire(["GPU-bbbb"], owner="job-2")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "device_missing"
    assert caught.value.detail["missing"] == ["GPU-bbbb"]
    manager.release(lease)

    async def empty_probe():
        return _probe_payload()

    manager = _manager(empty_probe, rows=rows)
    lease = await manager.acquire([0], owner="job-3")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "device_missing"
    assert caught.value.detail["missing"] == ["0"]
    manager.release(lease)


@pytest.mark.asyncio
async def test_prepare_eviction_failure_and_released_lease_are_typed_errors():
    async def probe():
        return _probe_payload(*_gpu_rows(free=(2048, 2048)))

    manager = _manager(probe)

    class FailingRegistry:
        async def evict_for_lease(self, lease):
            raise RuntimeError("stop failed")

    failing_registry = FailingRegistry()  # registration is weak; keep it alive
    manager.register_registry(failing_registry)
    lease = await manager.acquire([0], owner="job-1")
    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "eviction_failed"
    assert "stop failed" in str(caught.value)
    manager.release(lease)

    with pytest.raises(GpuLeaseDrainError) as caught:
        await manager.prepare(lease, safety_floor_mib=0)
    assert caught.value.reason == "lease_inactive"


@pytest.mark.asyncio
async def test_prepare_does_not_hold_the_coordinator_lock_across_the_probe():
    started = asyncio.Event()
    proceed = asyncio.Event()
    rows = _gpu_rows()

    async def probe():
        started.set()
        await proceed.wait()
        return _probe_payload(*rows)

    clock = FakeClock()
    manager = _manager(probe, rows=rows, clock=clock, sleep=clock.sleep, probe_timeout=1.0)
    lease = await manager.acquire([0], owner="job-1")
    task = asyncio.create_task(manager.prepare(lease, safety_floor_mib=1024))
    await started.wait()
    # Snapshot and a non-overlapping acquire must complete while the probe is in flight.
    assert manager.snapshot()["leases"][0]["state"] == "draining"
    side = await asyncio.wait_for(manager.acquire([1], owner="job-side"), timeout=1)
    assert side.devices == (1,)
    assert manager.conflicts([1])["leased"] is True
    assert manager.conflicts([0])["leases"][0]["owner"] == "job-1"
    proceed.set()
    summary = await asyncio.wait_for(task, timeout=1)
    assert summary["devices"] == [0]
    manager.release(side)
    manager.release(lease)


@pytest.mark.asyncio
async def test_registry_refuses_auto_load_on_leased_gpu_without_spawning(monkeypatch):
    rows = _gpu_rows()
    manager = _manager(lambda: _probe_payload(*rows), rows=rows)
    spawned = []

    def fail_popen(*args, **kwargs):
        spawned.append(args)
        raise AssertionError("a leased GPU must not spawn a process")

    monkeypatch.setattr(registry_module.subprocess, "Popen", fail_popen)
    factory_calls = []

    async def factory(model_id):
        factory_calls.append(model_id)
        return _spec(model_id, devices="0"), "r" * 64, None

    registry = ProcessRegistry(factory, lease_manager=manager)
    lease = await manager.acquire([0], owner="job-1")
    with pytest.raises(GpuLeaseBusyError) as caught:
        await registry.acquire("demo")

    error = caught.value
    assert error.code == GPU_LEASE_BUSY
    assert error.http_status == 503 and error.retry_after == 30
    assert str(error) == (
        "GPU lease held by 'job-1' on devices [0]; refusing to start resident model 'demo'."
    )
    payload = error.payload()
    assert payload["code"] == "GPU_LEASE_BUSY"
    assert payload["detail"]["lease_id"] == lease.id
    assert payload["detail"]["owner"] == "job-1"
    assert payload["detail"]["model"] == "demo"
    assert payload["detail"]["retry_after"] == 30
    assert RegistryError.response(error)[0] == 503
    assert RegistryError.response_headers(error) == [(b"retry-after", b"30")]
    assert RegistryError.response_headers(RegistryError("ordinary")) == []
    assert spawned == []
    assert factory_calls == ["demo"]
    assert registry.snapshot() == []
    assert registry._loads == {}
    manager.release(lease)


@pytest.mark.asyncio
async def test_registry_refuses_loaded_resident_while_leased_then_allows_after_release():
    rows = _gpu_rows()
    manager = _manager(lambda: _probe_payload(*rows), rows=rows)
    factory_calls = []

    async def factory(model_id):
        factory_calls.append(model_id)
        return _spec(model_id, devices="0"), "r" * 64, None

    registry = ProcessRegistry(factory, lease_manager=manager)
    generation = _generation("demo", ("0",), pid=201)
    registry._active["demo"] = generation
    registry._generations[201] = generation
    lease = await manager.acquire([0], owner="job-1")
    with pytest.raises(GpuLeaseBusyError):
        await registry.acquire("demo")
    assert factory_calls == []

    manager.release(lease)
    again = await registry.acquire("demo")
    assert again is generation
    registry.release(again)


@pytest.mark.asyncio
async def test_dataplane_maps_lease_refusal_to_503_with_retry_after_30():
    rows = _gpu_rows()
    manager = _manager(lambda: _probe_payload(*rows), rows=rows)

    async def factory(model_id):
        raise AssertionError("an already-loaded resident must not be relaunched")

    registry = ProcessRegistry(factory, lease_manager=manager)
    generation = _generation("demo", ("0",), pid=301)
    registry._active["demo"] = generation
    registry._generations[301] = generation
    lease = await manager.acquire([0], owner="job-1")
    app = StudioDataPlane(registry, lambda requested: ResolvedModel("demo"))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "demo", "messages": [{"role": "user", "content": "hi"}]},
            )
    finally:
        await app.close()
        manager.release(lease)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "30"
    body = response.json()
    assert body["code"] == "GPU_LEASE_BUSY"
    assert body["error"] == (
        "GPU lease held by 'job-1' on devices [0]; refusing to start resident model 'demo'."
    )
    assert body["detail"]["lease_id"] == lease.id
    assert body["detail"]["owner"] == "job-1"
    assert body["detail"]["devices"] == [0]
    assert body["detail"]["retry_after"] == 30


@pytest.mark.asyncio
async def test_dataplane_keeps_ordinary_engine_errors_free_of_retry_after():
    class FailingRegistry:
        async def acquire(self, model_id):
            raise RegistryError("engine exited before readiness (code 1)")

        def release(self, generation):
            return None

        def snapshot(self):
            return []

    app = StudioDataPlane(FailingRegistry(), lambda requested: ResolvedModel("demo"))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "demo", "messages": []},
            )
    finally:
        await app.close()
    assert response.status_code == 502
    assert "retry-after" not in response.headers
    assert response.json() == {"error": "engine exited before readiness (code 1)"}


@pytest.mark.asyncio
async def test_generation_snapshot_reports_gpu_selection():
    registry = ProcessRegistry(lambda model: _spec(model))
    generation = _generation("demo", ("0", "GPU-bbbb"), pid=401)
    registry._active["demo"] = generation
    registry._generations[401] = generation
    assert registry.snapshot()[0]["gpu_selection"] == ["0", "GPU-bbbb"]
    registry._active["cpu"] = _generation("cpu", None, pid=402)
    assert registry.snapshot()[1]["gpu_selection"] is None


@pytest.mark.asyncio
async def test_global_singleton_registers_registries_weakly_and_supports_injection():
    manager = get_gpu_lease_manager()
    assert get_gpu_lease_manager() is manager

    async def factory(model_id):
        return _spec(model_id), "r" * 64, None

    registry = ProcessRegistry(factory)
    assert manager.registry_count == 1
    reference = weakref.ref(registry)
    del registry
    gc.collect()
    assert reference() is None
    assert manager.registry_count == 0

    injected = GpuLeaseManager(inventory=_gpu_rows)
    registry = ProcessRegistry(factory, lease_manager=injected)
    assert injected.registry_count == 1
    assert manager.registry_count == 0
    del registry
    gc.collect()
    assert injected.registry_count == 0

    replacement = GpuLeaseManager(inventory=_gpu_rows)
    previous = set_gpu_lease_manager(replacement)
    assert previous is manager
    registry = ProcessRegistry(factory)
    assert replacement.registry_count == 1
    del registry
    gc.collect()
    assert replacement.registry_count == 0


@pytest.mark.asyncio
async def test_empty_acquire_is_rejected():
    manager = _manager(lambda: _probe_payload(*_gpu_rows()))
    with pytest.raises(ValueError):
        await manager.acquire([])
    with pytest.raises(ValueError):
        await manager.acquire(None)
