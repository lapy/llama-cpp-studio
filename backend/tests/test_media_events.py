"""Tests for the in-memory media event hub: replay, live fan-out, terminal state."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone

import pytest

from backend.media.events import (
    DEFAULT_MAX_CHANNELS,
    DEFAULT_MAX_LOGS,
    DEFAULT_QUEUE_SIZE,
    MediaEventHub,
)

UTC_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
EMPTY_SNAPSHOT = {
    "logs": [],
    "progress": {},
    "done": None,
    "terminal": False,
    "status": None,
}


def _is_utc(value: object) -> bool:
    if not isinstance(value, str) or UTC_Z.match(value) is None:
        return False
    datetime.fromisoformat(value.replace("Z", "+00:00"))
    return True


def _assert_log_event(event: dict, seq: int, line: str) -> None:
    assert event["event"] == "log"
    data = event["data"]
    assert data["seq"] == seq
    assert data["line"] == line
    assert _is_utc(data["ts"])


# --------------------------------------------------------------------------- #
# Synchronous state: logs, ring bound, progress, status, done
# --------------------------------------------------------------------------- #


def test_sync_use_without_a_running_event_loop():
    hub = MediaEventHub()
    assert hub.snapshot("job") == EMPTY_SNAPSHOT
    assert hub.has_channel("job") is False
    assert hub.is_done("job") is False

    hub.ensure("job", progress={"stage": "loading"})
    assert hub.has_channel("job") is True
    first = hub.publish_log("job", "hello", ts=1.5)
    assert first == {"seq": 1, "line": "hello", "ts": 1.5}
    second = hub.publish_log("job", "world")
    assert second is not None and second["seq"] == 2 and _is_utc(second["ts"])

    snapshot = hub.snapshot("job")
    assert snapshot["logs"] == [first, second]
    assert snapshot["progress"]["stage"] == "loading"
    assert snapshot["done"] is None and snapshot["terminal"] is False

    job = {"id": "job", "status": "completed", "params": {"prompt": "x"}}
    hub.publish_done("job", job)
    assert hub.is_done("job") is True
    terminal = hub.snapshot("job")
    assert terminal["terminal"] is True
    assert terminal["done"] == job
    assert terminal["status"] == "completed"
    assert terminal["logs"] == [first, second]

    # publish_done can be the first call for a channel (e.g. cancelled queued job).
    hub.publish_done("never-ensured", {"id": "never-ensured", "status": "cancelled"})
    assert hub.is_done("never-ensured") is True
    fresh = hub.snapshot("never-ensured")
    assert fresh["logs"] == [] and fresh["progress"] == {}
    assert fresh["done"] == {"id": "never-ensured", "status": "cancelled"}


def test_log_sequence_and_bounded_ring():
    hub = MediaEventHub(max_logs=3)
    hub.ensure("j")
    entries = [hub.publish_log("j", f"line-{index}") for index in range(1, 6)]
    assert [entry["seq"] for entry in entries if entry is not None] == [1, 2, 3, 4, 5]
    assert all(isinstance(entry, dict) and _is_utc(entry["ts"]) for entry in entries)

    snapshot = hub.snapshot("j")
    assert [(entry["seq"], entry["line"]) for entry in snapshot["logs"]] == [
        (3, "line-3"),
        (4, "line-4"),
        (5, "line-5"),
    ]

    # Explicit timestamps (number or datetime) are preserved; seq keeps growing.
    assert hub.publish_log("j", "explicit", ts=123.5)["ts"] == 123.5
    aware = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    aware_entry = hub.publish_log("j", "aware", ts=aware)
    assert aware_entry["ts"] == "2026-01-02T03:04:05.000000Z"
    assert aware_entry["seq"] == 7
    snapshot = hub.snapshot("j")
    assert [(entry["seq"], entry["line"]) for entry in snapshot["logs"]] == [
        (5, "line-5"),
        (6, "explicit"),
        (7, "aware"),
    ]
    assert snapshot["logs"][1]["ts"] == 123.5

    # Snapshots are defensive copies.
    snapshot["logs"][0]["line"] = "mutated"
    snapshot["logs"].append({"seq": 99, "line": "fake", "ts": 0})
    later = hub.snapshot("j")
    assert [entry["line"] for entry in later["logs"]] == ["line-5", "explicit", "aware"]
    assert all(entry["seq"] <= 7 for entry in later["logs"])


def test_default_log_ring_is_bounded_to_500():
    assert DEFAULT_MAX_LOGS == 500
    assert DEFAULT_MAX_CHANNELS == 256
    assert DEFAULT_QUEUE_SIZE == 1024
    hub = MediaEventHub()
    hub.ensure("j")
    for index in range(1, 601):
        hub.publish_log("j", f"line-{index}")
    snapshot = hub.snapshot("j")
    assert len(snapshot["logs"]) == 500
    assert snapshot["logs"][0]["seq"] == 101
    assert snapshot["logs"][-1]["seq"] == 600


def test_publish_validation_and_channel_isolation():
    hub = MediaEventHub()
    with pytest.raises(TypeError):
        hub.publish_log("j", 123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        hub.publish_done("j", "not-a-job")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hub.publish_log("", "x")
    with pytest.raises(ValueError):
        hub.snapshot("")
    with pytest.raises(ValueError):
        hub.ensure(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hub.publish_progress("j", "not-a-mapping")  # type: ignore[arg-type]

    hub.ensure("a")
    hub.ensure("b")
    hub.publish_log("a", "a-1")
    hub.publish_log("b", "b-1")
    assert hub.publish_log("a", "a-2")["seq"] == 2
    assert hub.publish_log("b", "b-2")["seq"] == 2
    hub.publish_progress("a", {"stage": "denoise", "step": 1})
    assert hub.snapshot("a")["progress"]["stage"] == "denoise"
    assert hub.snapshot("b")["progress"] == {}
    assert [entry["line"] for entry in hub.snapshot("a")["logs"]] == ["a-1", "a-2"]
    assert [entry["line"] for entry in hub.snapshot("b")["logs"]] == ["b-1", "b-2"]


def test_publish_progress_replaces_and_normalizes():
    hub = MediaEventHub()
    returned = hub.publish_progress(
        "j", {"stage": "denoise", "step": 2, "total_steps": 8, "fps": 3.5}
    )
    assert returned == {
        "stage": "denoise",
        "step": 2,
        "total_steps": 8,
        "elapsed_s": 0.0,
        "message": None,
        "fps": 3.5,
    }
    assert hub.snapshot("j")["progress"] == returned

    # Replacement, not merge: an omitted step does not keep the previous step.
    replaced = hub.publish_progress("j", {"stage": "muxing"})
    assert replaced == {
        "stage": "muxing",
        "step": None,
        "total_steps": None,
        "elapsed_s": 0.0,
        "message": None,
    }
    assert hub.snapshot("j")["progress"] == replaced

    # Deep copies at the edges: caller mutation and snapshot mutation are isolated.
    payload = {"stage": "x", "nested": {"a": 1}}
    hub.publish_progress("j", payload)
    payload["nested"]["a"] = 99
    snapshot = hub.snapshot("j")
    assert snapshot["progress"]["nested"] == {"a": 1}
    snapshot["progress"]["nested"]["a"] = 7
    assert hub.snapshot("j")["progress"]["nested"] == {"a": 1}


def test_ensure_seeds_progress_once_and_does_not_reset():
    hub = MediaEventHub()
    assert hub.ensure("j", progress={"stage": "loading"}) is None
    seeded = hub.snapshot("j")["progress"]
    assert seeded["stage"] == "loading"
    assert seeded["step"] is None and seeded["elapsed_s"] == 0.0

    hub.publish_progress("j", {"stage": "denoise", "step": 1, "total_steps": 4})
    hub.ensure("j", progress={"stage": "loading"})  # existing channel is not reset
    assert hub.snapshot("j")["progress"]["stage"] == "denoise"
    hub.ensure("j")
    assert hub.snapshot("j")["progress"]["stage"] == "denoise"

    hub.ensure("plain")
    assert hub.snapshot("plain")["progress"] == {}


def test_publish_status_updates_snapshot_and_fans_out():
    hub = MediaEventHub()
    payload = hub.publish_status("j", "running", message="warming up")
    assert payload == {"status": "running", "message": "warming up"}
    assert hub.snapshot("j")["status"] == "running"

    mapped = hub.publish_status("j", {"status": "postprocessing", "stage": "verifying"})
    assert mapped == {"status": "postprocessing", "stage": "verifying"}
    assert hub.snapshot("j")["status"] == "postprocessing"

    with pytest.raises(ValueError):
        hub.publish_status("j", "")
    with pytest.raises(ValueError):
        hub.publish_status("j", {"message": "missing status"})
    assert hub.snapshot("j")["status"] == "postprocessing"

    hub.publish_done("j", {"id": "j", "status": "completed"})
    assert hub.publish_status("j", "running") is None
    assert hub.snapshot("j")["status"] == "completed"


def test_done_is_frozen_and_second_done_only_updates_replay():
    hub = MediaEventHub()
    hub.ensure("j")
    hub.publish_log("j", "before")
    hub.publish_progress("j", {"stage": "running", "step": 1})
    job = {
        "id": "j",
        "status": "failed",
        "error": "exit 1",
        "progress": {"stage": "postprocessing", "message": "failed"},
    }
    hub.publish_done("j", job)
    frozen = hub.snapshot("j")
    assert frozen["terminal"] is True and frozen["done"] == job
    assert frozen["progress"]["stage"] == "postprocessing"
    assert frozen["progress"]["message"] == "failed"
    assert frozen["status"] == "failed"
    assert [entry["line"] for entry in frozen["logs"]] == ["before"]

    # Post-terminal publishes are ignored and do not change replay state.
    assert hub.publish_log("j", "after") is None
    assert hub.publish_progress("j", {"stage": "late"}) is None
    assert hub.publish_status("j", "running") is None
    assert hub.snapshot("j") == frozen

    # A second done payload updates future snapshots (existing subscribers were
    # already closed and are not notified again).
    updated = {**job, "error": "updated detail"}
    hub.publish_done("j", updated)
    assert hub.snapshot("j")["done"] == updated
    assert hub.snapshot("j")["logs"] == frozen["logs"]


def test_constructor_validation():
    for kwargs in (
        {"max_logs": 0},
        {"max_logs": -1},
        {"max_logs": True},
        {"max_channels": 0},
        {"max_channels": -5},
        {"queue_maxsize": 0},
        {"queue_maxsize": 1},
        {"queue_maxsize": True},
    ):
        with pytest.raises(ValueError):
            MediaEventHub(**kwargs)


# --------------------------------------------------------------------------- #
# Subscriptions: replay, live delivery, multiple subscribers
# --------------------------------------------------------------------------- #


async def test_subscription_snapshot_then_live_events():
    hub = MediaEventHub()
    hub.ensure("j", progress={"stage": "loading"})
    hub.publish_log("j", "boot")
    hub.publish_progress("j", {"stage": "encoding", "step": 1, "total_steps": 4})

    async with hub.subscribe("j") as queue:
        snapshot = queue.snapshot
        assert [(entry["seq"], entry["line"]) for entry in snapshot["logs"]] == [(1, "boot")]
        assert snapshot["progress"]["stage"] == "encoding"
        assert snapshot["terminal"] is False
        assert queue.empty()

        hub.publish_log("j", "encode")
        hub.publish_progress("j", {"stage": "denoise", "step": 2, "total_steps": 4})
        hub.publish_log("j", "more")

        first = await asyncio.wait_for(queue.get(), timeout=1.0)
        second = await asyncio.wait_for(queue.get(), timeout=1.0)
        third = await asyncio.wait_for(queue.get(), timeout=1.0)
        _assert_log_event(first, 2, "encode")
        assert second["event"] == "progress"
        assert second["data"]["stage"] == "denoise"
        assert second["data"]["step"] == 2
        assert second["data"]["total_steps"] == 4
        _assert_log_event(third, 3, "more")
        assert queue.empty()

    # Leaving the context unsubscribes the queue.
    hub.publish_log("j", "after-unsubscribe")
    assert queue.empty()


async def test_open_subscription_is_atomic_with_replay():
    hub = MediaEventHub()
    hub.ensure("j")
    hub.publish_log("j", "one")

    queue, snapshot = hub.open_subscription("j")
    assert queue.snapshot == snapshot
    assert [entry["line"] for entry in snapshot["logs"]] == ["one"]

    # Publishes made before the consumer reads are queued exactly once, with no
    # overlap against the snapshot and no gap after it.
    hub.publish_log("j", "two")
    hub.publish_progress("j", {"stage": "denoise", "step": 1, "total_steps": 2})
    hub.publish_log("j", "three")

    drained = []
    while not queue.empty():
        drained.append(queue.get_nowait())
    assert [event["event"] for event in drained] == ["log", "progress", "log"]
    assert drained[0]["data"]["seq"] == 2 and drained[0]["data"]["line"] == "two"
    assert drained[1]["data"]["stage"] == "denoise"
    assert drained[2]["data"]["seq"] == 3
    assert [entry["line"] for entry in hub.snapshot("j")["logs"]] == ["one", "two", "three"]

    hub.unsubscribe("j", queue)
    hub.publish_log("j", "four")
    assert queue.empty()
    hub.unsubscribe("j", queue)  # idempotent
    hub.unsubscribe("missing", queue)  # unknown channel is harmless


async def test_multiple_subscribers_and_done_fanout():
    hub = MediaEventHub()
    hub.ensure("j")
    job = {
        "id": "j",
        "status": "completed",
        "params": {"prompt": "a cat"},
        "progress": {
            "stage": "postprocessing",
            "step": 1,
            "total_steps": 1,
            "elapsed_s": 4.0,
            "message": "done",
        },
    }

    async with hub.subscribe("j") as first, hub.subscribe("j") as second:
        hub.publish_log("j", "shared")
        hub.publish_progress("j", {"stage": "denoise", "step": 1, "total_steps": 2})
        for queue in (first, second):
            log_event = await asyncio.wait_for(queue.get(), timeout=1.0)
            progress_event = await asyncio.wait_for(queue.get(), timeout=1.0)
            _assert_log_event(log_event, 1, "shared")
            assert progress_event["event"] == "progress"
            assert progress_event["data"]["stage"] == "denoise"

        hub.publish_done("j", job)
        for queue in (first, second):
            done = await asyncio.wait_for(queue.get(), timeout=1.0)
            assert done["event"] == "done"
            assert done["data"] == job
            assert await asyncio.wait_for(queue.get(), timeout=1.0) is None
            assert queue.empty()

    assert hub.is_done("j") is True
    snapshot = hub.snapshot("j")
    assert snapshot["terminal"] is True and snapshot["done"] == job
    assert [entry["line"] for entry in snapshot["logs"]] == ["shared"]
    assert snapshot["progress"]["stage"] == "postprocessing"
    assert snapshot["status"] == "completed"

    # A late subscriber still gets the replayed snapshot and a terminating queue.
    async with hub.subscribe("j") as late:
        assert late.snapshot["terminal"] is True
        assert late.snapshot["done"] == job
        assert [entry["line"] for entry in late.snapshot["logs"]] == ["shared"]
        done = await asyncio.wait_for(late.get(), timeout=1.0)
        assert done == {"event": "done", "data": job}
        assert await asyncio.wait_for(late.get(), timeout=1.0) is None

    # A second late subscriber gets the same preloaded terminal sequence.
    queue, snap = hub.open_subscription("j")
    assert snap["terminal"] is True
    assert queue.get_nowait() == {"event": "done", "data": job}
    assert queue.get_nowait() is None


async def test_done_is_delivered_after_a_bounded_queue_overflowed():
    hub = MediaEventHub(queue_maxsize=3)
    async with hub.subscribe("j") as queue:
        for index in range(1, 21):
            hub.publish_log("j", f"line-{index}")
        assert queue.qsize() == 3
        hub.publish_done("j", {"id": "j", "status": "completed"})

        drained = []
        while True:
            event = await asyncio.wait_for(queue.get(), timeout=1.0)
            if event is None:
                break
            drained.append(event)
        assert [event["event"] for event in drained] == ["log", "done"]
        assert drained[0]["data"]["seq"] == 20  # oldest pending logs were dropped
        assert drained[1]["data"] == {"id": "j", "status": "completed"}
        assert queue.empty()

    snapshot = hub.snapshot("j")
    assert len(snapshot["logs"]) == 20  # the replay ring is independent of the queue
    assert snapshot["terminal"] is True


async def test_bounded_queue_keeps_the_latest_progress_updates():
    hub = MediaEventHub(queue_maxsize=3)
    async with hub.subscribe("j") as queue:
        for step in range(1, 11):
            hub.publish_progress("j", {"stage": "denoise", "step": step, "total_steps": 10})
        assert queue.qsize() == 3
        received = []
        while not queue.empty():
            received.append(queue.get_nowait())
        assert [event["event"] for event in received] == ["progress"] * 3
        assert [event["data"]["step"] for event in received] == [8, 9, 10]
        assert hub.snapshot("j")["progress"]["step"] == 10


async def test_threaded_publish_reaches_a_loop_subscriber():
    hub = MediaEventHub()
    job = {"id": "j", "status": "cancelled"}

    async with hub.subscribe("j") as queue:
        await asyncio.to_thread(hub.publish_log, "j", "from-worker", 12.5)
        log_event = await asyncio.wait_for(queue.get(), timeout=2.0)
        assert log_event["event"] == "log"
        assert log_event["data"] == {"seq": 1, "line": "from-worker", "ts": 12.5}

        await asyncio.to_thread(hub.publish_progress, "j", {"stage": "encoding"})
        progress_event = await asyncio.wait_for(queue.get(), timeout=2.0)
        assert progress_event["event"] == "progress"
        assert progress_event["data"]["stage"] == "encoding"

        await asyncio.to_thread(hub.publish_done, "j", job)
        done = await asyncio.wait_for(queue.get(), timeout=2.0)
        assert done == {"event": "done", "data": job}
        assert await asyncio.wait_for(queue.get(), timeout=2.0) is None


# --------------------------------------------------------------------------- #
# Discard, reset, channel cap
# --------------------------------------------------------------------------- #


async def test_discard_wakes_subscribers_and_forgets_channel():
    hub = MediaEventHub()
    hub.ensure("j")
    hub.publish_log("j", "one")

    async with hub.subscribe("j") as queue:
        assert hub.discard("j") is True
        assert await asyncio.wait_for(queue.get(), timeout=1.0) is None
        assert hub.has_channel("j") is False
        assert hub.snapshot("j") == EMPTY_SNAPSHOT
        assert hub.is_done("j") is False
        assert hub.discard("j") is False

    # Recreating the channel starts sequence numbers and logs afresh.
    fresh = hub.publish_log("j", "fresh")
    assert fresh is not None and fresh["seq"] == 1
    assert hub.snapshot("j")["logs"] == [fresh]


async def test_reset_clears_all_channels_and_wakes_subscribers():
    hub = MediaEventHub()
    hub.ensure("a")
    hub.ensure("b")
    hub.publish_log("a", "a-1")
    hub.publish_done("old", {"id": "old", "status": "completed"})

    async with hub.subscribe("a") as first, hub.subscribe("b") as second:
        hub.reset()
        assert await asyncio.wait_for(first.get(), timeout=1.0) is None
        assert await asyncio.wait_for(second.get(), timeout=1.0) is None
        for job_id in ("a", "b", "old"):
            assert hub.has_channel(job_id) is False
            assert hub.snapshot(job_id) == EMPTY_SNAPSHOT
            assert hub.is_done(job_id) is False

    # The hub remains usable after a reset.
    hub.ensure("a")
    assert hub.publish_log("a", "again")["seq"] == 1


def test_max_channels_evicts_oldest_terminal_channels_only():
    hub = MediaEventHub(max_channels=2)
    hub.ensure("a")
    hub.publish_done("a", {"id": "a", "status": "completed"})
    hub.ensure("b")
    hub.publish_done("b", {"id": "b", "status": "completed"})

    hub.ensure("c")  # active
    assert hub.has_channel("a") is False
    assert hub.has_channel("b") is True and hub.has_channel("c") is True

    hub.ensure("d")  # active; evicts the remaining terminal channel
    assert hub.has_channel("b") is False
    assert hub.has_channel("c") is True and hub.has_channel("d") is True

    hub.ensure("e")  # all remaining channels are active: nothing is evicted
    assert hub.has_channel("c") is True
    assert hub.has_channel("d") is True
    assert hub.has_channel("e") is True
