"""Bounded in-memory event channels for media jobs (SSE replay and live delivery).

The hub is engine- and storage-agnostic.  Each job channel keeps a bounded,
sequence-numbered log ring, the latest progress payload, an optional status
value and the terminal ``done`` payload.  Subscribers get an atomic snapshot
plus a bounded queue of events published after registration, so replay and live
delivery meet exactly once: events published before the snapshot are not
queued, and every event published after it is delivered.

Queue items are ``{"event": name, "data": payload}`` dictionaries followed by a
final ``None`` sentinel:

* ``log``      -> ``{"seq": int, "line": str, "ts": str | number}`` (seq starts at 1)
* ``progress`` -> the complete latest progress object
* ``status``   -> ``{"status": str, ...}``
* ``done``     -> the terminal job dict

All coroutine/queue work runs on the single API event loop.  ``publish_*`` may
also be called from a worker thread: each subscriber's loop is captured at
subscription time and cross-thread publishes are marshalled with
``loop.call_soon_threadsafe``.  No event loop is looked up at import time.
"""

from __future__ import annotations

import asyncio
import copy
import threading
from collections import deque
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .contracts import format_utc, normalize_progress, utc_now

DEFAULT_MAX_LOGS = 500
DEFAULT_MAX_CHANNELS = 256
DEFAULT_QUEUE_SIZE = 1024


@dataclass
class _Subscriber:
    queue: asyncio.Queue[dict[str, Any] | None]
    loop: asyncio.AbstractEventLoop | None


@dataclass
class _Channel:
    logs: deque[dict[str, Any]]
    progress: dict[str, Any] = field(default_factory=dict)
    status: str | None = None
    done: dict[str, Any] | None = None
    next_seq: int = 1
    subscribers: list[_Subscriber] = field(default_factory=list)


class MediaSubscriptionQueue(asyncio.Queue[dict[str, Any] | None]):
    """Bounded subscriber queue carrying the snapshot taken at registration.

    ``snapshot`` is the exact channel state at the instant the subscription was
    registered: the initial snapshot event and this queue therefore partition
    history and live events with no gap and no duplicate.
    """

    snapshot: dict[str, Any]


def _job_key(job_id: Any) -> str:
    if not isinstance(job_id, str) or not job_id:
        raise ValueError("job_id must be a non-empty string")
    return job_id


def _log_timestamp(ts: Any) -> Any:
    if ts is None:
        return utc_now()
    if isinstance(ts, datetime):
        return format_utc(ts)
    return ts


def _progress_payload(progress: Any) -> dict[str, Any]:
    if (
        progress is not None
        and not isinstance(progress, Mapping)
        and not hasattr(progress, "model_dump")
    ):
        raise ValueError("progress must be a mapping, MediaProgress model or null")
    return normalize_progress(progress)


class MediaEventHub:
    """Thread- and loop-aware fan-out of per-job logs, progress and terminal state.

    ``max_logs`` bounds each channel's replay ring (oldest entries are dropped
    while sequence numbers keep increasing).  ``max_channels`` evicts the
    oldest terminal channels once the registry grows past it; active channels
    are never evicted.  ``queue_maxsize`` bounds each subscriber queue: slow
    consumers lose their oldest pending events, but the terminal ``done`` event
    and the closing ``None`` sentinel are always delivered.
    """

    def __init__(
        self,
        *,
        max_logs: int = DEFAULT_MAX_LOGS,
        max_channels: int = DEFAULT_MAX_CHANNELS,
        queue_maxsize: int = DEFAULT_QUEUE_SIZE,
    ) -> None:
        if isinstance(max_logs, bool) or not isinstance(max_logs, int) or max_logs < 1:
            raise ValueError("max_logs must be a positive integer")
        if isinstance(max_channels, bool) or not isinstance(max_channels, int) or max_channels < 1:
            raise ValueError("max_channels must be a positive integer")
        if (
            isinstance(queue_maxsize, bool)
            or not isinstance(queue_maxsize, int)
            or queue_maxsize < 2
        ):
            # Two slots are the minimum that can hold the done event and the
            # closing sentinel even when a consumer has fallen behind.
            raise ValueError("queue_maxsize must be an integer of at least 2")
        self._max_logs = max_logs
        self._max_channels = max_channels
        self._queue_maxsize = queue_maxsize
        self._channels: dict[str, _Channel] = {}
        self._lock = threading.RLock()

    # -- channel lifecycle -------------------------------------------------

    def ensure(self, job_id: str, progress: Mapping[str, Any] | None = None) -> None:
        """Create the channel if needed and seed its progress for replay.

        An existing channel is never reset; progress is only seeded when the
        channel has no progress yet.  This is the call to make before
        subscribing to a job loaded from the durable store so the SSE snapshot
        carries its last persisted progress.
        """
        key = _job_key(job_id)
        with self._lock:
            channel = self._channels.get(key)
            if channel is None:
                seeded = _progress_payload(progress) if progress is not None else {}
                self._channels[key] = _Channel(logs=deque(maxlen=self._max_logs), progress=seeded)
                self._trim_channels_locked()
            elif not channel.progress and progress is not None and channel.done is None:
                channel.progress = _progress_payload(progress)

    def has_channel(self, job_id: str) -> bool:
        """Whether the hub currently holds any state for ``job_id``."""
        key = _job_key(job_id)
        with self._lock:
            return key in self._channels

    def is_done(self, job_id: str) -> bool:
        """Whether a terminal ``done`` payload has been published for ``job_id``."""
        key = _job_key(job_id)
        with self._lock:
            channel = self._channels.get(key)
            return channel is not None and channel.done is not None

    def snapshot(self, job_id: str) -> dict[str, Any]:
        """Return a defensive copy of the channel state.

        Keys: ``logs`` (oldest-first entries), ``progress`` (possibly ``{}``
        before the first update), ``done`` (terminal job dict or ``None``),
        ``terminal`` (whether ``done`` exists) and ``status`` (last published
        status, or the done job's status).  Unknown jobs yield an empty,
        non-terminal snapshot without creating a channel.
        """
        key = _job_key(job_id)
        with self._lock:
            channel = self._channels.get(key)
            if channel is None:
                return {
                    "logs": [],
                    "progress": {},
                    "done": None,
                    "terminal": False,
                    "status": None,
                }
            return self._snapshot_locked(channel)

    def discard(self, job_id: str) -> bool:
        """Forget a channel (after deletion or shutdown), waking subscribers."""
        key = _job_key(job_id)
        with self._lock:
            channel = self._channels.pop(key, None)
            if channel is None:
                return False
            subscribers, channel.subscribers = channel.subscribers, []
            for subscriber in subscribers:
                self._deliver(subscriber, None)
            return True

    def reset(self) -> None:
        """Drop every channel, sending a closing sentinel to live subscribers."""
        with self._lock:
            channels = list(self._channels.values())
            self._channels.clear()
            for channel in channels:
                subscribers, channel.subscribers = channel.subscribers, []
                for subscriber in subscribers:
                    self._deliver(subscriber, None)

    # -- publishing --------------------------------------------------------

    def publish_log(self, job_id: str, line: str, ts: Any = None) -> dict[str, Any] | None:
        """Append one log line to the ring and fan it out to subscribers.

        Returns the stored entry ``{seq, line, ts}`` or ``None`` when the
        channel already published ``done`` (post-terminal publishes are ignored
        so replay stays frozen at the terminal state).
        """
        key = _job_key(job_id)
        if not isinstance(line, str):
            raise TypeError("log line must be a string")
        stamp = _log_timestamp(ts)
        with self._lock:
            channel = self._ensure_channel_locked(key)
            if channel.done is not None:
                return None
            entry = {"seq": channel.next_seq, "line": line, "ts": stamp}
            channel.next_seq += 1
            channel.logs.append(entry)
            for subscriber in channel.subscribers:
                self._deliver(subscriber, {"event": "log", "data": dict(entry)})
            return dict(entry)

    def publish_progress(
        self, job_id: str, progress: Mapping[str, Any] | None
    ) -> dict[str, Any] | None:
        """Replace the latest progress snapshot and fan it out.

        The payload is treated as the complete latest progress: missing
        standard fields take their defaults and extra keys are preserved.
        Returns the normalized payload, or ``None`` if the channel is done.
        """
        key = _job_key(job_id)
        payload = _progress_payload(progress)
        with self._lock:
            channel = self._ensure_channel_locked(key)
            if channel.done is not None:
                return None
            channel.progress = copy.deepcopy(payload)
            for subscriber in channel.subscribers:
                self._deliver(subscriber, {"event": "progress", "data": copy.deepcopy(payload)})
            return copy.deepcopy(payload)

    def publish_status(
        self, job_id: str, status: str | Mapping[str, Any], **fields: Any
    ) -> dict[str, Any] | None:
        """Publish a lightweight status change (and optional extra fields).

        ``status`` may be the status string or a complete payload mapping.
        Returns the published payload, or ``None`` if the channel is done.
        """
        key = _job_key(job_id)
        if isinstance(status, Mapping):
            payload = copy.deepcopy(dict(status))
            payload.update(fields)
            status_value = payload.get("status")
        else:
            status_value = status
            payload = {"status": status, **fields}
        if not isinstance(status_value, str) or not status_value:
            raise ValueError("status must be a non-empty string")
        with self._lock:
            channel = self._ensure_channel_locked(key)
            if channel.done is not None:
                return None
            channel.status = status_value
            for subscriber in channel.subscribers:
                self._deliver(subscriber, {"event": "status", "data": copy.deepcopy(payload)})
            return copy.deepcopy(payload)

    def publish_done(self, job_id: str, job: Mapping[str, Any]) -> None:
        """Publish the terminal job payload and close the channel to new events.

        Subscribers receive a ``done`` event followed by the ``None`` sentinel;
        the log ring, progress and done payload stay available to later
        subscribers via :meth:`snapshot` / :meth:`open_subscription`.  A second
        call updates the stored payload for future snapshots without
        re-notifying existing subscribers.
        """
        key = _job_key(job_id)
        if not isinstance(job, Mapping):
            raise TypeError("done payload must be a job mapping")
        payload = copy.deepcopy(dict(job))
        with self._lock:
            channel = self._ensure_channel_locked(key)
            if channel.done is not None:
                channel.done = payload
                self._adopt_done_state_locked(channel, payload)
                return
            channel.done = payload
            self._adopt_done_state_locked(channel, payload)
            subscribers, channel.subscribers = channel.subscribers, []
            for subscriber in subscribers:
                self._deliver(subscriber, {"event": "done", "data": copy.deepcopy(payload)})
                self._deliver(subscriber, None)

    # -- subscriptions -----------------------------------------------------

    def open_subscription(self, job_id: str) -> tuple[MediaSubscriptionQueue, dict[str, Any]]:
        """Atomically register a subscriber and capture the replay snapshot.

        Returns ``(queue, snapshot)``.  The snapshot contains exactly the state
        before registration and the queue receives every event after it, so a
        caller can emit the snapshot and then drain the queue without gaps or
        duplicates.  For an already-terminal channel the snapshot carries
        ``done`` and the queue is preloaded with the ``done`` event and closing
        sentinel so a generic drain loop always terminates.
        """
        key = _job_key(job_id)
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        queue: MediaSubscriptionQueue = MediaSubscriptionQueue(maxsize=self._queue_maxsize)
        with self._lock:
            channel = self._ensure_channel_locked(key)
            snapshot = self._snapshot_locked(channel)
            subscriber = _Subscriber(queue=queue, loop=loop)
            if channel.done is not None:
                self._offer(queue, {"event": "done", "data": copy.deepcopy(channel.done)})
                self._offer(queue, None)
            else:
                channel.subscribers.append(subscriber)
        queue.snapshot = snapshot
        return queue, snapshot

    @asynccontextmanager
    async def subscribe(self, job_id: str):
        """Async context manager yielding the subscription queue.

        The queue's ``snapshot`` attribute holds the replay snapshot taken
        atomically with registration.  The subscription is removed on exit.
        """
        queue, _snapshot = self.open_subscription(job_id)
        try:
            yield queue
        finally:
            self.unsubscribe(job_id, queue)

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[Any]) -> None:
        """Remove a subscriber queue (safe when the channel is already gone)."""
        key = _job_key(job_id)
        with self._lock:
            channel = self._channels.get(key)
            if channel is None:
                return
            channel.subscribers = [
                subscriber for subscriber in channel.subscribers if subscriber.queue is not queue
            ]

    # -- internals ---------------------------------------------------------

    def _ensure_channel_locked(self, key: str) -> _Channel:
        channel = self._channels.get(key)
        if channel is None:
            channel = _Channel(logs=deque(maxlen=self._max_logs))
            self._channels[key] = channel
            self._trim_channels_locked()
        return channel

    def _snapshot_locked(self, channel: _Channel) -> dict[str, Any]:
        return {
            "logs": [dict(entry) for entry in channel.logs],
            "progress": copy.deepcopy(channel.progress),
            "done": copy.deepcopy(channel.done),
            "terminal": channel.done is not None,
            "status": channel.status,
        }

    def _trim_channels_locked(self) -> None:
        while len(self._channels) > self._max_channels:
            victim = next(
                (key for key, channel in self._channels.items() if channel.done is not None),
                None,
            )
            if victim is None:
                # Only active channels remain; they are bounded by the worker
                # itself and must never be evicted while subscribed.
                return
            self._channels.pop(victim, None)

    @staticmethod
    def _adopt_done_state_locked(channel: _Channel, payload: Mapping[str, Any]) -> None:
        progress = payload.get("progress")
        if isinstance(progress, Mapping) and progress:
            channel.progress = normalize_progress(progress)
        status = payload.get("status")
        if isinstance(status, str) and status:
            channel.status = status

    @staticmethod
    def _offer(queue: asyncio.Queue[dict[str, Any] | None], item: dict[str, Any] | None) -> None:
        """Put an item, dropping the oldest pending item(s) when full."""
        while True:
            try:
                queue.put_nowait(item)
                return
            except asyncio.QueueFull:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    return

    def _deliver(self, subscriber: _Subscriber, event: dict[str, Any] | None) -> None:
        """Enqueue an event on the subscriber's loop, safely across threads."""
        queue, loop = subscriber.queue, subscriber.loop
        if loop is None:
            self._offer(queue, event)
            return
        if loop.is_closed():
            return
        try:
            running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._offer(queue, event)
            return
        try:
            loop.call_soon_threadsafe(self._offer, queue, event)
        except RuntimeError:
            # The subscriber's loop closed between the is_closed() check and
            # the scheduling call; nobody can consume the event anymore.
            return


__all__ = [
    "DEFAULT_MAX_CHANNELS",
    "DEFAULT_MAX_LOGS",
    "DEFAULT_QUEUE_SIZE",
    "MediaEventHub",
    "MediaSubscriptionQueue",
]
