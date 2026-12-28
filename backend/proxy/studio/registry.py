"""Process generations for Studio's native inference proxy.

Behavior adapted from llama-swap's process/log monitoring design (MIT), using
Studio's structured LaunchSpec as the source of truth.
"""

from __future__ import annotations

import asyncio
import codecs
import math
import os
import re
import signal
import socket
import subprocess
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Optional

import httpx

from backend.logging_config import get_logger
from backend.proxy.launch_spec import LaunchSpec, launch_device_selection
from backend.proxy.studio.ring import EventRing

logger = get_logger(__name__)


def process_start_ticks(pid: int) -> str:
    """Return the Linux `/proc/<pid>/stat` start-time field, or ``""``."""
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as handle:
            stat = handle.read()
    except OSError:
        return ""
    end = stat.rfind(")")
    if end < 0:
        return ""
    fields = stat[end + 2 :].split()
    if len(fields) < 20:
        return ""
    return fields[19]


class RegistryError(RuntimeError):
    """Engine start/lifecycle failure.

    ``http_status`` and ``payload()`` are optional overrides: a subclass may pin
    a status and a structured body (admission refusals do), while plain errors
    keep the historical queue-vs-engine status split.
    """

    @classmethod
    def response(cls, exc: BaseException) -> tuple[int, dict[str, Any], str]:
        """HTTP status, JSON body and observation code for a failed start.

        Admission refusals carry their own status, code and structured detail
        (for example ``INSUFFICIENT_VRAM``); ordinary engine errors keep the
        queue-vs-engine split and the byte-compatible ``{"error": ...}`` body.
        """
        status = int(getattr(exc, "http_status", 0) or 0)
        if not status:
            status = 429 if "queue" in str(exc) or "maximum loaded" in str(exc) else 502
        payload = exc.payload() if hasattr(exc, "payload") else {"error": str(exc)}
        trace_code = payload.get("code") or (
            "queue_timeout" if status == 429 else "engine_unavailable"
        )
        return status, dict(payload), str(trace_code).lower()

    @classmethod
    def response_headers(cls, exc: BaseException) -> list[tuple[bytes, bytes]]:
        """Extra HTTP headers for a failed start.

        A GPU-lease refusal asks the caller to retry after the one-shot media
        job has had time to finish (``Retry-After: 30``). Ordinary engine errors
        add no headers, so their responses stay byte-compatible.
        """
        retry_after = getattr(exc, "retry_after", None)
        if retry_after is None:
            return []
        try:
            seconds = int(retry_after)
        except (TypeError, ValueError):
            return []
        if seconds <= 0:
            return []
        return [(b"retry-after", str(seconds).encode("ascii"))]


# Captured payloads are deliberately memory-only: they are never written to the
# accounting database or logs. The window is small and bodies are capped so an
# operator can replay a recent request without turning the proxy into a
# transcript store.
CAPTURE_MAX_REQUESTS = 200
CAPTURE_MAX_BODY_BYTES = 256 * 1024
_SENSITIVE_CAPTURE_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "anthropic-api-key",
        "openai-api-key",
        "x-auth-token",
        "x-access-token",
    }
)
_SENSITIVE_HEADER_TOKENS = frozenset(
    {"authorization", "auth", "key", "token", "secret", "cookie", "password"}
)
_SKIP_CAPTURE_HEADERS = frozenset(
    {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}
)


def _is_sensitive_capture_header(name: str) -> bool:
    if name in _SENSITIVE_CAPTURE_HEADERS:
        return True
    # Vendor keys use names such as x-custom-api-key or x-goog-api-key.
    tokens = [part for part in re.split(r"[-_]+", name) if part]
    return any(token in _SENSITIVE_HEADER_TOKENS for token in tokens)


def _sanitize_captured_headers(headers: Any) -> tuple[dict[str, str], list[str]]:
    if not isinstance(headers, Mapping):
        return {}, []
    captured: dict[str, str] = {}
    redacted: list[str] = []
    for name, value in headers.items():
        lower = str(name).strip().lower()
        if not lower:
            continue
        if _is_sensitive_capture_header(lower):
            redacted.append(lower)
            continue
        if lower in _SKIP_CAPTURE_HEADERS:
            continue
        captured[lower] = str(value)
    return captured, redacted


def _capture_body_text(body: Any) -> tuple[Optional[str], bool]:
    if body is None or body == b"" or body == "":
        return None, False
    if isinstance(body, bytes):
        raw = body
    else:
        raw = str(body).encode("utf-8", "replace")
    truncated = len(raw) > CAPTURE_MAX_BODY_BYTES
    return raw[:CAPTURE_MAX_BODY_BYTES].decode("utf-8", "replace"), truncated


# Engines explicitly known to expose no /health route. For these only, a
# persistent 404 on /health falls back to probing "/" for liveness. Every
# engine Studio ships (llama.cpp family, vllm, sglang, lmdeploy, audio.cpp)
# serves /health that reports load completion, so this set is deliberately
# empty; add an engine id only after verifying it has no health endpoint.
ENGINES_WITHOUT_HEALTH_ROUTE: frozenset[str] = frozenset()
ENGINE_START_SAMPLE_LIMIT = 50


@dataclass
class Generation:
    model_id: str
    revision: str
    port: int
    process: subprocess.Popen[str]
    engine_id: str = ""
    engine_install_id: str = ""
    created_at: float = field(default_factory=time.time)
    stats_since: float = field(default_factory=time.time)
    # Carried by a generation's own start and stamped when /health proves it
    # ready.  Kept separate from request latency and from the duration of any
    # request that happens to wait on this generation.
    started_monotonic: Optional[float] = None
    ready_monotonic: Optional[float] = None
    ready_wall: Optional[float] = None
    engine_start_to_ready_ms: Optional[float] = None
    ready: bool = False
    loading_progress: Optional[float] = None
    draining: bool = False
    inflight: int = 0
    request_count: int = 0
    error_count: int = 0
    client_error_count: int = 0
    server_error_count: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_tokens_cached: int = 0
    input_tokens_cache_known: int = 0
    confirmed_requests: int = 0
    partial_requests: int = 0
    cache_known_requests: int = 0
    latency_total_ms: float = 0.0
    latency_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    ttft_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    decode_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    # Completion-attributed output increments for explicit rolling windows.
    output_events: deque[tuple[float, int]] = field(default_factory=deque)
    last_used: float = field(default_factory=time.monotonic)
    logs: EventRing[str] = field(default_factory=lambda: EventRing(2000))
    exit_code: Optional[int] = None
    failure_reason: Optional[str] = None
    log_truncated_bytes: int = 0
    # Additive GPU observation: filled by the admission observer once the
    # generation is ready, and by admission itself for the selected devices.
    vram: Optional[dict[str, Any]] = None
    # Opaque VRAM-admission reservation; released on terminate (and at ready
    # observation, when the probe already reflects the loaded model).
    admission_token: Optional[Any] = field(default=None, repr=False)
    # CUDA selection this generation launched with: None for CPU, ("all",) for
    # inherited visibility, else numeric indices/UUIDs in launch order. GPU
    # leases use it to decide which resident generations overlap a media job.
    gpu_selection: Optional[tuple[str, ...]] = None
    _partial_log: dict[str, int] = field(default_factory=dict, repr=False)
    _terminated: bool = False
    _terminate_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _watch_task: Optional[asyncio.Task] = field(default=None, repr=False)
    _drained: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _log_tasks: list[asyncio.Task[None]] = field(default_factory=list, repr=False)

    @property
    def upstream(self) -> str:
        return f"http://127.0.0.1:{self.port}"


LaunchFactory = Callable[[str], Awaitable[tuple[LaunchSpec, str, Optional[str]]]]


class ProcessRegistry:
    def __init__(
        self,
        launch_factory: LaunchFactory,
        *,
        readiness_timeout: float = 2700.0,
        drain_timeout: float = 30.0,
        idle_ttl: Optional[float] = None,
        max_loaded_models: Optional[int] = None,
        per_model_concurrency: Optional[int] = None,
        queue_timeout: float = 30.0,
        admission: Optional[Any] = None,
        lease_manager: Optional[Any] = None,
    ) -> None:
        self._launch_factory = launch_factory
        self.readiness_timeout = readiness_timeout
        self.drain_timeout = drain_timeout
        self.idle_ttl = idle_ttl
        self.max_loaded_models = max_loaded_models
        self.per_model_concurrency = per_model_concurrency
        self.queue_timeout = queue_timeout
        self._active: dict[str, Generation] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._loads: dict[str, asyncio.Task] = {}
        self._waiters: dict[asyncio.Task, int] = {}
        self._stops: dict[str, asyncio.Task] = {}
        self._failed: dict[str, Generation] = {}
        self._request_slots: dict[str, asyncio.Semaphore] = {}
        # Generations whose process is spawned but not yet ready. Reported in
        # snapshots with llama-swap's "loading" state.
        self._starting: dict[str, Generation] = {}
        # Includes draining generations, not only the currently routed one.
        # Shutdown must never leave a replaced process group behind.
        self._generations: dict[int, Generation] = {}
        # Measured cold-start durations per model, newest last.  Bounded because
        # this is a scheduling hint, not an unbounded telemetry store.
        self._engine_ready_samples: dict[str, deque[float]] = {}
        self.activities: EventRing[dict[str, Any]] = EventRing(1000)
        self.requests: EventRing[dict[str, Any]] = EventRing(100)
        # Request-id -> captured method/path/headers/body for replay/export.
        # Bounded and in-memory only (never persisted by accounting).
        self.replay_payloads: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._closed = False
        self._reaper: Optional[asyncio.Task[None]] = None
        self._background: set[asyncio.Task[None]] = set()
        self._observer: Optional[Callable[[LaunchSpec, str, int], None]] = None
        # VRAM admission runs after the LaunchSpec is known and before any
        # process is spawned. It is optional so CPU-only and test registries are
        # unchanged; ``off`` is the manager's default.
        self._admission = admission
        if admission is not None:
            binder = getattr(admission, "bind_activity", None)
            if binder is not None:
                binder(self._record_admission_activity)
        # Resident starts and one-shot media jobs share GPU leases. Registration
        # is weak, so the process-wide manager never keeps a closed registry
        # alive; an explicit manager (tests or alternate coordinators) is
        # supported with the same protocol.
        if lease_manager is None:
            from backend.proxy.studio.leases import get_gpu_lease_manager

            lease_manager = get_gpu_lease_manager()
        self._lease_manager = lease_manager
        register = getattr(lease_manager, "register_registry", None)
        if callable(register):
            register(self)

    def set_launch_observer(
        self, observer: Optional[Callable[[LaunchSpec, str, int], None]]
    ) -> None:
        """Called after a process spawns with (spec, revision, pid).

        The manager writes the durable launch receipt here so apply journals
        and restart reconciliation recognize natively-launched generations.
        """
        self._observer = observer

    def active(self, model_id: str) -> Optional[Generation]:
        generation = self._active.get(model_id)
        if generation and generation.process.poll() is None:
            return generation
        return None

    def generation(self, model_id: str) -> Optional[Generation]:
        """Return a live ready or starting generation for observation."""
        return self.active(model_id) or self._starting.get(model_id) or self._failed.get(model_id)

    def remove_failed_instance(self, model_id: str) -> bool:
        """Forget a failed instance and reset the status it contributed.

        Only terminal failures are removable. A model that is active or still
        starting is never discarded here; that would hide a live process.
        """
        generation = self._failed.get(model_id)
        if generation is None:
            return False
        if generation.process.poll() is None:
            return False
        if self._active.get(model_id) is generation or self._starting.get(model_id) is generation:
            return False
        self._failed.pop(model_id, None)
        self._generations.pop(generation.process.pid, None)
        generation.failure_reason = None
        generation.exit_code = None
        generation.ready = False
        generation.loading_progress = None
        generation.draining = False
        generation._terminated = True
        generation.log_truncated_bytes = 0
        generation.logs.clear()
        generation._partial_log.clear()
        return True

    def snapshot(self) -> list[dict[str, Any]]:
        rows = [self.describe(item) for item in self._active.values()]
        for model_id, item in self._starting.items():
            if self._active.get(model_id) is not item:
                rows.append(self.describe(item))
        for model_id, item in self._failed.items():
            if model_id not in self._active and model_id not in self._starting:
                rows.append(self.describe(item))
        for row in rows:
            stats = self.engine_start_to_ready_stats(str(row.get("model") or ""))
            row.update(
                {
                    "engine_start_to_ready_samples": stats["samples"],
                    "p50_engine_start_to_ready_ms": stats["p50_ms"],
                    "p90_engine_start_to_ready_ms": stats["p90_ms"],
                    "p95_engine_start_to_ready_ms": stats["p95_ms"],
                }
            )
        return rows

    @staticmethod
    def describe(item: Generation) -> dict[str, Any]:
        exited = item.process.poll()
        ready = item.ready and exited is None and not item._terminated
        state = (
            "failed"
            if item.failure_reason or (exited is not None and not item.draining)
            else "stopped"
            if item._terminated
            else "draining"
            if item.draining
            else "ready"
            if ready
            else "loading"
        )
        samples = sorted(item.latency_samples.values())
        ttft_samples = sorted(item.ttft_samples.values())
        decode_samples = sorted(item.decode_samples.values())

        def percentile(fraction: float, values: Optional[list[float]] = None) -> Optional[float]:
            values = samples if values is None else values
            if not values:
                return None
            return values[min(len(values) - 1, max(0, math.ceil(len(values) * fraction) - 1))]

        now_wall = time.time()
        # Bound the retained completion increments without pretending they are
        # token-event observations; windows are explicitly completion-attributed.
        while item.output_events and item.output_events[0][0] < now_wall - 300:
            item.output_events.popleft()

        def rolling_rate(seconds: float) -> Optional[float]:
            # Startup precedes readiness; only ready-to-now time is the rate
            # denominator, matching the dedicated engine-start measurement.
            cutoff = max(now_wall - seconds, item.stats_since)
            active_seconds = max(0.0, now_wall - cutoff)
            tokens = sum(count for timestamp, count in item.output_events if timestamp >= cutoff)
            return tokens / active_seconds if active_seconds > 0 else 0.0

        lifetime_rate = item.output_tokens / max(0.001, now_wall - item.stats_since)
        return {
            "model": item.model_id,
            "engine": item.engine_id,
            "engine_build": item.engine_install_id,
            "revision": item.revision,
            "pid": item.process.pid,
            "port": item.port,
            "ready": ready,
            "state": state,
            "exit_code": item.exit_code if item.exit_code is not None else exited,
            "failure_reason": item.failure_reason,
            "log_truncated_bytes": item.log_truncated_bytes,
            "vram": item.vram,
            "gpu_selection": (list(item.gpu_selection) if item.gpu_selection is not None else None),
            "loading_progress": item.loading_progress,
            "engine_start_to_ready_ms": item.engine_start_to_ready_ms,
            "draining": item.draining,
            "inflight": item.inflight,
            "created_at": item.created_at,
            "request_count": item.request_count,
            "error_count": item.error_count,
            "client_error_count": item.client_error_count,
            "server_error_count": item.server_error_count,
            "input_bytes": item.input_bytes,
            "output_bytes": item.output_bytes,
            "input_tokens": item.input_tokens,
            "output_tokens": item.output_tokens,
            "input_tokens_cached": item.input_tokens_cached,
            "cache_known_requests": item.cache_known_requests,
            "cache_hit_ratio": (
                item.input_tokens_cached / item.input_tokens_cache_known
                if item.input_tokens_cache_known
                else None
            ),
            "confirmed_requests": item.confirmed_requests,
            "partial_requests": item.partial_requests,
            # Deprecated alias kept for older clients; this is wall-clock
            # throughput including idle time, never generation speed.
            "output_tokens_per_second": lifetime_rate,
            "lifetime_output_tokens_per_second": lifetime_rate,
            "rolling_10s_output_tokens_per_second": rolling_rate(10),
            "rolling_60s_output_tokens_per_second": rolling_rate(60),
            "average_latency_ms": (
                item.latency_total_ms / item.request_count if item.request_count else None
            ),
            "p50_latency_ms": percentile(0.50),
            "p95_latency_ms": percentile(0.95),
            "p50_ttft_ms": percentile(0.50, ttft_samples),
            "p95_ttft_ms": percentile(0.95, ttft_samples),
            "p50_decode_tokens_per_second": percentile(0.50, decode_samples),
            "p95_decode_tokens_per_second": percentile(0.95, decode_samples),
        }

    def remember_replay_payload(
        self,
        request_id: str,
        *,
        model: str,
        method: str,
        path: str,
        headers: Any,
        body: Any,
    ) -> None:
        """Keep a bounded, memory-only capture for replay and export."""
        if not request_id:
            return
        captured_headers, redacted = _sanitize_captured_headers(headers)
        captured_body, body_truncated = _capture_body_text(body)
        if not captured_headers and captured_body is None:
            return
        self.replay_payloads[request_id] = {
            "id": request_id,
            "model": str(model or ""),
            "method": str(method or "POST").upper(),
            "path": str(path or "/"),
            "headers": captured_headers,
            "redacted_headers": redacted,
            "body": captured_body,
            "body_truncated": body_truncated,
        }
        self.replay_payloads.move_to_end(request_id)
        while len(self.replay_payloads) > CAPTURE_MAX_REQUESTS:
            self.replay_payloads.popitem(last=False)

    def replay_payload(self, request_id: str) -> Optional[dict[str, Any]]:
        payload = self.replay_payloads.get(str(request_id or ""))
        return dict(payload) if payload else None

    async def enter_request(self, model_id: str) -> None:
        if not self.per_model_concurrency:
            return
        slot = self._request_slots.setdefault(
            model_id, asyncio.Semaphore(self.per_model_concurrency)
        )
        try:
            await asyncio.wait_for(slot.acquire(), timeout=self.queue_timeout)
        except asyncio.TimeoutError as exc:
            raise RegistryError("model request queue timed out") from exc

    def leave_request(self, model_id: str) -> None:
        if self.per_model_concurrency:
            slot = self._request_slots.get(model_id)
            if slot is not None:
                slot.release()

    def record_request(
        self,
        generation: Generation,
        *,
        status: int,
        latency_ms: float,
        input_bytes: int,
        output_bytes: int,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        method: str = "",
        path: str = "",
        observation: Mapping[str, Any] | None = None,
        request_headers: Mapping[str, Any] | None = None,
        request_body: Any = None,
    ) -> None:
        """Consume a finalized observation, never raw pre-normalization counts.

        ``observation`` is the record produced by ``finalize_observation``.
        Unknown counts stay unknown and are not folded into committed totals.
        """
        record = dict(observation or {})
        if input_tokens is not None and record.get("input_tokens") is None:
            record["input_tokens"] = input_tokens
        if output_tokens is not None and record.get("output_tokens") is None:
            record["output_tokens"] = output_tokens
        timestamp = time.time()
        request_id = record.get("id") or uuid.uuid4().hex
        # Regular latency statistics and request throughput exclude the
        # dedicated cold-start measurement.  The raw latency stays on the
        # persisted request row; only the derived value is aggregated here.
        effective_latency = record.get("latency_excluding_startup_ms")
        if not isinstance(effective_latency, (int, float)) or effective_latency < 0:
            effective_latency = latency_ms
        self.requests.append(
            {
                "id": request_id,
                "completed_at": timestamp,
                "model": generation.model_id,
                "engine": generation.engine_id,
                "method": method,
                "path": path,
                "status": status,
                "latency_ms": effective_latency,
                "input_bytes": input_bytes,
                "output_bytes": output_bytes,
                "input_tokens": record.get("input_tokens"),
                "output_tokens": record.get("output_tokens"),
                "input_tokens_cached": record.get("input_tokens_cached"),
                "usage_status": record.get("usage_status"),
                "schema_version": record.get("schema_version"),
                "pid": generation.process.pid,
            }
        )
        if request_headers is not None or request_body is not None:
            self.remember_replay_payload(
                request_id,
                model=generation.model_id,
                method=method,
                path=path,
                headers=request_headers,
                body=request_body,
            )
        generation.request_count += 1
        generation.error_count += int(status >= 400)
        generation.client_error_count += int(400 <= status < 500)
        generation.server_error_count += int(status >= 500)
        generation.input_bytes += max(0, input_bytes)
        generation.output_bytes += max(0, output_bytes)
        generation.latency_total_ms += max(0.0, effective_latency)
        generation.latency_samples.append(max(0.0, effective_latency))
        # Only confirmed/finalized counts are attributed to committed totals
        # and rolling windows. A retained reservation is not measured output.
        confirmed_output = record.get("output_tokens")
        if confirmed_output is not None:
            generation.output_tokens += max(0, int(confirmed_output))
            generation.output_events.append((timestamp, max(0, int(confirmed_output))))
            while len(generation.output_events) > 10000:
                generation.output_events.popleft()
        confirmed_input = record.get("input_tokens_total")
        if confirmed_input is not None:
            generation.input_tokens += max(0, int(confirmed_input))
        cached_input = record.get("input_tokens_cached")
        if confirmed_input is not None and cached_input is not None:
            generation.input_tokens_cached += max(0, int(cached_input))
            generation.input_tokens_cache_known += max(0, int(confirmed_input))
            generation.cache_known_requests += 1
        if record.get("usage_status") == "authoritative":
            generation.confirmed_requests += 1
        elif record.get("usage_status") in ("partial", "missing"):
            generation.partial_requests += 1
        ttft = record.get("ttft_excluding_startup_ms")
        if not isinstance(ttft, (int, float)) or ttft < 0:
            ttft = record.get("ttft_ms")
        if isinstance(ttft, (int, float)) and ttft >= 0:
            generation.ttft_samples.append(float(ttft))
        decode_rate = record.get("proxy_decode_tokens_per_second")
        if isinstance(decode_rate, (int, float)) and decode_rate > 0:
            generation.decode_samples.append(float(decode_rate))

    def _record_engine_start_to_ready(self, model_id: str, duration_ms: float) -> None:
        if not isinstance(model_id, str) or not model_id:
            return
        if not isinstance(duration_ms, (int, float)) or not math.isfinite(duration_ms):
            return
        if duration_ms < 0:
            return
        samples = self._engine_ready_samples.setdefault(
            model_id, deque(maxlen=ENGINE_START_SAMPLE_LIMIT)
        )
        samples.append(float(duration_ms))

    def engine_start_to_ready_stats(self, model_id: str) -> dict[str, Any]:
        """Measured cold-start distribution for one model, independent of requests."""
        samples = sorted(self._engine_ready_samples.get(model_id) or ())

        def percentile(fraction: float) -> Optional[float]:
            if not samples:
                return None
            index = max(0, math.ceil(len(samples) * fraction) - 1)
            return round(samples[index], 1)

        return {
            "samples": len(samples),
            "p50_ms": percentile(0.5),
            "p90_ms": percentile(0.9),
            "p95_ms": percentile(0.95),
        }

    def engine_start_to_ready_estimate_ms(self, model_id: str) -> Optional[float]:
        """Conservative startup estimate used when composing a busy retry hint."""
        return self.engine_start_to_ready_stats(model_id)["p90_ms"]

    def reset_stats(self) -> None:
        for generation in self._generations.values():
            for name in (
                "request_count",
                "error_count",
                "client_error_count",
                "server_error_count",
                "input_bytes",
                "output_bytes",
                "input_tokens",
                "output_tokens",
                "input_tokens_cached",
                "input_tokens_cache_known",
                "confirmed_requests",
                "partial_requests",
                "cache_known_requests",
                "latency_total_ms",
            ):
                setattr(generation, name, 0)
            generation.latency_samples.clear()
            generation.ttft_samples.clear()
            generation.decode_samples.clear()
            generation.output_events.clear()
            generation.stats_since = time.time()
        self._engine_ready_samples.clear()

    async def acquire(self, model_id: str) -> Generation:
        """Share one process-owned start; cancelling a waiter does not cancel peers.

        Adapted from llama-swap v265's EnsureReady/run-loop guarantees. A stop
        owns teardown and subsequent acquires wait for it rather than launching
        a replacement underneath the drain.
        """
        while True:
            if self._closed:
                raise RegistryError("proxy registry is closed")
            stop = self._stops.get(model_id)
            if stop is not None and not stop.done():
                await asyncio.shield(stop)
                continue
            task = self._loads.get(model_id)
            if task is not None and (
                task.cancelling()
                or (task.done() and (task.cancelled() or task.exception() is not None))
            ):
                await asyncio.shield(asyncio.gather(task, return_exceptions=True))
                if self._loads.get(model_id) is task:
                    self._loads.pop(model_id, None)
                # Recheck stop/load publication after every asynchronous wait.
                continue
            if task is None:
                task = asyncio.create_task(self._load(model_id))
                self._loads[model_id] = task
            break
        self._waiters[task] = self._waiters.get(task, 0) + 1
        try:
            try:
                generation = await asyncio.shield(task)
            except asyncio.CancelledError:
                if not asyncio.current_task().cancelling():
                    raise RegistryError("engine startup was stopped") from None
                raise
            if self._closed:
                raise RegistryError("engine is no longer available")
            self._ensure_not_leased(model_id, generation.gpu_selection)
            if generation.draining or generation.process.poll() is not None:
                raise RegistryError("engine is no longer available")
            generation.inflight += 1
            generation._drained.clear()
            generation.last_used = time.monotonic()
            return generation
        finally:
            remaining = self._waiters[task] - 1
            if remaining:
                self._waiters[task] = remaining
            else:
                self._waiters.pop(task, None)
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                if self._loads.get(model_id) is task:
                    self._loads.pop(model_id, None)

    async def _load(self, model_id: str) -> Generation:
        async with self._locks.setdefault(model_id, asyncio.Lock()):
            if self._closed:
                raise RegistryError("proxy registry is closed")
            self._ensure_capacity(model_id)
            # A live generation keeps its launch. Desired/published changes are
            # applied by stopping this process first (restart_now, reload,
            # unload); demand must never replace a healthy engine underneath
            # in-flight work. This also means an engine version install cannot
            # make the next proxied request try to start a second engine while
            # the first still owns the GPU.
            current = self.active(model_id)
            if current is not None and not current.draining:
                self._ensure_not_leased(model_id, current.gpu_selection)
                return current
            spec, revision, artifact_dir = await self._launch_factory(model_id)
            gpu_selection = launch_device_selection(spec)
            self._ensure_not_leased(model_id, gpu_selection)
            self._ensure_capacity(model_id)
            admission_token = await self._admit_launch(spec)
            try:
                # A media lease may arrive while admission awaits its probe.
                self._ensure_not_leased(model_id, gpu_selection)
                replacement = await self._start(
                    spec,
                    revision,
                    artifact_dir,
                    admission_token=admission_token,
                    gpu_selection=gpu_selection,
                )
            except BaseException:
                # A refusal raised by admission itself never reaches here; this
                # covers a failed spawn/readiness after a reservation was made.
                self._release_admission(admission_token)
                raise
            old = self._active.get(model_id)
            self._active[model_id] = replacement
            self._failed.pop(model_id, None)
            if old:
                old.draining = True
                self._spawn_background(self._drain_and_stop(old))
            self._ensure_reaper()
            return replacement

    def _ensure_capacity(self, model_id: str) -> None:
        live_models = {*self._active.keys(), *self._starting.keys()}
        if (
            self.max_loaded_models
            and model_id not in live_models
            and len(live_models) >= self.max_loaded_models
        ):
            raise RegistryError(f"maximum loaded models reached ({self.max_loaded_models})")

    def _ensure_not_leased(self, model_id: str, selection: Any) -> None:
        """Refuse a resident start when a media job holds an overlapping GPU lease."""
        manager = getattr(self, "_lease_manager", None)
        if manager is None or selection is None:
            return
        check = getattr(manager, "conflict_for_selection", None)
        if not callable(check):
            return
        lease = check(selection)
        if lease is None:
            return
        from backend.proxy.studio.leases import (
            GPU_LEASE_RETRY_AFTER_SECONDS,
            MAX_GPU_LEASE_RETRY_AFTER_SECONDS,
            MIN_GPU_LEASE_RETRY_AFTER_SECONDS,
            GpuLeaseBusyError,
        )

        hint: dict[str, Any] = {}
        hint_for_lease = getattr(manager, "busy_hint_for_lease", None)
        if callable(hint_for_lease):
            try:
                hint = hint_for_lease(lease) or {}
            except Exception:  # noqa: BLE001 - enrichment never replaces the 503
                logger.debug("Could not compute GPU lease retry hint", exc_info=True)
        # Once the lease's own work is nearly done, a retry that waits only for
        # lease release may still pay a cold start.  Include this model's
        # separately measured start-to-ready time in the regular back-off hint.
        # Short eviction/drain probes intentionally stay short and refresh.
        transitioning = hint.get("job_status") not in (None, "running") or hint.get(
            "lease_state"
        ) in ("acquired", "evicting", "draining")
        startup_ms = self.engine_start_to_ready_estimate_ms(model_id)
        if startup_ms is not None and not transitioning:
            base_retry = hint.get("retry_after")
            if not isinstance(base_retry, (int, float)) or base_retry <= 0:
                base_retry = GPU_LEASE_RETRY_AFTER_SECONDS
            base_eta = hint.get("eta_s")
            if not isinstance(base_eta, (int, float)) or base_eta < 0:
                base_eta = base_retry
            startup_s = float(startup_ms) / 1000.0
            total = float(base_eta) + startup_s
            hint["engine_start_to_ready_ms"] = round(float(startup_ms), 1)
            hint["eta_s"] = round(total, 1)
            hint["retry_after"] = int(
                max(
                    MIN_GPU_LEASE_RETRY_AFTER_SECONDS,
                    min(MAX_GPU_LEASE_RETRY_AFTER_SECONDS, math.ceil(total)),
                )
            )
        raise GpuLeaseBusyError.for_conflict(model_id, lease, selection, retry_hint=hint)

    def overlapping_model_ids(self, selection: Any) -> list[str]:
        """Resident model ids whose CUDA selection overlaps ``selection``.

        Active (ready) and starting (loading) generations are the residents a
        one-shot GPU lease must evict. Failed and stopped generations are not
        included, and CPU generations never overlap a GPU lease.
        """
        manager = getattr(self, "_lease_manager", None)
        overlaps = getattr(manager, "lease_overlaps_selection", None)
        if not callable(overlaps):
            return []
        found: list[str] = []
        for model_id, generation in list(self._active.items()):
            if model_id not in found and overlaps(selection, generation.gpu_selection):
                found.append(model_id)
        for model_id, generation in list(self._starting.items()):
            if model_id not in found and overlaps(selection, generation.gpu_selection):
                found.append(model_id)
        return found

    async def evict_for_lease(self, lease: Any) -> list[str]:
        """Stop overlapping active/starting generations for a GPU lease.

        Returns the victim model ids. Stops go through the normal drain and
        terminate path, so awaiting this method waits for those process groups
        to exit; non-overlapping resident generations keep running.
        """
        victims = self.overlapping_model_ids(lease)
        for model_id in victims:
            await self.stop(model_id)
        return victims

    def release(self, generation: Generation) -> None:
        generation.inflight = max(0, generation.inflight - 1)
        generation.last_used = time.monotonic()
        if generation.inflight == 0:
            generation._drained.set()

    async def stop(self, model_id: str) -> bool:
        task = self._stops.get(model_id)
        if task is None:
            task = asyncio.create_task(self._stop_model(model_id))
            self._stops[model_id] = task
            task.add_done_callback(
                lambda done: (
                    self._stops.pop(model_id, None) if self._stops.get(model_id) is done else None
                )
            )
        return await asyncio.shield(task)

    async def _stop_model(self, model_id: str) -> bool:
        load = self._loads.get(model_id)
        was_loading = load is not None and not load.done()
        if was_loading:
            load.cancel()
            await asyncio.gather(load, return_exceptions=True)
        async with self._locks.setdefault(model_id, asyncio.Lock()):
            generation = self._active.pop(model_id, None) or self._starting.get(model_id)
            if generation is None:
                return was_loading
            generation.draining = True
            await self._drain_and_stop(generation)
            return True

    async def close(self) -> None:
        self._closed = True
        if self._reaper:
            self._reaper.cancel()
            await asyncio.gather(self._reaper, return_exceptions=True)
            self._reaper = None
        loads = tuple(self._loads.values())
        for task in loads:
            task.cancel()
        await asyncio.gather(*loads, return_exceptions=True)
        tasks = tuple(self._background) + tuple(self._stops.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        generations = list(self._generations.values())
        self._active.clear()
        for item in generations:
            item.draining = True
        await asyncio.gather(*(self._terminate(item) for item in generations))

    async def _start(
        self,
        spec: LaunchSpec,
        revision: str,
        artifact_dir: Optional[str],
        *,
        admission_token: Optional[Any] = None,
        gpu_selection: Optional[tuple[str, ...]] = None,
    ) -> Generation:
        port = _free_loopback_port()
        argv = [_resolve_arg(item, port, artifact_dir) for item in spec.argv]
        env = dict(os.environ)
        env.update({key: str(value) for key, value in spec.env.set.items()})
        for key in spec.env.unset:
            env.pop(key, None)
        spawn_started = time.monotonic()
        process = subprocess.Popen(
            [spec.executable, *argv],
            cwd=spec.cwd or None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        if gpu_selection is None:
            gpu_selection = launch_device_selection(spec)
        generation = Generation(
            spec.model_id,
            revision,
            port,
            process,
            spec.engine_id,
            engine_install_id=getattr(spec, "engine_install_id", "") or "",
            started_monotonic=spawn_started,
            admission_token=admission_token,
            gpu_selection=gpu_selection,
        )
        # A restarted build may expose a different optional counting route than
        # the previous process under the same nominal revision. Re-probe once.
        from backend.engines.capabilities import probe_cache

        probe_cache.invalidate(spec.engine_id, generation.engine_install_id or revision)
        self._generations[process.pid] = generation
        self._starting[spec.model_id] = generation
        generation._log_tasks = [
            asyncio.create_task(self._pump(stream, generation, label))
            for stream, label in ((process.stdout, "stdout"), (process.stderr, "stderr"))
            if stream is not None
        ]
        generation._watch_task = asyncio.create_task(self._watch_exit(generation))
        self._emit("starting", generation)
        try:
            # A launch without its durable receipt cannot be reconciled after
            # a crash. Treat receipt persistence as part of starting and kill
            # the process if it fails instead of serving an unowned runtime.
            if self._observer:
                self._observer(spec, revision, process.pid)
            await self._wait_ready(generation)
            if generation.process.poll() is not None:
                raise RegistryError(
                    f"engine exited before readiness (code {generation.process.returncode})"
                )
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                generation.failure_reason = str(exc)[:512] or type(exc).__name__
                self._remember_failure(generation)
            else:
                generation.draining = True
            # Covers asyncio.CancelledError (a BaseException): a request that
            # disconnects mid-cold-start must still tree-kill the spawn, or
            # the engine is orphaned and the next request launches a second
            # generation for the same model.
            self._starting.pop(spec.model_id, None)
            cleanup = asyncio.create_task(self._terminate(generation))
            try:
                await asyncio.shield(cleanup)
            except BaseException:
                pass  # cleanup keeps running detached; the error re-raises
            raise
        generation.ready = True
        generation.last_used = time.monotonic()
        generation.ready_monotonic = generation.last_used
        generation.ready_wall = time.time()
        # The dedicated startup data point: process spawn -> verified /health.
        generation.engine_start_to_ready_ms = round(
            max(0.0, (generation.ready_monotonic - spawn_started) * 1000.0), 1
        )
        # Throughput windows begin when the engine is actually ready, so
        # startup does not dilute lifetime or rolling token rates.
        generation.stats_since = generation.ready_wall
        self._record_engine_start_to_ready(spec.model_id, generation.engine_start_to_ready_ms)
        self._starting.pop(spec.model_id, None)
        self._emit("ready", generation)
        self._observe_admission(generation)
        return generation

    async def _wait_ready(self, generation: Generation) -> None:
        # Only a success status on the engine's /health proves model weights
        # finished loading. A 401/404/503 there means still initializing and
        # must keep us waiting — never route early. "/" is not a readiness
        # signal for any engine (WebUIs and redirects can answer long before
        # the model loads), so it is only used as a fallback for engine ids
        # explicitly known to lack /health entirely.
        allow_root_fallback = generation.engine_id in ENGINES_WITHOUT_HEALTH_ROUTE
        deadline = time.monotonic() + self.readiness_timeout
        consecutive_missing = 0
        async with httpx.AsyncClient(timeout=1.0) as client:
            while time.monotonic() < deadline:
                code = generation.process.poll()
                if code is not None:
                    tail = "\n".join(generation.logs.values()[-20:])
                    raise RegistryError(f"engine exited with status {code}\n{tail}")
                try:
                    response = await client.get(generation.upstream + "/health")
                except httpx.HTTPError:
                    consecutive_missing = 0
                    await asyncio.sleep(0.1)
                    continue
                if 200 <= response.status_code < 300:
                    return
                if allow_root_fallback and response.status_code == 404:
                    consecutive_missing += 1
                    if consecutive_missing % 50 == 1:
                        try:
                            root = await client.get(generation.upstream + "/")
                        except httpx.HTTPError:
                            root = None
                        # Strictly 2xx: a 3xx redirect answers before the
                        # model has finished loading just as often as after.
                        if root is not None and root.status_code < 300:
                            return
                else:
                    consecutive_missing = 0
                await asyncio.sleep(0.1)
        raise RegistryError(f"engine readiness timed out after {self.readiness_timeout:g}s")

    async def _pump(self, stream: Any, generation: Generation, label: str) -> None:
        """Drain bounded pipe chunks without occupying an executor worker.

        Both ``\\n`` and ``\\r`` terminate a write. A bare carriage return is a
        terminal redraw (progress bars, load percentages), so it replaces the
        previous line in place instead of appending a new one.
        """
        reader = asyncio.StreamReader(limit=65536)
        protocol = asyncio.StreamReaderProtocol(reader)
        transport = None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending = ""
        inline = False

        def deliver(text: str, *, partial: bool, commit: bool = True) -> None:
            if len(text) > 8192:
                generation.log_truncated_bytes += len(text) - 8192
                text = text[:8192]
            self._log_line(generation, label, text, partial=partial, commit=commit)

        try:
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: protocol, stream
            )
            while True:
                chunk = await reader.read(16384)
                text = decoder.decode(chunk, final=not chunk)
                pending += text
                while pending:
                    newline = pending.find("\n")
                    carriage = pending.find("\r")
                    if newline == -1 and carriage == -1:
                        break
                    if carriage != -1 and (newline == -1 or carriage < newline):
                        line = pending[:carriage]
                        if carriage + 1 < len(pending) and pending[carriage + 1] == "\n":
                            pending = pending[carriage + 2 :]
                            deliver(line, partial=inline, commit=True)
                            inline = False
                        else:
                            pending = pending[carriage + 1 :]
                            if line:
                                deliver(line, partial=True, commit=False)
                            inline = True
                    else:
                        line = pending[:newline]
                        pending = pending[newline + 1 :]
                        deliver(line, partial=inline, commit=True)
                        inline = False
                if len(pending) > 8192:
                    generation.log_truncated_bytes += len(pending) - 8192
                    pending = pending[-8192:]
                if not chunk:
                    if pending:
                        deliver(pending, partial=inline, commit=True)
                    return
        finally:
            if transport:
                transport.close()

    def _log_line(
        self,
        generation: Generation,
        label: str,
        line: str,
        *,
        partial: bool = False,
        commit: bool = True,
    ):
        clean = line.rstrip()
        if partial and not clean:
            if commit:
                generation._partial_log.pop(label, None)
            return
        prefixed = f"{label}: {clean}"
        if partial:
            sequence = generation._partial_log.get(label)
            if sequence is not None and generation.logs.last_sequence == sequence:
                generation.logs.replace_last(prefixed)
            else:
                item = generation.logs.append(prefixed)
                generation._partial_log[label] = item.sequence
            if commit:
                generation._partial_log.pop(label, None)
        else:
            generation.logs.append(prefixed)
            generation._partial_log.pop(label, None)
        progress = _loading_progress(clean)
        if progress is not None and progress != generation.loading_progress:
            generation.loading_progress = progress
            self._emit("loading_progress", generation)

    def _remember_failure(self, generation: Generation):
        generation.ready = False
        self._failed[generation.model_id] = generation
        if len(self._failed) > 100:
            self._failed.pop(next(iter(self._failed)))

    async def _watch_exit(self, generation: Generation):
        while generation.process.poll() is None:
            await asyncio.sleep(0.05)
        generation.exit_code = generation.process.returncode
        if not generation.draining and not self._closed:
            generation.failure_reason = f"Engine exited unexpectedly (code {generation.exit_code})"
            self._remember_failure(generation)
            if self._active.get(generation.model_id) is generation:
                self._active.pop(generation.model_id, None)
            self._emit("exited", generation)
            await self._terminate(generation)

    async def _drain_and_stop(self, generation: Generation) -> None:
        if generation.inflight:
            generation._drained.clear()
            try:
                await asyncio.wait_for(generation._drained.wait(), self.drain_timeout)
            except asyncio.TimeoutError:
                self._emit("drain_timeout", generation)
        await self._terminate(generation)

    async def _terminate(self, generation: Generation) -> None:
        async with generation._terminate_lock:
            if generation._terminated:
                return
            process = generation.process
            # Like llama-swap's Unix runtime, signal the process group and cap
            # shutdown even when descendants retain stdout/stderr pipes.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 5
            while process.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            try:
                # Also clean descendants after a wrapper/root exited first.
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            while process.poll() is None:
                await asyncio.sleep(0.01)
            generation.exit_code = process.returncode
            generation._terminated = True
            generation.ready = False
            if generation._log_tasks:
                # Preserve final crash diagnostics, but never wait indefinitely
                # on a descendant retaining an inherited pipe (v265 WaitDelay).
                await asyncio.wait(generation._log_tasks, timeout=0.1)
            for task in generation._log_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*generation._log_tasks, return_exceptions=True)
            watch = generation._watch_task
            if watch and watch is not asyncio.current_task() and not watch.done():
                watch.cancel()
                await asyncio.gather(watch, return_exceptions=True)
            self._generations.pop(process.pid, None)
            if self._starting.get(generation.model_id) is generation:
                self._starting.pop(generation.model_id, None)
            if self._active.get(generation.model_id) is generation:
                self._active.pop(generation.model_id, None)
            self._release_admission(generation.admission_token)
            generation.admission_token = None
            self._emit("failed" if generation.failure_reason else "stopped", generation)

    def _emit(self, kind: str, generation: Generation) -> None:
        self.activities.append(
            {"type": kind, **self.describe(generation), "timestamp": time.time()}
        )

    def _record_admission_activity(self, kind: str, payload: Mapping[str, Any]) -> None:
        """Append a VRAM admission activity to the same ring as lifecycle events."""
        self.activities.append({"type": kind, **dict(payload), "timestamp": time.time()})

    async def _admit_launch(self, spec: LaunchSpec) -> Optional[Any]:
        """Run the optional admission check before any process is spawned."""
        if self._admission is None:
            return None
        admit = getattr(self._admission, "admit", None)
        if admit is None:
            return None
        from backend.proxy.studio.vram import VramAdmissionError

        try:
            return await admit(spec)
        except VramAdmissionError:
            raise
        except Exception:  # noqa: BLE001 - admission must never block every start
            logger.exception("VRAM admission check failed; admitting the launch")
            return None

    def _release_admission(self, token: Optional[Any]) -> None:
        if self._admission is None or token is None:
            return
        release = getattr(self._admission, "release", None)
        if release is None:
            return
        try:
            release(token)
        except Exception:  # noqa: BLE001 - teardown must not fail on observation state
            logger.debug("Could not release VRAM admission reservation", exc_info=True)

    def _observe_admission(self, generation: Generation) -> None:
        """Sample the ready-time VRAM delta without delaying readiness."""
        observer = getattr(self._admission, "observe_ready", None)
        if observer is None or generation.admission_token is None:
            return

        async def run() -> None:
            try:
                await observer(generation, generation.admission_token)
            except Exception:  # noqa: BLE001 - observation is additive, never fatal
                logger.debug("VRAM ready observation failed", exc_info=True)

        self._spawn_background(run())

    def _ensure_reaper(self) -> None:
        if self.idle_ttl and (self._reaper is None or self._reaper.done()):
            self._reaper = asyncio.create_task(self._reap_idle())

    def _spawn_background(self, coroutine: Awaitable[None]) -> None:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _reap_idle(self) -> None:
        while not self._closed:
            await asyncio.sleep(min(max(self.idle_ttl or 1.0, 0.1), 5.0))
            now = time.monotonic()
            expired = [
                model_id
                for model_id, generation in self._active.items()
                if not generation.inflight
                and now - generation.last_used >= (self.idle_ttl or float("inf"))
            ]
            for model_id in expired:
                await self.stop(model_id)


def _free_loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_arg(item: object, port: int, artifact_dir: Optional[str]) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping) and item.get("runtime") == "port":
        return str(port)
    if isinstance(item, Mapping) and item.get("artifact") and artifact_dir:
        name = str(item["artifact"])
        candidate = os.path.realpath(os.path.join(artifact_dir, name))
        root = os.path.realpath(artifact_dir)
        if candidate != root and not candidate.startswith(root + os.sep):
            raise RegistryError("artifact path escapes generation")
        return candidate
    raise RegistryError(f"unsupported launch argument: {item!r}")


_PERCENT_PROGRESS = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%")
_FRACTION_PROGRESS = re.compile(r"(?:load|loading)[^\d]{0,20}(\d+)\s*/\s*(\d+)", re.I)


def _loading_progress(line: str) -> Optional[float]:
    """Parse common engine progress lines without coupling to one logger."""
    match = _PERCENT_PROGRESS.search(line)
    if match:
        return min(100.0, float(match.group(1)))
    match = _FRACTION_PROGRESS.search(line)
    if match and int(match.group(2)) > 0:
        return min(100.0, 100.0 * int(match.group(1)) / int(match.group(2)))
    return None
