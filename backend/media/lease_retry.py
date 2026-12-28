"""State-based ``Retry-After`` estimates for inference starts blocked by a media lease.

A one-shot media job holds the GPUs while it evicts, loads, runs and verifies.
An inference request that arrives at that moment is refused with a GPU-lease
busy error.  A fixed retry delay is a poor fit for that window: a short image
job and a long video job, or a video with more work queued behind it, have very
different expected release times.

This module turns the persisted job queue and completed-job history into a
small, bounded hint.  It is intentionally read-only: the GPU lease coordinator
keeps ownership of admission and the provider must never block or fail the 503
response.  The hint is always an estimate; callers re-evaluate it on every
retry, and clients that can wait on job state should prefer that to sleeping.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from statistics import median
from typing import Any, Callable, Mapping, Optional

DEFAULT_RETRY_AFTER_SECONDS = 30
MIN_RETRY_AFTER_SECONDS = 2
MAX_RETRY_AFTER_SECONDS = 120
TRANSITION_RETRY_AFTER_SECONDS = 5

_HISTORY_LIMIT = 200
_QUEUE_LIMIT = 100
_ACTIVE_JOB_STATUSES = frozenset({"running", "postprocessing"})
_TRANSITION_LEASE_STATES = frozenset({"acquired", "evicting", "draining", "released"})
# Parameters that scale the expensive work.  Video is duration x pixels x steps;
# image has no duration and stays a single unit so only like-for-like history
# matters.  Load time is a fixed per-job cost and is deliberately not scaled.
_WORK_PARAMS = ("duration", "megapixels", "steps")


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_instant(value: Any) -> Optional[float]:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _params(job: Mapping[str, Any]) -> Mapping[str, Any]:
    value = job.get("params")
    return value if isinstance(value, Mapping) else {}


def _progress(job: Mapping[str, Any]) -> Mapping[str, Any]:
    value = job.get("progress")
    return value if isinstance(value, Mapping) else {}


def _job_duration_s(job: Mapping[str, Any]) -> Optional[float]:
    """Wall time from worker claim to terminal stamp, or the recorded elapsed value."""
    started = _parse_instant(job.get("started_at"))
    finished = _parse_instant(job.get("finished_at"))
    if started is not None and finished is not None and finished > started:
        return finished - started
    elapsed = _number(_progress(job).get("elapsed_s"))
    return elapsed if elapsed is not None and elapsed > 0 else None


def _job_elapsed_s(job: Mapping[str, Any], now: float) -> float:
    """Most trustworthy elapsed clock for an in-flight job.

    Real engines use different progress parsers (some never emit per-step
    lines), so wall time since ``started_at`` is used when it is larger than
    the recorded progress clock.
    """
    elapsed = _number(_progress(job).get("elapsed_s")) or 0.0
    started = _parse_instant(job.get("started_at"))
    if started is not None:
        elapsed = max(elapsed, max(0.0, now - started))
    return elapsed


def _work_units(job: Mapping[str, Any]) -> float:
    params = _params(job)
    duration = _number(params.get("duration"))
    if duration is None:
        return 1.0
    megapixels = _number(params.get("megapixels")) or 1.0
    steps = _number(params.get("steps")) or 1.0
    return max(1.0, duration) * max(0.05, megapixels) * max(1.0, steps)


def _work_signature(job: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
    params = _params(job)
    return tuple(
        (key, value) for key in _WORK_PARAMS if (value := _number(params.get(key))) is not None
    )


def _percentile_90(samples: list[float]) -> float:
    ordered = sorted(samples)
    index = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return ordered[index]


def _clamp_retry_after(seconds: float) -> int:
    return int(
        max(
            MIN_RETRY_AFTER_SECONDS,
            min(MAX_RETRY_AFTER_SECONDS, math.ceil(max(0.0, seconds))),
        )
    )


class MediaLeaseRetryEstimator:
    """Read job state/history and answer how long an overlapping lease may last.

    The estimate is intentionally conservative (p90 duration plus any matching
    queued jobs) and always bounded so a wild value cannot turn a refusal into
    a long client park.  Every retry re-reads state, so a bad first estimate is
    corrected by the next 503.
    """

    def __init__(
        self,
        store: Any,
        manifests: Any,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.manifests = manifests
        self._clock = clock

    # -- public API ---------------------------------------------------------

    def hint_for_lease(self, lease: Any) -> dict[str, Any]:
        """Return a JSON-safe retry hint for one active lease, never raising."""
        state = str(getattr(lease, "state", "") or "")
        hint: dict[str, Any] = {"lease_state": state} if state else {}
        try:
            job = self._job_for_lease(lease)
            if job is None:
                return hint
            return self._hint_for_job(job, lease, hint)
        except Exception:  # noqa: BLE001 - a hint must never replace the 503
            return hint

    # -- lease/job lookup ---------------------------------------------------

    def _job_for_lease(self, lease: Any) -> Optional[Mapping[str, Any]]:
        owner = str(getattr(lease, "owner", "") or "")
        if not owner.startswith("media:"):
            return None
        job_id = owner[len("media:") :]
        if not job_id:
            return None
        getter = getattr(self.store, "get_job", None)
        if not callable(getter):
            return None
        job = getter(job_id)
        return job if isinstance(job, Mapping) else None

    def _hint_for_job(
        self,
        job: Mapping[str, Any],
        lease: Any,
        base: Mapping[str, Any],
    ) -> dict[str, Any]:
        hint = dict(base)
        job_id = str(job.get("id") or "")
        status = str(job.get("status") or "")
        if job_id:
            hint["job_id"] = job_id
        if status:
            hint["job_status"] = status
        now = float(self._clock())
        elapsed = _job_elapsed_s(job, now)
        hint["elapsed_s"] = round(elapsed, 1)
        lease_state = str(getattr(lease, "state", "") or "")
        history = self._completed_history()
        queued = self._queued_jobs(lease)
        queue_depth = len(queued)
        if queue_depth:
            hint["queue_depth"] = queue_depth

        # Eviction/drain and finishing phases are short; don't ask a client to
        # sit through the whole render when the state is about to become useful.
        transitioning = (
            status not in _ACTIVE_JOB_STATUSES
            or lease_state in _TRANSITION_LEASE_STATES
            or status == "postprocessing"
        )
        if transitioning:
            queue_eta = self._queue_eta(queued, history)
            if queue_depth:
                hint["queue_eta_s"] = round(queue_eta, 1)
            hint["retry_after"] = TRANSITION_RETRY_AFTER_SECONDS
            hint["eta_s"] = TRANSITION_RETRY_AFTER_SECONDS
            return hint

        expected = self._expected_duration(job, history)
        if expected is None:
            remaining = float(DEFAULT_RETRY_AFTER_SECONDS)
        elif elapsed >= expected:
            # The first estimate was too optimistic.  Don't hot-loop on the
            # overrun; give the worker a normal retry interval.
            remaining = float(DEFAULT_RETRY_AFTER_SECONDS)
        else:
            remaining = max(float(TRANSITION_RETRY_AFTER_SECONDS), expected - elapsed)
        queue_eta = self._queue_eta(queued, history)
        total = remaining + queue_eta
        hint["eta_s"] = round(total, 1)
        if queue_depth:
            hint["queue_eta_s"] = round(queue_eta, 1)
        hint["retry_after"] = _clamp_retry_after(total)
        return hint

    # -- queue/history ------------------------------------------------------

    def _completed_history(self) -> list[tuple[Mapping[str, Any], float]]:
        lister = getattr(self.store, "list_jobs", None)
        if not callable(lister):
            return []
        try:
            rows, _total = lister(status="completed", limit=_HISTORY_LIMIT)
        except Exception:  # noqa: BLE001 - no history means the default hint
            return []
        history: list[tuple[Mapping[str, Any], float]] = []
        for row in rows or ():
            if not isinstance(row, Mapping):
                continue
            duration = _job_duration_s(row)
            if duration is not None and duration > 0:
                history.append((row, duration))
        return history

    def _queued_jobs(self, lease: Any) -> list[Mapping[str, Any]]:
        lister = getattr(self.store, "list_jobs", None)
        if not callable(lister):
            return []
        try:
            rows, _total = lister(status="queued", limit=_QUEUE_LIMIT)
        except Exception:  # noqa: BLE001 - the active ETA still works
            return []
        target = self._lease_devices(lease)
        ordered = sorted(
            (row for row in rows or () if isinstance(row, Mapping)),
            key=lambda row: (str(row.get("created_at") or ""), str(row.get("id") or "")),
        )
        return [row for row in ordered if self._profile_overlaps(row, target)]

    def _lease_devices(self, lease: Any) -> Optional[set[int]]:
        """Numeric devices for the lease; ``None`` means overlap cannot be narrowed."""
        raw = getattr(lease, "devices", None) or getattr(lease, "selection", None) or ()
        tokens = [str(item).strip().lower() for item in raw]
        if not tokens or "all" in tokens:
            return None
        numbers: set[int] = set()
        for token in tokens:
            if not token.isdigit():
                return None  # UUIDs / unknown aliases: stay conservative
            numbers.add(int(token))
        return numbers

    def _profile_devices(self, job: Mapping[str, Any]) -> Optional[list[str]]:
        preset_id = str(job.get("preset_id") or "")
        gpu_profile = str(job.get("gpu_profile") or "")
        if not preset_id or not gpu_profile:
            return None
        try:
            selection = self.manifests.preset(preset_id)
            spec = selection.engine.gpu_profile(gpu_profile)
            devices = spec.get("devices") if isinstance(spec, Mapping) else None
        except Exception:  # noqa: BLE001 - deleted preset/profile: conservative fallback
            return None
        if not isinstance(devices, (list, tuple)):
            return None
        return [str(item).strip().lower() for item in devices]

    def _profile_overlaps(self, job: Mapping[str, Any], target: Optional[set[int]]) -> bool:
        if target is None:
            return True
        devices = self._profile_devices(job)
        if not devices or "all" in devices:
            return True
        numbers: set[int] = set()
        for token in devices:
            if not token.isdigit():
                return True  # conservative for UUID/unknown profile selection
            numbers.add(int(token))
        return bool(numbers & target)

    def _queue_eta(
        self, queued: list[Mapping[str, Any]], history: list[tuple[Mapping[str, Any], float]]
    ) -> float:
        total = 0.0
        for row in queued:
            expected = self._expected_duration(row, history)
            total += expected if expected is not None else float(DEFAULT_RETRY_AFTER_SECONDS)
        return total

    def _expected_duration(
        self, job: Mapping[str, Any], history: list[tuple[Mapping[str, Any], float]]
    ) -> Optional[float]:
        """p90 of comparable completed jobs, scaled by the target's video work.

        Exact matches for all available work parameters are preferred.  With no
        exact row, the same preset/profile history is scaled by work units
        (duration x megapixels x steps for video); this keeps a 5 s default
        preset from inheriting a 3 s sample's estimate while capping runaway
        extrapolation.  No history yields ``None`` (the caller's 30 s fallback).
        """
        preset_id = str(job.get("preset_id") or "")
        gpu_profile = str(job.get("gpu_profile") or "")
        rows = [
            (row, duration)
            for row, duration in history
            if str(row.get("preset_id") or "") == preset_id
            and str(row.get("gpu_profile") or "") == gpu_profile
        ]
        if not rows:
            return None
        signature = _work_signature(job)
        if signature:
            exact = [(row, duration) for row, duration in rows if _work_signature(row) == signature]
            if exact:
                rows = exact
        samples = [duration for _row, duration in rows]
        base = _percentile_90(samples)
        if signature:
            target_work = _work_units(job)
            historical_work = median([_work_units(row) for row, _duration in rows])
            if target_work > 0 and historical_work > 0:
                ratio = max(0.25, min(4.0, target_work / historical_work))
                base *= ratio
        return max(1.0, base)


__all__ = [
    "DEFAULT_RETRY_AFTER_SECONDS",
    "MAX_RETRY_AFTER_SECONDS",
    "MIN_RETRY_AFTER_SECONDS",
    "TRANSITION_RETRY_AFTER_SECONDS",
    "MediaLeaseRetryEstimator",
]
