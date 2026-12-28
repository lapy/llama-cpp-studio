"""Process-wide GPU leasing for resident servers and one-shot media jobs.

Resident inference generations and one-shot media jobs share the same physical
GPUs, so they share one coordinator. A job acquires an exclusive lease for its
target CUDA selection, evicts overlapping resident generations, and waits for
every target device to report enough free memory before it spawns its engine.
While a lease is active, :class:`ProcessRegistry` refuses overlapping resident
starts with :class:`GpuLeaseBusyError` (HTTP 503 + a ``Retry-After`` hint).
The hint defaults to 30 seconds and may be refined by a registered provider
from the lease owner's job state and queue; clients should always treat it as
an estimate and re-read it on retry.

Lease state is protected by a short synchronous lock. The lock is never held
across awaits, GPU probes, eviction, or the drain poll; the default probe
delegates to :func:`backend.gpu_detector.probe_gpu_memory`, which already runs
on the shared blocking pool.
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from backend.logging_config import get_logger
from backend.proxy.studio.registry import RegistryError

logger = get_logger(__name__)

DRAIN_POLL_INTERVAL_SECONDS = 0.25
DRAIN_TIMEOUT_SECONDS = 10.0
PROBE_TIMEOUT_SECONDS = 10.0
GPU_LEASE_RETRY_AFTER_SECONDS = 30
MIN_GPU_LEASE_RETRY_AFTER_SECONDS = 2
MAX_GPU_LEASE_RETRY_AFTER_SECONDS = 120
GPU_LEASE_BUSY = "GPU_LEASE_BUSY"
GPU_LEASE_DRAIN_FAILED = "GPU_LEASE_DRAIN_FAILED"

#: Extra, JSON-safe context a retry-hint provider may attach to a busy 503.
_BUSY_HINT_FIELDS = (
    "job_id",
    "job_status",
    "lease_state",
    "elapsed_s",
    "eta_s",
    "engine_start_to_ready_ms",
    "queue_depth",
    "queue_eta_s",
)

Probe = Callable[[], Awaitable[Mapping[str, Any]]]
Inventory = Callable[[], Iterable[Mapping[str, Any]]]


def _finite_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize_gpu_selection(devices: Any) -> Tuple[str, ...]:
    """Normalize a CUDA selection to ordered tokens.

    Accepts an int, a string (``"0,1"``, ``"all"``, a GPU UUID), or an iterable
    of ints/strings. ``None``, empty values and ``"-1"`` mean "no GPU" and
    return ``()``. ``"all"`` absorbs a narrower selection because a launch
    cannot express both inheritance and a pinned list.
    """
    if devices is None:
        return ()
    if isinstance(devices, (str, int)):
        raw: List[Any] = [devices]
    else:
        try:
            raw = list(devices)
        except TypeError:
            raw = [devices]
    tokens: List[str] = []
    for item in raw:
        if item is None:
            continue
        pieces = (
            [part.strip() for part in item.split(",")]
            if isinstance(item, str)
            else [str(item).strip()]
        )
        for piece in pieces:
            if not piece or piece == "-1":
                continue
            token = "all" if piece.lower() == "all" else piece
            if token not in tokens:
                tokens.append(token)
    if "all" in tokens:
        return ("all",)
    return tuple(tokens)


@dataclass(frozen=True)
class GpuDeviceSet:
    """Resolved CUDA identity: numeric indices plus UUID evidence."""

    indices: frozenset[int] = frozenset()
    uuids: frozenset[str] = frozenset()
    unresolved: frozenset[str] = frozenset()
    all_devices: bool = False

    @property
    def empty(self) -> bool:
        return not (self.all_devices or self.indices or self.uuids or self.unresolved)


def _row_index(row: Mapping[str, Any]) -> Optional[int]:
    value = row.get("index")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _row_uuid(row: Mapping[str, Any]) -> str:
    return str(row.get("uuid") or "").strip().lower()


def resolve_gpu_selection(devices: Any, rows: Iterable[Mapping[str, Any]]) -> GpuDeviceSet:
    """Map a CUDA selection onto numeric indices using GPU inventory rows.

    Numeric ids match directly. UUID tokens are mapped through the supplied
    ``index``/``uuid`` rows and remain in :attr:`GpuDeviceSet.unresolved` when
    no row maps them yet, so overlap checks can stay conservative.
    """
    tokens = normalize_gpu_selection(devices)
    if not tokens:
        return GpuDeviceSet()
    all_indices: Set[int] = set()
    all_uuids: Set[str] = set()
    uuid_index: Dict[str, int] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        index = _row_index(row)
        if index is None or index < 0:
            continue
        all_indices.add(index)
        uuid_value = _row_uuid(row)
        if uuid_value:
            all_uuids.add(uuid_value)
            uuid_index.setdefault(uuid_value, index)
    if tokens == ("all",):
        return GpuDeviceSet(frozenset(all_indices), frozenset(all_uuids), frozenset(), True)
    indices: Set[int] = set()
    uuids: Set[str] = set()
    unresolved: Set[str] = set()
    for token in tokens:
        if token.lstrip("-").isdigit():
            index = int(token)
            if index >= 0:
                indices.add(index)
            continue
        lowered = token.lower()
        uuids.add(lowered)
        index = uuid_index.get(lowered)
        if index is None:
            unresolved.add(lowered)
        else:
            indices.add(index)
    return GpuDeviceSet(frozenset(indices), frozenset(uuids), frozenset(unresolved))


def gpu_device_sets_overlap(left: GpuDeviceSet, right: GpuDeviceSet) -> bool:
    """Whether two resolved CUDA selections can refer to the same GPU.

    An inherited ``"all"`` selection overlaps every non-empty GPU selection.
    Unmapped UUIDs are deliberately conservative: without inventory evidence
    they are treated as overlapping rather than risk sharing a device.
    """
    if left.empty or right.empty:
        return False
    if left.all_devices or right.all_devices:
        return True
    if left.indices & right.indices:
        return True
    if left.uuids & right.uuids:
        return True
    return bool(left.unresolved or right.unresolved)


@dataclass
class GpuLease:
    """An exclusive claim on one GPU selection, held until released."""

    id: str
    owner: str
    selection: Tuple[str, ...]
    devices: Tuple[int, ...] = ()
    created_at: float = field(default_factory=time.time)
    state: str = "acquired"
    prepared_at: Optional[float] = None

    @property
    def lease_id(self) -> str:
        return self.id

    @property
    def prepared(self) -> bool:
        return self.state == "ready"

    def document(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "owner": self.owner,
            "devices": list(self.devices),
            "selection": list(self.selection),
            "state": self.state,
            "created_at": self.created_at,
            "prepared_at": self.prepared_at,
        }


class GpuLeaseBusyError(RegistryError):
    """A resident model start refused because an overlapping GPU lease is held."""

    code = GPU_LEASE_BUSY
    http_status = 503
    retry_after = GPU_LEASE_RETRY_AFTER_SECONDS

    def __init__(
        self,
        message: str,
        *,
        lease_id: str = "",
        owner: str = "",
        model_id: str = "",
        devices: Iterable[int] = (),
        selection: Iterable[str] = (),
        retry_after: Optional[int] = None,
        retry_hint: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.lease_id = lease_id
        self.owner = owner
        self.model_id = model_id
        self.devices = tuple(devices)
        self.selection = tuple(selection)
        hint = dict(retry_hint or {})
        resolved = retry_after
        if resolved is None and isinstance(hint.get("retry_after"), (int, float, str)):
            try:
                resolved = int(hint["retry_after"])
            except (TypeError, ValueError):
                resolved = None
        if resolved is None or resolved <= 0:
            resolved = self.retry_after
        self.retry_after = int(resolved)
        self.retry_hint = {
            key: hint[key] for key in _BUSY_HINT_FIELDS if key in hint and hint[key] is not None
        }
        super().__init__(message)

    @classmethod
    def for_conflict(
        cls,
        model_id: str,
        lease: GpuLease,
        selection: Any = None,
        *,
        retry_hint: Optional[Mapping[str, Any]] = None,
    ) -> "GpuLeaseBusyError":
        """Build the refusal for a resident model overlapping ``lease``."""
        owner_text = repr(lease.owner) if lease.owner else "an active media job"
        device_text = ", ".join(str(item) for item in lease.devices) or ", ".join(lease.selection)
        message = (
            f"GPU lease held by {owner_text} on devices [{device_text}]; "
            f"refusing to start resident model {model_id!r}."
        )
        requested = normalize_gpu_selection(selection) if selection is not None else lease.selection
        return cls(
            message,
            lease_id=lease.id,
            owner=lease.owner,
            model_id=model_id,
            devices=lease.devices,
            selection=requested,
            retry_hint=retry_hint,
        )

    def payload(self) -> Dict[str, Any]:
        detail = {
            "message": str(self),
            "model": self.model_id,
            "lease_id": self.lease_id,
            "owner": self.owner,
            "devices": list(self.devices),
            "selection": list(self.selection),
            "retry_after": self.retry_after,
        }
        detail.update(self.retry_hint)
        detail["retry_after"] = self.retry_after
        return {
            "error": str(self),
            "code": self.code,
            "detail": detail,
        }


class GpuLeaseDrainError(RuntimeError):
    """A GPU lease could not be prepared for a safe job launch.

    ``reason`` is one of ``drain_timeout``, ``probe_failed``,
    ``device_missing``, ``eviction_failed``, ``lease_released`` or
    ``lease_inactive``. Admission never launches after this error.
    """

    code = GPU_LEASE_DRAIN_FAILED

    def __init__(
        self, message: str, *, reason: str, detail: Optional[Mapping[str, Any]] = None
    ) -> None:
        self.reason = reason
        self.detail: Dict[str, Any] = dict(detail or {})
        self.detail.setdefault("reason", reason)
        super().__init__(message)

    def payload(self) -> Dict[str, Any]:
        return {"error": str(self), "code": self.code, "detail": dict(self.detail)}


class _ReleaseResult:
    """Awaitable boolean for ``release`` so sync and ``await`` callers work alike."""

    __slots__ = ("released",)

    def __init__(self, released: bool) -> None:
        self.released = released

    def __bool__(self) -> bool:
        return self.released

    def __await__(self):
        if False:  # pragma: no cover - makes this a generator without suspending
            yield None
        return self.released


async def _default_probe() -> Mapping[str, Any]:
    from backend.gpu_detector import probe_gpu_memory

    return await probe_gpu_memory()


def _default_inventory() -> List[Mapping[str, Any]]:
    try:
        from backend.services.model_metadata import get_startup_gpu_list

        inventory = get_startup_gpu_list() or {}
        rows = inventory.get("gpus") if isinstance(inventory, Mapping) else None
        return [dict(row) for row in rows or [] if isinstance(row, Mapping)]
    except Exception:  # noqa: BLE001 - inventory is an accelerator, never a dependency
        logger.debug("GPU inventory unavailable for lease overlap", exc_info=True)
        return []


class GpuLeaseManager:
    """Exclusive GPU leases, resident eviction, and VRAM-drain admission."""

    def __init__(
        self,
        *,
        probe: Optional[Probe] = None,
        inventory: Optional[Inventory] = None,
        poll_interval: float = DRAIN_POLL_INTERVAL_SECONDS,
        drain_timeout: float = DRAIN_TIMEOUT_SECONDS,
        probe_timeout: float = PROBE_TIMEOUT_SECONDS,
        clock: Optional[Callable[[], float]] = None,
        sleep: Optional[Callable[[float], Awaitable[None]]] = None,
    ) -> None:
        self._probe_impl = probe or _default_probe
        self._inventory = inventory or _default_inventory
        self.poll_interval = max(0.0, float(poll_interval))
        self.drain_timeout = max(0.0, float(drain_timeout))
        self.probe_timeout = max(0.0, float(probe_timeout))
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep
        self._lock = threading.RLock()
        self._leases: Dict[str, GpuLease] = {}
        self._waiters: Dict[str, Dict[str, Any]] = {}
        self._changed: Optional[asyncio.Event] = None
        self._registries: "weakref.WeakSet[Any]" = weakref.WeakSet()
        self._probe_cache: List[Dict[str, Any]] = []
        self._busy_hint_provider: Optional[Callable[[GpuLease], Mapping[str, Any]]] = None

    # -- registry registration -------------------------------------------

    def register_registry(self, registry: Any) -> None:
        """Weakly register a resident :class:`ProcessRegistry` for eviction."""
        with self._lock:
            self._registries.add(registry)

    def unregister_registry(self, registry: Any) -> None:
        with self._lock:
            self._registries.discard(registry)

    def registered_registries(self) -> List[Any]:
        with self._lock:
            return list(self._registries)

    @property
    def registry_count(self) -> int:
        with self._lock:
            return len(self._registries)

    # -- busy retry hints -------------------------------------------------

    def set_busy_hint_provider(
        self, provider: Optional[Callable[[GpuLease], Mapping[str, Any]]]
    ) -> None:
        """Install the state/history estimator used for ``Retry-After`` hints.

        The provider is advisory: exceptions, invalid values, and non-mapping
        results are ignored and the generic 30 s fallback still applies.
        """
        with self._lock:
            self._busy_hint_provider = provider if callable(provider) else None

    def clear_busy_hint_provider(
        self, provider: Optional[Callable[[GpuLease], Mapping[str, Any]]] = None
    ) -> None:
        """Remove the provider, or only remove it when it is still ``provider``."""
        with self._lock:
            if provider is None or self._busy_hint_provider == provider:
                self._busy_hint_provider = None

    def busy_hint_for_lease(self, lease: GpuLease) -> Dict[str, Any]:
        """Return the sanitized retry hint for a busy lease (empty = use default)."""
        with self._lock:
            provider = self._busy_hint_provider
        if provider is None:
            return {}
        try:
            raw = provider(lease)
        except Exception:  # noqa: BLE001 - hint enrichment must never replace the 503
            logger.warning("GPU lease retry-hint provider failed; using fallback", exc_info=True)
            return {}
        if not isinstance(raw, Mapping):
            return {}
        hint: Dict[str, Any] = {}
        for key in _BUSY_HINT_FIELDS:
            value = raw.get(key)
            if value is None:
                continue
            if key in {"elapsed_s", "eta_s", "queue_eta_s", "engine_start_to_ready_ms"}:
                number = _finite_number(value)
                if number is not None and number >= 0:
                    hint[key] = round(number, 1)
            elif key == "queue_depth":
                try:
                    depth = int(value)
                except (TypeError, ValueError):
                    continue
                if depth >= 0:
                    hint[key] = depth
            elif key in {"job_id", "job_status", "lease_state"}:
                text = str(value).strip()
                if text:
                    hint[key] = text[:64]
        seconds = _finite_number(raw.get("retry_after"))
        if seconds is not None and seconds > 0:
            hint["retry_after"] = int(
                max(
                    MIN_GPU_LEASE_RETRY_AFTER_SECONDS,
                    min(MAX_GPU_LEASE_RETRY_AFTER_SECONDS, math.ceil(seconds)),
                )
            )
        lease_state = str(getattr(lease, "state", "") or "").strip()
        if lease_state:
            hint.setdefault("lease_state", lease_state[:64])
        return hint

    # -- inventory and overlap -------------------------------------------

    def _inventory_rows(self) -> List[Dict[str, Any]]:
        try:
            raw = self._inventory()
            if isinstance(raw, Mapping):
                raw = raw.get("gpus") or []
            return [dict(row) for row in raw or [] if isinstance(row, Mapping)]
        except Exception:  # noqa: BLE001 - inventory is an accelerator
            logger.debug("GPU inventory unavailable for lease overlap", exc_info=True)
            return []

    def _known_rows(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = [dict(row) for row in self._probe_cache]
        # The freshest probe mapping wins; startup inventory fills any gaps.
        rows.extend(self._inventory_rows())
        return rows

    def selection_overlaps(self, left: Any, right: Any) -> bool:
        """Whether two CUDA selections (tokens, ids, UUIDs or ``"all"``) overlap."""
        rows = self._known_rows()
        return gpu_device_sets_overlap(
            resolve_gpu_selection(left, rows), resolve_gpu_selection(right, rows)
        )

    def lease_overlaps_selection(self, lease: Any, selection: Any) -> bool:
        tokens = getattr(lease, "selection", None)
        if tokens is None:
            tokens = getattr(lease, "devices", lease)
        return self.selection_overlaps(tokens, selection)

    def _conflict_for_tokens(self, tokens: Tuple[str, ...], rows: List[Dict[str, Any]]):
        wanted = resolve_gpu_selection(tokens, rows)
        if wanted.empty:
            return None
        with self._lock:
            leases = list(self._leases.values())
        for lease in leases:
            if gpu_device_sets_overlap(wanted, resolve_gpu_selection(lease.selection, rows)):
                return lease
        return None

    def conflict_for_selection(self, selection: Any) -> Optional[GpuLease]:
        """Return an active lease overlapping a resident CUDA selection, if one exists."""
        tokens = normalize_gpu_selection(selection)
        if not tokens:
            return None
        return self._conflict_for_tokens(tokens, self._known_rows())

    # -- acquire / release ------------------------------------------------

    async def acquire(self, devices: Any, *, owner: str = "") -> GpuLease:
        """Take an exclusive lease, waiting while any overlapping lease is held."""
        tokens = normalize_gpu_selection(devices)
        if not tokens:
            raise ValueError("a GPU lease requires at least one GPU device")
        owner_text = str(owner or "")
        waiter_id = uuid.uuid4().hex
        waiter = {
            "id": waiter_id,
            "owner": owner_text,
            "selection": tokens,
            "created_at": time.time(),
        }
        try:
            while True:
                rows = self._known_rows()
                event: Optional[asyncio.Event] = None
                with self._lock:
                    conflict = self._conflict_for_tokens(tokens, rows)
                    if conflict is None:
                        lease = GpuLease(
                            id=uuid.uuid4().hex,
                            owner=owner_text,
                            selection=tokens,
                            devices=tuple(sorted(resolve_gpu_selection(tokens, rows).indices)),
                        )
                        self._leases[lease.id] = lease
                        self._waiters.pop(waiter_id, None)
                        return lease
                    self._waiters[waiter_id] = waiter
                    if self._changed is None:
                        self._changed = asyncio.Event()
                    event = self._changed
                # The lock is released before waiting; every release wakes all
                # waiters, which re-check under the lock in this loop.
                await event.wait()
        finally:
            with self._lock:
                self._waiters.pop(waiter_id, None)

    def release(self, lease: Any) -> _ReleaseResult:
        """Release a lease (idempotent). Succeeds synchronously or via ``await``.

        Waiters are woken; a second release of the same lease is a no-op.
        """
        lease_id = ""
        if isinstance(lease, str):
            lease_id = lease
        elif lease is not None:
            lease_id = str(getattr(lease, "id", "") or getattr(lease, "lease_id", "") or "")
        if not lease_id:
            return _ReleaseResult(False)
        with self._lock:
            current = self._leases.pop(lease_id, None)
            if current is None:
                return _ReleaseResult(False)
            current.state = "released"
            if lease is not current and isinstance(lease, GpuLease):
                lease.state = "released"
            event = self._changed
            self._changed = None
            if event is not None:
                event.set()
            return _ReleaseResult(True)

    def is_lease_active(self, lease: Any) -> bool:
        lease_id = lease if isinstance(lease, str) else getattr(lease, "id", "")
        if not lease_id:
            return False
        with self._lock:
            return str(lease_id) in self._leases

    def active_leases(self) -> List[GpuLease]:
        with self._lock:
            return list(self._leases.values())

    def _set_state(self, lease: Any, state: str, *, prepared_at: Optional[float] = None) -> None:
        lease_id = lease if isinstance(lease, str) else getattr(lease, "id", "")
        with self._lock:
            current = self._leases.get(str(lease_id))
            if current is None:
                return
            current.state = state
            if prepared_at is not None:
                current.prepared_at = prepared_at
            if isinstance(lease, GpuLease) and lease is not current:
                lease.state = state
                if prepared_at is not None:
                    lease.prepared_at = prepared_at

    # -- prepare: evict residents, then poll the memory probe ------------

    async def prepare(
        self,
        lease: GpuLease,
        *,
        safety_floor_mib: int = 0,
        timeout: Optional[float] = None,
        poll_interval: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evict overlapping residents and wait until target GPUs have free VRAM.

        The coordinator lock is not held across eviction, probing, or sleeping.
        Raises :class:`GpuLeaseDrainError` instead of admitting an unverified
        launch. The caller still owns the lease and must release it in
        ``finally``; a failed prepare does not release the lease itself.
        """
        lease_id = str(getattr(lease, "id", "") or "")
        if not lease_id or not self.is_lease_active(lease_id):
            raise GpuLeaseDrainError(
                "GPU lease is no longer active; refusing to prepare a released lease.",
                reason="lease_inactive",
                detail={"lease_id": lease_id},
            )
        floor = max(0, int(safety_floor_mib or 0))
        wait_timeout = self.drain_timeout if timeout is None else max(0.0, float(timeout))
        interval = self.poll_interval if poll_interval is None else max(0.0, float(poll_interval))
        self._set_state(lease_id, "evicting")
        evicted: List[str] = []
        for registry in self.registered_registries():
            evict = getattr(registry, "evict_for_lease", None)
            if not callable(evict):
                continue
            try:
                victims = await evict(lease)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - turn eviction failure into a typed refusal
                raise GpuLeaseDrainError(
                    f"Evicting resident models for the GPU lease failed: "
                    f"{type(exc).__name__}: {exc}",
                    reason="eviction_failed",
                    detail={
                        "lease_id": lease_id,
                        "registry": type(registry).__name__,
                        "error": str(exc),
                    },
                ) from exc
            for model_id in victims or ():
                name = str(model_id)
                if name and name not in evicted:
                    evicted.append(name)
        self._set_state(lease_id, "draining")
        started = self._clock()
        deadline = started + wait_timeout
        attempts = 0
        targets: List[int] = []
        free_by_index: Dict[int, int] = {}
        while True:
            if not self.is_lease_active(lease_id):
                raise GpuLeaseDrainError(
                    "GPU lease was released while preparing its devices.",
                    reason="lease_released",
                    detail={"lease_id": lease_id},
                )
            attempts += 1
            gpus = await self._probe_gpus()
            self._remember_probe(gpus)
            targets, by_index = self._resolve_targets(lease, gpus)
            free_by_index = self._free_mib(targets, by_index)
            shortfalls = [
                (index, free_by_index[index]) for index in targets if free_by_index[index] < floor
            ]
            if not shortfalls:
                now = self._clock()
                self._set_state(lease_id, "ready", prepared_at=time.time())
                return {
                    "lease_id": lease_id,
                    "devices": list(targets),
                    "free_mib": {str(index): free_by_index[index] for index in targets},
                    "safety_floor_mib": floor,
                    "evicted": evicted,
                    "attempts": attempts,
                    "elapsed_seconds": round(now - started, 3),
                }
            now = self._clock()
            remaining = deadline - now
            if remaining <= 0:
                detail = {
                    "lease_id": lease_id,
                    "devices": list(targets),
                    "free_mib": {str(index): free_by_index[index] for index in targets},
                    "safety_floor_mib": floor,
                    "shortfalls": [
                        {"index": index, "free_mib": free, "required_mib": floor}
                        for index, free in shortfalls
                    ],
                    "attempts": attempts,
                    "elapsed_seconds": round(now - started, 3),
                    "timeout_seconds": wait_timeout,
                    "poll_interval_seconds": interval,
                }
                summary = ", ".join(
                    f"GPU {index} has {free} MiB free (< {floor} MiB floor)"
                    for index, free in shortfalls
                )
                raise GpuLeaseDrainError(
                    f"GPU memory did not drain within {wait_timeout:g}s ({summary}); "
                    "refusing to launch the media job.",
                    reason="drain_timeout",
                    detail=detail,
                )
            delay = interval if interval > 0 else 0.001
            await self._sleep(min(delay, remaining))

    async def _probe_gpus(self) -> List[Dict[str, Any]]:
        try:
            if self.probe_timeout > 0:
                raw = await asyncio.wait_for(self._probe_impl(), self.probe_timeout)
            else:
                raw = await self._probe_impl()
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError as exc:
            raise GpuLeaseDrainError(
                f"GPU memory probe timed out after {self.probe_timeout:g}s; "
                "refusing to launch the media job.",
                reason="probe_failed",
                detail={"error": "timeout", "timeout_seconds": self.probe_timeout},
            ) from exc
        except Exception as exc:  # noqa: BLE001 - probe failures are admission failures
            raise GpuLeaseDrainError(
                f"GPU memory probe failed: {type(exc).__name__}: {exc}; "
                "refusing to launch the media job.",
                reason="probe_failed",
                detail={"error": f"{type(exc).__name__}: {exc}"},
            ) from exc
        if not isinstance(raw, Mapping):
            raise GpuLeaseDrainError(
                "GPU memory probe returned an invalid payload; refusing to launch the media job.",
                reason="probe_failed",
                detail={"error": f"unexpected {type(raw).__name__}"},
            )
        error = raw.get("error")
        gpus = [dict(row) for row in raw.get("gpus") or [] if isinstance(row, Mapping)]
        if error:
            raise GpuLeaseDrainError(
                f"GPU memory probe failed: {error}; refusing to launch the media job.",
                reason="probe_failed",
                detail={"error": str(error), "tooling": raw.get("tooling")},
            )
        return gpus

    def _remember_probe(self, gpus: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._probe_cache = [dict(row) for row in gpus]

    def _resolve_targets(
        self, lease: GpuLease, gpus: List[Dict[str, Any]]
    ) -> Tuple[List[int], Dict[int, Dict[str, Any]]]:
        by_index: Dict[int, Dict[str, Any]] = {}
        uuid_index: Dict[str, int] = {}
        for row in gpus:
            index = _row_index(row)
            if index is None or index < 0:
                continue
            by_index.setdefault(index, row)
            uuid_value = _row_uuid(row)
            if uuid_value:
                uuid_index.setdefault(uuid_value, index)
        inventory_index: Dict[str, int] = {}
        inventory_indices: Set[int] = set()
        for row in self._inventory_rows():
            index = _row_index(row)
            if index is None or index < 0:
                continue
            inventory_indices.add(index)
            uuid_value = _row_uuid(row)
            if uuid_value:
                inventory_index.setdefault(uuid_value, index)
        tokens = lease.selection
        missing: List[str] = []
        if tokens == ("all",):
            targets = sorted(set(by_index) | inventory_indices)
            if not targets:
                missing = ["all"]
            else:
                missing = [str(index) for index in targets if index not in by_index]
        else:
            targets = []
            for token in tokens:
                if token.lstrip("-").isdigit():
                    index: Optional[int] = int(token)
                else:
                    index = uuid_index.get(token.lower())
                    if index is None:
                        index = inventory_index.get(token.lower())
                if index is None or index not in by_index:
                    missing.append(token)
                    continue
                if index not in targets:
                    targets.append(index)
            targets = sorted(targets)
        if missing:
            raise GpuLeaseDrainError(
                "GPU device(s) missing from the memory probe: "
                + ", ".join(str(item) for item in missing)
                + "; refusing to launch the media job.",
                reason="device_missing",
                detail={
                    "lease_id": lease.id,
                    "selection": list(tokens),
                    "devices": targets,
                    "missing": missing,
                },
            )
        with self._lock:
            current = self._leases.get(lease.id)
            if current is not None:
                current.devices = tuple(targets)
            if isinstance(lease, GpuLease):
                lease.devices = tuple(targets)
        return targets, by_index

    @staticmethod
    def _free_mib(targets: List[int], by_index: Dict[int, Dict[str, Any]]) -> Dict[int, int]:
        free: Dict[int, int] = {}
        for index in targets:
            row = by_index.get(index) or {}
            value = row.get("free_mib")
            try:
                free[index] = max(0, int(value))
            except (TypeError, ValueError):
                raise GpuLeaseDrainError(
                    f"GPU memory probe reported an invalid free_mib for device {index}; "
                    "refusing to launch the media job.",
                    reason="probe_failed",
                    detail={"device": index, "free_mib": value},
                ) from None
        return free

    # -- snapshot and UI queries ------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """Active leases, waiters, and in-flight preparation states."""
        with self._lock:
            leases = [lease.document() for lease in self._leases.values()]
            waiters = [
                {
                    "id": waiter["id"],
                    "owner": waiter["owner"],
                    "selection": list(waiter["selection"]),
                    "created_at": waiter["created_at"],
                }
                for waiter in self._waiters.values()
            ]
        return {
            "leases": leases,
            "waiters": waiters,
            "draining": [
                lease["id"] for lease in leases if lease["state"] in ("evicting", "draining")
            ],
        }

    def conflicts(self, devices: Any) -> Dict[str, Any]:
        """UI-ready conflict query for a GPU profile's CUDA selection.

        ``evicts`` lists resident model ids a media job on this profile would
        stop before launching; ``leased`` reports an overlapping active lease.
        """
        tokens = normalize_gpu_selection(devices)
        rows = self._known_rows()
        wanted = resolve_gpu_selection(tokens, rows)
        with self._lock:
            leases = list(self._leases.values())
            waiters = [dict(entry) for entry in self._waiters.values()]
        overlapping = [
            lease
            for lease in leases
            if gpu_device_sets_overlap(wanted, resolve_gpu_selection(lease.selection, rows))
        ]
        evicts: List[str] = []
        for registry in self.registered_registries():
            finder = getattr(registry, "overlapping_model_ids", None)
            if not callable(finder):
                continue
            try:
                found = finder(tokens)
            except Exception:  # noqa: BLE001 - a snapshot query must not fail a page
                logger.debug("Could not query resident GPU overlaps", exc_info=True)
                continue
            for model_id in found or ():
                name = str(model_id)
                if name and name not in evicts:
                    evicts.append(name)
        waiting = [
            {
                "id": waiter["id"],
                "owner": waiter["owner"],
                "selection": list(waiter["selection"]),
            }
            for waiter in waiters
            if gpu_device_sets_overlap(wanted, resolve_gpu_selection(waiter["selection"], rows))
        ]
        return {
            "selection": list(tokens),
            "devices": sorted(wanted.indices),
            "leased": bool(overlapping),
            "evicts": evicts,
            "leases": [lease.document() for lease in overlapping],
            "waiting": waiting,
        }

    def profile_state(self, devices: Any) -> Dict[str, Any]:
        """The two fields the Media composer shows for a GPU profile."""
        state = self.conflicts(devices)
        return {"evicts": state["evicts"], "leased": state["leased"]}

    def is_leased(self, devices: Any) -> bool:
        return bool(self.conflicts(devices)["leased"])

    def evicts(self, devices: Any) -> List[str]:
        return list(self.conflicts(devices)["evicts"])

    def reset(self) -> None:
        """Drop all leases and waiters (test hook; leaves registry registration intact)."""
        with self._lock:
            self._leases.clear()
            self._waiters.clear()
            self._changed = None
            self._probe_cache = []
            self._busy_hint_provider = None


_manager: Optional[GpuLeaseManager] = None
_manager_lock = threading.Lock()


def get_gpu_lease_manager() -> GpuLeaseManager:
    """Return the process-wide GPU lease coordinator."""
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = GpuLeaseManager()
    return _manager


def set_gpu_lease_manager(manager: Optional[GpuLeaseManager]) -> Optional[GpuLeaseManager]:
    """Install a manager (tests/fixtures) and return the previous singleton."""
    global _manager
    with _manager_lock:
        previous = _manager
        _manager = manager
        return previous


def reset_gpu_lease_manager_for_tests() -> None:
    """Drop the process-wide singleton so a test starts with clean lease state."""
    global _manager
    with _manager_lock:
        _manager = None


__all__ = [
    "DRAIN_POLL_INTERVAL_SECONDS",
    "DRAIN_TIMEOUT_SECONDS",
    "GPU_LEASE_BUSY",
    "GPU_LEASE_DRAIN_FAILED",
    "GPU_LEASE_RETRY_AFTER_SECONDS",
    "MAX_GPU_LEASE_RETRY_AFTER_SECONDS",
    "MIN_GPU_LEASE_RETRY_AFTER_SECONDS",
    "PROBE_TIMEOUT_SECONDS",
    "GpuDeviceSet",
    "GpuLease",
    "GpuLeaseBusyError",
    "GpuLeaseDrainError",
    "GpuLeaseManager",
    "get_gpu_lease_manager",
    "gpu_device_sets_overlap",
    "normalize_gpu_selection",
    "reset_gpu_lease_manager_for_tests",
    "resolve_gpu_selection",
    "set_gpu_lease_manager",
]
