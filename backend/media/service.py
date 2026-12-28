"""Orchestration for the engine-neutral one-shot media job service."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, AsyncIterator, Mapping, Optional

from fastapi import HTTPException

from backend.concurrency import run_blocking
from backend.logging_config import get_logger
from backend.media.assets import (
    MAX_ASSET_BYTES,
    AssetError,
    MediaAssetStore,
)
from backend.media.capabilities import CapabilityProbe, CapabilityReport
from backend.media.command import (
    MediaParamValidationError,
    resolve_reference_paths,
    validate_job_request,
)
from backend.media.contracts import (
    ACTIVE_JOB_STATUSES,
    JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
    MediaJobCreate,
    is_terminal_status,
    normalize_progress,
    utc_now,
)
from backend.media.events import MediaEventHub
from backend.media.lease_retry import MediaLeaseRetryEstimator
from backend.media.manifest import (
    JobManifestRegistry,
    ManifestError,
    default_manifest_registry,
    output_mime_type,
    preset_descriptor,
)
from backend.media.progress import initial_progress, progress_for_stage
from backend.media.runner import (
    MediaJobRunner,
    reap_orphan_process_group,
    terminate_process_group,
)
from backend.media.store import (
    INTERRUPTED_ERROR,
    JobActiveError,
    JobNotFoundError,
    MediaJobStore,
    MediaStoreError,
)
from backend.paths import studio_data_dir

logger = get_logger(__name__)

TERMINAL_EVENT_LOG_REPLAY_LINES = 500
SSE_HEARTBEAT_SECONDS = 15.0


def _sse(event: str, payload: Any, *, event_id: Optional[str] = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines) + "\n\n"


def _read_log_tail(path: str, max_lines: int = TERMINAL_EVENT_LOG_REPLAY_LINES) -> list[str]:
    from collections import deque

    tail: deque[str] = deque(maxlen=max_lines)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                tail.append(line.rstrip("\r\n"))
    except OSError:
        return []
    return list(tail)


class MediaService:
    """Durable queue, capability gating, assets and streaming for media jobs."""

    def __init__(
        self,
        *,
        root: Optional[str] = None,
        store: Optional[MediaJobStore] = None,
        assets: Optional[MediaAssetStore] = None,
        events: Optional[MediaEventHub] = None,
        manifests: Optional[JobManifestRegistry] = None,
        capabilities: Optional[Any] = None,
        leases: Optional[Any] = None,
        runner: Optional[Any] = None,
    ) -> None:
        self.root = os.path.abspath(root or os.path.join(studio_data_dir(), "media"))
        self.manifests = manifests or default_manifest_registry()
        self.store = store or MediaJobStore(self.root)
        self.assets = assets or MediaAssetStore(self.root)
        self.events = events or MediaEventHub()
        self.capabilities = capabilities or CapabilityProbe(self.manifests)
        self._leases = leases
        self._runner_injected = runner is not None
        self.runner = runner or MediaJobRunner(
            store=self.store,
            manifests=self.manifests,
            capabilities=self.capabilities,
            assets=self.assets,
            events=self.events,
            leases=leases,
            serialize_job=self.serialize_job,
        )
        if runner is not None and hasattr(runner, "_serialize_job"):
            try:
                runner._serialize_job = self.serialize_job
            except Exception:  # noqa: BLE001 - a custom runner may be immutable
                pass
        self.retry_estimator = MediaLeaseRetryEstimator(self.store, self.manifests)
        self._retry_hints_registered = False
        self._started = False
        self._warm_task: Optional[asyncio.Task[None]] = None

    # -- lifecycle ---------------------------------------------------------

    async def startup(self) -> None:
        if self._started:
            return
        self._started = True
        self._register_retry_hints()
        try:
            interrupted = await run_blocking(self.store.mark_interrupted_on_startup)
        except Exception:  # noqa: BLE001 - startup should not crash the whole app for media
            logger.exception("Could not sweep interrupted media jobs at startup")
            interrupted = []
        for row in interrupted:
            pgid = int(row.get("pgid") or 0)
            if pgid:
                try:
                    await reap_orphan_process_group(pgid)
                except Exception:  # noqa: BLE001
                    logger.exception("Could not reap orphaned media process group %s", pgid)
            try:
                serialized = self.serialize_job(row)
                self.events.ensure(str(row["id"]), progress=serialized.get("progress"))
                self.events.publish_done(str(row["id"]), serialized)
            except Exception:  # noqa: BLE001
                logger.debug("Could not seed interrupted media event channel", exc_info=True)
        try:
            await self.runner.start()
        except Exception:  # noqa: BLE001
            logger.exception("Could not start media worker")
        if self._warm_task is None or self._warm_task.done():
            self._warm_task = asyncio.create_task(
                self._warm_capabilities(), name="studio-media-capabilities"
            )

    async def _warm_capabilities(self) -> None:
        try:
            await self.capabilities.get_all(force=False)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - probes disable the UI; they never crash startup
            logger.exception("Media capability probe failed at startup")

    async def shutdown(self) -> None:
        if not self._started:
            return
        self._started = False
        warm = self._warm_task
        self._warm_task = None
        if warm is not None and not warm.done():
            warm.cancel()
            await asyncio.gather(warm, return_exceptions=True)
        try:
            await self.runner.stop()
        except Exception:  # noqa: BLE001
            logger.exception("Could not stop media worker cleanly")
        self._clear_retry_hints()

    # -- inference retry hints --------------------------------------------

    def retry_hint_for_lease(self, lease: Any) -> dict[str, Any]:
        """Estimate how long an active media lease may block a model start."""
        return self.retry_estimator.hint_for_lease(lease)

    def _register_retry_hints(self) -> None:
        setter = getattr(self.lease_manager(), "set_busy_hint_provider", None)
        if not callable(setter):
            return
        try:
            setter(self.retry_hint_for_lease)
            self._retry_hints_registered = True
        except Exception:  # noqa: BLE001 - retry hints are advisory
            logger.debug("Could not register media lease retry hints", exc_info=True)

    def _clear_retry_hints(self) -> None:
        if not self._retry_hints_registered:
            return
        clear = getattr(self.lease_manager(), "clear_busy_hint_provider", None)
        if callable(clear):
            try:
                clear(self.retry_hint_for_lease)
            except Exception:  # noqa: BLE001 - shutdown must continue
                logger.debug("Could not clear media lease retry hints", exc_info=True)
        self._retry_hints_registered = False

    # -- serialization -----------------------------------------------------

    def _profile_label(self, preset_id: str, gpu_profile: str) -> str:
        try:
            selection = self.manifests.preset(preset_id)
            spec = selection.engine.gpu_profile(gpu_profile)
            return str(spec.get("label") or gpu_profile)
        except Exception:  # noqa: BLE001 - a stale preset keeps its raw profile id
            return gpu_profile

    def serialize_job(self, row: Mapping[str, Any]) -> dict[str, Any]:
        data = dict(row)
        data["gpu_profile_label"] = self._profile_label(
            str(data.get("preset_id") or ""), str(data.get("gpu_profile") or "")
        )
        data["artifact_url"] = data.get("artifact_url")
        data["events_url"] = data.get("events_url") or (f"/api/media/jobs/{data.get('id')}/events")
        return data

    # -- leases and presets ------------------------------------------------

    def lease_manager(self) -> Any:
        if self._leases is not None:
            return self._leases
        from backend.proxy.studio.leases import get_gpu_lease_manager

        return get_gpu_lease_manager()

    async def list_presets(self, *, refresh: bool = False) -> dict[str, Any]:
        reports: list[CapabilityReport] = []
        if self.manifests.engines:
            try:
                reports = await self.capabilities.get_all(force=refresh)
            except Exception as exc:  # noqa: BLE001 - capability failure disables the surface
                logger.exception("Could not probe media capabilities")
                reports = []
                for engine in self.manifests.engines:
                    reports.append(
                        CapabilityReport(
                            engine_id=engine.engine_id,
                            engine_label=engine.engine_label,
                            ready=False,
                            probed_at=utc_now(),
                            checks=[
                                {
                                    "id": "probe",
                                    "label": "Capability probe",
                                    "status": "failed",
                                    "detail": str(exc),
                                }
                            ],
                            error=str(exc),
                        )
                    )
        capabilities = [report.public() for report in reports]
        presets = [preset_descriptor(selection) for selection in self.manifests.all_presets()]
        leases = self.lease_manager()
        gpu_profiles: list[dict[str, Any]] = []
        for profile in self.manifests.gpu_profiles():
            state: dict[str, Any] = {}
            try:
                state = leases.conflicts(profile["devices"]) or {}
            except Exception:  # noqa: BLE001 - live badge must not break the page
                logger.debug("Could not query GPU lease conflicts", exc_info=True)
            profile["evicts"] = list(state.get("evicts") or [])
            profile["leased"] = bool(state.get("leased"))
            gpu_profiles.append(profile)
        return {
            "ready": any(report.ready for report in reports),
            "capabilities": capabilities,
            "presets": presets,
            "gpu_profiles": gpu_profiles,
            "generated_at": utc_now(),
        }

    # -- assets ------------------------------------------------------------

    async def upload_asset(
        self, data: bytes, *, filename: str = "", content_type: str = ""
    ) -> dict[str, Any]:
        if len(data) > MAX_ASSET_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Asset upload exceeds the {MAX_ASSET_BYTES // (1024 * 1024)} MiB limit",
            )
        try:
            return await run_blocking(self.assets.save_upload, data, filename, content_type)
        except AssetError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None

    async def resolve_asset(self, asset_id: str) -> tuple[str, str, str]:
        """Return (absolute path, mime type, filename) for an uploaded asset."""
        try:
            metadata = await run_blocking(self.assets.get_metadata, asset_id)
            path = await run_blocking(self.assets.resolve, asset_id)
        except AssetError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
        return (
            str(path),
            str(metadata.get("mime_type") or "application/octet-stream"),
            str(metadata.get("filename") or asset_id),
        )

    # -- jobs --------------------------------------------------------------

    def _preset_or_422(self, preset_id: str):
        try:
            return self.manifests.preset(preset_id)
        except ManifestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    def _profile_for(
        self, selection: Any, gpu_profile: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        allowed = selection.allowed_gpu_profiles
        if gpu_profile not in allowed:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"GPU profile {gpu_profile!r} is not allowed for preset "
                    f"{selection.preset_id!r}; choose one of: {', '.join(allowed)}"
                ),
            )
        try:
            return self.manifests.gpu_profile(selection.engine.engine_id, gpu_profile)
        except ManifestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    async def create_job(self, request: MediaJobCreate | Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(request, MediaJobCreate):
            request = MediaJobCreate.model_validate(request)
        selection = self._preset_or_422(request.preset_id)
        self._profile_for(selection, request.gpu_profile)
        report = await self.capabilities.get(selection.engine.engine_id)
        if not report.ready:
            raise HTTPException(
                status_code=503,
                detail={
                    "message": (
                        f"{selection.engine.engine_label} media runner is unavailable: "
                        f"{report.error or 'capability checks failed'}"
                    ),
                    "code": "MEDIA_ENGINE_UNAVAILABLE",
                    "capability": report.public(),
                },
            )
        try:
            resolved, prompt = validate_job_request(
                selection,
                prompt=request.prompt,
                supplied_params=request.resolved_request_params(),
                ref_asset_ids=request.ref_asset_ids,
            )
            resolved_refs = await run_blocking(
                resolve_reference_paths,
                selection,
                list(request.ref_asset_ids),
                self.assets,
            )
        except MediaParamValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors) from None
        payload = {
            "prompt": prompt,
            "ref_asset_ids": [str(item) for item in request.ref_asset_ids],
            **resolved,
        }
        if len(resolved_refs) != len(request.ref_asset_ids):
            raise HTTPException(status_code=422, detail="Could not resolve reference images")
        job = await run_blocking(
            self.store.create_job,
            request.preset_id,
            selection.kind_id,
            selection.engine.engine_id,
            request.gpu_profile,
            payload,
        )
        serialized = self.serialize_job(job)
        self._notify_runner()
        return serialized

    def _notify_runner(self) -> None:
        notify = getattr(self.runner, "notify", None)
        if callable(notify):
            try:
                notify()
            except Exception:  # noqa: BLE001
                logger.debug("Could not wake media worker", exc_info=True)

    async def get_job(self, job_id: str) -> dict[str, Any]:
        job = await run_blocking(self.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Media job not found: {job_id}")
        return self.serialize_job(job)

    async def wait_for_job(self, job_id: str, timeout: float = 30.0) -> Optional[dict[str, Any]]:
        """Wait until a job reaches a terminal state or ``timeout`` seconds elapse.

        Polls the durable store (not in-memory state), so a job completed by the
        worker or recovered after a restart is observed.  Returns the latest
        serialized job, or ``None`` when the job does not exist.  The returned
        job may still be active when the timeout expires; callers decide whether
        to report a wait timeout.
        """
        row = await self._wait_terminal(job_id, timeout=timeout)
        if row is None:
            return None
        return self.serialize_job(row)

    async def list_jobs(
        self,
        *,
        kind: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if status is not None and status != "" and status not in JOB_STATUSES:
            raise HTTPException(status_code=422, detail=f"Unknown media job status {status!r}")
        rows, total = await run_blocking(
            self.store.list_jobs,
            kind=kind or None,
            status=status or None,
            limit=int(limit),
            offset=int(offset),
        )
        return {
            "items": [self.serialize_job(row) for row in rows],
            "total": int(total),
            "limit": int(limit),
            "offset": int(offset),
        }

    async def _wait_terminal(self, job_id: str, *, timeout: float) -> Optional[dict[str, Any]]:
        deadline = time.monotonic() + max(0.0, timeout)
        last: Optional[dict[str, Any]] = None
        while time.monotonic() <= deadline:
            last = await run_blocking(self.store.get_job, job_id)
            if last is None or is_terminal_status(last.get("status")):
                return last
            await asyncio.sleep(0.1)
        return last

    async def _publish_terminal(self, row: Mapping[str, Any]) -> None:
        serialized = self.serialize_job(row)
        try:
            self.events.ensure(str(serialized["id"]), progress=serialized.get("progress"))
            self.events.publish_done(str(serialized["id"]), serialized)
        except Exception:  # noqa: BLE001
            logger.debug("Could not publish terminal media event", exc_info=True)

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        job = await run_blocking(self.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Media job not found: {job_id}")
        status = str(job.get("status") or "")
        if status in TERMINAL_JOB_STATUSES:
            if status == "cancelled":
                return self.serialize_job(job)
            raise HTTPException(
                status_code=409, detail=f"Media job already finished with status {status}"
            )
        if status == "queued":
            cancelled = await run_blocking(self.store.cancel_queued, job_id)
            if cancelled is not None:
                cancelled = await run_blocking(
                    self.store.update_job,
                    job_id,
                    error="Cancelled by user",
                    progress=progress_for_stage("cancelled", job.get("progress")),
                )
                await self._publish_terminal(cancelled)
                return self.serialize_job(cancelled)
            job = await run_blocking(self.store.get_job, job_id) or job
            status = str(job.get("status") or "")
            if status in TERMINAL_JOB_STATUSES:
                return self.serialize_job(job)
        if status in ACTIVE_JOB_STATUSES:
            # Record the request first so a worker that is just claiming this
            # row sees it before spawning. An active worker owns SIGTERM/SIGKILL
            # and reports the final state through the durable row.
            request_cancel = getattr(self.runner, "request_cancel", None)
            if callable(request_cancel):
                await request_cancel(job_id)
            grace = float(getattr(self.runner, "cancel_grace_seconds", 5.0))
            final = await self._wait_terminal(job_id, timeout=grace + 3.0)
            if final is not None and is_terminal_status(final.get("status")):
                await self._publish_terminal(final)
                return self.serialize_job(final)
            if final is None:
                raise HTTPException(status_code=404, detail=f"Media job not found: {job_id}")
            # Orphaned active row with no local worker: terminate the recorded
            # process group directly, then record the cancellation.
            pgid = int(final.get("pgid") or job.get("pgid") or 0)
            if pgid:
                await terminate_process_group(None, pgid)
            cancelled = await run_blocking(
                self.store.update_job,
                job_id,
                status="cancelled",
                error="Cancelled by user",
                progress=progress_for_stage("cancelled", final.get("progress")),
            )
            await self._publish_terminal(cancelled)
            return self.serialize_job(cancelled)
        # Unexpected non-terminal status: refuse safely.
        raise HTTPException(
            status_code=409, detail=f"Media job cannot be cancelled in state {status}"
        )

    async def delete_job(self, job_id: str) -> None:
        try:
            deleted = await run_blocking(self.store.delete_job, job_id)
        except JobActiveError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except MediaStoreError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Media job not found: {job_id}")
        try:
            self.events.discard(job_id)
        except Exception:  # noqa: BLE001
            pass

    async def artifact_response(self, job_id: str) -> tuple[str, str]:
        job = await run_blocking(self.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Media job not found")
        if job.get("status") != "completed" or not job.get("artifact_path"):
            raise HTTPException(status_code=404, detail="Media artifact is not ready")
        path = await run_blocking(self.store.artifact_abs_path, job)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Media artifact is not available")
        mime_type = ""
        try:
            selection = self.manifests.preset(str(job.get("preset_id") or ""))
            mime_type = str(selection.output_descriptor().get("mime_type") or "")
        except Exception:  # noqa: BLE001
            mime_type = ""
        return str(path), mime_type or output_mime_type(str(path))

    # -- SSE ---------------------------------------------------------------

    async def _prepare_event_channel(self, job_id: str, job: Mapping[str, Any]) -> None:
        serialized = self.serialize_job(job)
        if is_terminal_status(job.get("status")):
            if not self.events.is_done(job_id):
                log_path = str(self.store.log_path(job_id))
                logs = await run_blocking(_read_log_tail, log_path)
                self.events.ensure(job_id, progress=job.get("progress"))
                for line in logs:
                    self.events.publish_log(job_id, line)
                self.events.publish_done(job_id, serialized)
        else:
            self.events.ensure(job_id, progress=job.get("progress"))

    async def event_stream(self, job_id: str) -> AsyncIterator[str]:
        job = await run_blocking(self.store.get_job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Media job not found: {job_id}")
        await self._prepare_event_channel(job_id, job)
        queue, snapshot = self.events.open_subscription(job_id)
        serialized_job = self.serialize_job(job)
        done = snapshot.get("done") or (
            serialized_job
            if snapshot.get("terminal") or is_terminal_status(job.get("status"))
            else None
        )
        initial = {
            "job": serialized_job,
            "progress": snapshot.get("progress") or job.get("progress") or initial_progress(),
            "logs": list(snapshot.get("logs") or []),
            "done": done is not None,
        }
        try:
            yield _sse("snapshot", initial)
            if snapshot.get("terminal"):
                if done is not None:
                    yield _sse("done", done)
                return
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=SSE_HEARTBEAT_SECONDS)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                name = str(item.get("event") or "")
                payload = item.get("data")
                if name == "log" and isinstance(payload, Mapping):
                    yield _sse("log", payload, event_id=str(payload.get("seq") or ""))
                elif name == "done":
                    yield _sse("done", payload)
                    break
                elif name in {"progress", "status"}:
                    yield _sse(name, payload)
        except asyncio.CancelledError:
            raise
        finally:
            self.events.unsubscribe(job_id, queue)


_SERVICE: Optional[MediaService] = None
_SERVICE_LOCK = asyncio.Lock()


def get_media_service() -> MediaService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = MediaService()
    return _SERVICE


def reset_media_service() -> None:
    global _SERVICE
    _SERVICE = None


__all__ = [
    "TERMINAL_EVENT_LOG_REPLAY_LINES",
    "MediaService",
    "get_media_service",
    "reset_media_service",
]
