"""One-shot media job supervisor: process groups, logs, progress and cleanup.

The worker claims one queued job at a time, acquires an exclusive GPU lease,
evicts overlapping residents and waits for VRAM drain, spawns the engine CLI in
its own session, streams merged output, and always reaps the process group
before releasing the lease. Cancellation and timeouts send SIGTERM, wait up to
five seconds, then SIGKILL the whole group.
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
import shutil
import signal
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from backend.concurrency import run_blocking
from backend.logging_config import get_logger
from backend.media.capabilities import scan_sections_for
from backend.media.command import (
    CommandBuildError,
    MediaParamValidationError,
    build_job_command,
    build_job_environment,
    resolve_reference_paths,
)
from backend.media.ffprobe import MediaProbeError, probe_artifact
from backend.media.manifest import JobManifestRegistry, PresetSelection
from backend.media.progress import ProgressParser, progress_for_stage

logger = get_logger(__name__)

CANCEL_GRACE_SECONDS = 5.0
TERMINATE_POLL_SECONDS = 0.05
LOG_TAIL_LINES = 40


class JobCancelled(RuntimeError):
    """Internal signal that the active job was cancelled."""


class JobTimedOut(RuntimeError):
    """Internal signal that the active job exceeded its manifest timeout."""


@dataclass
class ActiveJob:
    job_id: str
    preset_id: str
    started_monotonic: float
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    process: Any = None
    pgid: Optional[int] = None
    tail: deque[str] = field(default_factory=lambda: deque(maxlen=LOG_TAIL_LINES))
    cancel_requested: bool = False
    timeout_requested: bool = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(value: Any) -> Optional[float]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _signal_group(pgid: int, sig: int) -> None:
    """Signal a whole POSIX process group; Windows has no killpg API."""
    if not pgid or pgid <= 0:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(int(pgid), sig)
            return
    except ProcessLookupError:
        return
    except PermissionError:
        return
    except OSError:
        return
    # Windows fallback: best-effort taskkill of the process tree. Never used on
    # the Linux deployment path where killpg is authoritative.
    try:
        if sig == getattr(signal, "SIGKILL", signal.SIGTERM):
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pgid)],
                capture_output=True,
                timeout=5,
                check=False,
            )
        else:
            subprocess.run(
                ["taskkill", "/T", "/PID", str(pgid)],
                capture_output=True,
                timeout=5,
                check=False,
            )
    except Exception:  # noqa: BLE001 - cleanup is best effort on non-POSIX
        logger.debug("Could not signal process group %s", pgid, exc_info=True)


def _group_alive(pgid: int) -> bool:
    if not pgid or pgid <= 0:
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, AttributeError):
        return False


async def terminate_process_group(
    process: Any,
    pgid: int,
    *,
    grace_seconds: float = CANCEL_GRACE_SECONDS,
    poll_seconds: float = TERMINATE_POLL_SECONDS,
) -> None:
    """SIGTERM the group, wait up to ``grace_seconds``, then SIGKILL it.

    Sends the escalation even if the leader exited early so descendants that
    retained CUDA memory cannot outlive the job.
    """
    if not pgid or pgid <= 0:
        return
    try:
        _signal_group(pgid, signal.SIGTERM)
    except Exception:  # noqa: BLE001
        logger.debug("SIGTERM to process group %s failed", pgid, exc_info=True)
    deadline = time.monotonic() + max(0.0, float(grace_seconds))
    while time.monotonic() < deadline:
        if process is not None and getattr(process, "returncode", None) is not None:
            break
        if process is None and not _group_alive(pgid):
            break
        await asyncio.sleep(poll_seconds)
    try:
        _signal_group(pgid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        logger.debug("SIGKILL to process group %s failed", pgid, exc_info=True)
    if process is not None:
        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except (asyncio.TimeoutError, ProcessLookupError):
            pass


async def reap_orphan_process_group(
    pgid: int, *, grace_seconds: float = CANCEL_GRACE_SECONDS
) -> bool:
    """Reap a recorded process group left behind by a crashed gateway."""
    pgid = int(pgid or 0)
    if pgid <= 0 or not _group_alive(pgid):
        return False
    _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if not _group_alive(pgid):
            return True
        await asyncio.sleep(TERMINATE_POLL_SECONDS)
    _signal_group(pgid, signal.SIGKILL)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not _group_alive(pgid):
            return True
        await asyncio.sleep(TERMINATE_POLL_SECONDS)
    return not _group_alive(pgid)


async def _write_json_atomic(path: str, document: Mapping[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)

    def _write() -> None:
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(document, handle, indent=2, sort_keys=True, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass

    await run_blocking(_write)


def _append_line(path: str, line: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
        handle.flush()


async def _append_log_line(path: str, line: str) -> None:
    await run_blocking(_append_line, path, line)


def _spawn_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def _promote_directory_output(output_dir: str, artifact_path: str, pattern: str) -> str:
    """Promote the first declared output file from an output directory."""
    glob_pattern = pattern or "*"
    candidates = [
        path
        for path in glob.glob(os.path.join(output_dir, glob_pattern))
        if os.path.isfile(path) and os.path.getsize(path) > 0
    ]
    if not candidates:
        raise MediaProbeError(
            f"engine produced no output matching {glob_pattern!r} in {output_dir}"
        )
    candidates.sort(key=lambda path: (os.path.getmtime(path), os.path.basename(path)))
    os.makedirs(os.path.dirname(os.path.abspath(artifact_path)), exist_ok=True)
    shutil.move(candidates[0], artifact_path)
    return artifact_path


def _relative_artifact_path(media_root: str, artifact_path: str) -> str:
    root = os.path.realpath(media_root)
    target = os.path.realpath(artifact_path)
    if not (target == root or target.startswith(root + os.sep)):
        raise MediaProbeError("artifact path escaped the media root")
    return os.path.relpath(target, root).replace(os.sep, "/")


class MediaJobRunner:
    """Serial worker for one-shot media jobs (one active job at a time)."""

    def __init__(
        self,
        *,
        store: Any,
        manifests: JobManifestRegistry,
        capabilities: Any,
        assets: Any,
        events: Any,
        leases: Any = None,
        serialize_job: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        ffprobe_bin: str = "ffprobe",
        cancel_grace_seconds: float = CANCEL_GRACE_SECONDS,
        spawn: Optional[Callable[..., Awaitable[Any]]] = None,
    ) -> None:
        self.store = store
        self.manifests = manifests
        self.capabilities = capabilities
        self.assets = assets
        self.events = events
        self._leases = leases
        self._serialize_job = serialize_job or (lambda row: dict(row))
        self.ffprobe_bin = ffprobe_bin
        self.cancel_grace_seconds = float(cancel_grace_seconds)
        self._spawn = spawn or self._default_spawn
        self._task: Optional[asyncio.Task[None]] = None
        self._wake = asyncio.Event()
        self._closed = False
        self._active: Optional[ActiveJob] = None
        self._cancel_requested: set[str] = set()
        self._shutdown_error: Optional[str] = None
        self._last_job_id: Optional[str] = None

    @property
    def active_job_id(self) -> Optional[str]:
        return self._active.job_id if self._active is not None else None

    def lease_manager(self) -> Any:
        if self._leases is not None:
            return self._leases
        from backend.proxy.studio.leases import get_gpu_lease_manager

        return get_gpu_lease_manager()

    def notify(self) -> None:
        self._wake.set()

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._closed = False
        self._task = asyncio.create_task(self._run_loop(), name="studio-media-worker")

    async def stop(self, *, shutdown_error: str = "Studio shut down during execution") -> None:
        self._closed = True
        self._shutdown_error = shutdown_error
        self.notify()
        active = self._active
        if active is not None:
            active.cancel_requested = True
            active.cancel_event.set()
            if active.process is not None and active.pgid:
                await terminate_process_group(
                    active.process,
                    int(active.pgid),
                    grace_seconds=self.cancel_grace_seconds,
                )
        task = self._task
        if task is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(task), timeout=self.cancel_grace_seconds + 5.0
                )
            except asyncio.TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            except asyncio.CancelledError:
                pass
        self._task = None

    async def request_cancel(self, job_id: str) -> bool:
        """Request cancellation; signal an active process immediately."""
        self._cancel_requested.add(job_id)
        active = self._active
        if active is None or active.job_id != job_id:
            return False
        active.cancel_requested = True
        active.cancel_event.set()
        if active.process is not None and active.pgid:
            _signal_group(int(active.pgid), signal.SIGTERM)
        return True

    def clear_cancel_request(self, job_id: str) -> None:
        self._cancel_requested.discard(job_id)

    async def _default_spawn(
        self, executable: str, args: Sequence[str], *, env: Mapping[str, str], cwd: Optional[str]
    ) -> Any:
        return await asyncio.create_subprocess_exec(
            executable,
            *[str(item) for item in args],
            cwd=cwd or None,
            env=dict(env),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            **_spawn_kwargs(),
        )

    async def _run_loop(self) -> None:
        while not self._closed:
            claimed = False
            try:
                job = await run_blocking(self.store.claim_next_queued)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a store failure must not kill the worker forever
                logger.exception("Could not claim a queued media job")
                job = None
            if job is None:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
                continue
            claimed = True
            job_id = str(job.get("id") or "")
            await self._execute(job)
            if claimed and not self._closed:
                self.notify()

    async def _execute(self, job: Mapping[str, Any]) -> None:
        job_id = str(job.get("id") or "")
        self._last_job_id = job_id
        started_monotonic = time.monotonic()
        started_wall = _parse_iso(job.get("started_at")) or time.time()
        active = ActiveJob(
            job_id=job_id,
            preset_id=str(job.get("preset_id") or ""),
            started_monotonic=started_monotonic,
        )
        if job_id in self._cancel_requested:
            active.cancel_requested = True
            active.cancel_event.set()
        self._active = active
        lease = None
        process = None
        parser = ProgressParser()
        progress = progress_for_stage("evicting_gpus", job.get("progress"), elapsed_s=0.0)
        selection: Optional[PresetSelection] = None
        log_path = str(self.store.log_path(job_id))
        terminal_status: Optional[str] = None
        terminal_error: Optional[str] = None
        media_meta: Optional[dict[str, Any]] = None
        artifact_abs: Optional[str] = None
        exit_code: Optional[int] = None
        try:
            await self._ensure_channel(job_id, job, progress)
            selection = self.manifests.preset(str(job.get("preset_id") or ""))
            gpu_spec = selection.engine.gpu_profile(str(job.get("gpu_profile") or ""))
            device_values = [int(item) for item in gpu_spec.get("devices") or ()]
            safety_floor = int(gpu_spec.get("safety_floor_mib") or 1024)
            timeout_seconds = int(
                selection.preset.get("timeout_seconds") or selection.engine.timeout_seconds
            )
            params = job.get("params") if isinstance(job.get("params"), Mapping) else {}
            if not params and job.get("params_json"):
                try:
                    params = json.loads(str(job["params_json"]))
                except ValueError:
                    params = {}
            prompt = str(params.get("prompt") or "")
            ref_ids = [str(item) for item in params.get("ref_asset_ids") or ()]
            param_values = {
                key: value
                for key, value in params.items()
                if key not in {"prompt", "ref_asset_ids"}
            }
            parser = ProgressParser(
                ((selection.kind.get("progress") or {}).get("rules") or [])
                if isinstance(selection.kind.get("progress"), Mapping)
                else (),
                stage_order=[str(stage["id"]) for stage in selection.stages()],
            )

            active_row = await run_blocking(self._active_row, selection.engine.engine_id)
            if not active_row:
                raise CommandBuildError(
                    f"{selection.engine.engine_label} has no active installed version"
                )
            report = await self.capabilities.get(selection.engine.engine_id)
            if not report.ready:
                raise CommandBuildError(
                    f"{selection.engine.engine_label} media runner is unavailable: "
                    f"{report.error or 'capability checks failed'}"
                )
            scan_sections = scan_sections_for(report, selection.kind_id)

            await self._update_progress(job_id, progress, active)
            if active.cancel_requested:
                raise JobCancelled()

            ref_paths = await run_blocking(resolve_reference_paths, selection, ref_ids, self.assets)
            leases = self.lease_manager()
            acquire_task = asyncio.create_task(
                leases.acquire(device_values, owner=f"media:{job_id}")
            )
            acquire_cancel = asyncio.create_task(active.cancel_event.wait())
            try:
                acquired, _ = await asyncio.wait(
                    {acquire_task, acquire_cancel}, return_when=asyncio.FIRST_COMPLETED
                )
                if acquire_task in acquired:
                    lease = acquire_task.result()
                else:
                    acquire_task.cancel()
                    await asyncio.gather(acquire_task, return_exceptions=True)
                    raise JobCancelled()
            finally:
                if not acquire_cancel.done():
                    acquire_cancel.cancel()
                await asyncio.gather(acquire_cancel, return_exceptions=True)
            if active.cancel_requested:
                raise JobCancelled()

            prepare_task = asyncio.create_task(leases.prepare(lease, safety_floor_mib=safety_floor))
            cancel_wait = asyncio.create_task(active.cancel_event.wait())
            try:
                done, _pending = await asyncio.wait(
                    {prepare_task, cancel_wait}, return_when=asyncio.FIRST_COMPLETED
                )
                if prepare_task in done:
                    await prepare_task  # propagate typed drain/admission errors
                elif cancel_wait in done:
                    prepare_task.cancel()
                    await asyncio.gather(prepare_task, return_exceptions=True)
                    raise JobCancelled()
            finally:
                if not cancel_wait.done():
                    cancel_wait.cancel()
                await asyncio.gather(cancel_wait, return_exceptions=True)

            command = await run_blocking(
                lambda: build_job_command(
                    selection,
                    gpu_profile=gpu_spec,
                    resolved_params={"prompt": prompt, **param_values},
                    ref_paths=ref_paths,
                    job_dir=str(self.store.job_dir(job_id)),
                    executable=report.binary_path,
                    scan_sections=scan_sections,
                    active_row=active_row,
                )
            )
            env_set, env_unset, _cwd = await run_blocking(
                build_job_environment,
                selection,
                active=active_row,
                executable=report.binary_path,
                devices=device_values,
            )
            request_document = dict(command.request_document)
            request_document.update(
                {
                    "job_id": job_id,
                    "created_at": utc_now(),
                    "env": {
                        "set": dict(env_set),
                        "unset": list(env_unset),
                    },
                }
            )
            request_path = str(self.store.request_path(job_id))
            await _write_json_atomic(request_path, request_document)

            if active.cancel_requested:
                raise JobCancelled()
            progress = progress_for_stage(
                "loading", progress, elapsed_s=time.monotonic() - started_monotonic
            )
            await self._set_status_and_progress(job_id, "running", progress, active)

            run_env = dict(os.environ)
            run_env.update({str(key): str(value) for key, value in env_set.items()})
            for key in env_unset:
                run_env.pop(key, None)
            await run_blocking(_ensure_log_file, log_path)
            process = await self._spawn(
                command.executable,
                command.args,
                env=run_env,
                cwd=command.cwd,
            )
            pgid = int(getattr(process, "pid", 0) or 0)
            if hasattr(os, "getpgid") and pgid:
                try:
                    pgid = int(os.getpgid(pgid))
                except OSError:
                    pass
            active.process = process
            active.pgid = pgid
            await run_blocking(
                self.store.update_job, job_id, pid=int(getattr(process, "pid", 0) or 0), pgid=pgid
            )

            reader_task = asyncio.create_task(
                self._consume_output(
                    job_id,
                    process,
                    active=active,
                    parser=parser,
                    progress=progress,
                    log_path=log_path,
                    started_monotonic=started_monotonic,
                )
            )
            wait_task = asyncio.create_task(process.wait())
            cancel_task = asyncio.create_task(active.cancel_event.wait())
            timeout_task = asyncio.create_task(asyncio.sleep(max(1.0, float(timeout_seconds))))
            try:
                finished, _ = await asyncio.wait(
                    {wait_task, cancel_task, timeout_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if wait_task in finished:
                    exit_code = int(wait_task.result() or 0)
                elif cancel_task in finished or active.cancel_requested:
                    await terminate_process_group(
                        process, pgid, grace_seconds=self.cancel_grace_seconds
                    )
                    active.cancel_requested = True
                    exit_code = getattr(process, "returncode", None)
                    if exit_code is None:
                        try:
                            exit_code = await asyncio.wait_for(wait_task, timeout=2.0)
                        except asyncio.TimeoutError:
                            exit_code = None
                elif timeout_task in finished:
                    active.timeout_requested = True
                    await terminate_process_group(
                        process, pgid, grace_seconds=self.cancel_grace_seconds
                    )
                    exit_code = getattr(process, "returncode", None)
                    if exit_code is None:
                        try:
                            exit_code = await asyncio.wait_for(wait_task, timeout=2.0)
                        except asyncio.TimeoutError:
                            exit_code = None
            finally:
                for task in (cancel_task, timeout_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(cancel_task, timeout_task, return_exceptions=True)
                if reader_task is not None:
                    try:
                        await asyncio.wait_for(asyncio.shield(reader_task), timeout=10.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        reader_task.cancel()
                        await asyncio.gather(reader_task, return_exceptions=True)
                    except Exception:  # noqa: BLE001 - surface below via exit/result
                        logger.debug("Media output reader ended unexpectedly", exc_info=True)
                if not wait_task.done():
                    if getattr(process, "returncode", None) is None:
                        await terminate_process_group(
                            process,
                            pgid,
                            grace_seconds=self.cancel_grace_seconds,
                        )
                    wait_task.cancel()
                    await asyncio.gather(wait_task, return_exceptions=True)

            elapsed = round(time.monotonic() - started_monotonic, 3)
            if active.timeout_requested:
                raise JobTimedOut(
                    f"Media job timed out after {timeout_seconds:g}s and its process group was terminated"
                )
            if active.cancel_requested or self._shutdown_error:
                raise JobCancelled()
            if exit_code not in (0, None):
                tail = self._tail_text(active)
                raise CommandBuildError(
                    f"Media job exited with code {exit_code}" + (f":\n{tail}" if tail else "")
                )
            if exit_code is None:
                raise CommandBuildError("Media job exited without a return code")

            progress = progress_for_stage("postprocessing", progress, elapsed_s=elapsed)
            await self._set_status_and_progress(job_id, "postprocessing", progress, active)
            output = selection.output_descriptor()
            artifact_path = command.artifact_path
            if command.output_mode == "directory":
                artifact_path = await run_blocking(
                    _promote_directory_output,
                    command.output_dir or "",
                    artifact_path,
                    str(output.get("pattern") or "*"),
                )
            try:
                media_meta = await probe_artifact(
                    artifact_path,
                    output=output,
                    ffprobe_bin=self.ffprobe_bin,
                )
            except MediaProbeError as exc:
                raise CommandBuildError(f"output verification failed: {exc}") from exc
            artifact_abs = artifact_path
            relative = _relative_artifact_path(str(self.store.root), artifact_path)
            await run_blocking(
                self.store.update_artifact,
                job_id,
                relative,
                media_meta,
            )
            progress = progress_for_stage(
                "completed", progress, elapsed_s=round(time.monotonic() - started_monotonic, 3)
            )
            terminal_status = "completed"
            await run_blocking(
                self.store.update_job,
                job_id,
                status="completed",
                progress=progress,
                error=None,
                finished_at=utc_now(),
            )
            await self._publish_progress(job_id, progress)
        except JobCancelled:
            status = "failed" if self._shutdown_error else "cancelled"
            terminal_status = status
            terminal_error = self._shutdown_error or "Cancelled by user"
            if self._shutdown_error is None:
                await self._append_best_effort(log_path, terminal_error)
            progress = progress_for_stage(
                status, progress, elapsed_s=round(time.monotonic() - started_monotonic, 3)
            )
            await run_blocking(
                self.store.update_job,
                job_id,
                status=status,
                error=terminal_error,
                progress=progress,
                finished_at=utc_now(),
            )
            await self._publish_progress(job_id, progress)
        except JobTimedOut as exc:
            terminal_status = "failed"
            terminal_error = str(exc)
            await self._append_best_effort(log_path, terminal_error)
            progress = progress_for_stage(
                "failed", progress, elapsed_s=round(time.monotonic() - started_monotonic, 3)
            )
            await run_blocking(
                self.store.update_job,
                job_id,
                status="failed",
                error=terminal_error,
                progress=progress,
                finished_at=utc_now(),
            )
            await self._publish_progress(job_id, progress)
        except Exception as exc:  # noqa: BLE001 - every failure becomes a durable job error
            terminal_status = "failed"
            if isinstance(exc, (CommandBuildError, MediaParamValidationError, MediaProbeError)):
                detail = str(exc)
            else:
                logger.exception("Media job %s failed unexpectedly", job_id)
                detail = f"{type(exc).__name__}: {exc}"
            terminal_error = detail[-4000:]
            await self._append_best_effort(log_path, terminal_error)
            progress = progress_for_stage(
                "failed", progress, elapsed_s=round(time.monotonic() - started_monotonic, 3)
            )
            await run_blocking(
                self.store.update_job,
                job_id,
                status="failed",
                error=terminal_error,
                progress=progress,
                finished_at=utc_now(),
            )
            await self._publish_progress(job_id, progress)
        finally:
            if process is not None:
                try:
                    if getattr(process, "returncode", None) is None:
                        await terminate_process_group(
                            process,
                            int(active.pgid or 0),
                            grace_seconds=self.cancel_grace_seconds,
                        )
                except Exception:  # noqa: BLE001
                    logger.exception("Media job cleanup could not terminate child %s", job_id)
            if lease is not None:
                try:
                    leases = self.lease_manager()
                    await leases.release(lease)
                except Exception:  # noqa: BLE001 - release must never mask the job result
                    logger.exception("Could not release media GPU lease for %s", job_id)
            self._cancel_requested.discard(job_id)
            self._active = None
            try:
                final_row = await run_blocking(self.store.get_job, job_id)
                if final_row is not None:
                    await self._publish_done(job_id, final_row)
            except Exception:  # noqa: BLE001
                logger.exception("Could not publish terminal media event for %s", job_id)

    def _active_row(self, engine_id: str) -> Mapping[str, Any]:
        from backend.data_store import get_store

        try:
            return dict(get_store().get_active_engine_version(engine_id) or {})
        except Exception:  # noqa: BLE001
            return {}

    async def _consume_output(
        self,
        job_id: str,
        process: Any,
        *,
        active: ActiveJob,
        parser: ProgressParser,
        progress: dict[str, Any],
        log_path: str,
        started_monotonic: float,
    ) -> None:
        stream = getattr(process, "stdout", None)
        if stream is None:
            return
        last_db_progress = 0.0
        last_stage = str(progress.get("stage") or "")
        while True:
            raw = await stream.readline()
            if not raw:
                break
            if isinstance(raw, bytes):
                line = raw.decode("utf-8", "replace")
            else:
                line = str(raw)
            line = line.rstrip("\r\n")
            await _append_log_line(log_path, line)
            active.tail.append(line)
            await self._publish_log(job_id, line)
            elapsed = time.monotonic() - started_monotonic
            parsed = parser.parse(line, previous=progress, elapsed_s=elapsed)
            if parsed is not None:
                progress = parsed
                if parsed.get("stage") != last_stage or (
                    time.monotonic() - last_db_progress >= 0.25
                ):
                    await run_blocking(self.store.set_progress, job_id, progress)
                    last_db_progress = time.monotonic()
                    last_stage = str(parsed.get("stage") or "")
                await self._publish_progress(job_id, progress)

    def _tail_text(self, active: ActiveJob) -> str:
        lines = [line for line in active.tail if str(line).strip()]
        return "\n".join(lines[-20:])[-3000:]

    async def _ensure_channel(
        self, job_id: str, job: Mapping[str, Any], progress: Mapping[str, Any]
    ) -> None:
        ensure = getattr(self.events, "ensure", None)
        if callable(ensure):
            ensure(job_id, progress=dict(progress))

    async def _update_progress(
        self, job_id: str, progress: Mapping[str, Any], active: ActiveJob
    ) -> None:
        progress = progress_for_stage(
            str(progress.get("stage") or "evicting_gpus"),
            progress,
            elapsed_s=max(0.0, time.monotonic() - active.started_monotonic),
        )
        await run_blocking(self.store.set_progress, job_id, dict(progress))
        await self._publish_progress(job_id, progress)

    async def _set_status_and_progress(
        self,
        job_id: str,
        status: str,
        progress: Mapping[str, Any],
        active: ActiveJob,
    ) -> None:
        progress = dict(progress)
        progress["elapsed_s"] = round(max(0.0, time.monotonic() - active.started_monotonic), 3)
        await run_blocking(self.store.update_job, job_id, status=status, progress=progress)
        await self._publish_progress(job_id, progress)

    async def _publish_progress(self, job_id: str, progress: Mapping[str, Any]) -> None:
        publisher = getattr(self.events, "publish_progress", None)
        if callable(publisher):
            try:
                publisher(job_id, dict(progress))
            except Exception:  # noqa: BLE001 - event fan-out must not fail the job
                logger.debug("Could not publish media progress for %s", job_id, exc_info=True)

    async def _publish_log(self, job_id: str, line: str) -> None:
        publisher = getattr(self.events, "publish_log", None)
        if callable(publisher):
            try:
                result = publisher(job_id, line, ts=time.time())
                if asyncio.iscoroutine(result):
                    await result
            except TypeError:
                try:
                    result = publisher(job_id, line)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:  # noqa: BLE001
                    logger.debug("Could not publish media log for %s", job_id, exc_info=True)
            except Exception:  # noqa: BLE001
                logger.debug("Could not publish media log for %s", job_id, exc_info=True)

    async def _publish_done(self, job_id: str, job: Mapping[str, Any]) -> None:
        try:
            payload = self._serialize_job(dict(job))
        except Exception:  # noqa: BLE001
            payload = dict(job)
        publisher = getattr(self.events, "publish_done", None)
        if callable(publisher):
            try:
                result = publisher(job_id, payload)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # noqa: BLE001
                logger.debug("Could not publish media done for %s", job_id, exc_info=True)

    async def _append_best_effort(self, log_path: str, line: str) -> None:
        try:
            await _append_log_line(log_path, line)
        except Exception:  # noqa: BLE001
            pass
        if self._active is not None:
            self._active.tail.append(line)
            await self._publish_log(self._active.job_id, line)


def _ensure_log_file(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n"):
        pass


__all__ = [
    "CANCEL_GRACE_SECONDS",
    "ActiveJob",
    "JobCancelled",
    "JobTimedOut",
    "MediaJobRunner",
    "reap_orphan_process_group",
    "terminate_process_group",
    "utc_now",
]
