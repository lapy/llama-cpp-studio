"""Durable SQLite state and job-folder paths for generic media jobs.

All public methods are synchronous and may block on SQLite or filesystem work;
callers on the API event loop must dispatch them through
``backend.concurrency.run_blocking``.  Every operation opens its own short-lived
SQLite connection (WAL, ``synchronous=FULL``, a busy timeout) so threads never
share a connection, and state transitions use explicit ``BEGIN IMMEDIATE``
transactions.  ``claim_next_queued`` and ``cancel_queued`` are each a single
transaction, so a queued job can never be both claimed and cancelled by racing
callers.

The store is engine-agnostic: kinds, presets, GPU profiles and parameter
payloads are opaque values owned by the manifest and service layers.  Root is
the media data directory (``<STUDIO_DATA_DIR>/media``)::

    <root>/media_jobs.sqlite3
    <root>/jobs/<job_id>/{request.json,run.log,<artifact>}
    <root>/assets/<asset_id>.<ext>
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel

from .contracts import (
    ACTIVE_JOB_STATUSES,
    JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
    format_utc,
    normalize_progress,
    utc_now,
)

#: Directory/file names inside the media data root (see the contract document).
JOB_DB_NAME = "media_jobs.sqlite3"
JOBS_DIRNAME = "jobs"
ASSETS_DIRNAME = "assets"
REQUEST_FILENAME = "request.json"
LOG_FILENAME = "run.log"

#: Public URL prefixes for job artifacts and the job event stream.
ARTIFACT_URL_PREFIX = "/api/media/artifacts"
EVENTS_URL_PREFIX = "/api/media/jobs"

#: Exact error recorded for rows that were active when the gateway stopped.
INTERRUPTED_ERROR = "Gateway restarted during execution"

#: UUID hex job ids are the only ids accepted by path-taking methods.
JOB_ID_PATTERN = re.compile(r"[0-9a-f]{32}")

_SQLITE_TIMEOUT_SECONDS = 10.0
_BUSY_TIMEOUT_MS = 10000

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS media_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    preset_id TEXT NOT NULL,
    engine_id TEXT NOT NULL,
    gpu_profile TEXT NOT NULL,
    params_json TEXT NOT NULL,
    pid INTEGER,
    pgid INTEGER,
    progress_json TEXT,
    artifact_path TEXT,
    media_meta_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_media_jobs_created_at
    ON media_jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_media_jobs_kind_created_at
    ON media_jobs(kind, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_media_jobs_status_created_at
    ON media_jobs(status, created_at DESC);
"""

#: Raw database columns in schema order; ``job_to_dict`` always emits all of them.
_RAW_COLUMNS: tuple[str, ...] = (
    "id",
    "kind",
    "status",
    "preset_id",
    "engine_id",
    "gpu_profile",
    "params_json",
    "pid",
    "pgid",
    "progress_json",
    "artifact_path",
    "media_meta_json",
    "error",
    "created_at",
    "started_at",
    "finished_at",
)

#: Columns ``update_job`` may write.  ``id`` and ``created_at`` are immutable.
_UPDATE_COLUMNS = frozenset(_RAW_COLUMNS) - {"id", "created_at"}
#: Convenience aliases accepted by ``update_job`` beside the raw column names.
_UPDATE_ALIASES: dict[str, str] = {
    "params": "params_json",
    "progress": "progress_json",
    "media_meta": "media_meta_json",
}

_UNSET = object()


# --------------------------------------------------------------------------- #
# Errors and small validators
# --------------------------------------------------------------------------- #


class MediaStoreError(Exception):
    """Base error for media job persistence failures (HTTP 500 by default)."""

    status_code = 500


class JobNotFoundError(MediaStoreError):
    """The requested job does not exist in the durable store (HTTP 404)."""

    status_code = 404

    def __init__(self, job_id: Any = "") -> None:
        super().__init__(f"Media job not found: {job_id}")


class InvalidJobIdError(JobNotFoundError, ValueError):
    """A job id is not 32 lowercase hex digits; path methods reject it (HTTP 404)."""

    def __init__(self, job_id: Any = "") -> None:
        MediaStoreError.__init__(self, f"Invalid media job id: {job_id!r}")


class JobActiveError(MediaStoreError):
    """A non-terminal job cannot be deleted (HTTP 409)."""

    status_code = 409

    def __init__(self, job_id: str, status: str = "") -> None:
        self.status = status
        suffix = f" (status={status})" if status else ""
        super().__init__(f"Media job is still active and cannot be deleted: {job_id}{suffix}")


def validate_job_id(job_id: Any) -> str:
    """Return ``job_id`` when it is a safe UUID hex id, else raise ``InvalidJobIdError``."""
    if not isinstance(job_id, str) or JOB_ID_PATTERN.fullmatch(job_id) is None:
        raise InvalidJobIdError(job_id)
    return job_id


def _check_status(status: Any) -> str:
    if not isinstance(status, str) or status not in JOB_STATUSES:
        raise ValueError(f"Unknown media job status: {status!r}")
    return status


def _require_text(field: str, value: Any, *, max_length: int | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if max_length is not None and len(value) > max_length:
        raise ValueError(f"{field} must be at most {max_length} characters")
    return value


def _json_object_text(field: str, value: Any, *, allow_null: bool) -> str | None:
    """Serialize/validate a JSON-object column value (mapping, model or JSON text)."""
    if value is None:
        if allow_null:
            return None
        raise ValueError(f"{field} cannot be null")
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must contain valid JSON") from exc
        if parsed is None and allow_null:
            # JSON ``null`` is the text spelling of a SQL NULL for nullable columns.
            return None
        if not isinstance(parsed, dict):
            raise ValueError(f"{field} must encode a JSON object")
        # Preserve caller-supplied JSON text byte-for-byte; it is already valid.
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a JSON object, mapping or JSON string")
    try:
        document = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} is not JSON serializable: {exc}") from exc
    return document


def _coerce_timestamp(field: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return format_utc(value)
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"{field} must be an ISO timestamp string or null")


def _decode_json_object(raw: Any, fallback: Any) -> Any:
    """Decode a stored JSON object, falling back safely for missing/corrupt text."""
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw:
        return fallback
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return fallback
    return parsed if isinstance(parsed, dict) else fallback


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- #
# Row serialization
# --------------------------------------------------------------------------- #


def job_to_dict(row: sqlite3.Row | Mapping[str, Any]) -> dict[str, Any]:
    """Serialize a ``media_jobs`` row for the API and worker layers.

    Every raw database column is preserved (``id``, ``kind``, ``status``,
    ``preset_id``, ``engine_id``, ``gpu_profile``, ``params_json``, ``pid``,
    ``pgid``, ``progress_json``, ``artifact_path``, ``media_meta_json``,
    ``error``, ``created_at``, ``started_at``, ``finished_at``) beside the
    parsed ``params``, ``progress`` and ``media_meta`` convenience fields, the
    ``artifact_url`` (only when an artifact is recorded) and ``events_url``.

    ``gpu_profile_label`` is intentionally absent: it comes from the manifest
    and is added by the service.  ``progress`` is always a complete progress
    object (missing standard fields take their defaults).
    """
    data = dict(row)
    job: dict[str, Any] = {column: data.get(column) for column in _RAW_COLUMNS}
    job["params"] = _decode_json_object(data.get("params_json"), {})
    job["progress"] = normalize_progress(_decode_json_object(data.get("progress_json"), None))
    job["media_meta"] = _decode_json_object(data.get("media_meta_json"), None)
    artifact_path = job.get("artifact_path")
    job["artifact_url"] = (
        f"{ARTIFACT_URL_PREFIX}/{job['id']}"
        if isinstance(artifact_path, str) and artifact_path
        else None
    )
    job["events_url"] = f"{EVENTS_URL_PREFIX}/{job['id']}/events"
    return job


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #


class MediaJobStore:
    """Synchronous SQLite + job-folder persistence for media jobs.

    ``root`` is the media data directory.  Construction creates ``jobs/`` and
    ``assets/`` and the SQLite schema; ``initialize`` is idempotent and may be
    called explicitly at startup instead.  No state is cached in memory: every
    read reflects the current database, so a fresh instance after a gateway
    restart sees the same rows.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        try:
            raw_root = os.fspath(root)
        except TypeError as exc:
            raise ValueError("Media job store root is required") from exc
        if not isinstance(raw_root, str) or not raw_root.strip():
            raise ValueError("Media job store root must be a non-empty path")
        self.root = Path(raw_root).expanduser().resolve()
        self.jobs_dir = self.root / JOBS_DIRNAME
        self.assets_dir = self.root / ASSETS_DIRNAME
        self.db_path = self.root / JOB_DB_NAME
        self._lock = threading.RLock()
        self._initialized = False
        self.initialize()

    # -- lifecycle ---------------------------------------------------------

    def initialize(self) -> None:
        """Create the root directories, database, table and indexes (idempotent)."""
        with self._lock:
            if self._initialized:
                return
            self.root.mkdir(parents=True, exist_ok=True)
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            self.assets_dir.mkdir(parents=True, exist_ok=True)
            # Resolve after creation so containment checks compare canonical
            # paths even when an operator symlinks the data root.
            self.jobs_dir = self.jobs_dir.resolve()
            self.assets_dir = self.assets_dir.resolve()
            conn = sqlite3.connect(str(self.db_path), timeout=_SQLITE_TIMEOUT_SECONDS)
            try:
                conn.execute("PRAGMA busy_timeout = 10000")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=FULL")
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()
            self._initialized = True

    def close(self) -> None:
        """Release resources.

        Connections are opened per operation and closed before returning, so
        there is no long-lived handle to release; the method exists so callers
        can treat the store like other managed resources.
        """

    def __enter__(self) -> MediaJobStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    # -- connections -------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        if not self._initialized:
            self.initialize()
        conn = sqlite3.connect(
            str(self.db_path), timeout=_SQLITE_TIMEOUT_SECONDS, isolation_level=None
        )
        conn.row_factory = sqlite3.Row
        # These pragmas are per-connection; WAL itself is persistent and was
        # enabled by initialize().
        conn.execute("PRAGMA busy_timeout = 10000")
        conn.execute("PRAGMA synchronous=FULL")
        return conn

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.rollback()
                raise
            else:
                conn.commit()
        finally:
            conn.close()

    # -- job state ---------------------------------------------------------

    def create_job(
        self,
        preset_id: str,
        kind: str,
        engine_id: str,
        gpu_profile: str,
        params: Mapping[str, Any],
        *,
        job_id: str | None = None,
        status: str = "queued",
    ) -> dict[str, Any]:
        """Insert a job row and return its serialized form.

        ``params`` is persisted as the complete resolved payload (prompt,
        reference asset ids and manifest parameter values).  A caller-provided
        ``job_id`` must be 32 lowercase hex digits; otherwise a UUID hex id is
        generated.  The job folder is created lazily by :meth:`job_dir`.
        """
        resolved_id = uuid.uuid4().hex if job_id is None else validate_job_id(job_id)
        resolved_status = _check_status(status)
        resolved_preset = _require_text("preset_id", preset_id, max_length=128)
        resolved_kind = _require_text("kind", kind)
        resolved_engine = _require_text("engine_id", engine_id)
        resolved_profile = _require_text("gpu_profile", gpu_profile, max_length=128)
        if isinstance(params, BaseModel):
            params = params.model_dump(mode="json")
        if not isinstance(params, Mapping):
            raise ValueError("params must be a mapping")
        params_json = _json_object_text("params_json", params, allow_null=False)
        assert params_json is not None  # allow_null=False never returns None
        created_at = utc_now()
        try:
            with self._write() as conn:
                conn.execute(
                    "INSERT INTO media_jobs (id, kind, status, preset_id, engine_id, "
                    "gpu_profile, params_json, pid, pgid, progress_json, artifact_path, "
                    "media_meta_json, error, created_at, started_at, finished_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, ?, NULL, NULL)",
                    (
                        resolved_id,
                        resolved_kind,
                        resolved_status,
                        resolved_preset,
                        resolved_engine,
                        resolved_profile,
                        params_json,
                        created_at,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM media_jobs WHERE id = ?", (resolved_id,)
                ).fetchone()
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Media job already exists: {resolved_id}") from exc
        return job_to_dict(row)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return the normalized job dict, or ``None`` when absent or malformed."""
        if not isinstance(job_id, str) or JOB_ID_PATTERN.fullmatch(job_id) is None:
            return None
        with self._read() as conn:
            row = conn.execute("SELECT * FROM media_jobs WHERE id = ?", (job_id,)).fetchone()
        return job_to_dict(row) if row is not None else None

    def list_jobs(
        self,
        kind: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List jobs newest first, optionally filtered, plus the unfiltered-by-page total.

        The route layer enforces ``1 <= limit <= 100``; the store accepts any
        positive limit so internal callers can page larger sets.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        filters: list[str] = []
        values: list[Any] = []
        if kind is not None and kind != "":
            filters.append("kind = ?")
            values.append(str(kind))
        if status is not None and status != "":
            filters.append("status = ?")
            values.append(str(status))
        where = (" WHERE " + " AND ".join(filters)) if filters else ""
        with self._read() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM media_jobs{where}", values).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM media_jobs{where} ORDER BY created_at DESC, rowid DESC "
                "LIMIT ? OFFSET ?",
                (*values, limit, offset),
            ).fetchall()
        return [job_to_dict(row) for row in rows], int(total)

    def claim_next_queued(self) -> dict[str, Any] | None:
        """Atomically claim the oldest queued job (``evicting_gpus`` + ``started_at``).

        The select and update share one ``BEGIN IMMEDIATE`` transaction, so two
        workers or threads can never claim the same row.  Returns ``None`` when
        no job is queued.
        """
        with self._write() as conn:
            row = conn.execute(
                "SELECT id FROM media_jobs WHERE status = 'queued' "
                "ORDER BY created_at ASC, rowid ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            job_id = row["id"]
            conn.execute(
                "UPDATE media_jobs SET status = 'evicting_gpus', started_at = ? "
                "WHERE id = ? AND status = 'queued'",
                (utc_now(), job_id),
            )
            claimed = conn.execute("SELECT * FROM media_jobs WHERE id = ?", (job_id,)).fetchone()
        return job_to_dict(claimed)

    def cancel_queued(self, job_id: str) -> dict[str, Any] | None:
        """Atomically cancel a job that is still ``queued``.

        ``UPDATE ... WHERE id = ? AND status = 'queued'`` cannot race
        :meth:`claim_next_queued`: exactly one of the two transitions wins.
        Returns the cancelled row (``status="cancelled"``, ``finished_at`` set)
        or ``None`` when the job is missing or no longer queued.
        """
        job_id = validate_job_id(job_id)
        with self._write() as conn:
            cursor = conn.execute(
                "UPDATE media_jobs SET status = 'cancelled', finished_at = ? "
                "WHERE id = ? AND status = 'queued'",
                (utc_now(), job_id),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM media_jobs WHERE id = ?", (job_id,)).fetchone()
        return job_to_dict(row) if row is not None else None

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        """Update allowlisted columns and return the refreshed job dict.

        Accepted names are every ``media_jobs`` column except ``id`` and
        ``created_at``, plus the aliases ``params``/``progress``/``media_meta``
        for their ``*_json`` columns.  JSON columns accept a mapping, a Pydantic
        model or a valid JSON-object string (strings are stored verbatim).
        Setting a terminal ``status`` without ``finished_at`` stamps it once
        when the row has no finish time yet.  Unknown fields, invalid values
        and unknown job ids raise.
        """
        job_id = validate_job_id(job_id)
        updates: dict[str, Any] = {}
        for name, value in fields.items():
            column = _UPDATE_ALIASES.get(name, name)
            if column not in _UPDATE_COLUMNS:
                raise ValueError(f"Unsupported media job field: {name}")
            if column in updates:
                raise ValueError(f"Duplicate media job field: {name}")
            updates[column] = self._coerce_update_value(column, value, job_id=job_id)
        with self._write() as conn:
            current = conn.execute("SELECT * FROM media_jobs WHERE id = ?", (job_id,)).fetchone()
            if current is None:
                raise JobNotFoundError(job_id)
            if not updates:
                return job_to_dict(current)
            if (
                "status" in updates
                and updates["status"] in TERMINAL_JOB_STATUSES
                and "finished_at" not in updates
                and current["finished_at"] is None
            ):
                updates["finished_at"] = utc_now()
            assignments = ", ".join(f"{column} = ?" for column in updates)
            conn.execute(
                f"UPDATE media_jobs SET {assignments} WHERE id = ?",
                (*updates.values(), job_id),
            )
            row = conn.execute("SELECT * FROM media_jobs WHERE id = ?", (job_id,)).fetchone()
        return job_to_dict(row)

    def set_status(self, job_id: str, status: str, **fields: Any) -> dict[str, Any]:
        """Transition a job to ``status`` (terminal statuses stamp ``finished_at``).

        Extra keyword fields are forwarded to :meth:`update_job`, so e.g.
        ``set_status(job_id, "failed", error="...")`` records the failure in
        one atomic update.
        """
        job_id = validate_job_id(job_id)
        _check_status(status)
        return self.update_job(job_id, status=status, **fields)

    def set_progress(self, job_id: str, progress: Mapping[str, Any] | BaseModel) -> dict[str, Any]:
        """Replace the job's latest progress snapshot and return the updated job.

        The payload is the complete latest progress object (missing standard
        fields are filled when the job is read back).
        """
        job_id = validate_job_id(job_id)
        if isinstance(progress, BaseModel):
            payload: Mapping[str, Any] = progress.model_dump(mode="json")
        elif isinstance(progress, Mapping):
            payload = progress
        else:
            raise ValueError("progress must be a mapping or MediaProgress model")
        return self.update_job(job_id, progress_json=payload)

    def mark_interrupted_on_startup(self) -> list[dict[str, Any]]:
        """Fail rows left in an active phase by a previous gateway process.

        ``evicting_gpus``, ``running`` and ``postprocessing`` rows become
        ``failed`` with ``error="Gateway restarted during execution"`` and a
        ``finished_at`` stamp.  Original ``pid``/``pgid``/``started_at`` are
        preserved so the caller can reap still-live process groups.  Queued
        jobs stay queued to be picked up after startup.  Returns the updated
        rows oldest first (empty when nothing needed recovery).
        """
        placeholders = ", ".join("?" for _ in ACTIVE_JOB_STATUSES)
        with self._write() as conn:
            rows = conn.execute(
                f"SELECT * FROM media_jobs WHERE status IN ({placeholders}) "
                "ORDER BY created_at ASC, rowid ASC",
                ACTIVE_JOB_STATUSES,
            ).fetchall()
            if not rows:
                return []
            finished_at = utc_now()
            for row in rows:
                conn.execute(
                    "UPDATE media_jobs SET status = 'failed', error = ?, finished_at = ? "
                    "WHERE id = ?",
                    (INTERRUPTED_ERROR, finished_at, row["id"]),
                )
            id_placeholders = ", ".join("?" for _ in rows)
            recovered = conn.execute(
                f"SELECT * FROM media_jobs WHERE status = 'failed' AND error = ? "
                f"AND finished_at = ? AND id IN ({id_placeholders}) "
                "ORDER BY created_at ASC, rowid ASC",
                (INTERRUPTED_ERROR, finished_at, *[row["id"] for row in rows]),
            ).fetchall()
        return [job_to_dict(row) for row in recovered]

    def delete_job(self, job_id: str) -> bool:
        """Delete a terminal job row and its folder safely under the jobs root.

        Returns ``False`` when the job does not exist.  Raises
        :class:`JobActiveError` (HTTP 409) for a queued or active job; an
        unknown job id raises :class:`InvalidJobIdError`.  The folder is
        removed before the row so a failed removal leaves a retryable row.
        """
        job_id = validate_job_id(job_id)
        with self._lock:
            with self._read() as conn:
                row = conn.execute(
                    "SELECT status FROM media_jobs WHERE id = ?", (job_id,)
                ).fetchone()
            if row is None:
                return False
            if row["status"] not in TERMINAL_JOB_STATUSES:
                raise JobActiveError(job_id, row["status"])
            self._remove_job_dir(job_id)
            with self._write() as conn:
                deleted = conn.execute("DELETE FROM media_jobs WHERE id = ?", (job_id,)).rowcount
            return deleted > 0

    # -- artifact bookkeeping ---------------------------------------------

    def update_artifact(
        self,
        job_id: str,
        artifact_path: Any = _UNSET,
        media_meta: Any = _UNSET,
    ) -> dict[str, Any]:
        """Record the promoted artifact and/or its parsed media metadata.

        ``artifact_path`` may be absolute inside the jobs root, relative to the
        media root (``jobs/<id>/output.mp4``), relative to the job folder
        (``<id>/output.mp4``) or a bare filename; it is normalized to a
        jobs-root-relative POSIX path before storage.  ``media_meta`` accepts a
        mapping, ``None`` (clear) or a JSON-object string.
        """
        job_id = validate_job_id(job_id)
        fields: dict[str, Any] = {}
        if artifact_path is not _UNSET:
            fields["artifact_path"] = artifact_path
        if media_meta is not _UNSET:
            fields["media_meta_json"] = media_meta
        return self.update_job(job_id, **fields)

    def artifact_abs_path(self, job: Mapping[str, Any] | str) -> Path | None:
        """Resolve a job's stored ``artifact_path`` to an absolute path.

        Accepts a job dict (as returned by :meth:`get_job`) or a job id.  Returns
        ``None`` when no artifact is recorded; raises ``ValueError`` when the
        stored relative path escapes the jobs root and ``JobNotFoundError`` for
        an unknown job id.
        """
        if isinstance(job, str):
            validate_job_id(job)
            stored = self.get_job(job)
            if stored is None:
                raise JobNotFoundError(job)
            relative = stored.get("artifact_path")
        elif isinstance(job, Mapping):
            relative = job.get("artifact_path")
        else:
            raise TypeError("job must be a job dict or a job id")
        return self._artifact_path_from_storage(relative)

    def _artifact_path_from_storage(self, relative: Any) -> Path | None:
        if relative is None or relative == "":
            return None
        if not isinstance(relative, str) or "\x00" in relative:
            raise ValueError("artifact_path must be a relative path string")
        posix = relative.replace("\\", "/")
        pure = PurePosixPath(posix)
        if pure.is_absolute() or re.match(r"^[A-Za-z]:", posix):
            raise ValueError("artifact_path must be relative to the media root")
        candidate = (self.root / pure).resolve()
        if candidate == self.jobs_dir or not _is_within(candidate, self.jobs_dir):
            raise ValueError("artifact_path escapes the media jobs directory")
        return candidate

    # -- job folder paths --------------------------------------------------

    def job_dir(self, job_id: str) -> Path:
        """Return (creating if needed) the validated ``jobs/<job_id>`` folder."""
        job_id = validate_job_id(job_id)
        folder = self.jobs_dir / job_id
        resolved = folder.resolve()
        if resolved == self.jobs_dir or not _is_within(resolved, self.jobs_dir):
            raise MediaStoreError(f"Media job directory escapes the jobs root: {job_id}")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def job_paths(self, job_id: str) -> dict[str, Path]:
        """Return the job folder and its ``request.json``/``run.log`` paths."""
        folder = self.job_dir(job_id)
        request = folder / REQUEST_FILENAME
        log = folder / LOG_FILENAME
        return {
            "dir": folder,
            "request": request,
            "log": log,
            "request_path": request,
            "log_path": log,
        }

    def request_path(self, job_id: str) -> Path:
        """Return ``jobs/<job_id>/request.json`` (creating the job folder)."""
        return self.job_dir(job_id) / REQUEST_FILENAME

    def log_path(self, job_id: str) -> Path:
        """Return ``jobs/<job_id>/run.log`` (creating the job folder)."""
        return self.job_dir(job_id) / LOG_FILENAME

    def _remove_job_dir(self, job_id: str) -> None:
        """Remove a job folder without ever following a symlink out of the root."""
        folder = self.jobs_dir / job_id
        if not os.path.lexists(folder):
            return
        if folder.is_symlink():
            folder.unlink()
            return
        resolved = folder.resolve()
        if resolved == self.jobs_dir or not _is_within(resolved, self.jobs_dir):
            raise InvalidJobIdError(job_id)
        if folder.is_dir():
            shutil.rmtree(folder)
        else:
            folder.unlink()

    # -- update value coercion --------------------------------------------

    def _normalize_artifact_storage_path(self, job_id: str, value: Any) -> str | None:
        """Normalize any supported artifact path spelling to ``jobs/<id>/...``."""
        if value is None:
            return None
        if not isinstance(value, (str, os.PathLike)):
            raise ValueError("artifact_path must be a path string or null")
        raw = os.fspath(value)
        if not isinstance(raw, str):
            raise ValueError("artifact_path must be a string path")
        if not raw.strip():
            return None
        if "\x00" in raw:
            raise ValueError("artifact_path must not contain NUL bytes")
        posix = raw.replace("\\", "/")
        if PurePosixPath(posix).is_absolute() or re.match(r"^[A-Za-z]:", posix):
            candidate = Path(raw).resolve()
        else:
            parts = [part for part in PurePosixPath(posix).parts if part not in ("", ".")]
            if not parts or any(part == ".." for part in parts):
                raise ValueError("artifact_path must stay inside the media jobs directory")
            if parts[0] == JOBS_DIRNAME:
                candidate = self.root.joinpath(*parts).resolve()
            elif parts[0] == job_id:
                candidate = self.jobs_dir.joinpath(*parts).resolve()
            else:
                candidate = self.jobs_dir.joinpath(job_id, *parts).resolve()
        if candidate == self.jobs_dir or not _is_within(candidate, self.jobs_dir):
            raise ValueError("artifact_path must stay inside the media jobs directory")
        return candidate.relative_to(self.root).as_posix()

    def _coerce_update_value(self, column: str, value: Any, *, job_id: str) -> Any:
        if column == "status":
            return _check_status(value)
        if column == "params_json":
            return _json_object_text("params_json", value, allow_null=False)
        if column == "progress_json":
            return _json_object_text("progress_json", value, allow_null=True)
        if column == "media_meta_json":
            return _json_object_text("media_meta_json", value, allow_null=True)
        if column == "artifact_path":
            return self._normalize_artifact_storage_path(job_id, value)
        if column in ("kind", "engine_id"):
            return _require_text(column, value)
        if column in ("preset_id", "gpu_profile"):
            return _require_text(column, value, max_length=128)
        if column == "error":
            if value is not None and not isinstance(value, str):
                raise ValueError("error must be a string or null")
            return value
        if column in ("pid", "pgid"):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"{column} must be an integer or null")
            return value
        if column in ("started_at", "finished_at"):
            return _coerce_timestamp(column, value)
        raise ValueError(f"Unsupported media job field: {column}")


__all__ = [
    "ACTIVE_JOB_STATUSES",
    "ARTIFACT_URL_PREFIX",
    "ASSETS_DIRNAME",
    "EVENTS_URL_PREFIX",
    "INTERRUPTED_ERROR",
    "JOBS_DIRNAME",
    "JOB_DB_NAME",
    "JOB_ID_PATTERN",
    "JOB_STATUSES",
    "LOG_FILENAME",
    "REQUEST_FILENAME",
    "TERMINAL_JOB_STATUSES",
    "InvalidJobIdError",
    "JobActiveError",
    "JobNotFoundError",
    "MediaJobStore",
    "MediaStoreError",
    "job_to_dict",
    "utc_now",
    "validate_job_id",
]
