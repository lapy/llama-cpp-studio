"""Persisted audio results for the unified Media gallery.

Every audio-producing engine/task persists its output through this store, so the
Gallery can list, play (HTTP Range), download and delete generated audio without
knowing which engine produced it.  The store is deliberately engine-agnostic:
labels, task names, model identifiers and request input are opaque metadata
supplied by the caller.

Layout below the media data root (``<STUDIO_DATA_DIR>/media``)::

    <root>/audio_results.sqlite3     SQLite table ``media_audio_results``
    <root>/audio/<id>.<ext>          one durable file per result

All public methods are synchronous and may block on SQLite or file I/O; API
callers on the event loop must dispatch them through
``backend.concurrency.run_blocking``.  Every operation opens its own short-lived
SQLite connection (WAL, ``synchronous=FULL`` and a busy timeout) so threads
never share a connection.  Files are written to a unique temporary file in the
audio directory, fsynced and published with :func:`os.replace`; a failure
cleans up the temporary file (and any published file if the row insert fails).

The result dict returned by the store is the public API payload (see
:class:`AudioResultResponse`) plus ``artifact_path``, the media-root-relative
path recorded in the row.  The HTTP response model drops that internal field.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import struct
import threading
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .contracts import utc_now

# --------------------------------------------------------------------------- #
# Public constants
# --------------------------------------------------------------------------- #

#: SQLite database file and table owned by this store (inside the media root).
AUDIO_RESULT_DB_NAME = "audio_results.sqlite3"
AUDIO_RESULT_TABLE = "media_audio_results"
#: Directory (inside the media root) holding ``<id>.<ext>`` audio files.
AUDIO_DIRNAME = "audio"
#: Public URL prefix for result metadata; the audio bytes live at ``<prefix>/<id>/audio``.
AUDIO_RESULT_URL_PREFIX = "/api/media/audio-results"

#: Inclusive maximum accepted upload size: 256 MiB.
MAX_AUDIO_RESULT_BYTES = 256 * 1024 * 1024
#: Default label when the caller does not supply one.
DEFAULT_AUDIO_LABEL = "Audio"

MAX_AUDIO_RESULT_LABEL_LENGTH = 200
MAX_AUDIO_RESULT_FILENAME_LENGTH = 200
MAX_AUDIO_RESULT_METADATA_LENGTH = 256
MAX_AUDIO_RESULT_PROMPT_LENGTH = 200_000
MAX_AUDIO_RESULT_INPUT_BYTES = 1024 * 1024

#: Audio result ids are bare UUID4 hex strings: 32 lowercase hex digits.
AUDIO_RESULT_ID_PATTERN = re.compile(r"[0-9a-f]{32}")

_SQLITE_TIMEOUT_SECONDS = 10.0
_BUSY_TIMEOUT_MS = 10000

_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS {AUDIO_RESULT_TABLE} (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    duration_s REAL,
    model_id TEXT NOT NULL DEFAULT '',
    model_label TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL DEFAULT '',
    task_label TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    input_json TEXT,
    sample_rate INTEGER,
    channels INTEGER,
    artifact_path TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_audio_results_created_at
    ON {AUDIO_RESULT_TABLE}(created_at DESC);
"""

_INSERT_COLUMNS: tuple[str, ...] = (
    "id",
    "label",
    "filename",
    "mime_type",
    "size_bytes",
    "duration_s",
    "model_id",
    "model_label",
    "task",
    "task_label",
    "prompt",
    "input_json",
    "sample_rate",
    "channels",
    "artifact_path",
    "created_at",
)

#: Canonical extension -> canonical MIME type.  These are the only extensions
#: ever stored on disk; aliases below are normalized to the canonical spelling.
_CANONICAL_AUDIO_MIME: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "m4b": "audio/mp4",
    "aac": "audio/aac",
    "webm": "audio/webm",
    "mka": "audio/x-matroska",
    "aif": "audio/aiff",
    "aiff": "audio/aiff",
    "amr": "audio/amr",
    "caf": "audio/x-caf",
    "pcm": "audio/pcm",
    "wma": "audio/x-ms-wma",
}
#: Safe audio extensions accepted for the ``audio/*`` content-type fallback.
_AUDIO_EXTENSION_ALIASES: dict[str, str] = {
    "wav": "wav",
    "wave": "wav",
    "mp3": "mp3",
    "ogg": "ogg",
    "oga": "ogg",
    "opus": "opus",
    "flac": "flac",
    "m4a": "m4a",
    "m4b": "m4b",
    "aac": "aac",
    "webm": "webm",
    "weba": "webm",
    "mka": "mka",
    "aif": "aif",
    "aiff": "aiff",
    "amr": "amr",
    "caf": "caf",
    "pcm": "pcm",
    "wma": "wma",
}
_AUDIO_CONTENT_TYPE_PATTERN = re.compile(r"audio/[a-z0-9][a-z0-9!#$&^_.+-]{0,63}")
_FILENAME_FORBIDDEN = re.compile(r'[\x00-\x1f\x7f<>:"|?*]')
_TEXT_HEAD_BYTES = 4096
_TEXT_PREFIXES: tuple[bytes, ...] = (
    b"<!doctype",
    b"<html",
    b"<head",
    b"<body",
    b"<script",
    b"<svg",
    b"<?xml",
    b"<!--",
)
_OTHER_FORMAT_MAGIC: tuple[bytes, ...] = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"%PDF-",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"\x1f\x8b",
    b"7z\xbc\xaf\x27\x1c",
    b"II*\x00",
    b"MM\x00*",
)

_MP3_LAYER_MASK = 0x06
_MP3_VERSION_MASK = 0x18
_MP3_SYNC_MASK = 0xE0


# --------------------------------------------------------------------------- #
# Errors (routes map ``status_code`` directly to HTTP responses)
# --------------------------------------------------------------------------- #


class AudioResultError(Exception):
    """Base error for audio result persistence failures (HTTP 500 by default)."""

    status_code = 500


class AudioResultValidationError(AudioResultError, ValueError):
    """The upload, id or supplied metadata is invalid or unsafe (HTTP 400)."""

    status_code = 400


class AudioResultTooLargeError(AudioResultValidationError):
    """The upload exceeds :data:`MAX_AUDIO_RESULT_BYTES` (HTTP 413)."""

    status_code = 413


class AudioResultNotFoundError(AudioResultError):
    """No stored audio result matches the requested id (HTTP 404)."""

    status_code = 404


# --------------------------------------------------------------------------- #
# Pydantic response models
# --------------------------------------------------------------------------- #


class AudioResultResponse(BaseModel):
    """Public JSON representation of one persisted audio result.

    The store also knows the media-root-relative ``artifact_path``; it is a
    storage detail and is intentionally omitted from the API contract.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    kind: Literal["audio"] = "audio"
    label: str
    filename: str
    mime_type: str
    size: int
    duration_s: float | None = None
    model_id: str = ""
    model_label: str = ""
    task: str = ""
    task_label: str = ""
    prompt: str = ""
    input: dict[str, Any] | None = None
    sample_rate: int | None = None
    channels: int | None = None
    created_at: str
    url: str


class AudioResultListResponse(BaseModel):
    """Body of ``GET /api/media/audio-results`` (newest first)."""

    model_config = ConfigDict(extra="ignore")

    items: list[AudioResultResponse] = []
    total: int = 0
    limit: int = 50
    offset: int = 0


# --------------------------------------------------------------------------- #
# Type detection, filename sanitizing and WAV header parsing
# --------------------------------------------------------------------------- #


def sniff_audio_type(data: bytes) -> tuple[str, str] | None:
    """Return canonical ``(extension, mime_type)`` from audio magic bytes, else ``None``.

    Recognized containers: WAV (``RIFF``/``WAVE``), MP3 (``ID3`` tag or an MPEG
    audio frame sync), Ogg (``OggS``), FLAC (``fLaC``), M4A/AAC (ISO-BMFF
    ``ftyp`` box) and WebM/Matroska (EBML).  Only the signature is inspected;
    the payload is not decoded.
    """
    if not data:
        return None
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav", "audio/wav"
    if data.startswith(b"ID3"):
        return "mp3", "audio/mpeg"
    if len(data) >= 2 and data[0] == 0xFF:
        second = data[1]
        # 11-bit MPEG frame sync; exclude reserved version/layer combinations.
        if (
            (second & _MP3_SYNC_MASK) == _MP3_SYNC_MASK
            and (second & _MP3_VERSION_MASK) != 0x08
            and (second & _MP3_LAYER_MASK) != 0x00
        ):
            return "mp3", "audio/mpeg"
    if data.startswith(b"OggS"):
        return "ogg", "audio/ogg"
    if data.startswith(b"fLaC"):
        return "flac", "audio/flac"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "m4a", "audio/mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm", "audio/webm"
    return None


def _clean_basename(filename: str) -> str:
    """Basename a client-supplied filename and strip control/unsafe characters."""
    if not isinstance(filename, str) or not filename:
        return ""
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    base = _FILENAME_FORBIDDEN.sub("", base)
    return base.strip()


def _filename_extension(filename: str) -> str:
    """Return the lowercase alphanumeric extension of a cleaned basename, or ``""``."""
    base = _clean_basename(filename)
    if "." not in base:
        return ""
    extension = base.rsplit(".", 1)[-1].strip().lower()
    return extension if extension.isalnum() else ""


def _canonical_extension(extension: str) -> str | None:
    return _AUDIO_EXTENSION_ALIASES.get(extension.lower().lstrip("."))


def _looks_like_text(payload: bytes) -> bool:
    """Whether the head of the payload is HTML/XML or another plain-text document."""
    sample = payload[:_TEXT_HEAD_BYTES]
    if b"\x00" in sample:
        return False
    stripped = sample.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if stripped.startswith(_TEXT_PREFIXES):
        return True
    try:
        text = sample.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if not text:
        return True
    printable = sum(1 for char in text if char.isprintable() or char in "\r\n\t")
    return printable / len(text) >= 0.95


def _looks_like_other_binary(payload: bytes) -> bool:
    """Whether the payload carries a known non-audio signature (image, PDF, archive...)."""
    if payload.startswith(_OTHER_FORMAT_MAGIC):
        return True
    # Any RIFF container other than WAVE (e.g. WEBP/AVI) is not accepted here.
    return len(payload) >= 12 and payload[:4] == b"RIFF"


def resolve_audio_upload_type(
    data: bytes, *, filename: str = "", content_type: str = ""
) -> tuple[str, str]:
    """Resolve an upload to canonical ``(extension, mime_type)`` or raise.

    Magic bytes decide first and always win over a lying filename or content
    type.  Only when no known signature matches may a trusted ``audio/*``
    content type be combined with a safe audio filename extension; known
    non-audio payloads (HTML, text, images, documents, archives) are still
    rejected in that fallback.  The canonical extension and MIME type are
    derived from the detected type, never copied from the client path.
    """
    detected = sniff_audio_type(data)
    if detected is not None:
        return detected
    clean_type = (content_type or "").split(";", 1)[0].strip().lower()
    candidate = _canonical_extension(_filename_extension(filename))
    trusted_audio = _AUDIO_CONTENT_TYPE_PATTERN.fullmatch(clean_type) is not None
    if (
        trusted_audio
        and candidate is not None
        and not _looks_like_text(data)
        and not _looks_like_other_binary(data)
    ):
        return candidate, _CANONICAL_AUDIO_MIME[candidate]
    raise AudioResultValidationError(
        "Unsupported audio upload: only WAV, MP3, Ogg, FLAC, M4A/AAC and "
        "WebM/Matroska audio are accepted"
    )


def sanitize_audio_filename(filename: str, extension: str) -> str:
    """Build a safe display/download basename whose extension matches ``extension``.

    Client paths are reduced to their basename, control and separator
    characters are stripped, an existing extension is replaced by the detected
    canonical one and empty/degenerate names fall back to ``audio.<ext>``.
    """
    canonical = _canonical_extension(extension) or extension.lower().lstrip(".")
    base = _clean_basename(filename)
    stem = base.rsplit(".", 1)[0] if "." in base else base
    stem = stem.strip(" .")
    stem = re.sub(r"\s+", " ", stem).strip()
    if not stem or stem in {".", ".."}:
        stem = "audio"
    max_stem = max(1, MAX_AUDIO_RESULT_FILENAME_LENGTH - len(canonical) - 1)
    stem = stem[:max_stem].rstrip(" .")
    if not stem:
        stem = "audio"
    return f"{stem}.{canonical}"


@dataclass(frozen=True)
class WavHeader:
    """Metadata parsed from a RIFF/WAVE header (PCM or IEEE float only)."""

    duration_s: float | None = None
    sample_rate: int | None = None
    channels: int | None = None


def parse_wav_header(data: bytes) -> WavHeader | None:
    """Parse duration/sample-rate/channels from WAV ``fmt `` and ``data`` chunks.

    Returns ``None`` when the payload is not a RIFF/WAVE file, has no usable
    PCM/IEEE-float ``fmt `` chunk, or is truncated before its format header.
    ``duration_s`` is ``None`` when no ``data`` chunk was found; channels and
    sample rate can still be reported in that case.  Streaming writers that
    declare an oversized ``data`` chunk are clamped to the bytes actually
    present.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    fmt: tuple[int, int, int, int] | None = None  # channels, sample_rate, byte_rate, bits
    data_size: int | None = None
    offset = 12
    chunks = 0
    while offset + 8 <= len(data) and chunks < 4096:
        chunks += 1
        chunk_id = data[offset : offset + 4]
        size = struct.unpack_from("<I", data, offset + 4)[0]
        payload = offset + 8
        available = len(data) - payload
        if chunk_id == b"fmt " and size >= 16 and available >= 16:
            format_tag, channels, sample_rate, byte_rate, _block_align, bits = struct.unpack_from(
                "<HHIIHH", data, payload
            )
            if format_tag == 0xFFFE and size >= 40 and available >= 40:
                # WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts after the
                # 16-byte WAVEFORMATEX fields + cbSize (2) + valid bits (2) +
                # channel mask (4), i.e. at payload + 24.
                format_tag = struct.unpack_from("<H", data, payload + 24)[0]
            if format_tag in (1, 3) and channels > 0 and sample_rate > 0:
                fmt = (channels, sample_rate, byte_rate, bits)
        elif chunk_id == b"data":
            data_size = min(size, available) if available > 0 else 0
        if fmt is not None and data_size is not None:
            break
        advance = size + (size & 1)
        if advance <= 0:
            break
        offset = payload + advance
    if fmt is None:
        return None
    channels, sample_rate, byte_rate, bits = fmt
    duration: float | None = None
    if data_size is not None:
        bytes_per_second = byte_rate
        if bytes_per_second <= 0 and bits >= 8:
            bytes_per_second = sample_rate * channels * (bits // 8)
        if bytes_per_second > 0:
            duration = round(data_size / bytes_per_second, 6)
    return WavHeader(duration_s=duration, sample_rate=sample_rate, channels=channels)


# --------------------------------------------------------------------------- #
# Row / input serialization helpers
# --------------------------------------------------------------------------- #


def _is_valid_audio_result_id(value: Any) -> bool:
    return isinstance(value, str) and AUDIO_RESULT_ID_PATTERN.fullmatch(value) is not None


def validate_audio_result_id(value: Any) -> str:
    """Return ``value`` when it is 32 lowercase hex digits, else raise."""
    if not _is_valid_audio_result_id(value):
        raise AudioResultValidationError("Invalid audio result id")
    return value


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _decode_input_json(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def audio_result_to_dict(row: sqlite3.Row | Mapping[str, Any]) -> dict[str, Any]:
    """Serialize a ``media_audio_results`` row for the API and store callers.

    The dict matches the public result contract plus ``artifact_path``, the
    media-root-relative storage path.  ``size_bytes`` and ``input_json`` are
    exposed under their API names ``size`` and ``input``.
    """
    data = dict(row)
    audio_id = data.get("id")
    return {
        "id": audio_id,
        "kind": "audio",
        "label": data.get("label") or DEFAULT_AUDIO_LABEL,
        "filename": data.get("filename") or "",
        "mime_type": data.get("mime_type") or "",
        "size": int(data.get("size_bytes") or 0),
        "duration_s": data.get("duration_s"),
        "model_id": data.get("model_id") or "",
        "model_label": data.get("model_label") or "",
        "task": data.get("task") or "",
        "task_label": data.get("task_label") or "",
        "prompt": data.get("prompt") or "",
        "input": _decode_input_json(data.get("input_json")),
        "sample_rate": data.get("sample_rate"),
        "channels": data.get("channels"),
        "created_at": data.get("created_at"),
        "url": f"{AUDIO_RESULT_URL_PREFIX}/{audio_id}/audio",
        "artifact_path": data.get("artifact_path"),
    }


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #


class AudioResultStore:
    """Synchronous SQLite + audio-file persistence for generated audio.

    ``media_root`` is the same media data directory passed to
    :class:`backend.media.store.MediaJobStore` (``<STUDIO_DATA_DIR>/media``).
    Construction creates the audio directory and SQLite schema; ``initialize``
    is idempotent and may be called explicitly.  No state is cached in memory:
    every read reflects the current database, so a fresh instance after a
    gateway restart sees the same results.
    """

    def __init__(self, media_root: str | os.PathLike[str]) -> None:
        try:
            raw_root = os.fspath(media_root)
        except TypeError as exc:
            raise ValueError("Audio result store root is required") from exc
        if not isinstance(raw_root, str) or not raw_root.strip():
            raise ValueError("Audio result store root must be a non-empty path")
        self.root = Path(raw_root).expanduser().resolve()
        self.audio_dir = self.root / AUDIO_DIRNAME
        self.db_path = self.root / AUDIO_RESULT_DB_NAME
        self._lock = threading.RLock()
        self._initialized = False
        self.initialize()

    # -- lifecycle ---------------------------------------------------------

    def initialize(self) -> None:
        """Create the media root, audio directory, database, table and index."""
        with self._lock:
            if self._initialized:
                return
            self.root.mkdir(parents=True, exist_ok=True)
            self.audio_dir.mkdir(parents=True, exist_ok=True)
            # Resolve after creation so containment checks compare canonical
            # paths even when an operator symlinks the data root.
            self.audio_dir = self.audio_dir.resolve()
            conn = sqlite3.connect(str(self.db_path), timeout=_SQLITE_TIMEOUT_SECONDS)
            try:
                conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=FULL")
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()
            self._initialized = True

    def close(self) -> None:
        """No persistent handles are held; the method mirrors other stores."""
        # Connections are opened per operation and closed before returning.

    def __enter__(self) -> AudioResultStore:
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
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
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

    # -- writes ------------------------------------------------------------

    def save_result(
        self,
        data: bytes | bytearray | memoryview,
        *,
        label: str = DEFAULT_AUDIO_LABEL,
        filename: str = "",
        mime_type: str = "",
        model_id: str = "",
        model_label: str = "",
        task: str = "",
        task_label: str = "",
        prompt: str = "",
        input: Mapping[str, Any] | str | None = None,  # noqa: A002 - contract keyword
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> dict[str, Any]:
        """Validate, store and return one generated audio result.

        The upload must be non-empty audio no larger than
        :data:`MAX_AUDIO_RESULT_BYTES`.  The canonical extension and MIME type
        come from the detected type (see :func:`resolve_audio_upload_type`);
        the display ``filename`` is sanitized and receives that extension.
        For WAV uploads the ``fmt ``/``data`` chunks supply duration, sample
        rate and channel count; the supplied ``sample_rate``/``channels`` are
        only a fallback when the header cannot provide them.  ``input`` is
        persisted as a JSON object (or SQL NULL); other metadata is stored as
        supplied strings.  File and row are rolled back together on failure.
        """
        payload = _coerce_upload_bytes(data)
        if not payload:
            raise AudioResultValidationError("Audio upload is empty")
        if len(payload) > MAX_AUDIO_RESULT_BYTES:
            raise AudioResultTooLargeError(
                f"Audio upload exceeds the {MAX_AUDIO_RESULT_BYTES // (1024 * 1024)} MiB limit"
            )

        if filename is not None and not isinstance(filename, str):
            raise AudioResultValidationError("filename must be a string")
        if mime_type is not None and not isinstance(mime_type, str):
            raise AudioResultValidationError("mime_type must be a string")
        raw_filename = filename or ""
        content_type = (mime_type or "").strip()
        extension, canonical_mime = resolve_audio_upload_type(
            payload, filename=raw_filename, content_type=content_type
        )
        display_filename = sanitize_audio_filename(raw_filename, extension)

        resolved_label = (
            _metadata_text("label", label, max_length=MAX_AUDIO_RESULT_LABEL_LENGTH)
            or DEFAULT_AUDIO_LABEL
        )
        resolved_model_id = _metadata_text(
            "model_id", model_id, max_length=MAX_AUDIO_RESULT_METADATA_LENGTH
        )
        resolved_model_label = _metadata_text(
            "model_label", model_label, max_length=MAX_AUDIO_RESULT_METADATA_LENGTH
        )
        resolved_task = _metadata_text("task", task, max_length=MAX_AUDIO_RESULT_METADATA_LENGTH)
        resolved_task_label = _metadata_text(
            "task_label", task_label, max_length=MAX_AUDIO_RESULT_METADATA_LENGTH
        )
        resolved_prompt = _prompt_text(prompt)
        input_json = _normalize_input_json(input)
        provided_rate = _positive_int_or_none("sample_rate", sample_rate)
        provided_channels = _positive_int_or_none("channels", channels)
        resolved_rate = provided_rate
        resolved_channels = provided_channels
        duration_s: float | None = None
        if extension == "wav":
            header = parse_wav_header(payload)
            if header is not None:
                if header.duration_s is not None:
                    duration_s = header.duration_s
                if header.sample_rate is not None:
                    resolved_rate = header.sample_rate
                if header.channels is not None:
                    resolved_channels = header.channels

        audio_id = uuid.uuid4().hex
        artifact_path = f"{AUDIO_DIRNAME}/{audio_id}.{extension}"
        target = self.audio_dir / f"{audio_id}.{extension}"
        record: dict[str, Any] = {
            "id": audio_id,
            "label": resolved_label,
            "filename": display_filename,
            "mime_type": canonical_mime,
            "size_bytes": len(payload),
            "duration_s": duration_s,
            "model_id": resolved_model_id,
            "model_label": resolved_model_label,
            "task": resolved_task,
            "task_label": resolved_task_label,
            "prompt": resolved_prompt,
            "input_json": input_json,
            "sample_rate": resolved_rate,
            "channels": resolved_channels,
            "artifact_path": artifact_path,
            "created_at": utc_now(),
        }
        with self._lock:
            self._write_atomic(target, payload)
            try:
                row = self._insert_record(record)
            except BaseException:
                # The file was published before the row; never leave it behind.
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        return audio_result_to_dict(row)

    def _insert_record(self, record: Mapping[str, Any]) -> sqlite3.Row:
        columns = ", ".join(_INSERT_COLUMNS)
        placeholders = ", ".join("?" for _ in _INSERT_COLUMNS)
        with self._write() as conn:
            conn.execute(
                f"INSERT INTO {AUDIO_RESULT_TABLE} ({columns}) VALUES ({placeholders})",
                tuple(record[column] for column in _INSERT_COLUMNS),
            )
            row = conn.execute(
                f"SELECT * FROM {AUDIO_RESULT_TABLE} WHERE id = ?", (record["id"],)
            ).fetchone()
        if row is None:  # pragma: no cover - the insert above is in the same transaction
            raise AudioResultError("Audio result row disappeared after insert")
        return row

    def delete_result(self, audio_id: str) -> bool:
        """Delete a result row and its audio file; ``False`` when it is missing.

        A malformed id is treated as missing.  The stored path is validated
        against the audio directory before anything is unlinked, so a tampered
        row can never remove a file outside the store.  The file is removed
        before the row so a failed removal leaves a retryable record; a record
        whose file is already gone is still deleted.
        """
        if not _is_valid_audio_result_id(audio_id):
            return False
        with self._lock:
            with self._read() as conn:
                row = conn.execute(
                    f"SELECT artifact_path FROM {AUDIO_RESULT_TABLE} WHERE id = ?", (audio_id,)
                ).fetchone()
            if row is None:
                return False
            path = self._contained_audio_path(audio_id, row["artifact_path"])
            path.unlink(missing_ok=True)
            with self._write() as conn:
                deleted = conn.execute(
                    f"DELETE FROM {AUDIO_RESULT_TABLE} WHERE id = ?", (audio_id,)
                ).rowcount
            return deleted > 0

    # -- reads -------------------------------------------------------------

    def get_result(self, audio_id: str) -> dict[str, Any] | None:
        """Return one result dict, or ``None`` when absent or malformed."""
        if not _is_valid_audio_result_id(audio_id):
            return None
        with self._read() as conn:
            row = conn.execute(
                f"SELECT * FROM {AUDIO_RESULT_TABLE} WHERE id = ?", (audio_id,)
            ).fetchone()
        return audio_result_to_dict(row) if row is not None else None

    def list_results(self, limit: int = 50, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        """Return results newest first plus the total row count.

        The route layer enforces ``1 <= limit <= 100``; the store accepts any
        positive limit so internal callers can page larger sets.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise AudioResultValidationError("limit must be a positive integer")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise AudioResultValidationError("offset must be a non-negative integer")
        with self._read() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM {AUDIO_RESULT_TABLE}").fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM {AUDIO_RESULT_TABLE} "
                "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [audio_result_to_dict(row) for row in rows], int(total)

    def resolve_audio(self, audio_id: str) -> Path:
        """Resolve a result id to its contained, existing audio file path.

        Malformed ids and unknown results raise :class:`AudioResultNotFoundError`
        (HTTP 404).  The row's stored ``artifact_path`` is re-validated as
        ``audio/<id>.<safe-ext>`` inside the real audio directory before the
        path is returned; a tampered/symlinked escape raises
        :class:`AudioResultValidationError` (HTTP 400).
        """
        if not _is_valid_audio_result_id(audio_id):
            raise AudioResultNotFoundError(f"Audio result not found: {audio_id}")
        with self._read() as conn:
            row = conn.execute(
                f"SELECT artifact_path FROM {AUDIO_RESULT_TABLE} WHERE id = ?", (audio_id,)
            ).fetchone()
        if row is None:
            raise AudioResultNotFoundError(f"Audio result not found: {audio_id}")
        path = self._contained_audio_path(audio_id, row["artifact_path"])
        if not path.is_file():
            raise AudioResultNotFoundError(f"Audio result file not found: {audio_id}")
        return path

    # -- path containment / atomic file I/O --------------------------------

    def _contained_audio_path(self, audio_id: str, artifact_path: Any) -> Path:
        """Validate a stored ``artifact_path`` and return its resolved file path."""
        if not isinstance(artifact_path, str) or not artifact_path or "\x00" in artifact_path:
            raise AudioResultValidationError("Stored audio result path is invalid")
        posix = artifact_path.replace("\\", "/")
        pure = PurePosixPath(posix)
        if pure.is_absolute() or re.match(r"^[A-Za-z]:", posix) or ".." in pure.parts:
            raise AudioResultValidationError("Stored audio result path escapes the audio store")
        if len(pure.parts) != 2 or pure.parts[0] != AUDIO_DIRNAME:
            raise AudioResultValidationError("Stored audio result path escapes the audio store")
        name = pure.parts[1]
        prefix = f"{audio_id}."
        if not name.startswith(prefix):
            raise AudioResultValidationError("Stored audio result path does not match its id")
        extension = name[len(prefix) :].lower()
        if extension not in _CANONICAL_AUDIO_MIME:
            raise AudioResultValidationError("Stored audio result has an unsupported extension")
        candidate = (self.audio_dir / name).resolve()
        # Symlinks are resolved above: the target must still be a direct child
        # of the audio directory with the exact recorded name.
        if (
            candidate.parent != self.audio_dir
            or candidate.name != name
            or not _is_within(candidate, self.audio_dir)
        ):
            raise AudioResultValidationError("Stored audio result path escapes the audio store")
        return candidate

    def _write_atomic(self, target: Path, payload: bytes) -> None:
        temp = self.audio_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temp, "xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, target)
        except BaseException:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._fsync_directory()

    def _fsync_directory(self) -> None:
        """Best-effort directory fsync so the rename itself is durable (POSIX)."""
        if os.name == "nt":
            return
        try:
            fd = os.open(str(self.audio_dir), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)


# --------------------------------------------------------------------------- #
# Value coercion helpers
# --------------------------------------------------------------------------- #


def _coerce_upload_bytes(data: Any) -> bytes:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise AudioResultValidationError("Audio upload must be bytes")


def _metadata_text(field: str, value: Any, *, max_length: int | None = None) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise AudioResultValidationError(f"{field} must be a string")
    text = value.strip()
    if max_length is not None and len(text) > max_length:
        raise AudioResultValidationError(f"{field} must be at most {max_length} characters")
    return text


def _prompt_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise AudioResultValidationError("prompt must be a string")
    if len(value) > MAX_AUDIO_RESULT_PROMPT_LENGTH:
        raise AudioResultValidationError(
            f"prompt must be at most {MAX_AUDIO_RESULT_PROMPT_LENGTH} characters"
        )
    return value


def _positive_int_or_none(field: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AudioResultValidationError(f"{field} must be a positive integer or null")
    return value


def _normalize_input_json(value: Any) -> str | None:
    """Serialize/validate the optional ``input`` object for its JSON column."""
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise AudioResultValidationError("input_json must contain valid JSON") from exc
        if parsed is None:
            return None
        if not isinstance(parsed, dict):
            raise AudioResultValidationError("input_json must be a JSON object")
        value = parsed
    if not isinstance(value, Mapping):
        raise AudioResultValidationError(
            "input must be a JSON object, mapping, JSON string or null"
        )
    try:
        document = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AudioResultValidationError("input is not JSON serializable") from exc
    if len(document.encode("utf-8")) > MAX_AUDIO_RESULT_INPUT_BYTES:
        raise AudioResultValidationError("input is too large")
    return document


__all__ = [
    "AUDIO_DIRNAME",
    "AUDIO_RESULT_DB_NAME",
    "AUDIO_RESULT_ID_PATTERN",
    "AUDIO_RESULT_TABLE",
    "AUDIO_RESULT_URL_PREFIX",
    "DEFAULT_AUDIO_LABEL",
    "MAX_AUDIO_RESULT_BYTES",
    "AudioResultError",
    "AudioResultListResponse",
    "AudioResultNotFoundError",
    "AudioResultResponse",
    "AudioResultStore",
    "AudioResultTooLargeError",
    "AudioResultValidationError",
    "WavHeader",
    "audio_result_to_dict",
    "parse_wav_header",
    "resolve_audio_upload_type",
    "sanitize_audio_filename",
    "sniff_audio_type",
    "validate_audio_result_id",
]
