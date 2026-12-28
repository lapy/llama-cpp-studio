"""Content-addressed PNG/JPEG/WebP uploads for the media composer.

An upload is identified by the first 32 hex digits of its SHA-256 digest and
stored at ``<media root>/assets/<asset_id>.<ext>``.  The file type is decided
from magic bytes only: the client supplied ``filename`` and ``content_type``
never select a path, an extension or a MIME type, and the original upload name
is not persisted (the response ``filename`` is the content-addressed stored
basename).  The full SHA-256 digest is still returned and computed on demand
for metadata reads.

Writes go to a unique temporary file in the assets directory, are fsynced, and
are published with :func:`os.replace`; an existing identical asset is never
rewritten.  All methods are synchronous and may block on file I/O: dispatch
them through ``backend.concurrency.run_blocking`` from the API event loop.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

#: Maximum accepted upload size (inclusive): 20 MiB.
MAX_ASSET_BYTES = 20 * 1024 * 1024

ASSETS_DIRNAME = "assets"
ASSET_ID_HEX_LENGTH = 32
ASSET_URL_PREFIX = "/api/media/assets"

#: Asset ids are the 32-char prefix of a lowercase SHA-256 hex digest.
ASSET_ID_PATTERN = re.compile(r"[0-9a-f]{32}")

_EXTENSION_ORDER: tuple[str, ...] = ("png", "jpg", "webp")
_MIME_BY_EXTENSION: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
}

#: Bounded cache of full digests for assets read back after upload.
_DIGEST_CACHE_LIMIT = 4096
_CHUNK_SIZE = 1024 * 1024


# --------------------------------------------------------------------------- #
# Errors (routes map ``status_code`` directly to HTTP responses)
# --------------------------------------------------------------------------- #


class AssetError(Exception):
    """Base error for media asset storage failures."""

    status_code = 500


class AssetValidationError(AssetError):
    """The upload or asset id is invalid or unsafe (HTTP 400)."""

    status_code = 400


class AssetTooLargeError(AssetValidationError):
    """The upload exceeds :data:`MAX_ASSET_BYTES` (HTTP 413)."""

    status_code = 413


class AssetNotFoundError(AssetError):
    """No stored asset matches the requested id (HTTP 404)."""

    status_code = 404


# --------------------------------------------------------------------------- #
# Type sniffing and ids
# --------------------------------------------------------------------------- #


def sniff_image_type(data: bytes) -> tuple[str, str] | None:
    """Return ``(extension, mime_type)`` for PNG/JPEG/WebP magic bytes, else ``None``.

    Only the signature is inspected (as the API contract specifies); the image
    payload itself is not decoded here.
    """
    if not data:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", "image/webp"
    return None


def validate_asset_id(asset_id: Any) -> str:
    """Return ``asset_id`` when it is 32 lowercase hex digits, else raise."""
    if not isinstance(asset_id, str) or ASSET_ID_PATTERN.fullmatch(asset_id) is None:
        raise AssetValidationError("Invalid media asset id")
    return asset_id


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #


class MediaAssetStore:
    """Synchronous content-addressed asset store under ``<media root>/assets``.

    ``media_root`` is the same media data directory passed to
    :class:`backend.media.store.MediaJobStore` (the store's ``root``).
    """

    def __init__(self, media_root: str | os.PathLike[str]) -> None:
        try:
            raw_root = os.fspath(media_root)
        except TypeError as exc:
            raise ValueError("Media asset store root is required") from exc
        if not isinstance(raw_root, str) or not raw_root.strip():
            raise ValueError("Media asset store root must be a non-empty path")
        self.root = Path(raw_root).expanduser().resolve()
        self.assets_dir = self.root / ASSETS_DIRNAME
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.assets_dir.resolve()
        self._lock = threading.RLock()
        self._digests: dict[str, str] = {}

    # -- URLs and metadata -------------------------------------------------

    def asset_url(self, asset_id: str) -> str:
        """Return the public URL for an asset id (validating the id first)."""
        return f"{ASSET_URL_PREFIX}/{validate_asset_id(asset_id)}"

    def resolve(self, asset_id: str) -> Path:
        """Resolve an asset id to its contained, existing absolute path.

        Malformed ids raise :class:`AssetValidationError`; a syntactically
        valid id with no stored file raises :class:`AssetNotFoundError`.  The
        resolved path is checked against the real assets directory so a
        tampered symlink can never escape it.
        """
        asset_id = validate_asset_id(asset_id)
        for ext in _EXTENSION_ORDER:
            candidate = self.assets_dir / f"{asset_id}.{ext}"
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved == self.assets_dir or not _is_within(resolved, self.assets_dir):
                raise AssetValidationError("Media asset path escapes the asset store")
            if resolved.is_file():
                return resolved
        raise AssetNotFoundError(f"Media asset not found: {asset_id}")

    def get_metadata(self, asset_id: str) -> dict[str, Any]:
        """Return the public asset metadata (same fields as :meth:`save_upload`)."""
        asset_id = validate_asset_id(asset_id)
        path = self.resolve(asset_id)
        return self._metadata_for(asset_id, path)

    # -- upload ------------------------------------------------------------

    def save_upload(
        self,
        data: bytes,
        filename: str = "",
        content_type: str = "",
    ) -> dict[str, Any]:
        """Validate, deduplicate and store an uploaded image.

        ``filename`` and ``content_type`` are accepted for the route's
        convenience but are never trusted: type comes from magic bytes and the
        stored name from the SHA-256 digest.  Returns the public metadata dict
        ``{asset_id, url, sha256, mime_type, size, filename}``; an existing
        identical asset is left untouched (its mtime is not changed).
        """
        # Deliberately unused for validation/storage decisions; see docstring.
        del filename, content_type
        if isinstance(data, (bytes, bytearray, memoryview)):
            payload = bytes(data)
        else:
            raise AssetValidationError("Asset upload must be bytes")
        if not payload:
            raise AssetValidationError("Asset upload is empty")
        if len(payload) > MAX_ASSET_BYTES:
            limit_mib = MAX_ASSET_BYTES // (1024 * 1024)
            raise AssetTooLargeError(f"Asset upload exceeds the {limit_mib} MiB limit")
        detected = sniff_image_type(payload)
        if detected is None:
            raise AssetValidationError(
                "Unsupported media asset: only PNG, JPEG and WebP images are accepted"
            )
        ext, mime_type = detected
        sha256 = hashlib.sha256(payload).hexdigest()
        asset_id = sha256[:ASSET_ID_HEX_LENGTH]
        target = self.assets_dir / f"{asset_id}.{ext}"
        with self._lock:
            if target.exists():
                if target.is_symlink() or not target.is_file():
                    raise AssetValidationError("Media asset store entry is not a regular file")
                # Identical content is already stored: never rewrite it.
                self._remember_digest(asset_id, sha256)
                return self._metadata_for(asset_id, target)
            self._write_atomic(target, payload)
            self._remember_digest(asset_id, sha256)
        return {
            "asset_id": asset_id,
            "url": self.asset_url(asset_id),
            "sha256": sha256,
            "mime_type": mime_type,
            "size": len(payload),
            "filename": target.name,
        }

    # -- internals ---------------------------------------------------------

    def _metadata_for(self, asset_id: str, path: Path) -> dict[str, Any]:
        ext = path.suffix.lower().lstrip(".")
        mime_type = _MIME_BY_EXTENSION.get(ext)
        if mime_type is None:
            raise AssetNotFoundError(f"Media asset not found: {asset_id}")
        return {
            "asset_id": asset_id,
            "url": self.asset_url(asset_id),
            "sha256": self._full_sha256(asset_id, path),
            "mime_type": mime_type,
            "size": path.stat().st_size,
            "filename": path.name,
        }

    def _full_sha256(self, asset_id: str, path: Path) -> str:
        cached = self._digests.get(asset_id)
        if cached is not None:
            return cached
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
        full = digest.hexdigest()
        if not full.startswith(asset_id):
            raise AssetValidationError("Stored media asset does not match its content hash")
        self._remember_digest(asset_id, full)
        return full

    def _remember_digest(self, asset_id: str, sha256: str) -> None:
        with self._lock:
            if asset_id not in self._digests and len(self._digests) >= _DIGEST_CACHE_LIMIT:
                self._digests.clear()
            self._digests[asset_id] = sha256

    def _write_atomic(self, target: Path, payload: bytes) -> None:
        temp = self.assets_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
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
            fd = os.open(str(self.assets_dir), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)


__all__ = [
    "ASSETS_DIRNAME",
    "ASSET_ID_HEX_LENGTH",
    "ASSET_ID_PATTERN",
    "ASSET_URL_PREFIX",
    "MAX_ASSET_BYTES",
    "AssetError",
    "AssetNotFoundError",
    "AssetTooLargeError",
    "AssetValidationError",
    "MediaAssetStore",
    "sniff_image_type",
    "validate_asset_id",
]
