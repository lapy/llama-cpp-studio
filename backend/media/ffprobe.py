"""Post-run artifact verification for one-shot media jobs.

Video artifacts are inspected with ``ffprobe -print_format json``; image files
are checked from their headers so no extra codec dependency is introduced. A
missing, empty, truncated, or unreadable artifact is an error, never a
completed job.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
from typing import Any, Callable, Mapping, Optional

FFPROBE_TIMEOUT_SECONDS = 30.0


class MediaProbeError(RuntimeError):
    """The produced artifact failed verification."""


async def probe_artifact(
    path: str,
    *,
    output: Mapping[str, Any],
    ffprobe_bin: str = "ffprobe",
    timeout_s: float = FFPROBE_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Verify ``path`` and return normalized metadata for the job row."""
    resolved = os.path.abspath(str(path))
    try:
        size = os.path.getsize(resolved)
    except OSError as exc:
        raise MediaProbeError(f"artifact is missing: {resolved}") from exc
    if not os.path.isfile(resolved) or size <= 0:
        raise MediaProbeError(f"artifact is missing or empty: {resolved}")
    if str(output.get("mode") or "file") == "directory" or _looks_image(output):
        return _probe_image(resolved, size)
    return await _run_ffprobe(resolved, size, ffprobe_bin=ffprobe_bin, timeout_s=timeout_s)


def _looks_image(output: Mapping[str, Any]) -> bool:
    mime = str(output.get("mime_type") or "").lower()
    media_kind = str(output.get("media_kind") or "").lower()
    artifact = str(output.get("artifact") or "").lower()
    return (
        media_kind == "image"
        or mime.startswith("image/")
        or artifact.endswith((".png", ".jpg", ".jpeg", ".webp"))
    )


async def _run_ffprobe(
    path: str, size: int, *, ffprobe_bin: str, timeout_s: float
) -> dict[str, Any]:
    args = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    try:
        process = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
    except FileNotFoundError as exc:
        raise MediaProbeError(f"ffprobe is not available: {ffprobe_bin}") from exc
    except asyncio.TimeoutError as exc:
        raise MediaProbeError(f"ffprobe timed out after {timeout_s:g}s") from exc
    except OSError as exc:
        raise MediaProbeError(f"could not run ffprobe: {exc}") from exc
    if process.returncode != 0:
        detail = (stderr or stdout or b"").decode("utf-8", "replace").strip()
        raise MediaProbeError(
            f"ffprobe rejected the artifact (exit {process.returncode})"
            + (f": {detail[-500:]}" if detail else "")
        )
    try:
        document = json.loads(stdout.decode("utf-8", "replace"))
    except ValueError as exc:
        raise MediaProbeError("ffprobe returned invalid JSON") from exc
    if not isinstance(document, dict):
        raise MediaProbeError("ffprobe returned no stream metadata")
    meta = normalize_ffprobe_document(document, size)
    if not meta.get("width") or not meta.get("height"):
        raise MediaProbeError("artifact has no decodable video dimensions")
    return meta


def normalize_ffprobe_document(document: Mapping[str, Any], size: int = 0) -> dict[str, Any]:
    """Project an ffprobe JSON document onto the media metadata fields."""
    streams = [item for item in document.get("streams") or [] if isinstance(item, Mapping)]
    video = next(
        (item for item in streams if str(item.get("codec_type") or "") == "video"),
        None,
    )
    audio = next(
        (item for item in streams if str(item.get("codec_type") or "") == "audio"),
        None,
    )
    fmt = document.get("format") if isinstance(document.get("format"), Mapping) else {}
    meta: dict[str, Any] = {
        "width": _int_or_none(video.get("width")) if video else None,
        "height": _int_or_none(video.get("height")) if video else None,
        "fps": _rate(video.get("avg_frame_rate") or video.get("r_frame_rate")) if video else None,
        "duration": _float_or_none(fmt.get("duration")),
        "audio_sample_rate": _int_or_none(audio.get("sample_rate")) if audio else None,
        "has_audio": bool(audio),
        "video_codec": str(video.get("codec_name") or "") or None if video else None,
        "audio_codec": str(audio.get("codec_name") or "") or None if audio else None,
        "container": str(fmt.get("format_name") or "") or None,
        "size_bytes": int(size or _int_or_none(fmt.get("size")) or 0),
    }
    if meta["duration"] is None and video is not None:
        meta["duration"] = _float_or_none(video.get("duration"))
    return meta


def _int_or_none(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return (
        round(number, 3)
        if number == number and number not in (float("inf"), float("-inf"))
        else None
    )


def _rate(value: Any) -> Optional[float]:
    raw = str(value or "").strip()
    if not raw:
        return None
    if "/" in raw:
        numerator, _, denominator = raw.partition("/")
        try:
            top, bottom = float(numerator), float(denominator)
        except ValueError:
            return None
        if not bottom:
            return None
        rate = top / bottom
    else:
        try:
            rate = float(raw)
        except ValueError:
            return None
    if rate != rate or rate <= 0 or rate == float("inf"):
        return None
    return round(rate, 3)


# ---------------------------------------------------------------------------
# Image headers
# ---------------------------------------------------------------------------

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SIGNATURE = b"\xff\xd8\xff"
_WEBP_SIGNATURE = b"RIFF"


def probe_image_headers(path: str) -> dict[str, Any]:
    """Read dimensions/format from PNG, JPEG or WebP bytes without decoding."""
    with open(path, "rb") as handle:
        data = handle.read(32 * 1024)
    if data.startswith(_PNG_SIGNATURE):
        if len(data) < 24 or data[12:16] != b"IHDR":
            raise MediaProbeError("PNG header is truncated")
        width, height = struct.unpack(">II", data[16:24])
        return _image_meta("png", "image/png", width, height, path)
    if data.startswith(_JPEG_SIGNATURE):
        width, height = _jpeg_dimensions(data)
        return _image_meta("jpeg", "image/jpeg", width, height, path)
    if len(data) >= 16 and data[:4] == _WEBP_SIGNATURE and data[8:12] == b"WEBP":
        width, height = _webp_dimensions(data)
        return _image_meta("webp", "image/webp", width, height, path)
    raise MediaProbeError("artifact is not a PNG, JPEG or WebP image")


def _image_meta(fmt: str, mime_type: str, width: int, height: int, path: str) -> dict[str, Any]:
    if width <= 0 or height <= 0:
        raise MediaProbeError("image has invalid dimensions")
    size = os.path.getsize(path)
    return {
        "width": int(width),
        "height": int(height),
        "format": fmt,
        "mime_type": mime_type,
        "size_bytes": int(size),
        "fps": None,
        "duration": None,
        "audio_sample_rate": None,
        "has_audio": False,
    }


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    index = 2
    while index + 4 <= len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        index += 2
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > len(data):
            break
        length = struct.unpack(">H", data[index : index + 2])[0]
        if length < 2:
            break
        if marker in {
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        }:
            if index + 7 > len(data):
                break
            height, width = struct.unpack(">HH", data[index + 3 : index + 7])
            return int(width), int(height)
        index += length
    raise MediaProbeError("JPEG header has no frame dimensions")


def _webp_dimensions(data: bytes) -> tuple[int, int]:
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        width = 1 + int.from_bytes(data[24:27], "little")
        height = 1 + int.from_bytes(data[27:30], "little")
        return width, height
    if chunk == b"VP8 " and len(data) >= 30:
        width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
        return width, height
    if chunk == b"VP8L" and len(data) >= 25:
        bits = int.from_bytes(data[21:25], "little")
        width = 1 + (bits & 0x3FFF)
        height = 1 + ((bits >> 14) & 0x3FFF)
        return width, height
    raise MediaProbeError("WebP header has no dimensions")


def _probe_image(path: str, size: int) -> dict[str, Any]:
    del size  # probe_image_headers reads the final size itself
    try:
        return probe_image_headers(path)
    except OSError as exc:
        raise MediaProbeError(f"could not read image header: {exc}") from exc


# Injectable seam used by tests that do not want to spawn ffprobe.
FfprobeRunner = Callable[[str], Any]
