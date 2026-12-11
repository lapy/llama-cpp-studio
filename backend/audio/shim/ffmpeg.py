"""Low-latency streaming transcoding through one long-lived ffmpeg process.

This is the realtime heart of the shim. Audio bytes are piped into ffmpeg as
they arrive and encoded packets are yielded as soon as the muxer writes them;
nothing waits for the whole utterance. A bounded write path and a single stdout
reader give end-to-end backpressure: a slow client stops the ffmpeg writer,
which stops reading the engine response, which slows generation instead of
buffering it in memory.

Failure and cancellation are explicit:

* ffmpeg's stderr is drained concurrently (never deadlocking a full pipe) and
  its tail becomes the actionable transport error.
* Closing the output generator (client disconnect) terminates the process
  group, so no orphan encoder survives a dropped stream.
* A non-zero exit before any output is reported as a failed transcode rather
  than an empty successful response.

The process is deliberately generic: the command is supplied by the codec
registry, and tests can substitute any copy/filter program for ffmpeg.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
from typing import AsyncIterable, AsyncIterator, Optional

from backend.audio.shim.codecs import (
    decode_args,
    get_codec,
    output_args,
    DEFAULT_PCM_CHANNELS,
    DEFAULT_PCM_SAMPLE_RATE,
    valid_layout,
)
from backend.audio.shim.errors import AudioShimError, AudioTranscodeError
from backend.audio.shim.wav import prepare_wav_stream

DEFAULT_CHUNK_SIZE = 64 * 1024
DEFAULT_STDERR_LIMIT = 64 * 1024
DEFAULT_TERMINATE_TIMEOUT = 2.0
# ffmpeg's default probe budget (5 s / 5 MB) holds a live stream until several
# seconds of audio have accumulated. With the input container named explicitly
# the demuxer needs almost no probe: 32 bytes plus the self-describing header.
LOW_LATENCY_PROBE_ARGS = ("-probesize", "32", "-analyzeduration", "0")
# Unknown/absent containers keep a small but nonzero probe so codec detection
# still works without waiting for seconds of media.
GENERIC_PROBE_ARGS = ("-probesize", "32768", "-analyzeduration", "0")
_INPUT_DEMUXERS = {
    "wav": "wav",
    "opus": "ogg",
    "ogg": "ogg",
    "vorbis": "ogg",
    "mp3": "mp3",
    "flac": "flac",
    "webm": "webm",
}


def ffmpeg_executable() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


def ffmpeg_available() -> bool:
    return bool(shutil.which("ffmpeg"))


def build_command(
    *,
    output_codec: str,
    input_codec: Optional[str] = None,
    input_sample_rate: Optional[int] = None,
    input_channels: Optional[int] = None,
    input_sample_format: str = "s16le",
    bitrate: object = None,
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    application: object = None,
    executable: Optional[str] = None,
) -> list[str]:
    """Build the ffmpeg argv for one streaming transcode."""
    entry = get_codec(output_codec)
    if entry is None:
        raise AudioShimError(f"Unsupported audio codec '{output_codec}'.", status_code=400)
    command = [
        executable or ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
    ]
    input_entry = get_codec(input_codec) if input_codec else None
    if input_entry is not None and input_entry.id == "pcm":
        command.extend(LOW_LATENCY_PROBE_ARGS)
        command.extend(
            decode_args(
                codec="pcm",
                sample_rate=input_sample_rate,
                channels=input_channels,
                sample_format=input_sample_format,
            )
        )
    elif input_entry is not None and input_entry.id in _INPUT_DEMUXERS:
        command.extend(LOW_LATENCY_PROBE_ARGS)
        command.extend(["-f", _INPUT_DEMUXERS[input_entry.id]])
    else:
        command.extend(GENERIC_PROBE_ARGS)
    command.extend(["-i", "pipe:0", "-map", "0:a:0", "-vn", "-sn", "-dn"])
    command.extend(
        output_args(
            entry.id,
            bitrate=bitrate,
            sample_rate=sample_rate,
            channels=channels,
            application=application,
        )
    )
    command.append("pipe:1")
    return command


class FfmpegStream:
    """One running ffmpeg process with incremental stdin/stdout access."""

    def __init__(
        self,
        command: list[str],
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        stderr_limit: int = DEFAULT_STDERR_LIMIT,
        max_output_bytes: Optional[int] = None,
        max_input_bytes: Optional[int] = None,
    ) -> None:
        self.command = list(command)
        self.chunk_size = max(1024, int(chunk_size))
        self.stderr_limit = max(1024, int(stderr_limit))
        self.max_output_bytes = max_output_bytes
        self.max_input_bytes = max_input_bytes
        self._process: Optional[asyncio.subprocess.Process] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._stderr = bytearray()
        self._input_bytes = 0
        self._output_bytes = 0
        self._input_closed = False
        self._finished = False
        self._input_error: Optional[BaseException] = None

    @property
    def pid(self) -> Optional[int]:
        return self._process.pid if self._process is not None else None

    @property
    def input_bytes(self) -> int:
        return self._input_bytes

    @property
    def output_bytes(self) -> int:
        return self._output_bytes

    async def start(self) -> None:
        if self._process is not None:
            return
        executable = self.command[0]
        if os.path.sep not in executable and shutil.which(executable) is None:
            raise AudioTranscodeError(
                "ffmpeg is not installed; streaming audio conversion is unavailable",
                status_code=503,
            )
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=max(self.chunk_size * 2, 64 * 1024),
                start_new_session=os.name != "nt",
            )
        except OSError as exc:
            raise AudioTranscodeError(
                f"Could not start the audio transcoder: {exc}", status_code=503
            ) from exc
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        try:
            while True:
                chunk = await self._process.stderr.read(4096)
                if not chunk:
                    break
                self._stderr.extend(chunk)
                if len(self._stderr) > self.stderr_limit:
                    del self._stderr[: len(self._stderr) - self.stderr_limit]
        except (asyncio.CancelledError, OSError):
            return

    def stderr_tail(self, limit: int = 2000) -> str:
        text = bytes(self._stderr).decode("utf-8", errors="replace").strip()
        return text[-limit:]

    async def write(self, data: bytes) -> None:
        if not data:
            return
        if self._input_error is not None:
            raise self._input_error
        if self._input_closed or self._process is None or self._process.stdin is None:
            raise AudioTranscodeError("audio transcoder input is closed")
        self._input_bytes += len(data)
        if self.max_input_bytes is not None and self._input_bytes > self.max_input_bytes:
            await self.abort()
            raise AudioShimError("Audio conversion input exceeds the size limit", status_code=413)
        try:
            self._process.stdin.write(data)
            await self._process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise self._process_error("audio transcoder stopped reading input") from exc

    async def close_input(self) -> None:
        if self._input_closed:
            return
        self._input_closed = True
        process = self._process
        if process is None or process.stdin is None:
            return
        try:
            process.stdin.close()
            await process.stdin.wait_closed()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    async def read(self) -> AsyncIterator[bytes]:
        """Yield encoded output chunks, then verify the process succeeded."""
        if self._process is None or self._process.stdout is None:
            raise AudioTranscodeError("audio transcoder was not started")
        while True:
            chunk = await self._process.stdout.read(self.chunk_size)
            if not chunk:
                break
            self._output_bytes += len(chunk)
            if self.max_output_bytes is not None and self._output_bytes > self.max_output_bytes:
                await self.abort()
                raise AudioShimError("Converted audio exceeds the size limit", status_code=413)
            yield chunk
        await self.close_input()
        returncode = await self._process.wait()
        await self._await_stderr()
        if self._input_error is not None:
            raise self._input_error
        if returncode != 0:
            raise self._process_error(f"Audio conversion failed (ffmpeg exit {returncode})")
        self._finished = True

    async def _await_stderr(self) -> None:
        if self._stderr_task is not None:
            try:
                await self._stderr_task
            except asyncio.CancelledError:
                pass

    def _process_error(self, message: str) -> AudioTranscodeError:
        detail = self.stderr_tail()
        return AudioTranscodeError(f"{message}: {detail}" if detail else message)

    async def _pump(self, source: AsyncIterable[bytes]) -> None:
        try:
            async for chunk in source:
                await self.write(chunk)
        except BaseException as exc:  # cancelled, disconnected, or bad input
            self._input_error = exc
            await self.abort()
            raise
        finally:
            await self.close_input()

    async def run(self, source: AsyncIterable[bytes]) -> AsyncIterator[bytes]:
        """Feed *source* while yielding the process output."""
        writer = asyncio.create_task(self._pump(source))
        try:
            async for chunk in self.read():
                yield chunk
            await writer
        except BaseException:
            await self.abort()
            writer.cancel()
            with contextlib.suppress(BaseException):
                await writer
            raise
        finally:
            if not self._finished:
                await self.abort()
            if not writer.done():
                writer.cancel()
                with contextlib.suppress(BaseException):
                    await writer
            else:
                with contextlib.suppress(BaseException):
                    writer.result()

    async def abort(self) -> None:
        """Terminate the process group; safe to call repeatedly or on cancel."""
        process = self._process
        if process is None:
            return
        with contextlib.suppress(ProcessLookupError):
            if process.returncode is None:
                try:
                    if os.name != "nt":
                        os.killpg(process.pid, 15)
                    else:  # pragma: no cover - Windows fallback
                        process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), DEFAULT_TERMINATE_TIMEOUT)
                except asyncio.TimeoutError:
                    try:
                        if os.name != "nt":
                            os.killpg(process.pid, 9)
                        else:  # pragma: no cover - Windows fallback
                            process.kill()
                    except ProcessLookupError:
                        pass
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(process.wait(), DEFAULT_TERMINATE_TIMEOUT)
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            with contextlib.suppress(BaseException):
                await self._stderr_task
        await self.close_input()


async def transcode_stream(
    source: AsyncIterable[bytes],
    *,
    output_codec: str,
    input_codec: Optional[str] = None,
    input_sample_rate: Optional[int] = None,
    input_channels: Optional[int] = None,
    bitrate: object = None,
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    application: object = None,
    max_output_bytes: Optional[int] = None,
    max_input_bytes: Optional[int] = None,
    executable: Optional[str] = None,
) -> AsyncIterator[bytes]:
    """Transcode an async byte stream, yielding output as ffmpeg emits it.

    A WAV source is parsed into raw PCM first. This is not an optimization: the
    WAV demuxer does not stream from a non-seekable pipe (FFmpeg ticket #7002),
    which would postpone every live TTS page until EOF.
    """
    effective_input = input_codec
    input_sample_format = "s16le"
    source_entry = get_codec(input_codec or "")
    if source_entry is not None and source_entry.id == "wav":
        header, source = await prepare_wav_stream(source)
        effective_input = "pcm"
        input_sample_rate = header.sample_rate
        input_channels = header.channels
        input_sample_format = header.sample_format
    command = build_command(
        output_codec=output_codec,
        input_codec=effective_input,
        input_sample_rate=input_sample_rate,
        input_channels=input_channels,
        input_sample_format=input_sample_format,
        bitrate=bitrate,
        sample_rate=sample_rate,
        channels=channels,
        application=application,
        executable=executable,
    )
    process = FfmpegStream(
        command,
        max_output_bytes=max_output_bytes,
        max_input_bytes=max_input_bytes,
    )
    await process.start()
    async for chunk in process.run(source):
        yield chunk


async def transcode_bytes(
    content: bytes,
    *,
    output_codec: str,
    input_codec: Optional[str] = None,
    input_sample_rate: Optional[int] = None,
    input_channels: Optional[int] = None,
    bitrate: object = None,
    sample_rate: Optional[int] = None,
    channels: Optional[int] = None,
    application: object = None,
    max_output_bytes: Optional[int] = None,
    executable: Optional[str] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> bytes:
    """Bounded in-memory transcode for uploads and tests."""

    async def source() -> AsyncIterator[bytes]:
        for offset in range(0, len(content), chunk_size):
            yield content[offset : offset + chunk_size]

    output = bytearray()
    async for chunk in transcode_stream(
        source(),
        output_codec=output_codec,
        input_codec=input_codec,
        input_sample_rate=input_sample_rate,
        input_channels=input_channels,
        bitrate=bitrate,
        sample_rate=sample_rate,
        channels=channels,
        application=application,
        max_output_bytes=max_output_bytes,
        executable=executable,
    ):
        output.extend(chunk)
    return bytes(output)


def pcm_layout_from_query(
    query: object = None,
    *,
    default_rate: int = DEFAULT_PCM_SAMPLE_RATE,
    default_channels: int = DEFAULT_PCM_CHANNELS,
) -> tuple[int, int]:
    """Read ``sample_rate``/``channels`` from a query mapping or string."""
    values: dict[str, str] = {}
    if isinstance(query, dict):
        values = {str(key): str(value) for key, value in query.items()}
    elif query:
        for pair in str(query).split("&"):
            key, _separator, value = pair.partition("=")
            values[key] = value
    return valid_layout(
        values.get("sample_rate") or default_rate,
        values.get("channels") or default_channels,
    ) or (default_rate, default_channels)


__all__ = [
    "FfmpegStream",
    "build_command",
    "ffmpeg_available",
    "ffmpeg_executable",
    "pcm_layout_from_query",
    "transcode_bytes",
    "transcode_stream",
]
