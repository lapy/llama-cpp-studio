"""Inference-origin audio shim tests: response transcoding and live bodies."""

from __future__ import annotations

import asyncio
import io
import wave
from typing import Any

import httpx
import pytest

from backend.audio.shim import ffmpeg_available, transcode_bytes
from backend.proxy.studio.dataplane import ResolvedModel, StudioDataPlane


def _wav(frames: int = 8000, rate: int = 16000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames * channels)
    return buffer.getvalue()


class _Generation:
    upstream = "http://engine.test"


class _Registry:
    def __init__(self) -> None:
        self.released = False

    async def acquire(self, model: str) -> _Generation:
        assert model == "demo"
        return _Generation()

    def release(self, generation: _Generation) -> None:
        self.released = True

    def snapshot(self) -> list:
        return []


async def _plane(handler: Any) -> tuple[StudioDataPlane, _Registry]:
    registry = _Registry()
    plane = StudioDataPlane(
        registry,
        lambda name: ResolvedModel(name, engine_id="") if name == "demo" else None,
    )
    await plane.client.aclose()
    plane.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return plane, registry


def _scope(path: str, query: bytes, content_type: bytes = b"application/octet-stream") -> dict:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query,
        "root_path": "",
        "headers": [
            (b"content-type", content_type),
            (b"host", b"proxy.test"),
        ],
        "server": ("proxy.test", 80),
        "client": ("client.test", 50000),
    }


def test_dataplane_resolves_a_multipart_transcription_model():
    from backend.proxy.studio.dataplane import _requested_model

    body = (
        b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\nasr\r\n'
        b'--b\r\nContent-Disposition: form-data; name="file"; filename="x.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\nRIFF\r\n--b--\r\n"
    )
    scope = {
        "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
        "query_string": b"",
    }
    assert _requested_model(scope, body) == "asr"


@pytest.mark.asyncio
async def test_dataplane_unwraps_streaming_speech_sse_to_opus():
    import base64
    import json

    if not ffmpeg_available():
        pytest.skip("ffmpeg is required for response transcoding")
    pcm = b"\x00\x00" * 12_000  # 0.5 s of 24 kHz mono PCM16
    sse = (
        b'data: {"type":"speech.audio.delta","audio":"'
        + base64.b64encode(pcm[:12_000])
        + b'"}\n\ndata: {"type":"speech.audio.delta","audio":"'
        + base64.b64encode(pcm[12_000:])
        + b'"}\n\ndata: {"type":"speech.audio.done","timing":{"ttft_ms":1}}\n\n'
        b"data: [DONE]\n\n"
    )
    seen: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(await request.aread())
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(sse),
        )

    plane, _registry = await _plane(handler)
    transport = httpx.ASGITransport(app=plane)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/audio/speech",
            json={"model": "demo", "input": "hello", "response_format": "opus"},
        )
    await plane.close()
    assert seen["payload"]["response_format"] == "pcm"
    assert response.status_code == 200, response.text
    assert response.content.startswith(b"OggS")
    assert response.headers["content-type"].startswith("audio/opus")
    assert response.headers["x-studio-audio-transcode"] == "1"


@pytest.mark.asyncio
async def test_dataplane_rewrites_explicit_wav_to_pcm_for_streaming_speech():
    import base64
    import json

    if not ffmpeg_available():
        pytest.skip("ffmpeg is required for response transcoding")
    pcm = b"\x00\x00" * 8_000
    sse = (
        b'data: {"type":"speech.audio.delta","audio":"'
        + base64.b64encode(pcm)
        + b'"}\n\ndata: [DONE]\n\n'
    )
    seen: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(await request.aread())
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(sse),
        )

    plane, _registry = await _plane(handler)
    transport = httpx.ASGITransport(app=plane)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/audio/speech",
            json={"model": "demo", "input": "hello", "response_format": "wav"},
        )
    await plane.close()
    assert seen["payload"]["response_format"] == "pcm"
    assert response.status_code == 200, response.text
    assert response.content.startswith(b"RIFF")
    from backend.audio.shim import wav_data_chunk_readable

    assert wav_data_chunk_readable(response.content)


@pytest.mark.asyncio
async def test_dataplane_unwraps_streaming_speech_sse_to_default_wav():
    import base64

    if not ffmpeg_available():
        pytest.skip("ffmpeg is required for response transcoding")
    pcm = b"\x00\x00" * 8_000
    sse = (
        b'data: {"type":"speech.audio.delta","audio":"'
        + base64.b64encode(pcm)
        + b'"}\n\ndata: [DONE]\n\n'
    )

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(sse),
        )

    plane, _registry = await _plane(handler)
    transport = httpx.ASGITransport(app=plane)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/audio/speech",
            json={"model": "demo", "input": "hello"},
        )
    await plane.close()
    assert response.status_code == 200, response.text
    assert response.content.startswith(b"RIFF")
    assert response.headers["content-type"].startswith("audio/wav")
    from backend.audio.shim import wav_data_chunk_readable

    assert wav_data_chunk_readable(response.content)


@pytest.mark.asyncio
async def test_dataplane_transcodes_speech_output_when_engine_returns_wav():
    if not ffmpeg_available():
        pytest.skip("ffmpeg is required for response transcoding")
    wav = _wav()

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=wav, headers={"content-type": "audio/wav"})

    plane, registry = await _plane(handler)
    transport = httpx.ASGITransport(app=plane)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/audio/speech",
            json={"model": "demo", "input": "hello", "response_format": "opus"},
        )
    await plane.close()
    assert response.status_code == 200
    assert response.content.startswith(b"OggS")
    assert response.headers["content-type"].startswith("audio/opus")
    assert response.headers["x-studio-audio-transcode"] == "1"
    assert response.headers["x-studio-audio-codec"] == "opus"
    assert registry.released is True


@pytest.mark.asyncio
async def test_dataplane_leaves_native_codec_output_untouched():
    native = b"OggS" + b"native-opus-payload"

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "audio/opus"},
            stream=httpx.ByteStream(native),
        )

    plane, _registry = await _plane(handler)
    transport = httpx.ASGITransport(app=plane)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/audio/speech",
            json={"model": "demo", "response_format": "opus"},
        )
    await plane.close()
    assert response.content == native, (
        response.status_code,
        dict(response.headers),
        response.content,
    )
    assert "x-studio-audio-transcode" not in response.headers


@pytest.mark.asyncio
async def test_dataplane_negotiates_output_from_accept_header():
    if not ffmpeg_available():
        pytest.skip("ffmpeg is required for response transcoding")
    wav = _wav()

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=wav, headers={"content-type": "audio/wav"})

    plane, _registry = await _plane(handler)
    transport = httpx.ASGITransport(app=plane)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/audio/speech",
            json={"model": "demo", "input": "hello"},
            headers={"accept": "audio/webm"},
        )
    await plane.close()
    assert response.status_code == 200
    assert response.content.startswith(b"\x1aE\xdf\xa3")
    assert response.headers["content-type"].startswith("audio/webm")


@pytest.mark.asyncio
async def test_dataplane_live_pcm_body_is_forwarded_incrementally():
    chunks = [b"pcm-one", b"pcm-two", b"pcm-three"]
    pending = list(chunks)
    pulled: list[bytes] = []
    observed: list[tuple[bytes, tuple[bytes, ...]]] = []

    async def receive():
        if pending:
            chunk = pending.pop(0)
            pulled.append(chunk)
            return {"type": "http.request", "body": chunk, "more_body": True}
        return {"type": "http.request", "body": b"", "more_body": False}

    responses: list[dict] = []

    async def send(message):
        responses.append(message)

    class FakeClient:
        def build_request(self, method, url, **kwargs):
            from types import SimpleNamespace

            return SimpleNamespace(method=method, url=url, kwargs=kwargs)

        async def send(self, request, stream=True):
            content = request.kwargs["content"]
            assert hasattr(content, "__aiter__"), "live audio must not be buffered"
            async for chunk in content:
                observed.append((chunk, tuple(pulled)))
            return httpx.Response(
                200,
                content=b"data: [DONE]\n\n",
                headers={"content-type": "text/event-stream"},
            )

        async def aclose(self):
            return None

    plane, registry = await _plane(lambda _request: None)
    await plane.client.aclose()
    plane.client = FakeClient()
    await plane(
        _scope(
            "/v1/audio/transcriptions/live",
            b"model=demo&sample_format=s16le&sample_rate=16000&channels=1",
        ),
        receive,
        send,
    )
    await plane.close()
    forwarded = [(chunk, mark) for chunk, mark in observed if chunk]
    assert [chunk for chunk, _ in forwarded] == chunks
    for index, (_chunk, mark) in enumerate(forwarded):
        assert mark == tuple(chunks[: index + 1])
    assert responses[0]["status"] == 200
    assert registry.released is True


@pytest.mark.asyncio
async def test_dataplane_decodes_compressed_live_body_to_pcm():
    if not ffmpeg_available():
        pytest.skip("ffmpeg is required for live input transcoding")
    opus = await transcode_bytes(_wav(frames=8000), output_codec="opus", input_codec="wav")
    chunks = [opus[: len(opus) // 2], opus[len(opus) // 2 :]]
    pending = list(chunks)
    received = bytearray()
    seen_query = ""

    async def receive():
        if pending:
            chunk = pending.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": True}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(_message):
        return None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_query
        seen_query = request.url.query.decode()
        async for chunk in request.stream:
            received.extend(chunk)
        return httpx.Response(
            200, content=b"data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
        )

    plane, _registry = await _plane(handler)
    await plane(
        _scope(
            "/v1/audio/transcriptions/live",
            b"model=demo&sample_rate=16000&channels=1",
            content_type=b"audio/ogg",
        ),
        receive,
        send,
    )
    await plane.close()
    assert seen_query
    assert "sample_format=s16le" in seen_query
    assert "sample_rate=16000" in seen_query
    assert "channels=1" in seen_query
    # The engine receives raw PCM, not the Ogg Opus container it cannot read.
    assert received
    assert not received.startswith(b"OggS")
    assert len(received) % 2 == 0
