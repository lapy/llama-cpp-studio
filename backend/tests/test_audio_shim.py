"""Codec negotiation and streaming tests for the generic audio shim."""

from __future__ import annotations

import asyncio
import io
import wave

import pytest

from backend.audio import shim
from backend.audio.shim import (
    AudioCodecError,
    AudioTranscodePlan,
    accept_codec,
    build_command,
    codec_for_content_type,
    normalize_codec,
    plan_input,
    plan_output,
    requested_output_codec,
    sniff_codec,
    support_for_engine,
    transcode_bytes,
    transcode_stream,
)


def _wav(frames: int = 16000, rate: int = 16000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames * channels)
    return buffer.getvalue()


requires_ffmpeg = pytest.mark.skipif(
    not shim.ffmpeg_available(), reason="ffmpeg is required for live audio transcoding"
)


def test_codec_registry_normalizes_names_mimes_and_extensions():
    assert normalize_codec("WAV") == "wav"
    assert normalize_codec("audio/mpeg") == "mp3"
    assert normalize_codec(".opus") == "opus"
    assert normalize_codec("webm_opus") == "webm"
    assert normalize_codec("not-a-codec") is None
    assert codec_for_content_type("audio/ogg; codecs=opus") == "opus"
    assert codec_for_content_type("audio/x-wav") == "wav"


def test_codec_sniffing_prefers_magic_over_misleading_metadata():
    assert sniff_codec(b"RIFF....WAVEfmt ") == "wav"
    assert sniff_codec(b"OggS\x00\x02OpusHead....", content_type="audio/mpeg") == "opus"
    assert sniff_codec(b"fLaC....", content_type="audio/mpeg") == "flac"
    assert sniff_codec(b"ID3\x04\x00\x00", content_type="audio/wav") == "mp3"
    assert sniff_codec(b"\x1aE\xdf\xa3....", filename="clip.ogg") == "webm"


def test_accept_header_negotiation():
    assert accept_codec("audio/ogg; codecs=opus, audio/mpeg;q=0.5") == "opus"
    assert accept_codec("audio/mpeg;q=0.2, audio/ogg;q=0.9") == "ogg"
    assert accept_codec("audio/*") == "wav"
    assert accept_codec("*/*") is None
    assert accept_codec("audio/opus;q=0") is None


def test_requested_output_precedence_and_invalid_value():
    assert (
        requested_output_codec(
            body={"response_format": "opus"},
            query="response_format=mp3",
            accept="audio/flac",
        )
        == "opus"
    )
    assert requested_output_codec(body={}, query="format=mp3") == "mp3"
    assert requested_output_codec(body={}, accept="audio/webm") == "webm"
    assert requested_output_codec(body={"response_format": "json"}) is None
    with pytest.raises(AudioCodecError):
        requested_output_codec(body={"response_format": "wma"})


def test_default_support_is_conservative_and_engine_agnostic():
    support = support_for_engine("")
    assert support.input == {"wav"}
    assert support.output == {"wav"}
    assert support.streaming_input == {"pcm"}
    assert support.declared is False
    assert plan_input(engine_id="", source_codec="wav").transcodes is False
    assert plan_input(engine_id="", source_codec="pcm", live=True).transcodes is False
    decode = plan_input(engine_id="", source_codec="opus")
    assert decode.transcodes is True
    assert decode.target_codec == "wav"


def test_declared_engine_support_becomes_passthrough(monkeypatch):
    from types import SimpleNamespace

    import backend.engines.capabilities as engine_caps

    declared = SimpleNamespace(
        audio=True,
        audio_input_codecs=("wav", "pcm", "opus", "mp3"),
        audio_output_codecs=("wav", "opus", "mp3"),
    )
    monkeypatch.setattr(engine_caps, "capabilities_for", lambda _name: declared)
    support = support_for_engine("custom-audio-engine")
    assert support.declared is True
    assert plan_input(engine_id="custom-audio-engine", source_codec="opus").transcodes is False
    plan = plan_output(
        engine_id="custom-audio-engine",
        requested="opus",
        upstream_content_type="audio/wav",
    )
    assert plan.transcodes is True
    # An engine that already answered in the requested codec is left alone.
    native = plan_output(
        engine_id="custom-audio-engine",
        requested="opus",
        upstream_content_type="audio/opus",
    )
    assert native.transcodes is False


def test_output_plan_passthrough_and_transcode_matrix():
    native = plan_output(engine_id="", requested="wav", upstream_content_type="audio/wav")
    assert native.transcodes is False
    already = plan_output(engine_id="", requested="opus", upstream_content_type="audio/opus")
    assert already.transcodes is False
    encoded = plan_output(engine_id="", requested="opus", upstream_content_type="audio/wav")
    assert encoded.transcodes is True
    assert encoded.media_type.startswith("audio/opus")
    non_audio = plan_output(
        engine_id="", requested="opus", upstream_content_type="application/json"
    )
    assert non_audio.transcodes is False
    error = plan_output(
        engine_id="", requested="opus", upstream_content_type="audio/wav", status_code=500
    )
    assert error.transcodes is False


def test_build_command_uses_low_latency_streaming_flags():
    command = build_command(output_codec="opus", input_codec="wav")
    assert "-application" in command and "lowdelay" in command
    assert "-frame_duration" in command and "10" in command
    assert "-page_duration" in command
    assert "-flush_packets" in command
    assert command[-3:-1] == ["-f", "opus"]
    assert "pipe:1" in command
    mp3 = build_command(output_codec="mp3", input_codec="wav")
    assert "-write_xing" in mp3 and "0" in mp3


@requires_ffmpeg
@pytest.mark.asyncio
async def test_transcode_bytes_produces_each_streaming_codec():
    wav = _wav(frames=8000)
    expected = {
        "opus": b"OggS",
        "mp3": b"\xff",
        "aac": b"\xff",
        "flac": b"fLaC",
        "webm": b"\x1aE\xdf\xa3",
    }
    for codec, magic in expected.items():
        output = await transcode_bytes(wav, output_codec=codec, input_codec="wav")
        assert output.startswith(magic), codec
    pcm = await transcode_bytes(wav, output_codec="pcm", input_codec="wav")
    assert len(pcm) == 16000


@requires_ffmpeg
@pytest.mark.asyncio
async def test_streaming_transcode_emits_before_the_source_finishes():
    """The first encoded page is available while the engine is still talking."""
    wav = _wav(frames=32000)
    midpoint = len(wav) // 2
    release = asyncio.Event()

    async def source():
        yield wav[:midpoint]
        await asyncio.wait_for(release.wait(), timeout=5)
        yield wav[midpoint:]

    iterator = transcode_stream(source(), output_codec="opus", input_codec="wav")
    first = await asyncio.wait_for(iterator.__anext__(), timeout=10)
    assert first.startswith(b"OggS")
    # The source is deliberately still paused: output arrived without EOF.
    assert not release.is_set()
    release.set()
    rest = [chunk async for chunk in iterator]
    assert all(rest)


@requires_ffmpeg
@pytest.mark.asyncio
async def test_invalid_audio_fails_with_an_actionable_transport_error():
    async def source():
        yield b"not-audio"

    with pytest.raises(shim.AudioTranscodeError) as excinfo:
        async for _chunk in transcode_stream(source(), output_codec="opus", input_codec="wav"):
            pass
    assert "WAV" in str(excinfo.value)


@requires_ffmpeg
@pytest.mark.asyncio
async def test_transcode_stream_cancellation_closes_the_encoder():
    wav = _wav(frames=32000)

    async def source():
        yield wav

    iterator = transcode_stream(source(), output_codec="opus", input_codec="wav")
    await iterator.__anext__()
    await iterator.aclose()
    # Closing the consumer must not leave a generator or process error behind.
    with pytest.raises(StopAsyncIteration):
        await iterator.__anext__()


@requires_ffmpeg
@pytest.mark.asyncio
async def test_prepare_upload_converts_compressed_audio_for_a_wav_engine():
    from backend.audio.shim import prepare_upload

    opus = await transcode_bytes(_wav(frames=8000), output_codec="opus", input_codec="wav")
    prepared = await asyncio.to_thread(
        prepare_upload,
        opus,
        engine_id="",
        filename="memo.opus",
        content_type="audio/opus",
    )
    assert prepared.transcoded is True
    assert prepared.content_type == "audio/wav"
    assert prepared.content.startswith(b"RIFF")
    assert prepared.filename.endswith(".wav")


def test_prepare_upload_passthrough_for_a_native_codec(monkeypatch):
    from types import SimpleNamespace

    import backend.engines.capabilities as engine_caps
    from backend.audio.shim import prepare_upload

    monkeypatch.setattr(
        engine_caps,
        "capabilities_for",
        lambda _name: SimpleNamespace(
            audio=True,
            audio_input_codecs=("wav", "opus"),
            audio_output_codecs=("wav", "opus"),
        ),
    )
    payload = b"OggS" + b"OpusHead" + b"native-opus-payload"
    prepared = prepare_upload(
        payload,
        engine_id="custom-audio-engine",
        filename="memo.opus",
        content_type="audio/opus",
    )
    assert prepared.transcoded is False
    assert prepared.content == payload
    assert prepared.content_type == "audio/opus"


def test_prepare_upload_rejects_empty_audio():
    from backend.audio.shim import AudioCodecError, prepare_upload

    with pytest.raises(AudioCodecError):
        prepare_upload(b"", engine_id="")


def test_live_detection_is_transport_shaped_not_path_shaped():
    from backend.proxy.studio.audio_transport import is_live_audio_request

    def scope(path, content_type=b"audio/ogg"):
        return {
            "method": "POST",
            "path": path,
            "headers": [(b"content-type", content_type)],
            "query_string": b"model=demo",
        }

    assert is_live_audio_request(scope("/v1/audio/transcriptions")) is True
    assert is_live_audio_request(scope("/v1/audio/speech/live")) is True
    assert is_live_audio_request(scope("/audioapi/v1/audio/transcriptions")) is True
    assert is_live_audio_request(scope("/v1/audio/speech", b"application/json")) is False
    assert is_live_audio_request(scope("/v1/chat/completions")) is False
    assert (
        is_live_audio_request(
            {"method": "POST", "path": "/v1/audio/x", "headers": [], "query_string": b""}
        )
        is False
    )


def test_multipart_model_field_is_resolved_without_parsing_the_file():
    from backend.audio.routing import multipart_field_value

    body = (
        b"--boundary\r\n"
        b'Content-Disposition: form-data; name="model"\r\n\r\n'
        b"asr-demo\r\n"
        b"--boundary\r\n"
        b'Content-Disposition: form-data; name="file"; filename="memo.opus"\r\n'
        b"Content-Type: audio/opus\r\n\r\n" + b"OggS-not-really-a-model" + b"\r\n--boundary--\r\n"
    )
    assert multipart_field_value(body, "multipart/form-data; boundary=boundary") == "asr-demo"
    assert multipart_field_value(body, "application/json") == ""


@pytest.mark.asyncio
async def test_sse_speech_audio_is_unwrapped_from_split_events():
    import base64

    from backend.audio.shim import sse_audio_pcm

    first = b"\x01\x00" * 160
    second = b"\x02\x00" * 160
    stream = (
        b'data: {"type":"speech.audio.delta","audio":"'
        + base64.b64encode(first)
        + b'"}\n\ndata: {"type":"speech.audio.delta","audio":"'
        + base64.b64encode(second)
        + b'"}\n\ndata: [DONE]\n\n'
    )
    chunks = [stream[:17], stream[17:53], stream[53:]]

    async def source():
        for chunk in chunks:
            yield chunk

    output = b"".join([chunk async for chunk in sse_audio_pcm(source())])
    assert output == first + second


@pytest.mark.asyncio
async def test_sse_speech_error_event_fails_loudly():
    from backend.audio.shim import AudioShimError, sse_audio_pcm

    async def source():
        yield b'data: {"type":"error","error":{"message":"synthesis failed"}}\n\n'

    with pytest.raises(AudioShimError, match="synthesis failed"):
        async for _chunk in sse_audio_pcm(source()):
            pass


def test_pipe_style_wav_sizes_are_repaired():
    import struct

    from backend.audio.shim import finalize_wav_bytes, wav_data_chunk_readable

    wav = bytearray(_wav(frames=100))
    struct.pack_into("<I", wav, 4, 0xFFFFFFFF)
    data_offset = wav.find(b"data")
    struct.pack_into("<I", wav, data_offset + 4, 0xFFFFFFFF)
    repaired = finalize_wav_bytes(bytes(wav))
    assert wav_data_chunk_readable(repaired)
    assert struct.unpack_from("<I", repaired, 4)[0] == len(repaired) - 8


def test_plan_defaults_are_frozen_values():
    assert AudioTranscodePlan().action == "none"
    with pytest.raises(shim.AudioShimError):
        build_command(output_codec="wma")
