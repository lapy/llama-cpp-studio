"""Tests for persisted audio results: store, validation, Range serving and API."""

from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import struct
import wave
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.media import audio_results, audio_routes
from backend.media.audio_results import (
    AUDIO_RESULT_DB_NAME,
    AUDIO_RESULT_TABLE,
    AUDIO_RESULT_URL_PREFIX,
    MAX_AUDIO_RESULT_BYTES,
    AudioResultError,
    AudioResultListResponse,
    AudioResultNotFoundError,
    AudioResultResponse,
    AudioResultStore,
    AudioResultTooLargeError,
    AudioResultValidationError,
    WavHeader,
    parse_wav_header,
    sanitize_audio_filename,
    sniff_audio_type,
    validate_audio_result_id,
)

UTC_Z = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
RESULT_KEYS = {
    "id",
    "kind",
    "label",
    "filename",
    "mime_type",
    "size",
    "duration_s",
    "model_id",
    "model_label",
    "task",
    "task_label",
    "prompt",
    "input",
    "sample_rate",
    "channels",
    "created_at",
    "url",
}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
OPAQUE_AUDIO = b"\x00\x01\x02\x03opaque audio payload\x00"


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #


@pytest.fixture
def store(tmp_path: Path):
    instance = AudioResultStore(tmp_path / "media")
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def audio_api(tmp_path: Path):
    instance = AudioResultStore(tmp_path / "media")
    app.dependency_overrides[audio_routes.get_audio_result_store] = lambda: instance
    client = TestClient(app)
    try:
        yield client, instance
    finally:
        app.dependency_overrides.pop(audio_routes.get_audio_result_store, None)
        client.close()
        instance.close()


def wav_bytes(
    *, seconds: float = 0.25, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2
) -> bytes:
    """Build a valid PCM WAV in memory (no external binaries)."""
    frames = int(round(seconds * sample_rate)) * channels
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sample_width)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\x00" * (frames * sample_width))
    return buffer.getvalue()


def riff_wav(chunks: list[tuple[bytes, bytes]], *, riff_tag: bytes = b"RIFF") -> bytes:
    body = b"WAVE"
    for chunk_id, payload in chunks:
        body += chunk_id + struct.pack("<I", len(payload)) + payload
        if len(payload) % 2:
            body += b"\x00"
    return riff_tag + struct.pack("<I", len(body)) + body


def float_wav_bytes(*, seconds: float = 0.5, sample_rate: int = 8000, channels: int = 2) -> bytes:
    samples = int(round(seconds * sample_rate)) * channels
    data = b"\x00" * (samples * 4)
    block_align = channels * 4
    byte_rate = sample_rate * block_align
    fmt = struct.pack("<HHIIHH", 3, channels, sample_rate, byte_rate, block_align, 32)
    return riff_wav([(b"fmt ", fmt), (b"data", data)])


def pcm_fmt(
    *, format_tag: int = 1, channels: int = 1, sample_rate: int = 16000, bits: int = 16
) -> bytes:
    block_align = channels * bits // 8
    byte_rate = sample_rate * block_align
    return struct.pack("<HHIIHH", format_tag, channels, sample_rate, byte_rate, block_align, bits)


def extensible_pcm_fmt(*, channels: int = 2, sample_rate: int = 8000, bits: int = 16) -> bytes:
    """WAVE_FORMAT_EXTENSIBLE ``fmt `` chunk whose sub-format is PCM."""
    block_align = channels * bits // 8
    base = struct.pack(
        "<HHIIHHH",
        0xFFFE,
        channels,
        sample_rate,
        sample_rate * block_align,
        block_align,
        bits,
        22,
    )
    return base + struct.pack("<HI", bits, 3) + struct.pack("<H", 1) + b"\x00" * 14


def upload(
    client: TestClient,
    data: bytes | None = None,
    *,
    name: str = "voice.wav",
    content_type: str = "audio/wav",
    **fields: str,
):
    payload = wav_bytes() if data is None else data
    form = {key: str(value) for key, value in fields.items()}
    return client.post(
        "/api/media/audio-results",
        files={"file": (name, payload, content_type)},
        data=form,
    )


def _assert_utc(value: object) -> None:
    assert isinstance(value, str) and UTC_Z.match(value), value
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert parsed.tzinfo == timezone.utc


def _set_artifact_path(store: AudioResultStore, audio_id: str, value: str | None) -> None:
    conn = sqlite3.connect(store.db_path)
    try:
        conn.execute(
            f"UPDATE {AUDIO_RESULT_TABLE} SET artifact_path = ? WHERE id = ?",
            (value, audio_id),
        )
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Store schema, layout and atomic writes
# --------------------------------------------------------------------------- #


def test_store_initializes_dedicated_sqlite_schema(store: AudioResultStore, tmp_path: Path):
    root = (tmp_path / "media").resolve()
    assert store.root == root
    assert store.db_path == root / AUDIO_RESULT_DB_NAME
    assert store.db_path.name == "audio_results.sqlite3"
    assert store.audio_dir == root / "audio"
    assert store.audio_dir.is_dir()

    conn = sqlite3.connect(store.db_path)
    try:
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({AUDIO_RESULT_TABLE})")]
        assert columns == [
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
        ]
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert journal.lower() == "wal"
    finally:
        conn.close()

    # PRAGMAs are per-connection; every store connection must set them itself.
    operation_conn = store._connect()
    try:
        assert operation_conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
        assert operation_conn.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
    finally:
        operation_conn.close()

    # initialize() is idempotent and construction is repeatable on the same root.
    store.initialize()
    other = AudioResultStore(root)
    try:
        assert other.root == store.root and other.db_path == store.db_path
    finally:
        other.close()


def test_store_save_result_writes_file_and_contract_fields(store: AudioResultStore):
    data = wav_bytes(seconds=0.25, sample_rate=16000, channels=1)
    saved = store.save_result(
        data,
        label="Narration",
        filename="../../My Voice.WAV",
        mime_type="application/octet-stream",
        model_id="model-alpha",
        model_label="Alpha Voice",
        task="tts",
        task_label="Text to speech",
        prompt="Hello from the gallery.",
        input={"voice": "alloy", "speed": 1.25},
        sample_rate=999,
        channels=9,
    )
    audio_id = saved["id"]
    assert re.fullmatch(r"[0-9a-f]{32}", audio_id)
    assert saved == {
        "id": audio_id,
        "kind": "audio",
        "label": "Narration",
        "filename": "My Voice.wav",
        "mime_type": "audio/wav",
        "size": len(data),
        "duration_s": 0.25,
        "model_id": "model-alpha",
        "model_label": "Alpha Voice",
        "task": "tts",
        "task_label": "Text to speech",
        "prompt": "Hello from the gallery.",
        "input": {"voice": "alloy", "speed": 1.25},
        "sample_rate": 16000,
        "channels": 1,
        "created_at": saved["created_at"],
        "url": f"{AUDIO_RESULT_URL_PREFIX}/{audio_id}/audio",
        "artifact_path": f"audio/{audio_id}.wav",
    }
    _assert_utc(saved["created_at"])

    stored = store.audio_dir / f"{audio_id}.wav"
    assert stored.is_file()
    assert stored.read_bytes() == data
    assert list(store.audio_dir.iterdir()) == [stored]
    assert store.resolve_audio(audio_id) == stored.resolve()

    assert store.get_result(audio_id) == saved
    rows, total = store.list_results()
    assert total == 1 and rows == [saved]

    conn = sqlite3.connect(store.db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = dict(conn.execute(f"SELECT * FROM {AUDIO_RESULT_TABLE}").fetchone())
    finally:
        conn.close()
    assert row["id"] == audio_id
    assert row["label"] == "Narration"
    assert row["filename"] == "My Voice.wav"
    assert row["mime_type"] == "audio/wav"
    assert row["size_bytes"] == len(data)
    assert row["duration_s"] == 0.25
    assert row["model_id"] == "model-alpha"
    assert row["model_label"] == "Alpha Voice"
    assert row["task"] == "tts"
    assert row["task_label"] == "Text to speech"
    assert row["prompt"] == "Hello from the gallery."
    assert json.loads(row["input_json"]) == {"voice": "alloy", "speed": 1.25}
    assert row["sample_rate"] == 16000
    assert row["channels"] == 1
    assert row["artifact_path"] == f"audio/{audio_id}.wav"
    assert row["created_at"] == saved["created_at"]


def test_response_models_expose_public_contract_without_artifact_path(store: AudioResultStore):
    saved = store.save_result(wav_bytes(), filename="voice.wav", input={"k": "v"})
    assert "artifact_path" in saved  # internal storage detail on the store dict

    validated = AudioResultResponse.model_validate(saved)
    payload = validated.model_dump()
    assert set(payload) == RESULT_KEYS
    assert payload["kind"] == "audio"
    assert payload["input"] == {"k": "v"}
    assert "artifact_path" not in payload

    listing = AudioResultListResponse.model_validate(
        {"items": [saved], "total": 1, "limit": 50, "offset": 0}
    )
    assert listing.total == 1 and listing.items[0].id == saved["id"]


def test_atomic_write_failure_cleans_temp_and_leaves_no_row(
    store: AudioResultStore, monkeypatch: pytest.MonkeyPatch
):
    def fail_replace(_src: object, _dst: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(audio_results.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        store.save_result(wav_bytes(), filename="voice.wav")
    assert list(store.audio_dir.iterdir()) == []
    assert store.list_results() == ([], 0)


def test_row_insert_failure_removes_published_file(
    store: AudioResultStore, monkeypatch: pytest.MonkeyPatch
):
    def fail_insert(_record: object) -> None:
        raise RuntimeError("simulated insert failure")

    monkeypatch.setattr(store, "_insert_record", fail_insert)
    with pytest.raises(RuntimeError, match="simulated insert failure"):
        store.save_result(wav_bytes(), filename="voice.wav")
    assert list(store.audio_dir.iterdir()) == []
    assert store.list_results() == ([], 0)


def test_results_persist_across_store_instances(tmp_path: Path):
    root = tmp_path / "media"
    first = AudioResultStore(root)
    data = wav_bytes()
    saved = first.save_result(data, filename="voice.wav", model_id="model-alpha", input={"k": "v"})
    first.close()

    second = AudioResultStore(root)
    try:
        assert second.get_result(saved["id"]) == saved
        assert second.list_results() == ([saved], 1)
        assert second.resolve_audio(saved["id"]).read_bytes() == data
        assert second.delete_result(saved["id"]) is True
        assert second.get_result(saved["id"]) is None
    finally:
        second.close()


# --------------------------------------------------------------------------- #
# Type detection, filename sanitizing and WAV parsing
# --------------------------------------------------------------------------- #


def test_parse_wav_header_reads_pcm_and_float_chunks():
    mono = parse_wav_header(wav_bytes(seconds=0.25, sample_rate=16000, channels=1))
    assert mono == WavHeader(duration_s=0.25, sample_rate=16000, channels=1)

    stereo = parse_wav_header(wav_bytes(seconds=0.5, sample_rate=8000, channels=2, sample_width=2))
    assert stereo == WavHeader(duration_s=0.5, sample_rate=8000, channels=2)

    floating = parse_wav_header(float_wav_bytes(seconds=0.5, sample_rate=8000, channels=2))
    assert floating == WavHeader(duration_s=0.5, sample_rate=8000, channels=2)

    # 24-bit PCM derives duration from the header byte rate.
    pcm24 = parse_wav_header(wav_bytes(seconds=0.25, sample_rate=8000, channels=1, sample_width=3))
    assert pcm24 == WavHeader(duration_s=0.25, sample_rate=8000, channels=1)

    # WAVE_FORMAT_EXTENSIBLE resolves its sub-format GUID to PCM.
    extensible = riff_wav([(b"fmt ", extensible_pcm_fmt()), (b"data", b"\x00" * 16000)])
    assert parse_wav_header(extensible) == WavHeader(duration_s=0.5, sample_rate=8000, channels=2)


def test_parse_wav_header_handles_missing_or_unusable_chunks():
    assert parse_wav_header(b"") is None
    assert parse_wav_header(b"RIFF1234WAVE") is None  # truncated: no chunks
    assert parse_wav_header(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16) is None
    # Only the format chunk: channels/rate are usable, duration is unknown.
    fmt_only = riff_wav([(b"fmt ", pcm_fmt(channels=2, sample_rate=22050))])
    assert parse_wav_header(fmt_only) == WavHeader(duration_s=None, sample_rate=22050, channels=2)
    # A non-PCM/float codec tag is not decoded here.
    adpcm = riff_wav([(b"fmt ", pcm_fmt(format_tag=0x11)), (b"data", b"\x00" * 64)])
    assert parse_wav_header(adpcm) is None
    # Odd-sized chunks are word-aligned before the next chunk header.
    odd_fmt = riff_wav([(b"junk", b"abc"), (b"fmt ", pcm_fmt()), (b"data", b"\x00" * 3200)])
    assert parse_wav_header(odd_fmt) == WavHeader(duration_s=0.1, sample_rate=16000, channels=1)
    # Chunk order does not matter: ``data`` may precede ``fmt ``.
    data_first = riff_wav([(b"data", b"\x00" * 3200), (b"fmt ", pcm_fmt())])
    assert parse_wav_header(data_first) == WavHeader(duration_s=0.1, sample_rate=16000, channels=1)
    # A truncated data chunk is clamped to the bytes actually present.
    truncated = riff_wav([(b"fmt ", pcm_fmt()), (b"data", b"\x00" * 3200)])[:-1600]
    parsed = parse_wav_header(truncated)
    assert parsed is not None and parsed.duration_s == 0.05


def test_sniff_audio_type_recognizes_supported_signatures():
    assert sniff_audio_type(wav_bytes())[0] == "wav"
    assert sniff_audio_type(b"ID3\x04\x00\x00\x00\x00\x00\x00") == ("mp3", "audio/mpeg")
    assert sniff_audio_type(b"\xff\xfb\x90\x64") == ("mp3", "audio/mpeg")
    assert sniff_audio_type(b"\xff\xf3\x90\x64") == ("mp3", "audio/mpeg")
    assert sniff_audio_type(b"OggS\x00\x02") == ("ogg", "audio/ogg")
    assert sniff_audio_type(b"fLaC\x00\x00\x00\x22") == ("flac", "audio/flac")
    assert sniff_audio_type(b"\x00\x00\x00\x18ftypM4A ") == ("m4a", "audio/mp4")
    assert sniff_audio_type(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01") == ("webm", "audio/webm")

    for bad in (
        b"",
        b"RIFF1234WEBP",
        b"RIFF1234WAVE",  # only 12 bytes is still detected as WAV
        b"not audio at all",
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 16,
        # ADTS AAC shares the 0xFFF sync but is not an MP3 frame header.
        b"\xff\xf1\x50\x80\x02\x1f\xfc",
    ):
        expected = ("wav", "audio/wav") if bad == b"RIFF1234WAVE" else None
        assert sniff_audio_type(bad) == expected, bad


def test_sanitize_audio_filename_is_safe_and_extension_consistent():
    assert sanitize_audio_filename("../../etc/passwd.mp3", "wav") == "passwd.wav"
    assert sanitize_audio_filename("C:\\Users\\x\\voice.ogg", "wav") == "voice.wav"
    assert sanitize_audio_filename("bad\x00\x1fname<>.mp3", "wav") == "badname.wav"
    assert sanitize_audio_filename("My Voice.WAV", "wav") == "My Voice.wav"
    assert sanitize_audio_filename("track.wav", "mp3") == "track.mp3"
    assert sanitize_audio_filename("...", "wav") == "audio.wav"
    assert sanitize_audio_filename("", "mp3") == "audio.mp3"
    assert sanitize_audio_filename(".../", "flac") == "audio.flac"
    long_name = sanitize_audio_filename("x" * 500, "wav")
    assert long_name.endswith(".wav")
    assert len(long_name) <= 200


# --------------------------------------------------------------------------- #
# Upload validation
# --------------------------------------------------------------------------- #


MAGIC_FORMATS = [
    ("wav", "audio/wav", wav_bytes()),
    ("mp3", "audio/mpeg", b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 8),
    ("mp3", "audio/mpeg", b"\xff\xfb\x90\x64" + b"\x00" * 16),
    ("ogg", "audio/ogg", b"OggS\x00\x02" + b"\x00" * 20),
    ("flac", "audio/flac", b"fLaC\x00\x00\x00\x22" + b"\x00" * 20),
    ("m4a", "audio/mp4", b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00" + b"\x00" * 12),
    ("webm", "audio/webm", b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01" + b"\x00" * 16),
]


@pytest.mark.parametrize("extension,mime_type,payload", MAGIC_FORMATS)
def test_uploaded_formats_are_stored_with_canonical_extension_and_mime(
    audio_api, extension: str, mime_type: str, payload: bytes
):
    client, store = audio_api
    response = upload(client, payload, name="../../evil.html", content_type="text/html")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["kind"] == "audio"
    assert body["mime_type"] == mime_type
    assert body["filename"] == f"evil.{extension}"
    assert body["size"] == len(payload)
    stored = store.audio_dir / f"{body['id']}.{extension}"
    assert stored.read_bytes() == payload

    served = client.get(body["url"])
    assert served.status_code == 200
    assert served.headers["content-type"].startswith(mime_type)
    assert served.content == payload


def test_uploaded_wav_derives_duration_sample_rate_and_channels(audio_api):
    client, _store = audio_api
    data = wav_bytes(seconds=0.25, sample_rate=16000, channels=1)
    response = upload(
        client,
        data,
        name="voice.wav",
        label="Greeting",
        model_id="model-alpha",
        task="tts",
        sample_rate="48000",
        channels="2",
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["duration_s"] == 0.25
    assert body["sample_rate"] == 16000  # WAV header wins over form values
    assert body["channels"] == 1
    assert body["size"] == len(data)
    assert set(body) == RESULT_KEYS
    _assert_utc(body["created_at"])
    assert body["url"] == f"{AUDIO_RESULT_URL_PREFIX}/{body['id']}/audio"


def test_wav_form_values_fallback_when_header_is_unusable(audio_api):
    client, store = audio_api
    # RIFF/WAVE magic is present, but there is no usable fmt/data chunk.
    broken = b"RIFF\x24\x00\x00\x00WAVEJUNK"
    response = upload(
        client,
        broken,
        name="broken.wav",
        content_type="audio/wav",
        sample_rate="22050",
        channels="2",
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["mime_type"] == "audio/wav"
    assert body["duration_s"] is None
    assert body["sample_rate"] == 22050
    assert body["channels"] == 2

    # Non-WAV formats keep the supplied sample rate/channels and have no duration.
    mp3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 8
    response = upload(
        client,
        mp3,
        name="clip.mp3",
        content_type="audio/mpeg",
        sample_rate="44100",
        channels="2",
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["mime_type"] == "audio/mpeg"
    assert body["filename"] == "clip.mp3"
    assert body["duration_s"] is None
    assert body["sample_rate"] == 44100
    assert body["channels"] == 2
    assert len(list(store.audio_dir.iterdir())) == 2


def test_trusted_audio_content_type_requires_safe_extension(audio_api):
    client, store = audio_api
    accepted = upload(
        client,
        OPAQUE_AUDIO,
        name="raw.WAVE",
        content_type="audio/x-wav; codecs=1",
    )
    assert accepted.status_code == 201, accepted.text
    body = accepted.json()
    assert body["mime_type"] == "audio/wav"
    assert body["filename"] == "raw.wav"
    assert body["duration_s"] is None
    assert (store.audio_dir / f"{body['id']}.wav").read_bytes() == OPAQUE_AUDIO

    # ADTS AAC is not claimed as MP3; a trusted audio/aac type plus .aac is accepted.
    adts = b"\xff\xf1\x50\x80\x02\x1f\xfc" + b"\x00" * 8
    aac = upload(client, adts, name="clip.aac", content_type="audio/aac")
    assert aac.status_code == 201, aac.text
    assert aac.json()["mime_type"] == "audio/aac"
    assert aac.json()["filename"] == "clip.aac"

    # Additional safe audio extensions may use the trusted content-type fallback
    # and receive their canonical MIME type.
    aiff = upload(client, OPAQUE_AUDIO, name="take.aiff", content_type="audio/aiff")
    assert aiff.status_code == 201, aiff.text
    assert aiff.json()["mime_type"] == "audio/aiff"
    assert aiff.json()["filename"] == "take.aiff"

    # A content type alone (no safe audio extension) is not trusted.
    no_extension = upload(client, OPAQUE_AUDIO, name="raw.bin", content_type="audio/wav")
    assert no_extension.status_code == 400
    # A safe extension alone (non-audio content type) is not trusted either.
    not_audio_type = upload(
        client, OPAQUE_AUDIO, name="raw.wav", content_type="application/octet-stream"
    )
    assert not_audio_type.status_code == 400
    assert len(list(store.audio_dir.iterdir())) == 3
    assert store.list_results()[1] == 3


NON_AUDIO_UPLOADS = [
    ("empty.wav", b"", "audio/wav"),
    ("page.html", b"<!doctype html><html><body>not audio</body></html>", "text/html"),
    ("note.txt", b"just some text, definitely not an audio file", "text/plain"),
    ("fake.wav", b"<html><body>pretending to be audio</body></html>", "audio/wav"),
    ("fake.mp3", b"plain text pretending to be mp3", "audio/mpeg"),
    ("fake.wav", PNG_MAGIC + b"\x00" * 24, "audio/wav"),
    ("fake.wav", b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n", "audio/wav"),
    ("fake.wav", b"PK\x03\x04" + b"\x00" * 16, "audio/wav"),
    ("fake.wav", b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 16, "audio/wav"),
    ("fake.ogg", b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", "audio/ogg"),
    ("audio.wav", OPAQUE_AUDIO, "application/octet-stream"),
    ("audio.bin", OPAQUE_AUDIO, "audio/wav"),
    ("noext", OPAQUE_AUDIO, "audio/wav"),
    ("audio.wav", OPAQUE_AUDIO, "text/plain"),
]


@pytest.mark.parametrize("name,payload,content_type", NON_AUDIO_UPLOADS)
def test_non_audio_uploads_are_rejected(audio_api, name: str, payload: bytes, content_type: str):
    client, store = audio_api
    response = upload(client, payload, name=name, content_type=content_type)
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert isinstance(detail, str) and detail
    assert store.list_results() == ([], 0)
    assert list(store.audio_dir.iterdir()) == []


def test_size_limit_is_256_mib_and_oversized_uploads_leave_no_residue(
    audio_api, monkeypatch: pytest.MonkeyPatch
):
    client, store = audio_api
    assert MAX_AUDIO_RESULT_BYTES == 256 * 1024 * 1024
    wav = wav_bytes()

    # Store-level boundary with a small patched limit.
    monkeypatch.setattr(audio_results, "MAX_AUDIO_RESULT_BYTES", len(wav) + 64)
    accepted = store.save_result(wav, filename="ok.wav", mime_type="audio/wav")
    assert accepted["size"] == len(wav)
    with pytest.raises(AudioResultTooLargeError) as excinfo:
        store.save_result(wav + b"\x00" * 128, filename="big.wav", mime_type="audio/wav")
    assert excinfo.value.status_code == 413
    assert len(list(store.audio_dir.iterdir())) == 1

    # API-level boundary: an exact-limit upload is accepted, one byte more is 413.
    monkeypatch.setattr(audio_routes, "MAX_AUDIO_RESULT_BYTES", len(wav))
    boundary = upload(client, wav, name="boundary.wav")
    assert boundary.status_code == 201, boundary.text
    before_files = {path.name for path in store.audio_dir.iterdir()}
    before_total = store.list_results()[1]

    monkeypatch.setattr(audio_routes, "MAX_AUDIO_RESULT_BYTES", len(wav) - 1)
    rejected = upload(client, wav, name="too-big.wav")
    assert rejected.status_code == 413, rejected.text
    assert isinstance(rejected.json()["detail"], str)
    assert {path.name for path in store.audio_dir.iterdir()} == before_files
    assert store.list_results()[1] == before_total


def test_size_limit_still_applies_when_only_store_budget_is_patched(
    audio_api, monkeypatch: pytest.MonkeyPatch
):
    client, store = audio_api
    wav = wav_bytes()
    monkeypatch.setattr(audio_results, "MAX_AUDIO_RESULT_BYTES", 32)
    response = upload(client, wav, name="too-big.wav")
    assert response.status_code == 413, response.text
    assert store.list_results() == ([], 0)
    assert list(store.audio_dir.iterdir()) == []


def test_filename_sanitization_is_display_only_and_extension_consistent(audio_api, tmp_path: Path):
    client, store = audio_api
    wav = wav_bytes()
    response = upload(
        client,
        wav,
        name="../../outside/evil name.mp3",
        content_type="audio/mpeg",
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["filename"] == "evil name.wav"
    assert body["mime_type"] == "audio/wav"
    assert (store.audio_dir / f"{body['id']}.wav").read_bytes() == wav
    assert not (tmp_path / "outside").exists()
    assert not (tmp_path / "outside" / "evil.wav").exists()
    assert not (tmp_path / "outside" / "evil name.wav").exists()
    assert not (store.root / "evil.wav").exists()

    # The optional form ``filename`` overrides the multipart name for display,
    # but the extension still follows the detected type and the path is stripped.
    overridden = upload(
        client,
        wav,
        name="original.mp3",
        filename="../Custom Name.bin",
        content_type="audio/mpeg",
    )
    assert overridden.status_code == 201, overridden.text
    assert overridden.json()["filename"] == "Custom Name.wav"
    assert overridden.json()["mime_type"] == "audio/wav"

    # Empty/degenerate names fall back to audio.<ext>.
    fallback = store.save_result(wav)
    assert fallback["filename"] == "audio.wav"
    assert store.resolve_audio(fallback["id"]).name == f"{fallback['id']}.wav"


# --------------------------------------------------------------------------- #
# Metadata / input persistence
# --------------------------------------------------------------------------- #


def test_metadata_and_input_json_are_persisted(audio_api):
    client, store = audio_api
    input_payload = {"voice": "alloy", "speed": 1.25, "seed": 7, "nested": {"a": [1, 2]}}
    response = upload(
        client,
        wav_bytes(),
        name="voice.wav",
        label="Morning brief",
        model_id="model-alpha",
        model_label="Alpha TTS",
        task="tts",
        task_label="Text to speech",
        prompt="Hello there",
        input_json=json.dumps(input_payload),
        sample_rate="44100",
        channels="2",
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert set(body) == RESULT_KEYS
    assert body["label"] == "Morning brief"
    assert body["model_id"] == "model-alpha"
    assert body["model_label"] == "Alpha TTS"
    assert body["task"] == "tts"
    assert body["task_label"] == "Text to speech"
    assert body["prompt"] == "Hello there"
    assert body["input"] == input_payload
    assert body["sample_rate"] == 16000 and body["channels"] == 1
    assert body["duration_s"] == 0.25

    fetched = client.get(f"/api/media/audio-results/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == body

    stored = store.get_result(body["id"])
    assert stored is not None
    assert stored["input"] == input_payload
    assert stored["artifact_path"] == f"audio/{body['id']}.wav"
    assert "artifact_path" not in body

    conn = sqlite3.connect(store.db_path)
    try:
        raw = conn.execute(
            f"SELECT input_json, size_bytes FROM {AUDIO_RESULT_TABLE} WHERE id = ?",
            (body["id"],),
        ).fetchone()
    finally:
        conn.close()
    assert json.loads(raw[0]) == input_payload
    assert raw[1] == body["size"] == len(wav_bytes())


def test_optional_metadata_defaults_and_blank_label(audio_api):
    client, _store = audio_api
    body = upload(client, wav_bytes(), name="voice.wav").json()
    assert body["label"] == "Audio"
    assert body["input"] is None
    assert body["model_id"] == ""
    assert body["model_label"] == ""
    assert body["task"] == ""
    assert body["task_label"] == ""
    assert body["prompt"] == ""
    assert body["duration_s"] == 0.25
    assert body["sample_rate"] == 16000 and body["channels"] == 1

    blank_label = upload(client, wav_bytes(), name="voice2.wav", label="   ").json()
    assert blank_label["label"] == "Audio"

    # Empty and JSON-null input_json are both treated as absent.
    for raw in ("", "   ", "null"):
        response = upload(client, wav_bytes(), name="voice3.wav", input_json=raw)
        assert response.status_code == 201, response.text
        assert response.json()["input"] is None


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", '"hello"', "42"])
def test_invalid_input_json_is_rejected(audio_api, raw: str):
    client, store = audio_api
    response = upload(client, wav_bytes(), input_json=raw)
    assert response.status_code == 400, response.text
    assert "input_json" in response.json()["detail"]
    assert store.list_results() == ([], 0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sample_rate", "abc"),
        ("sample_rate", "0"),
        ("sample_rate", "-4"),
        ("sample_rate", "1.5"),
        ("channels", "two"),
        ("channels", "0"),
        ("channels", "-1"),
    ],
)
def test_invalid_integer_form_fields_are_rejected(audio_api, field: str, value: str):
    client, store = audio_api
    response = upload(client, wav_bytes(), **{field: value})
    assert response.status_code == 400, response.text
    assert field in response.json()["detail"]
    assert store.list_results() == ([], 0)
    assert list(store.audio_dir.iterdir()) == []


@pytest.mark.parametrize(
    "fields",
    [
        {"label": "x" * 201},
        {"model_id": "x" * 257},
        {"model_label": "x" * 257},
        {"task": "x" * 257},
        {"task_label": "x" * 257},
        {"prompt": "x" * 200_001},
    ],
)
def test_overlong_metadata_is_rejected_without_writing(audio_api, fields: dict[str, str]):
    client, store = audio_api
    response = upload(client, wav_bytes(), **fields)
    assert response.status_code == 400, response.text
    assert isinstance(response.json()["detail"], str)
    assert store.list_results() == ([], 0)
    assert list(store.audio_dir.iterdir()) == []


# --------------------------------------------------------------------------- #
# Listing, pagination and metadata lookups
# --------------------------------------------------------------------------- #


def test_list_is_newest_first_with_pagination_and_query_bounds(audio_api):
    client, store = audio_api
    assert client.get("/api/media/audio-results").json() == {
        "items": [],
        "total": 0,
        "limit": 50,
        "offset": 0,
    }
    created: list[str] = []
    for index in range(5):
        response = upload(client, wav_bytes(), name=f"voice-{index}.wav")
        assert response.status_code == 201, response.text
        created.append(response.json()["id"])

    first = client.get("/api/media/audio-results")
    assert first.status_code == 200
    body = first.json()
    assert set(body) == {"items", "total", "limit", "offset"}
    assert body["total"] == 5 and body["limit"] == 50 and body["offset"] == 0
    assert [item["id"] for item in body["items"]] == list(reversed(created))
    assert set(body["items"][0]) == RESULT_KEYS

    page = client.get("/api/media/audio-results", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 5 and page["limit"] == 2 and page["offset"] == 1
    assert [item["id"] for item in page["items"]] == [created[3], created[2]]

    tail = client.get("/api/media/audio-results", params={"limit": 10, "offset": 4}).json()
    assert tail["total"] == 5 and tail["limit"] == 10 and tail["offset"] == 4
    assert [item["id"] for item in tail["items"]] == [created[0]]

    empty = client.get("/api/media/audio-results", params={"offset": 99}).json()
    assert empty["items"] == [] and empty["total"] == 5 and empty["offset"] == 99

    for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"limit": "abc"}):
        assert client.get("/api/media/audio-results", params=params).status_code == 422

    with pytest.raises(AudioResultValidationError):
        store.list_results(limit=0)
    with pytest.raises(AudioResultValidationError):
        store.list_results(offset=-1)
    with pytest.raises(AudioResultValidationError):
        store.list_results(limit=True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_id",
    [
        "missing",
        "0" * 31,
        "0" * 33,
        "A" * 32,
        "g" * 32,
        "..%2F..%2Fetc",
    ],
)
def test_invalid_or_missing_ids_return_404(audio_api, bad_id: str):
    client, _store = audio_api
    assert client.get(f"/api/media/audio-results/{bad_id}").status_code == 404
    assert client.get(f"/api/media/audio-results/{bad_id}/audio").status_code == 404
    # Starlette's TestClient can answer HEAD for an encoded-slash path with 405
    # instead of reaching the explicit HEAD handler; either way a malformed id
    # never resolves to audio content.
    assert client.head(f"/api/media/audio-results/{bad_id}/audio").status_code in (404, 405)
    assert client.delete(f"/api/media/audio-results/{bad_id}").status_code in (404, 405)


def test_unknown_valid_id_returns_404_with_detail(audio_api):
    client, _store = audio_api
    missing = "0" * 32
    metadata = client.get(f"/api/media/audio-results/{missing}")
    assert metadata.status_code == 404
    assert isinstance(metadata.json()["detail"], str)
    audio = client.get(f"/api/media/audio-results/{missing}/audio")
    assert audio.status_code == 404
    assert isinstance(audio.json()["detail"], str)
    assert client.delete(f"/api/media/audio-results/{missing}").status_code == 404


def test_store_id_validation_and_lookup_errors(store: AudioResultStore):
    saved = store.save_result(wav_bytes(), filename="voice.wav")
    for bad in (
        "",
        "abc",
        "a" * 31,
        "a" * 33,
        "A" * 32,
        "g" * 32,
        "../" + "a" * 29,
        "a" * 32 + "\x00",
    ):
        with pytest.raises(AudioResultValidationError):
            validate_audio_result_id(bad)
        assert store.get_result(bad) is None
        assert store.delete_result(bad) is False
        with pytest.raises(AudioResultNotFoundError):
            store.resolve_audio(bad)

    missing = "0" * 32
    assert store.get_result(missing) is None
    assert store.delete_result(missing) is False
    with pytest.raises(AudioResultNotFoundError) as excinfo:
        store.resolve_audio(missing)
    assert excinfo.value.status_code == 404

    assert validate_audio_result_id(saved["id"]) == saved["id"]
    assert store.resolve_audio(saved["id"]) == (store.audio_dir / f"{saved['id']}.wav").resolve()
    assert AudioResultValidationError.status_code == 400
    assert AudioResultTooLargeError.status_code == 413
    assert AudioResultNotFoundError.status_code == 404
    assert issubclass(AudioResultTooLargeError, AudioResultValidationError)
    assert issubclass(AudioResultValidationError, AudioResultError)


# --------------------------------------------------------------------------- #
# Audio serving: Range, HEAD and content type
# --------------------------------------------------------------------------- #


def test_audio_serving_supports_range_and_head(audio_api):
    client, store = audio_api
    wav = wav_bytes(seconds=0.25, sample_rate=16000, channels=1)
    created = upload(client, wav, name="Voice Clip.WAV", content_type="audio/wav").json()
    assert created["filename"] == "Voice Clip.wav"
    url = created["url"]
    assert url == f"/api/media/audio-results/{created['id']}/audio"

    full = client.get(url)
    assert full.status_code == 200
    assert full.content == wav
    assert full.headers["content-type"].startswith("audio/wav")
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-length"] == str(len(wav))
    disposition = full.headers["content-disposition"]
    assert disposition.startswith("inline")
    assert "Voice Clip.wav" in unquote(disposition)

    ranged = client.get(url, headers={"Range": "bytes=2-5"})
    assert ranged.status_code == 206
    assert ranged.content == wav[2:6]
    assert ranged.headers["content-range"] == f"bytes 2-5/{len(wav)}"
    assert ranged.headers["accept-ranges"] == "bytes"
    assert ranged.headers["content-type"].startswith("audio/wav")
    assert ranged.headers["content-length"] == "4"

    open_ended = client.get(url, headers={"Range": "bytes=100-"})
    assert open_ended.status_code == 206
    assert open_ended.content == wav[100:]
    assert open_ended.headers["content-range"] == f"bytes 100-{len(wav) - 1}/{len(wav)}"

    head = client.head(url)
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-length"] == str(len(wav))
    assert head.headers["content-type"].startswith("audio/wav")
    assert head.headers["accept-ranges"] == "bytes"

    assert store.resolve_audio(created["id"]).read_bytes() == wav


def test_audio_serving_uses_canonical_mime_for_non_wav_formats(audio_api):
    client, _store = audio_api
    payload = b"OggS\x00\x02" + b"\x00" * 32
    created = upload(client, payload, name="clip.bin", content_type="application/octet-stream")
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["mime_type"] == "audio/ogg" and body["filename"] == "clip.ogg"
    full = client.get(body["url"])
    assert full.status_code == 200
    assert full.headers["content-type"].startswith("audio/ogg")
    ranged = client.get(body["url"], headers={"Range": "bytes=0-3"})
    assert ranged.status_code == 206
    assert ranged.content == b"OggS"
    assert ranged.headers["content-range"] == f"bytes 0-3/{len(payload)}"


# --------------------------------------------------------------------------- #
# Delete
# --------------------------------------------------------------------------- #


def test_delete_removes_row_file_and_then_returns_404(audio_api):
    client, store = audio_api
    first = upload(client, wav_bytes(), name="first.wav").json()
    second = upload(client, wav_bytes(seconds=0.5, sample_rate=8000), name="second.wav").json()
    first_path = store.audio_dir / f"{first['id']}.wav"
    second_path = store.audio_dir / f"{second['id']}.wav"
    assert first_path.is_file() and second_path.is_file()

    deleted = client.delete(f"/api/media/audio-results/{first['id']}")
    assert deleted.status_code == 204
    assert deleted.content == b""
    assert not first_path.exists()
    assert store.get_result(first["id"]) is None
    assert store.resolve_audio(second["id"]) == second_path.resolve()

    assert client.get(f"/api/media/audio-results/{first['id']}").status_code == 404
    assert client.get(first["url"]).status_code == 404
    assert client.head(first["url"]).status_code == 404
    assert client.delete(f"/api/media/audio-results/{first['id']}").status_code == 404

    listing = client.get("/api/media/audio-results").json()
    assert listing["total"] == 1
    assert [item["id"] for item in listing["items"]] == [second["id"]]
    assert client.get(f"/api/media/audio-results/{second['id']}").status_code == 200


def test_store_delete_tolerates_missing_file_and_invalid_ids(store: AudioResultStore):
    saved = store.save_result(wav_bytes(), filename="voice.wav")
    (store.audio_dir / f"{saved['id']}.wav").unlink()
    with pytest.raises(AudioResultNotFoundError):
        store.resolve_audio(saved["id"])
    assert store.delete_result(saved["id"]) is True
    assert store.get_result(saved["id"]) is None
    assert store.delete_result(saved["id"]) is False
    assert store.delete_result("not-an-id") is False


# --------------------------------------------------------------------------- #
# Store isolation, dependency resolution and path containment
# --------------------------------------------------------------------------- #


def test_stores_in_separate_roots_are_isolated(tmp_path: Path):
    first = AudioResultStore(tmp_path / "one" / "media")
    second = AudioResultStore(tmp_path / "two" / "media")
    try:
        saved = first.save_result(wav_bytes(), filename="voice.wav")
        assert first.get_result(saved["id"]) is not None
        assert second.get_result(saved["id"]) is None
        assert second.list_results() == ([], 0)
        with pytest.raises(AudioResultNotFoundError):
            second.resolve_audio(saved["id"])
        assert second.delete_result(saved["id"]) is False
        assert first.get_result(saved["id"]) == saved
        assert (tmp_path / "one" / "media" / "audio" / f"{saved['id']}.wav").is_file()
        assert (
            not (tmp_path / "two" / "media" / "audio").exists()
            or list((tmp_path / "two" / "media" / "audio").iterdir()) == []
        )
    finally:
        first.close()
        second.close()


def test_dependency_uses_studio_data_dir_and_override_isolates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_root = tmp_path / "data-root"
    monkeypatch.setenv("STUDIO_DATA_DIR", str(data_root))
    audio_routes.reset_audio_result_store()
    client = TestClient(app)
    try:
        default_store = audio_routes.get_audio_result_store()
        assert default_store.root == (data_root / "media").resolve()
        assert default_store.db_path == default_store.root / AUDIO_RESULT_DB_NAME
        assert default_store.audio_dir == default_store.root / "audio"
        response = upload(client, wav_bytes(), name="default.wav")
        assert response.status_code == 201, response.text
        default_result = response.json()
        assert (data_root / "media" / "audio" / f"{default_result['id']}.wav").is_file()
        assert client.get("/api/media/audio-results").json()["total"] == 1

        # A dependency override serves a completely separate store/root.
        override_store = AudioResultStore(tmp_path / "override" / "media")
        app.dependency_overrides[audio_routes.get_audio_result_store] = lambda: override_store
        try:
            assert client.get("/api/media/audio-results").json()["total"] == 0
            isolated = upload(client, wav_bytes(), name="override.wav")
            assert isolated.status_code == 201, isolated.text
            isolated_id = isolated.json()["id"]
            assert override_store.get_result(isolated_id) is not None
            assert default_store.get_result(isolated_id) is None
            assert client.get(f"/api/media/audio-results/{default_result['id']}").status_code == 404
            assert client.get(f"/api/media/audio-results/{isolated_id}").status_code == 200
        finally:
            app.dependency_overrides.pop(audio_routes.get_audio_result_store, None)
            override_store.close()

        # Removing the override restores the default-root store.
        assert client.get(f"/api/media/audio-results/{default_result['id']}").status_code == 200
        assert client.get("/api/media/audio-results").json()["total"] == 1
    finally:
        audio_routes.reset_audio_result_store()
        client.close()


def test_resolve_audio_rejects_tampered_paths(store: AudioResultStore, tmp_path: Path):
    saved = store.save_result(wav_bytes(), filename="voice.wav")
    audio_id = saved["id"]
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret outside bytes")
    expected = store.resolve_audio(audio_id)

    tampered_paths = [
        "../outside.wav",
        "audio/../outside.wav",
        "../../outside.wav",
        str(outside),
        outside.as_posix(),
        f"audio/{'f' * 32}.wav",
        f"audio/sub/{audio_id}.wav",
        f"audio/{audio_id}.exe",
        "audio\\..\\outside.wav",
        "",
    ]
    for tampered in tampered_paths:
        _set_artifact_path(store, audio_id, tampered)
        with pytest.raises(AudioResultValidationError):
            store.resolve_audio(audio_id)
        with pytest.raises(AudioResultValidationError):
            store.delete_result(audio_id)
        assert outside.read_bytes() == b"secret outside bytes"
        assert expected.is_file()

    _set_artifact_path(store, audio_id, f"audio/{audio_id}.wav")
    assert store.resolve_audio(audio_id) == expected
    assert store.delete_result(audio_id) is True
    assert store.get_result(audio_id) is None


def test_audio_route_rejects_tampered_artifact_path(audio_api):
    client, store = audio_api
    saved = upload(client, wav_bytes(), name="voice.wav").json()
    outside = store.root.parent / "outside.wav"
    outside.write_bytes(b"secret outside bytes")
    _set_artifact_path(store, saved["id"], "../outside.wav")

    # Metadata is still readable; the file route and delete refuse to escape.
    assert client.get(f"/api/media/audio-results/{saved['id']}").status_code == 200
    audio = client.get(saved["url"])
    assert audio.status_code == 400
    assert isinstance(audio.json()["detail"], str)
    deleted = client.delete(f"/api/media/audio-results/{saved['id']}")
    assert deleted.status_code == 400
    assert isinstance(deleted.json()["detail"], str)
    assert outside.read_bytes() == b"secret outside bytes"
    assert store.get_result(saved["id"]) is not None


def test_management_auth_applies_to_audio_routes(audio_api, monkeypatch: pytest.MonkeyPatch):
    client, store = audio_api
    saved = store.save_result(wav_bytes(), filename="voice.wav", mime_type="audio/wav")
    monkeypatch.setenv("STUDIO_ACCESS_MODE", "remote")
    monkeypatch.setenv("STUDIO_API_TOKEN", "studio-test-token")

    # The store dependency override applies to every request, but the existing
    # management middleware still rejects unauthenticated remote callers.
    assert client.get("/api/media/audio-results").status_code == 401
    assert client.get(f"/api/media/audio-results/{saved['id']}").status_code == 401
    assert client.get(saved["url"]).status_code == 401
    assert client.delete(f"/api/media/audio-results/{saved['id']}").status_code == 401
    assert store.get_result(saved["id"]) is not None

    headers = {"Authorization": "Bearer studio-test-token"}
    authorized = client.get("/api/media/audio-results", headers=headers)
    assert authorized.status_code == 200
    assert authorized.json()["total"] == 1
    assert client.get(saved["url"], headers=headers).status_code == 200


def test_resolve_audio_rejects_symlink_escape(store: AudioResultStore, tmp_path: Path):
    saved = store.save_result(wav_bytes(), filename="voice.wav")
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"secret outside bytes")
    link = store.audio_dir / f"{saved['id']}.wav"
    link.unlink()
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available in this environment")

    with pytest.raises(AudioResultValidationError):
        store.resolve_audio(saved["id"])
    with pytest.raises(AudioResultValidationError):
        store.delete_result(saved["id"])
    assert outside.read_bytes() == b"secret outside bytes"
    assert store.get_result(saved["id"]) is not None
