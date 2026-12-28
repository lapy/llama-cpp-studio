"""Tests for the content-addressed PNG/JPEG/WebP asset store."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from backend.media.assets import (
    ASSET_ID_HEX_LENGTH,
    MAX_ASSET_BYTES,
    AssetError,
    AssetNotFoundError,
    AssetTooLargeError,
    AssetValidationError,
    MediaAssetStore,
    sniff_image_type,
    validate_asset_id,
)
from backend.media.contracts import MediaAssetResponse

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
ASSET_ID_A = "a" * 32


def png_payload(tag: bytes = b"one") -> bytes:
    """PNG magic plus a minimal IHDR-shaped body (only the signature is sniffed)."""
    return (
        PNG_MAGIC
        + b"\x00\x00\x00\rIHDR"
        + b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
        + tag
    )


def jpeg_payload(tag: bytes = b"one") -> bytes:
    return (
        JPEG_MAGIC + b"\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + tag + b"\xff\xd9"
    )


def webp_payload(tag: bytes = b"one") -> bytes:
    body = b"VP8 " + tag
    return b"RIFF" + (len(body) + 4).to_bytes(4, "little") + b"WEBP" + body


@pytest.fixture
def assets(tmp_path: Path) -> MediaAssetStore:
    return MediaAssetStore(tmp_path / "media")


def _asset_files(store: MediaAssetStore) -> list[str]:
    return sorted(path.name for path in store.assets_dir.iterdir())


# --------------------------------------------------------------------------- #
# Sniffing and uploads
# --------------------------------------------------------------------------- #


def test_sniff_image_type_uses_magic_bytes_only():
    assert sniff_image_type(png_payload()) == ("png", "image/png")
    assert sniff_image_type(jpeg_payload()) == ("jpg", "image/jpeg")
    assert sniff_image_type(webp_payload()) == ("webp", "image/webp")
    for bad in (
        b"",
        b"GIF89a" + b"\x00" * 20,
        b"\x89PNG\r\n\x1a",
        b"\xff\xd8",
        b"RIFX1234WEBP",
        b"RIFF1234WAVE",
        b"<html>not an image</html>",
    ):
        assert sniff_image_type(bad) is None


def test_save_upload_png_jpeg_webp_content_addressed_layout(assets: MediaAssetStore):
    cases = [
        (png_payload(b"png"), "png", "image/png"),
        (jpeg_payload(b"jpeg"), "jpg", "image/jpeg"),
        (webp_payload(b"webp"), "webp", "image/webp"),
    ]
    expected_files = []
    for data, ext, mime_type in cases:
        digest = hashlib.sha256(data).hexdigest()
        result = assets.save_upload(
            data,
            filename="../../photo." + ext,
            content_type="application/octet-stream",
        )
        asset_id = digest[:ASSET_ID_HEX_LENGTH]
        assert asset_id == digest[:32]
        assert result == {
            "asset_id": asset_id,
            "url": f"/api/media/assets/{asset_id}",
            "sha256": digest,
            "mime_type": mime_type,
            "size": len(data),
            "filename": f"{asset_id}.{ext}",
        }
        assert MediaAssetResponse.model_validate(result).mime_type == mime_type

        stored = assets.assets_dir / f"{asset_id}.{ext}"
        expected_files.append(stored.name)
        assert stored.is_file()
        assert stored.read_bytes() == data
        assert assets.resolve(asset_id) == stored.resolve()
        assert assets.asset_url(asset_id) == result["url"]
        assert assets.get_metadata(asset_id) == result

    assert _asset_files(assets) == sorted(expected_files)
    # No temp files survive a successful write.
    assert not [name for name in _asset_files(assets) if name.endswith(".tmp")]


def test_save_upload_accepts_bytes_like_objects(assets: MediaAssetStore):
    data = png_payload(b"bytes-like")
    from_bytearray = assets.save_upload(bytearray(data))
    from_memoryview = assets.save_upload(memoryview(data))
    assert from_bytearray == from_memoryview
    assert from_bytearray["sha256"] == hashlib.sha256(data).hexdigest()


def test_content_type_and_filename_are_not_trusted(assets: MediaAssetStore, tmp_path: Path):
    # Bytes win over a lying MIME type and extension.
    data = png_payload(b"mismatch")
    result = assets.save_upload(data, filename="../../evil.jpg", content_type="text/plain")
    assert result["mime_type"] == "image/png"
    assert result["filename"].endswith(".png")
    assert assets.resolve(result["asset_id"]).read_bytes() == data
    assert not (tmp_path / "evil.jpg").exists()
    assert not (tmp_path / "media" / "evil.jpg").exists()
    assert _asset_files(assets) == [result["filename"]]

    # A trustworthy-looking name/content type cannot make non-image bytes pass.
    for payload in (
        b"<html>not an image</html>",
        b"GIF89a" + b"\x00" * 16,
        b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n",
        b"\x89PNG\r\n\x1a",  # truncated PNG signature
        b"\xff\xd8",  # truncated JPEG signature
        b"RIFX1234WEBP",  # WEBP-like body behind the wrong RIFF container
    ):
        with pytest.raises(AssetValidationError):
            assets.save_upload(payload, filename="photo.png", content_type="image/png")
    assert _asset_files(assets) == [result["filename"]]
    assert not (tmp_path / "media" / "photo.png").exists()


def test_empty_upload_is_rejected(assets: MediaAssetStore):
    with pytest.raises(AssetValidationError) as excinfo:
        assets.save_upload(b"", filename="empty.png", content_type="image/png")
    assert excinfo.value.status_code == 400
    assert not isinstance(excinfo.value, AssetTooLargeError)
    assert _asset_files(assets) == []

    with pytest.raises(AssetValidationError):
        assets.save_upload("not bytes")  # type: ignore[arg-type]
    assert _asset_files(assets) == []


def test_size_limit_is_inclusive_and_rejects_oversized(assets: MediaAssetStore):
    assert MAX_ASSET_BYTES == 20 * 1024 * 1024
    base = png_payload(b"size-limit")
    filler = b"\x00" * (MAX_ASSET_BYTES - len(base))
    largest = base + filler
    assert len(largest) == MAX_ASSET_BYTES

    # One byte over the limit is rejected before anything is written.
    with pytest.raises(AssetTooLargeError) as excinfo:
        assets.save_upload(largest + b"\x00")
    assert excinfo.value.status_code == 413
    assert isinstance(excinfo.value, AssetValidationError)
    assert isinstance(excinfo.value, AssetError)
    assert _asset_files(assets) == []

    accepted = assets.save_upload(largest)
    assert accepted["size"] == MAX_ASSET_BYTES
    assert accepted["asset_id"] == hashlib.sha256(largest).hexdigest()[:32]
    stored = assets.resolve(accepted["asset_id"])
    assert stored.stat().st_size == MAX_ASSET_BYTES
    assert assets.get_metadata(accepted["asset_id"]) == accepted
    assert _asset_files(assets) == [accepted["filename"]]


def test_duplicate_upload_dedupes_and_never_rewrites(assets: MediaAssetStore):
    data = png_payload(b"dedupe-me")
    first = assets.save_upload(data, filename="first.png", content_type="image/png")
    path = assets.resolve(first["asset_id"])
    os.utime(path, (1_000_000_000, 1_000_000_000))
    before_ns = path.stat().st_mtime_ns
    before_listing = _asset_files(assets)

    second = assets.save_upload(data, filename="renamed.png", content_type="image/jpeg")
    assert second == first
    assert path.stat().st_mtime_ns == before_ns  # identical asset was not rewritten
    assert _asset_files(assets) == before_listing

    # Same bytes with an explicit different extension is still the same asset.
    third = assets.save_upload(bytearray(data))
    assert third == first
    assert path.stat().st_mtime_ns == before_ns

    # Different content produces its own content-addressed file.
    other_data = png_payload(b"different")
    other = assets.save_upload(other_data)
    assert other["asset_id"] != first["asset_id"]
    assert other["filename"] != first["filename"]
    assert len(_asset_files(assets)) == 2
    assert assets.get_metadata(other["asset_id"]) == other
    assert assets.get_metadata(first["asset_id"]) == first


# --------------------------------------------------------------------------- #
# Resolution, validation and containment
# --------------------------------------------------------------------------- #


def test_resolve_metadata_and_url_validation(assets: MediaAssetStore):
    uploaded = assets.save_upload(png_payload(b"validation"))
    asset_id = uploaded["asset_id"]
    assert assets.resolve(asset_id).is_file()
    assert assets.get_metadata(asset_id) == uploaded

    bad_ids = (
        "",
        "abc",
        "a" * 31,
        "a" * 33,
        "A" * 32,
        "g" * 32,
        "a" * 32 + "/..",
        "a" * 32 + "\x00",
        "../" + "a" * 29,
        "assets/" + "a" * 32,
        hashlib.sha256(png_payload(b"validation")).hexdigest(),  # full 64-char hash
    )
    for bad in bad_ids:
        with pytest.raises(AssetValidationError):
            assets.resolve(bad)
        with pytest.raises(AssetValidationError):
            assets.get_metadata(bad)
        with pytest.raises(AssetValidationError):
            assets.asset_url(bad)
        with pytest.raises(AssetValidationError):
            validate_asset_id(bad)

    unknown = "b" * 32
    assert unknown != asset_id
    with pytest.raises(AssetNotFoundError) as excinfo:
        assets.resolve(unknown)
    assert excinfo.value.status_code == 404
    with pytest.raises(AssetNotFoundError):
        assets.get_metadata(unknown)
    # URL construction only validates the id shape; existence is resolved on GET.
    assert assets.asset_url(unknown) == f"/api/media/assets/{unknown}"

    assert AssetNotFoundError.status_code == 404
    assert AssetValidationError.status_code == 400
    assert AssetTooLargeError.status_code == 413
    assert issubclass(AssetTooLargeError, AssetValidationError)
    assert issubclass(AssetValidationError, AssetError)
    assert issubclass(AssetNotFoundError, AssetError)

    # The uploaded asset is untouched by all the rejected lookups.
    assert assets.resolve(asset_id).read_bytes() == png_payload(b"validation")


def test_resolve_rejects_symlink_escape(assets: MediaAssetStore, tmp_path: Path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(png_payload(b"outside"))
    link = assets.assets_dir / f"{'e' * 32}.png"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available in this environment")

    with pytest.raises(AssetValidationError):
        assets.resolve("e" * 32)
    with pytest.raises(AssetValidationError):
        assets.get_metadata("e" * 32)
    # Traversal ids never reach the filesystem at all.
    with pytest.raises(AssetValidationError):
        assets.resolve(f"../{outside.name}")
    assert outside.read_bytes() == png_payload(b"outside")


def test_get_metadata_recomputes_digest_after_restart(tmp_path: Path):
    root = tmp_path / "media"
    first = MediaAssetStore(root)
    data = webp_payload(b"restart")
    uploaded = first.save_upload(data)
    assert uploaded["sha256"] == hashlib.sha256(data).hexdigest()

    # A fresh instance has an empty in-memory digest cache and must re-hash.
    second = MediaAssetStore(root)
    assert second.get_metadata(uploaded["asset_id"]) == uploaded
    assert second.resolve(uploaded["asset_id"]) == first.resolve(uploaded["asset_id"])

    # A corrupted file whose content no longer matches its id is detected by a
    # cold reader (the second instance cached the digest above).
    stored = second.resolve(uploaded["asset_id"])
    stored.write_bytes(png_payload(b"tampered"))
    third = MediaAssetStore(root)
    with pytest.raises(AssetValidationError):
        third.get_metadata(uploaded["asset_id"])


def test_store_creates_assets_directory_under_media_root(tmp_path: Path):
    root = tmp_path / "media"
    store = MediaAssetStore(root)
    assert store.root == root.resolve()
    assert store.assets_dir == root.resolve() / "assets"
    assert store.assets_dir.is_dir()
    # Construction is idempotent against an existing assets directory.
    again = MediaAssetStore(root)
    result = again.save_upload(png_payload(b"idempotent"))
    assert again.resolve(result["asset_id"]).is_file()
    assert _asset_files(again) == [result["filename"]]
