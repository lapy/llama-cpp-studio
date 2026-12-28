"""Searchable media model recipes, pinned install, and task-model config."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from backend.media.manifest import default_manifest_registry, reset_manifest_registry
from backend.media.model_catalog import (
    MediaModelCatalogError,
    catalog_source_paths,
    load_media_model_catalog,
    load_media_task_kinds,
    media_model_file_status,
    validate_catalog_model,
    validate_catalog_component,
)
from backend.media.openai_tasks import MediaTaskError, map_media_task_request, resolve_media_task
from backend.media.task_models import (
    ensure_task_generation_model,
    find_task_generation_model,
    task_generation_config,
    task_generation_model_id,
    task_generation_model_record,
)
from backend.media.weight_install import (
    install_media_model_weights,
    media_weights_blobs_root,
)
from backend.media.weight_provider import MediaWeightsCatalogProvider
from backend.model_catalog.base import TASK_MODALITIES
from backend.model_catalog.service import (
    ModelCatalogService,
    sort_catalog_items,
)
from backend.models.config import (
    MediaTaskConfigError,
    media_task_config_fields,
    merge_model_config_put,
    normalize_model_config,
)
from backend.media.openai_tasks import validate_media_task_config
from backend.data_store import get_store


def _engine_id() -> str:
    engines = default_manifest_registry().engines
    return next(engine.engine_id for engine in engines if engine.engine_id != "")


def _entries() -> dict[str, dict]:
    return {entry["id"]: entry for entry in load_media_model_catalog(_engine_id())}


def test_media_catalog_components_are_shared_and_recipes_reference_them():
    entries = _entries()
    assert set(entries) == {
        "minimax_h3_image",
        "minimax_h3_image_nvfp4",
        "minimax_h3_ref2va_turbo8",
    }
    video = entries["minimax_h3_ref2va_turbo8"]
    image = entries["minimax_h3_image"]
    nvfp4 = entries["minimax_h3_image_nvfp4"]
    assert video["kind"] == "video" and video["task"] == "text-to-video"
    assert image["kind"] == "image" and image["task"] == "text-to-image"
    assert nvfp4["kind"] == "image" and nvfp4["task"] == "text-to-image"
    assert "h3-qwen3vl-int8" in video["components"]
    assert "h3-qwen3vl-int8" in image["components"]
    assert "h3-tokenizer" in video["components"] and "h3-tokenizer" in image["components"]
    shared = {"h3-qwen3vl-int8", "h3-tokenizer"}
    video_files = {file["sha256"] for file in video["files"]}
    image_files = {file["sha256"] for file in image["files"]}
    shared_shas = {
        file["sha256"]
        for component in video["component_files"].values()
        for file in component
        if file["destination"]
        in {
            "tokenizer.json",
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        }
    }
    assert shared_shas
    assert shared_shas <= video_files and shared_shas <= image_files
    assert video["size_bytes"] == sum(file["size"] for file in video["files"])
    assert image["size_bytes"] == sum(file["size"] for file in image["files"])
    assert nvfp4["size_bytes"] == 29_400_275_516
    assert set(nvfp4["components"]) == {"h3-tokenizer", "h3-image-vae", "h3-image-nvfp4"}
    assert len(nvfp4["files"]) == 4
    # The shared tokenizer/VAE files are the same bytes as the INT8 image recipe.
    nvfp4_shas = {file["sha256"] for file in nvfp4["files"]}
    image_shas = {file["sha256"] for file in image["files"]}
    assert len(nvfp4_shas & image_shas) == 2
    assert {file["sha256"] for file in image["files"]} <= (video_files | image_files)
    from backend.paths import studio_data_dir

    assert image["model_path"] == os.path.join(studio_data_dir(), "models", "MiniMax-H3-Image")
    assert nvfp4["model_path"] == os.path.join(
        studio_data_dir(), "models", "MiniMax-H3-Image-NVFP4"
    )
    assert video["model_path"] == os.path.join(studio_data_dir(), "models", "MiniMax-H3-Ref2VA")
    # Every file is pinned and addressable by SHA-256.
    for entry in (video, image, nvfp4):
        assert entry["components"] == list(entry["component_files"])
        for file in entry["files"]:
            assert len(file["sha256"]) == 64
            assert file["revision_url"].startswith("https://huggingface.co/")


def test_media_catalog_rejects_unsafe_or_unresolved_recipes(tmp_path):
    raw = json.loads(open("backend/media/model_catalogs/1catrt.json", encoding="utf-8").read())
    components = raw["components"]
    model = copy.deepcopy(raw["models"]["minimax_h3_image"])
    with pytest.raises(MediaModelCatalogError, match="unknown component"):
        validate_catalog_model("x", {**model, "components": ["missing"]}, components)
    bad_components = copy.deepcopy(components)
    unsafe_file = copy.deepcopy(components["h3-image-vae"]["files"][0])
    unsafe_file["path"] = "../escape"
    unsafe_file["destination"] = "../escape"
    bad_components["unsafe"] = {"files": [unsafe_file]}
    with pytest.raises(MediaModelCatalogError, match="path segments"):
        validate_catalog_component("unsafe", {"files": [unsafe_file]})
    with pytest.raises(MediaModelCatalogError, match="unknown keys"):
        validate_catalog_model("x", {**model, "unexpected": True}, components)
    with pytest.raises(MediaModelCatalogError, match="declared together"):
        validate_catalog_model(
            "x", {key: value for key, value in model.items() if key != "preset_profile"}, components
        )
    bad_profile = copy.deepcopy(model["preset_profile"])
    bad_profile["unexpected"] = True
    with pytest.raises(MediaModelCatalogError, match="preset_profile has unknown keys"):
        validate_catalog_model("x", {**model, "preset_profile": bad_profile}, components)


def test_user_and_engine_catalog_sources_are_discovered_and_filtered(tmp_path, monkeypatch):
    import backend.media.model_catalog as catalog_module

    monkeypatch.setattr("backend.paths.studio_data_dir", lambda: str(tmp_path / "data"))
    user_dir = tmp_path / "data" / "media" / "model_catalogs"
    user_dir.mkdir(parents=True)
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    monkeypatch.setattr(
        catalog_module, "_active_version_row", lambda _engine: {"install_dir": str(engine_dir)}
    )
    image = copy.deepcopy(_entries()["minimax_h3_image"])
    # A stripped valid user override: same components, different label.
    raw_doc = json.loads(open("backend/media/model_catalogs/1catrt.json", encoding="utf-8").read())
    text = json.dumps(
        {
            "schema_version": 1,
            "components": raw_doc["components"],
            "models": {
                "minimax_h3_image": {
                    **raw_doc["models"]["minimax_h3_image"],
                    "label": "User H3 Image",
                },
                "ghost_model": {
                    **raw_doc["models"]["minimax_h3_image"],
                    "preset": "missing_preset",
                },
            },
        }
    )
    (user_dir / f"{_engine_id()}.json").write_text(text, encoding="utf-8")
    engine_doc = {
        "schema_version": 1,
        "components": raw_doc["components"],
        "models": {
            "minimax_h3_image": {
                **raw_doc["models"]["minimax_h3_image"],
                "label": "Engine-provided H3 Image",
            }
        },
    }
    (engine_dir / "media-models.json").write_text(json.dumps(engine_doc), encoding="utf-8")

    sources = catalog_source_paths(_engine_id())
    assert [source for source, _ in sources] == ["bundled", "user", "engine"]
    entries = _entries()
    assert set(entries) == {
        "minimax_h3_image",
        "minimax_h3_image_nvfp4",
        "minimax_h3_ref2va_turbo8",
    }
    assert entries["minimax_h3_image"]["label"] == "Engine-provided H3 Image"
    assert entries["minimax_h3_image"]["source"] == "engine"
    assert image["label"] == "MiniMax H3 Image"


def test_media_catalog_uses_standard_task_modalities():
    assert TASK_MODALITIES["text-to-image"] == (["text"], ["image"])
    assert TASK_MODALITIES["text-to-video"] == (["text", "image"], ["video", "audio"])


def test_media_model_path_token_resolves_to_writable_data_root(monkeypatch):
    from backend.media.manifest import resolve_media_manifest_path
    from backend.paths import studio_data_dir

    root = studio_data_dir()
    assert resolve_media_manifest_path("{data_dir}/models/MiniMax-H3-Ref2VA") == os.path.join(
        root, "models", "MiniMax-H3-Ref2VA"
    )
    # Existing absolute overrides remain untouched.
    assert resolve_media_manifest_path("/models/MiniMax-H3-Ref2VA") == ("/models/MiniMax-H3-Ref2VA")
    assert resolve_media_manifest_path("{data_dir}") == root
    assert resolve_media_manifest_path("") == ""


def test_task_profiles_live_in_catalog_not_engine_yaml():
    from backend.engines.definitions.loader import load_default_engine_definitions

    definition = load_default_engine_definitions().get("1catrt")
    assert definition is not None
    assert dict(definition.one_shot_jobs)["kinds"] == {}
    raw = json.loads(open("backend/media/model_catalogs/1catrt.json", encoding="utf-8").read())
    assert set(raw["task_kinds"]) == {"video", "image"}
    for model_id, kind_id in (
        ("minimax_h3_ref2va_turbo8", "video"),
        ("minimax_h3_image", "image"),
        ("minimax_h3_image_nvfp4", "image"),
    ):
        entry = raw["models"][model_id]
        assert entry["kind"] == kind_id
        profile = entry["preset_profile"]
        assert profile["label"] == entry["label"]
        assert (
            profile["model_path"] == f"{{data_dir}}/models/{profile['model_path'].split('/')[-1]}"
        )
        assert profile["allowed_gpu_profiles"] == ["v100_tp4", "v100_tp2"]
    kinds = load_media_task_kinds("1catrt")
    assert set(kinds) == {"video", "image"}
    assert kinds["video"]["subcommand"] == ["video"]
    assert set(kinds["video"]["presets"]) == {"minimax_h3_ref2va_turbo8"}
    assert set(kinds["image"]["presets"]) == {
        "minimax_h3_image",
        "minimax_h3_image_nvfp4",
    }
    assert kinds["image"]["bindings"]["output"]["mode"] == "directory"
    assert kinds["image"]["presets"]["minimax_h3_image_nvfp4"]["defaults"] == {
        "nvfp4_dit": True,
        "nvfp4_text": True,
    }


def test_catalog_sync_document_records_provenance_and_every_model():
    raw = json.loads(open("backend/media/model_catalogs/1catrt.json", encoding="utf-8").read())
    sync_doc = Path("docs/1cat-media-catalog-sync.md").read_text(encoding="utf-8")
    assert "a7dc7211940fabe1526715bd345c4ad419a72f98" in sync_doc
    assert "52387981e00a6bc56c6c2be0b5b3ed14a910f4b5" in sync_doc
    assert "f026ae75" in sync_doc
    assert "docs/1cat-media-catalog-sync.md" in Path("README.md").read_text(encoding="utf-8")
    for model_id, entry in raw["models"].items():
        assert model_id in sync_doc
        assert entry["preset"] in sync_doc
    for upstream in ("h3-video-int8", "h3-image-int8", "h3-image-nvfp4"):
        assert upstream in sync_doc
    for excluded in ("FL2VA", "FastH3", "Z-Image"):
        assert excluded in sync_doc


def test_user_catalog_can_add_task_profile_without_editing_engine_yaml(tmp_path, monkeypatch):
    import backend.media.model_catalog as catalog_module

    data_root = tmp_path / "data"
    user_dir = data_root / "media" / "model_catalogs"
    user_dir.mkdir(parents=True)
    monkeypatch.setattr("backend.paths.studio_data_dir", lambda: str(data_root))
    raw = json.loads(open("backend/media/model_catalogs/1catrt.json", encoding="utf-8").read())
    image_kind = copy.deepcopy(raw["task_kinds"]["image"])
    image_kind["label"] = "Image HD"
    image_kind["description"] = "Catalog-provided image task profile."
    image_entry = copy.deepcopy(raw["models"]["minimax_h3_image"])
    image_entry.update(
        {
            "label": "MiniMax H3 Image HD",
            "description": "Added entirely from user catalog data.",
            "kind": "image_hd",
            "preset": "minimax_h3_image_hd",
            "preset_profile": {
                "label": "MiniMax H3 Image HD",
                "description": "Catalog-provided preset.",
                "model_path": "{data_dir}/models/MiniMax-H3-Image-HD",
                "allowed_gpu_profiles": ["v100_tp2"],
            },
        }
    )
    user_doc = {
        "schema_version": 1,
        "task_kinds": {"image_hd": image_kind},
        "components": raw["components"],
        "models": {"minimax_h3_image_hd": image_entry},
    }
    (user_dir / "1catrt.json").write_text(json.dumps(user_doc), encoding="utf-8")
    reset_manifest_registry()
    try:
        registry = default_manifest_registry()
        selection = registry.preset("minimax_h3_image_hd")
        assert selection.engine.engine_id == "1catrt"
        assert selection.kind_id == "image_hd"
        assert selection.kind["label"] == "Image HD"
        assert selection.model_path == str(data_root / "models" / "MiniMax-H3-Image-HD")
        assert selection.allowed_gpu_profiles == ("v100_tp2",)
        assert "image_hd" in registry.engine("1catrt").kind_ids()
        # Bundled profiles remain alongside the catalog addition.
        assert registry.preset("minimax_h3_image").engine.engine_id == "1catrt"
        entries = {entry["id"]: entry for entry in load_media_model_catalog("1catrt")}
        assert entries["minimax_h3_image_hd"]["kind_label"] == "Image HD"
        assert entries["minimax_h3_image_hd"]["source"] == "user"
        assert set(entries) == {
            "minimax_h3_ref2va_turbo8",
            "minimax_h3_image",
            "minimax_h3_image_nvfp4",
            "minimax_h3_image_hd",
        }
    finally:
        catalog_module.invalidate_media_model_catalog_cache()
        reset_manifest_registry()


@pytest.mark.asyncio
async def test_search_provider_surfaces_media_recipes_with_filterable_metadata():
    provider = MediaWeightsCatalogProvider()
    items = await provider.search("minimax h3", 20, {})
    assert len(items) == 3
    video = next(item for item in items if item["metadata"]["kind"] == "video")
    images = [item for item in items if item["metadata"]["kind"] == "image"]
    assert len(images) == 2
    image = next(item for item in images if "NVFP4" not in item["display_name"])
    nvfp4 = next(item for item in images if "NVFP4" in item["display_name"])
    assert video["display_name"].startswith("MiniMax H3 Ref2VA")
    assert video["provider"] == "media_weights"
    assert video["tasks"] == ["text-to-video"]
    assert video["output_modalities"] == ["video", "audio"]
    assert video["compatible_engines"] == [_engine_id()]
    assert video["metadata"]["featured"] is True
    assert video["metadata"]["provider_label"] == "Media weights"
    variant = video["install_variants"][0]
    assert variant["method"] == "media_bundle"
    assert variant["installed"] is False
    assert variant["size_bytes"] > 50_000_000_000
    assert len(variant["files"]) == 7
    assert {file["role"] for file in variant["files"]} == {"media_weight"}
    assert image["tasks"] == ["text-to-image"]
    assert image["output_modalities"] == ["image"]
    assert nvfp4["tasks"] == ["text-to-image"]
    assert nvfp4["output_modalities"] == ["image"]
    assert len(nvfp4["install_variants"][0]["files"]) == 4
    assert nvfp4["install_variants"][0]["size_bytes"] == 29_400_275_516

    assert [item["metadata"]["kind"] for item in await provider.search("video", 20, {})] == [
        "video"
    ]
    image_results = await provider.search("text-to-image", 20, {})
    assert [item["metadata"]["kind"] for item in image_results] == ["image", "image"]
    assert await provider.search("not-a-real-model", 20, {}) == []


def test_catalog_provider_ids_and_featured_sorting():
    assert ModelCatalogService._provider_ids({"provider": "media_weights"}) == ["media_weights"]
    engine_ids = ModelCatalogService._provider_ids({"engine": _engine_id()})
    assert "media_weights" in engine_ids
    media = {
        "id": "media_weights:x",
        "display_name": "MiniMax H3 Ref2VA",
        "provider_item_id": "x",
        "compatible_engines": [_engine_id()],
        "metadata": {"featured": True},
        "provider": "media_weights",
    }
    hf = {
        "id": "huggingface:y",
        "display_name": "Comfy-Org/MiniMax-H3",
        "provider_item_id": "Comfy-Org/MiniMax-H3",
        "compatible_engines": [_engine_id()],
        "metadata": {"downloads": 999999},
        "provider": "huggingface",
    }
    ordered = sort_catalog_items([hf, media], query="minimax h3", sort="relevance")
    assert ordered[0]["id"] == "media_weights:x"


def test_catalog_search_service_exposes_media_facets_and_items():
    result = asyncio.run(
        ModelCatalogService().search(
            query="minimax h3",
            filters={"provider": "media_weights"},
            page=1,
            page_size=20,
        )
    )
    assert result["total"] == 3
    assert {item["provider"] for item in result["items"]} == {"media_weights"}
    facets = result["facets"]
    assert set(facets["tasks"]) == {"text-to-image", "text-to-video"}
    assert set(facets["install_methods"]) == {"media_bundle"}
    assert set(facets["output_modalities"]) == {"image", "video", "audio"}
    assert facets["providers"] == ["media_weights"]
    assert result["provider_status"]["media_weights"]["available"] is True


def test_media_file_status_checks_target_sizes(tmp_path):
    entry = {
        "model_path": str(tmp_path / "model"),
        "files": [
            {"destination": "a.bin", "size": 5},
            {"destination": "nested/b.bin", "size": 7},
        ],
    }
    os.makedirs(tmp_path / "model" / "nested")
    (tmp_path / "model" / "a.bin").write_bytes(b"12345")
    status = media_model_file_status(entry)
    assert status["installed"] is False
    assert status["files_present"] == 1
    assert status["missing_files"] == 1
    assert status["missing_destinations"] == ["nested/b.bin"]
    (tmp_path / "model" / "nested" / "b.bin").write_bytes(b"1234567")
    status = media_model_file_status(entry)
    assert status["installed"] is True
    assert status["size_bytes"] == 12


def test_task_generation_config_is_a_valid_model_config_and_validates_defaults():
    for entry in _entries().values():
        config = task_generation_config(entry)
        merged = normalize_model_config(config)
        validate_media_task_config(media_task_config_fields(merged))
        assert merged["media_task_handler"] == _engine_id()
        assert merged["media_task_presets"] == {entry["kind"]: entry["preset_id"]}
        assert merged["media_task_gpu_profiles"] == {entry["kind"]: "v100_tp4"}
        assert merged["media_task_reference_limit"] == (9 if entry["kind"] == "video" else 0)
        assert set(merged["media_task_defaults"]) == set(
            default_manifest_registry().preset(entry["preset_id"]).defaults()
        )
    video = _entries()["minimax_h3_ref2va_turbo8"]
    config = task_generation_config(video)
    bad = normalize_model_config(
        {**config, "media_task_defaults": {**config["media_task_defaults"], "duration": 999}}
    )
    with pytest.raises(MediaTaskConfigError, match="media_task_defaults"):
        validate_media_task_config(media_task_config_fields(bad))
    too_many = normalize_model_config({**config, "media_task_reference_limit": 10})
    with pytest.raises(MediaTaskConfigError, match="reference_limit"):
        validate_media_task_config(media_task_config_fields(too_many))


def test_media_task_defaults_and_reference_limit_merge_and_apply_to_requests():
    video = _entries()["minimax_h3_ref2va_turbo8"]
    config = task_generation_config(video)
    existing = {"engine": "llama_cpp", "engines": {}}
    merged = merge_model_config_put(existing, config)
    normalized = normalize_model_config(merged)
    validate_media_task_config(media_task_config_fields(normalized))
    assert normalized["media_task_defaults"]["duration"] == 5
    assert normalized["media_task_reference_limit"] == 9
    # A later partial PUT keeps defaults and reference limit unless cleared.
    updated = merge_model_config_put(merged, {"media_task_gpu_profiles": {"video": "v100_tp2"}})
    assert updated["media_task_defaults"] == normalized["media_task_defaults"]
    assert updated["media_task_reference_limit"] == 9
    assert updated["media_task_gpu_profiles"] == {"video": "v100_tp2"}

    model = {
        "proxy_name": "task-video",
        "config": {
            "engine": "llama_cpp",
            "engines": {},
            "media_task_handler": _engine_id(),
            "media_task_presets": {"video": video["preset_id"]},
            "media_task_gpu_profiles": {"video": "v100_tp4"},
            "media_task_defaults": {"duration": 7, "steps": 4, "aspect_ratio": "9:16"},
            "media_task_reference_limit": 2,
        },
    }
    plan = resolve_media_task("task-video", "video", models=[model])
    assert plan is not None
    assert plan.defaults["duration"] == 7
    assert plan.reference_limit == 2
    mapped = map_media_task_request(
        plan, json.dumps({"prompt": "waves", "duration": 3, "seed": 42}).encode()
    )
    assert mapped.job.params["duration"] == 3
    assert mapped.job.params["steps"] == 4
    assert mapped.job.params["aspect_ratio"] == "9:16"
    assert mapped.job.gpu_profile == "v100_tp4"
    with pytest.raises(MediaTaskError, match="reference image"):
        map_media_task_request(
            plan,
            json.dumps({"prompt": "waves", "ref_asset_ids": ["a", "b", "c"]}).encode(),
        )


class _FakeProgress:
    def __init__(self):
        self.updates = []
        self.completed = []
        self.failed = []
        self.emitted = []

    def update_task(self, task_id, **kwargs):
        self.updates.append((task_id, kwargs))

    def complete_task(self, task_id, message=""):
        self.completed.append((task_id, message))

    def fail_task(self, task_id, message=""):
        self.failed.append((task_id, message))

    def emit(self, name, payload=None):
        self.emitted.append((name, payload))


def _tiny_entry(
    tmp_path,
    *,
    entry_id: str,
    model_dir: str,
    files: list[dict],
    preset_id: str = "minimax_h3_image",
) -> dict:
    engine_id = _engine_id()
    return {
        "id": entry_id,
        "label": f"Test {entry_id}",
        "description": "test media model",
        "engine_id": engine_id,
        "engine_label": "Test Engine",
        "kind": "image",
        "kind_label": "Image",
        "preset_id": preset_id,
        "task": "text-to-image",
        "homepage": "https://huggingface.co/example/model",
        "model_path": str(tmp_path / model_dir),
        "components": ["test-component"],
        "files": files,
        "size_bytes": sum(int(file["size"]) for file in files),
    }


def _file(path: str, content: bytes):
    return {
        "repository": "example/model",
        "revision": "a" * 40,
        "path": path,
        "destination": path,
        "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "revision_url": f"https://huggingface.co/example/model/resolve/{'a' * 40}/{path}",
    }


def test_installer_downloads_pinned_components_once_and_registers_task_models(
    tmp_path, monkeypatch
):
    import backend.media.weight_install as install_module

    content_shared = b"shared!!"
    content_a = b"abcd"
    content_b = b"efghij"
    shared = _file("shared.bin", content_shared)
    file_a = _file("a.bin", content_a)
    file_b = _file("b.bin", content_b)
    downloads = []
    payloads = {
        hashlib.sha256(content_shared).hexdigest(): content_shared,
        hashlib.sha256(content_a).hexdigest(): content_a,
        hashlib.sha256(content_b).hexdigest(): content_b,
    }

    async def fake_download(url, dest, *, task_id, expected_size, expected_sha256, on_bytes=None):
        downloads.append(url)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = f"{dest}.part-{task_id}"
        payload = payloads[expected_sha256]
        assert len(payload) == expected_size
        with open(part, "wb") as handle:
            handle.write(payload)
        os.replace(part, dest)
        if on_bytes is not None:
            on_bytes(expected_size)

    monkeypatch.setattr(install_module, "_download_to_file", fake_download)
    fake_progress = _FakeProgress()
    monkeypatch.setattr(install_module, "get_progress_manager", lambda: fake_progress)
    registered = []

    def fake_ensure(entry, store=None):
        registered.append(entry["id"])
        return {"id": task_generation_model_id(entry)}

    monkeypatch.setattr(install_module, "ensure_task_generation_model", fake_ensure)

    first = _tiny_entry(
        tmp_path,
        entry_id="test_image",
        model_dir="one",
        files=[shared, file_a],
    )
    second = _tiny_entry(
        tmp_path,
        entry_id="test_image_two",
        model_dir="two",
        files=[shared, file_b],
    )
    asyncio.run(install_media_model_weights("task-1", first))
    assert len(downloads) == 2
    assert fake_progress.completed
    assert fake_progress.failed == []
    assert registered == ["test_image"]
    assert (tmp_path / "one" / "shared.bin").read_bytes() == content_shared
    assert (tmp_path / "one" / "a.bin").read_bytes() == content_a

    # Installing the second task model reuses the shared content-addressed blob.
    asyncio.run(install_media_model_weights("task-2", second))
    assert len(downloads) == 3
    assert (tmp_path / "two" / "shared.bin").read_bytes() == content_shared
    assert (tmp_path / "two" / "b.bin").read_bytes() == content_b
    blobs = [
        os.path.join(root, name)
        for root, _dirs, names in os.walk(media_weights_blobs_root())
        for name in names
        if not name.endswith(".verified")
    ]
    assert len(blobs) == 3
    assert registered == ["test_image", "test_image_two"]


def test_task_generation_record_is_a_normal_library_model_with_task_config():
    entry = _entries()["minimax_h3_ref2va_turbo8"]
    record = task_generation_model_record(entry)
    assert record["id"] == task_generation_model_id(entry)
    assert record["display_name"] == entry["label"]
    assert record["format"] == "safetensors"
    assert record["artifact"]["package_kind"] == "media_bundle"
    assert record["artifact"]["catalog_provider"] == "media_weights"
    assert record["compatible_engines"] == [_engine_id()]
    assert record["tasks"] == ["text-to-video"]
    assert record["task_generation"]["catalog_id"] == entry["id"]
    assert record["task_generation"]["kind"] == "video"
    assert record["task_generation"]["managed"] is True
    assert record["config"]["media_task_handler"] == _engine_id()
    assert record["config"]["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert record["config"]["media_task_defaults"]["duration"] == 5
    assert record["config_review_source"] == "download"
    # A user rename and saved config survive a later metadata refresh.
    renamed = task_generation_model_record(
        entry,
        existing={
            **record,
            "display_name": "My H3 Video",
            "config": {**record["config"], "media_task_defaults": {"duration": 9}},
            "config_review_source": "user",
            "config_reviewed_at": "2026-12-28T00:00:00+00:00",
        },
    )
    assert renamed["display_name"] == "My H3 Video"
    assert renamed["config"]["media_task_defaults"] == {"duration": 9}
    assert renamed["config_review_source"] == "user"
    assert renamed["config_reviewed_at"] == "2026-12-28T00:00:00+00:00"


@pytest.mark.skipif(
    os.name == "nt", reason="config-history directory fsync is unavailable on Windows"
)
def test_installed_task_model_is_registered_in_the_library(tmp_path):
    entry = _tiny_entry(
        tmp_path, entry_id="registered_test_image", model_dir="registered", files=[]
    )
    record = ensure_task_generation_model(entry)
    found = find_task_generation_model("registered_test_image", models=get_store().list_models())
    assert found is not None and found["id"] == record["id"]


def test_installer_refuses_to_overwrite_a_mismatched_existing_target(tmp_path, monkeypatch):
    import backend.media.weight_install as install_module

    content = b"good!"
    file = _file("a.bin", content)
    entry = _tiny_entry(tmp_path, entry_id="test_image", model_dir="one", files=[file])
    target = tmp_path / "one" / "a.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"evil!")

    async def fake_download(*args, **kwargs):
        raise AssertionError("should not download when an existing target is invalid")

    monkeypatch.setattr(install_module, "_download_to_file", fake_download)
    monkeypatch.setattr(install_module, "get_progress_manager", lambda: _FakeProgress())
    with pytest.raises(RuntimeError, match="does not match the pinned SHA-256"):
        asyncio.run(install_media_model_weights("task-3", entry))
    assert target.read_bytes() == b"evil!"


def test_installer_checks_target_writability_before_downloading(tmp_path, monkeypatch):
    import backend.media.weight_install as install_module

    entry = _tiny_entry(
        tmp_path,
        entry_id="blocked_image",
        model_dir="blocked",
        files=[_file("a.bin", b"abcd")],
    )
    entered = []
    real_makedirs = os.makedirs

    def deny_blocked(path, *args, **kwargs):
        entered.append(str(path))
        if str(path).startswith(str(tmp_path / "blocked")):
            raise PermissionError(13, "Permission denied", str(path))
        return real_makedirs(path, *args, **kwargs)

    async def no_download(*args, **kwargs):
        raise AssertionError("download must not start when the target is not writable")

    monkeypatch.setattr(install_module.os, "makedirs", deny_blocked)
    monkeypatch.setattr(install_module, "_download_to_file", no_download)
    monkeypatch.setattr(install_module, "get_progress_manager", lambda: _FakeProgress())
    with pytest.raises(RuntimeError, match="cannot be created"):
        asyncio.run(install_media_model_weights("task-blocked", entry))
    assert entered == [str(tmp_path / "blocked")]


def test_model_catalog_install_route_dispatches_media_weights(client, monkeypatch):
    import backend.media.weight_install as install_module

    calls = {}

    async def fake_schedule(item_key, variant_id=None):
        calls["item_key"] = item_key
        calls["variant_id"] = variant_id
        return {"success": True, "task_id": "media-task-1"}

    monkeypatch.setattr(install_module, "schedule_media_weights_install", fake_schedule)
    item_key = f"{_engine_id()}--minimax_h3_image"
    response = client.post(
        "/api/model-catalog/install",
        json={
            "provider": "media_weights",
            "provider_item_id": item_key,
            "variant_id": "minimax_h3_image",
        },
    )
    assert response.status_code == 200
    assert response.json()["task_id"] == "media-task-1"
    assert calls == {"item_key": item_key, "variant_id": "minimax_h3_image"}


@pytest.mark.skipif(
    os.name == "nt", reason="config-history directory fsync is unavailable on Windows"
)
def test_models_list_exposes_task_generation_marker_for_model_config(client):
    entry = _entries()["minimax_h3_image"]
    record = ensure_task_generation_model(entry)
    rows = client.get("/api/models").json()
    quantization = next(
        item["quantizations"][0]
        for item in rows
        if item["quantizations"] and item["quantizations"][0]["id"] == record["id"]
    )
    assert quantization["task_generation"]["managed"] is True
    assert quantization["task_generation"]["catalog_id"] == "minimax_h3_image"
    assert quantization["task_generation"]["preset_id"] == entry["preset_id"]
