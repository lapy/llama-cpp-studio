"""Normalized model catalog providers and filters."""

from backend.model_catalog.audio_cpp_provider import AudioCppCatalogProvider
from backend.model_catalog.base import item_matches_filters


def test_package_is_gated_uses_engine_metadata_and_description():
    from backend.model_catalog.audio_cpp_provider import package_is_gated

    assert package_is_gated(
        {"kind": "huggingface_snapshot", "repo_id": "org/new-model", "gated": True}
    )
    assert package_is_gated(
        {"kind": "huggingface_snapshot", "repo_id": "org/open"},
        description="Gated model — accept the license on Hugging Face.",
    )
    assert not package_is_gated({"kind": "huggingface_snapshot", "repo_id": "Qwen/Qwen3-TTS"})


def test_audio_catalog_requires_loader_scan_for_verified_compatibility(monkeypatch):
    class Store:
        def get_active_engine_version(self, engine):
            assert engine == "audio_cpp"
            return {"version": "v1", "source_commit": "abc"}

    provider = AudioCppCatalogProvider(Store())
    monkeypatch.setattr(
        "backend.model_catalog.audio_cpp_provider.get_version_entry",
        lambda *args: {
            "capabilities": {"families": ["qwen3_tts"], "family_tasks": {"qwen3_tts": ["tts"]}},
        },
    )
    items = provider._normalize_packages(
        [
            {
                "id": "qwen3_tts_0_6b_base",
                "family": "qwen3_tts",
                "display_name": "Qwen TTS",
                "installable": True,
                "source": {"kind": "huggingface_snapshot", "repo_id": "Qwen/test"},
            },
            {
                "id": "unknown",
                "display_name": "Unknown",
                "installable": True,
                "source": {"kind": "huggingface_snapshot", "repo_id": "org/unknown"},
            },
        ],
        {"version": "v1", "source_commit": "abc"},
    )
    assert items[0]["compatible_engines"] == ["audio_cpp"]
    assert items[1]["compatible_engines"] == []
    assert items[1]["unavailable_reason"]
    assert item_matches_filters(items[0], {"engine": "audio_cpp", "task": "tts"})
    # Engine filter still lists standalone catalog packages that this build
    # cannot verify, so users can see them as unavailable rather than missing.
    assert item_matches_filters(items[1], {"engine": "audio_cpp"})
    assert not item_matches_filters(
        {
            **items[1],
            "metadata": {
                **(items[1].get("metadata") or {}),
                "discovery": {
                    **((items[1].get("metadata") or {}).get("discovery") or {}),
                    "standalone": False,
                },
            },
        },
        {"engine": "audio_cpp"},
    )


def test_audio_catalog_exposes_install_method_labels_and_gated(monkeypatch):
    class Store:
        def get_active_engine_version(self, engine):
            return {"version": "v1", "source_commit": "abc"}

    provider = AudioCppCatalogProvider(Store())
    monkeypatch.setattr(
        "backend.model_catalog.audio_cpp_provider.get_version_entry",
        lambda *args: {
            "capabilities": {
                "families": ["qwen3_tts", "vibevoice_asr", "citrinet_asr", "pocket_tts"],
                "family_tasks": {
                    "qwen3_tts": ["tts"],
                    "vibevoice_asr": ["asr"],
                    "citrinet_asr": ["asr"],
                    "pocket_tts": ["tts"],
                },
            },
        },
    )
    items = provider._normalize_packages(
        [
            {
                "id": "qwen3_tts_0_6b_base",
                "display_name": "Qwen TTS",
                "installable": True,
                "install_kind": "snapshot",
                "source": {"kind": "huggingface_snapshot", "repo_id": "Qwen/test"},
            },
            {
                "id": "vibevoice_asr",
                "display_name": "VibeVoice ASR",
                "installable": True,
                "install_kind": "composite",
                "source": {"kind": "composite_snapshot", "placements": []},
            },
            {
                "id": "citrinet_asr",
                "display_name": "Citrinet",
                "installable": True,
                "install_kind": "composite",
                "source": {
                    "kind": "composite",
                    "operation_kind": "nemo_archive",
                    "description": "Convert NeMo",
                },
            },
            {
                "id": "pocket_tts",
                "display_name": "PocketTTS",
                "installable": True,
                "install_kind": "snapshot",
                "source": {
                    "kind": "huggingface_snapshot",
                    "repo_id": "kyutai/pocket-tts",
                    "gated": True,
                },
            },
        ],
        {"version": "v1", "source_commit": "abc"},
    )
    by_id = {item["provider_item_id"]: item for item in items}
    direct = by_id["qwen3_tts_0_6b_base"]["install_variants"][0]
    assemble = by_id["vibevoice_asr"]["install_variants"][0]
    convert = by_id["citrinet_asr"]["install_variants"][0]
    gated = by_id["pocket_tts"]
    assert direct["method"] == "direct"
    assert direct["uses_model_manager"] is False
    assert "Direct" in direct["method_label"]
    assert assemble["method"] == "composite"
    assert assemble["uses_model_manager"] is True
    assert "Assemble" in assemble["method_label"]
    assert convert["method"] == "converter"
    assert convert["uses_model_manager"] is True
    assert "Convert" in convert["method_label"]
    assert gated["gated"] is True


def test_audio_catalog_v2_variant_exposes_format_and_backend(monkeypatch):
    class Store:
        def get_active_engine_version(self, engine):
            return {"version": "v1", "source_commit": "abc"}

    provider = AudioCppCatalogProvider(Store())
    monkeypatch.setattr(
        "backend.model_catalog.audio_cpp_provider.get_version_entry",
        lambda *args: {
            "capabilities": {
                "families": ["qwen3_tts"],
                "family_tasks": {"qwen3_tts": ["tts"]},
            },
        },
    )
    items = provider._normalize_packages(
        [
            {
                "id": "qwen3_tts_q8",
                "display_name": "Qwen TTS Q8",
                "installable": True,
                "install_kind": "snapshot",
                "manager_backend": "v2",
                "format": "gguf",
                "precision": "q8_0",
                "default": True,
                "source": {"kind": "huggingface_snapshot", "repo_id": "audio-cpp/audio.cpp-gguf"},
            }
        ],
        {"version": "v1", "source_commit": "abc"},
    )
    variant = items[0]["install_variants"][0]
    assert variant["manager_backend"] == "v2"
    assert variant["format"] == "gguf"
    assert variant["precision"] == "q8_0"
    assert variant["default"] is True
    assert variant["uses_model_manager"] is False
    assert items[0]["metadata"]["manager_backend"] == "v2"


def test_audio_catalog_marks_subcomponent_with_parent_hint(monkeypatch):
    class Store:
        def get_active_engine_version(self, engine):
            return {"version": "v1", "source_commit": "abc", "source_path": ""}

    provider = AudioCppCatalogProvider(Store())
    monkeypatch.setattr(
        "backend.model_catalog.audio_cpp_provider.get_version_entry",
        lambda *args: {
            "capabilities": {
                "families": ["moss_tts"],
                "family_tasks": {"moss_tts": ["tts"]},
            },
        },
    )
    items = provider._normalize_packages(
        [
            {
                "id": "moss_tts_nano_100m",
                "family": "moss_tts",
                "display_name": "MOSS Nano",
                "target_directory": "MOSS-TTS-Nano-100M",
                "description": "Framework-ready MOSS Nano",
                "installable": True,
                "source": {"kind": "composite_snapshot", "placements": []},
            },
            {
                "id": "moss_audio_tokenizer_nano",
                "family": "moss_tts",
                "display_name": "MOSS tokenizer",
                "target_directory": "MOSS-TTS-Nano-100M",
                "description": "Subcomponent only. Use moss_tts_nano_100m.",
                "installable": True,
                "source": {"kind": "huggingface_snapshot"},
            },
        ],
        {"version": "v1", "source_commit": "abc", "source_path": ""},
    )
    by_id = {item["provider_item_id"]: item for item in items}
    assert by_id["moss_tts_nano_100m"]["compatible_engines"] == ["audio_cpp"]
    dep = by_id["moss_audio_tokenizer_nano"]
    assert dep["compatible_engines"] == []
    assert "moss_tts_nano_100m" in (dep.get("unavailable_reason") or "")
    assert dep["metadata"]["discovery"]["standalone"] is False


def test_audio_catalog_utility_packages_are_non_standalone(monkeypatch):
    class Store:
        def get_active_engine_version(self, engine):
            return {"version": "v1", "source_commit": "abc"}

    provider = AudioCppCatalogProvider(Store())
    monkeypatch.setattr(
        "backend.model_catalog.audio_cpp_provider.get_version_entry",
        lambda *args: {"capabilities": {"families": ["voxcpm2"]}},
    )
    items = provider._normalize_packages(
        [
            {
                "id": "voxcpm2",
                "display_name": "VoxCPM2",
                "target_directory": "VoxCPM2",
                "description": "Framework-ready",
                "installable": True,
                "source": {"kind": "composite_snapshot"},
            },
            {
                "id": "voxcpm2_audiovae",
                "display_name": "AudioVAE utility",
                "target_directory": "VoxCPM2",
                "description": "Utility only.",
                "installable": True,
                "source": {
                    "kind": "utility",
                    "operation_kind": "pytorch_to_safetensors",
                },
            },
        ],
        {"version": "v1", "source_commit": "abc"},
    )
    by_id = {item["provider_item_id"]: item for item in items}
    assert by_id["voxcpm2_audiovae"]["metadata"]["discovery"]["standalone"] is False
    assert by_id["voxcpm2_audiovae"]["install_variants"][0]["installable"] is False


def test_audio_catalog_uses_manager_family_identity(monkeypatch):
    class Store:
        def get_active_engine_version(self, engine):
            return {"version": "v1", "source_commit": "abc"}

    provider = AudioCppCatalogProvider(Store())
    monkeypatch.setattr(
        "backend.model_catalog.audio_cpp_provider.get_version_entry",
        lambda *args: {
            "capabilities": {
                "families": ["higgs_tts", "miocodec"],
                "family_tasks": {
                    "higgs_tts": ["tts"],
                    "miocodec": ["codec"],
                },
            },
        },
    )
    items = provider._normalize_packages(
        [
            {
                "id": "higgs_audio_v3_tts_4b",
                "family": "higgs_tts",
                "display_name": "Higgs TTS",
                "installable": True,
                "source": {"kind": "huggingface_snapshot", "repo_id": "org/higgs"},
            },
            {
                "id": "miocodec_25hz_44k_v2",
                "family": "miocodec",
                "display_name": "MioCodec",
                "installable": True,
                "source": {"kind": "huggingface_snapshot", "repo_id": "org/mio"},
            },
        ],
        {"version": "v1", "source_commit": "abc"},
    )
    by_id = {item["provider_item_id"]: item for item in items}
    assert by_id["higgs_audio_v3_tts_4b"]["family"] == "higgs_tts"
    assert by_id["higgs_audio_v3_tts_4b"]["compatible_engines"] == ["audio_cpp"]
    assert by_id["miocodec_25hz_44k_v2"]["family"] == "miocodec"
    assert by_id["miocodec_25hz_44k_v2"]["compatible_engines"] == ["audio_cpp"]


def test_discover_bundled_framework_packages(tmp_path):
    from backend.model_catalog.audio_cpp_provider import (
        discover_bundled_framework_packages,
        resolve_studio_install_method,
    )

    model_dir = tmp_path / "assets" / "framework" / "models" / "silero_vad"
    model_dir.mkdir(parents=True)
    (model_dir / "silero_vad_16k.safetensors").write_bytes(b"x")
    packages = discover_bundled_framework_packages(
        source_path=str(tmp_path),
        families=["silero_vad", "qwen3_tts"],
        existing_package_ids=["qwen3_tts_0_6b_base"],
    )
    assert len(packages) == 1
    assert packages[0]["id"] == "silero_vad"
    assert packages[0]["install_kind"] == "bundled"
    assert packages[0]["source"]["kind"] == "bundled_asset"
    assert resolve_studio_install_method(packages[0]) == "bundled"
    # Existing package ids suppress duplicates.
    assert (
        discover_bundled_framework_packages(
            source_path=str(tmp_path),
            families=["silero_vad"],
            existing_package_ids=["silero_vad"],
        )
        == []
    )


def test_catalog_search_ranks_exact_names_ahead_of_downloads():
    from backend.model_catalog.service import sort_catalog_items

    items = [
        {
            "id": "huggingface:popular:gguf",
            "display_name": "Popular mix",
            "provider_item_id": "org/popular-mix:gguf",
            "source": {"id": "org/popular-mix"},
            "description": "mentions qwen",
            "metadata": {"downloads": 9000, "likes": 10},
        },
        {
            "id": "huggingface:qwen:gguf",
            "display_name": "Qwen",
            "provider_item_id": "Qwen/Qwen2.5-7B-Instruct-GGUF:gguf",
            "source": {"id": "Qwen/Qwen2.5-7B-Instruct-GGUF"},
            "description": "",
            "metadata": {"downloads": 50, "likes": 1},
        },
    ]
    ranked = sort_catalog_items(items, query="Qwen/Qwen2.5-7B-Instruct-GGUF", sort="relevance")
    assert ranked[0]["id"] == "huggingface:qwen:gguf"
    by_downloads = sort_catalog_items(
        items, query="Qwen/Qwen2.5-7B-Instruct-GGUF", sort="downloads_desc"
    )
    assert by_downloads[0]["id"] == "huggingface:popular:gguf"


def test_coerce_positive_int_ignores_malformed_page_values():
    from backend.routes.model_catalog import _coerce_positive_int

    assert _coerce_positive_int({"value": "audio_cpp"}, 1) == 1
    assert _coerce_positive_int(None, 2) == 2
    assert _coerce_positive_int("5", 1) == 5
    assert _coerce_positive_int(3, 1, maximum=2) == 2


def test_search_catalog_post_tolerates_event_like_page(client, monkeypatch):
    captured = {}

    class FakeService:
        async def search(self, **kwargs):
            captured.update(kwargs)
            return {
                "items": [],
                "facets": {},
                "provider_status": {},
                "total": 0,
                "page": kwargs["page"],
                "has_more": False,
            }

    monkeypatch.setattr(
        "backend.routes.model_catalog.ModelCatalogService",
        FakeService,
    )
    r = client.post(
        "/api/model-catalog/search",
        json={"query": "tts", "page": {"value": "audio_cpp"}, "engine": "audio_cpp"},
    )
    assert r.status_code == 200
    assert captured["page"] == 1
    assert captured["filters"]["engine"] == "audio_cpp"


def test_huggingface_catalog_treats_sglang_and_vllm_as_safetensors():
    from backend.model_catalog.huggingface_provider import HuggingFaceCatalogProvider
    from backend.model_catalog.service import ModelCatalogService

    for engine in (
        "lmdeploy",
        "1cat_vllm",
        "vllm",
        "sglang",
        "sglang_v100",
        "sglang_sxm2",
        "revolta",
    ):
        assert HuggingFaceCatalogProvider._formats({"engine": engine}) == ["safetensors"]
        assert ModelCatalogService._provider_ids({"engine": engine}) == ["huggingface"]

    # 1CatRT accepts both of its documented generic formats; engine-filtered
    # model search must search both, not silently pick only one.
    assert HuggingFaceCatalogProvider._formats({"engine": "1catrt"}) == [
        "gguf",
        "safetensors",
    ]

    item = HuggingFaceCatalogProvider._normalize(
        {"id": "org/model", "name": "org/model"},
        "safetensors",
    )
    # Order follows registry declaration order (definition-owned engines load
    # after the literal map); the compatibility SET is the catalog contract.
    assert set(item["compatible_engines"]) == {
        "lmdeploy",
        "1cat_vllm",
        "vllm",
        "sglang",
        "sglang_v100",
        "sglang_sxm2",
        "revolta",
        "1catrt",
    }
    assert "audio_cpp" not in item["compatible_engines"]
    assert item["artifact_format"] == "safetensors"
    assert item["package_kind"] == "hf_snapshot"


def test_huggingface_gguf_variants_use_files_field():
    from backend.model_catalog.huggingface_provider import HuggingFaceCatalogProvider

    raw = {
        "id": "org/vision-model",
        "name": "org/vision-model",
        "quantizations": {
            "Q4_K_M": {
                "quantization": "Q4_K_M",
                "files": [
                    {"filename": "model-Q4_K_M.gguf", "size": 1000},
                    {"filename": "model-Q4_K_M-00002-of-00002.gguf", "size": 500},
                ],
                "total_size": 1500,
            },
            "Q5_K_M": {
                "quantization": "Q5_K_M",
                "filenames": ["legacy-Q5_K_M.gguf"],
                "total_size": 2000,
            },
        },
        "mmproj_files": [{"filename": "mmproj-F16.gguf", "size": 50}],
    }

    variants = HuggingFaceCatalogProvider._install_variants(raw, "gguf")
    by_id = {variant["id"]: variant for variant in variants}

    assert by_id["Q4_K_M"]["installable"] is True
    assert by_id["Q4_K_M"]["files"] == [
        "model-Q4_K_M.gguf",
        "model-Q4_K_M-00002-of-00002.gguf",
    ]
    assert by_id["Q4_K_M"]["sharded"] is True
    assert by_id["Q4_K_M"]["size_bytes"] == 1500

    assert by_id["Q5_K_M"]["installable"] is True
    assert by_id["Q5_K_M"]["files"] == ["legacy-Q5_K_M.gguf"]

    empty = HuggingFaceCatalogProvider._install_variants(
        {"quantizations": {"Q8_0": {"quantization": "Q8_0", "files": []}}},
        "gguf",
    )
    assert empty[0]["installable"] is False


def test_audio_access_metadata_distinguishes_unknown_and_spec_defaults(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(
        "backend.model_catalog.audio_cpp_provider.get_version_entry", lambda *_a: {}
    )
    specs = tmp_path / "model_specs"
    specs.mkdir()
    (specs / "future.json").write_text(
        json.dumps(
            {
                "family": "future",
                "tasks": ["tts"],
                "package_defaults": {"download": {"gated": True}},
                "packages": [{"id": "known"}, {"id": "public", "download": {"gated": False}}],
            }
        )
    )
    provider = AudioCppCatalogProvider(object())
    rows = provider._normalize_packages(
        [
            {
                "id": name,
                "family": "future",
                "source": {"kind": "huggingface_snapshot", "repo_id": "org/model"},
            }
            for name in ("unknown", "known", "public")
        ],
        {"version": "test", "source_path": str(tmp_path)},
    )
    by_id = {row["provider_item_id"]: row for row in rows}
    assert by_id["unknown"]["metadata"]["access_status"] == "unknown"
    assert by_id["known"]["metadata"]["access_status"] == "gated"
    assert by_id["known"]["gated"] is True
    assert by_id["public"]["metadata"]["access_status"] == "public"
    assert by_id["public"]["gated"] is False
