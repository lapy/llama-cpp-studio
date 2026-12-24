"""Model config normalization, merge, and helpers."""

from backend.models.config import (
    collect_engine_model_references,
    config_api_response,
    default_engine_for_format,
    effective_model_config,
    effective_model_config_from_raw,
    merge_model_config_put,
    normalize_model_config,
    set_embedding_flag,
)


def test_engine_references_split_selected_and_unused_sections():
    refs = collect_engine_model_references(
        [
            {"id": "plain", "display_name": "Plain"},
            {
                "id": "live",
                "display_name": "Live",
                "config": {
                    "engine": "ik_llama",
                    "engines": {
                        "ik_llama": {"ctx_size": 2048},
                        "llama_cpp": {"ctx_size": 1024},
                        "lmdeploy": {},
                    },
                },
            },
        ]
    )
    assert refs["selected"]["llama_cpp"] == ["Plain"]
    assert refs["selected"]["ik_llama"] == ["Live"]
    assert refs["dormant"]["llama_cpp"] == [{"name": "Live", "engine": "ik_llama"}]
    assert refs["dormant"]["lmdeploy"] == []


def test_normalize_empty():
    n = normalize_model_config(None)
    assert n["engine"] == "llama_cpp"
    assert n["engines"] == {}


def test_normalize_invalid_json_string_yields_default_shape():
    n = normalize_model_config("{not valid json")
    assert n["engine"] == "llama_cpp"
    assert n["engines"] == {}


def test_normalize_flat_dict_is_not_supported():
    n = normalize_model_config({"ctx_size": 4096, "engine": "llama_cpp"})
    assert n["engine"] == "llama_cpp"
    assert n["engines"] == {}


def test_normalize_multi_engine():
    raw = {
        "engine": "lmdeploy",
        "engines": {
            "llama_cpp": {"ctx_size": 2048},
            "lmdeploy": {"session_len": 8192},
        },
    }
    n = normalize_model_config(raw)
    assert n["engine"] == "lmdeploy"
    assert n["engines"]["lmdeploy"]["session_len"] == 8192


def test_normalize_invalid_engine_id_falls_back():
    n = normalize_model_config({"engine": "not_valid", "engines": {}})
    assert n["engine"] == "llama_cpp"


def test_effective_model_config():
    n = normalize_model_config(
        {
            "engine": "llama_cpp",
            "model_alias": "assistant",
            "engines": {"llama_cpp": {"temperature": 0.7}},
        }
    )
    eff = effective_model_config(n)
    assert eff["engine"] == "llama_cpp"
    assert eff["temperature"] == 0.7
    assert eff["model_alias"] == "assistant"


def test_effective_from_raw_string_json():
    eff = effective_model_config_from_raw(
        '{"engine":"llama_cpp","engines":{"llama_cpp":{"ctx_size":1024}}}'
    )
    assert eff["ctx_size"] == 1024


def test_config_api_response_includes_engines_map():
    n = normalize_model_config(
        {
            "engine": "llama_cpp",
            "model_alias": "assistant",
            "engines": {"llama_cpp": {"n_gpu_layers": 10}},
        }
    )
    api = config_api_response(n)
    assert api["n_gpu_layers"] == 10
    assert api["model_alias"] == "assistant"
    assert "engines" in api
    assert api["engines"]["llama_cpp"]["n_gpu_layers"] == 10
    assert "model_alias" not in api["engines"]["llama_cpp"]


def test_merge_put_updates_flat_params():
    existing = normalize_model_config(
        {"engine": "llama_cpp", "engines": {"llama_cpp": {"threads": 4}}}
    )
    merged = merge_model_config_put(existing, {"threads": 8})
    assert merged["engine"] == "llama_cpp"
    assert merged["engines"]["llama_cpp"]["threads"] == 8


def test_merge_put_replaces_engines_sections():
    existing = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {"ctx_size": 2048},
                "lmdeploy": {"session_len": 4096},
            },
        }
    )
    merged = merge_model_config_put(
        existing,
        {
            "engine": "lmdeploy",
            "engines": {"lmdeploy": {"session_len": 8192}},
        },
    )
    assert merged["engine"] == "lmdeploy"
    assert merged["engines"]["lmdeploy"]["session_len"] == 8192
    assert merged["engines"]["llama_cpp"]["ctx_size"] == 2048


def test_default_engine_for_format():
    assert default_engine_for_format("safetensors") == "lmdeploy"
    assert default_engine_for_format("gguf") == "llama_cpp"
    assert default_engine_for_format(None) == "llama_cpp"


def test_set_embedding_flag_uses_plural_embeddings_cli_name(monkeypatch):
    class FakeStore:
        def get_active_engine_version(self, engine):
            return {"version": "v1"}

    monkeypatch.setattr(
        "backend.models.config.get_version_entry",
        lambda store, eng, ver: {
            "sections": [
                {
                    "params": [
                        {
                            "key": "embeddings",
                            "flags": ["--embeddings"],
                            "type": "bool",
                        }
                    ]
                }
            ]
        },
    )
    n = set_embedding_flag(None, model_format="gguf", store=FakeStore())
    assert n["engines"]["llama_cpp"]["embeddings"] is True
    assert n["engines"]["llama_cpp"]["embedding"] is True


def test_set_embedding_flag_uses_catalog_embedding_key(monkeypatch):
    class FakeStore:
        def get_active_engine_version(self, engine):
            return {"version": "v1"}

    monkeypatch.setattr(
        "backend.models.config.get_version_entry",
        lambda store, eng, ver: {
            "sections": [
                {
                    "params": [
                        {
                            "key": "embedding",
                            "flags": ["--embedding"],
                            "type": "bool",
                        }
                    ]
                }
            ]
        },
    )
    n = set_embedding_flag(None, model_format="gguf", store=FakeStore())
    assert n["engine"] == "llama_cpp"
    assert n["engines"]["llama_cpp"]["embedding"] is True


def test_set_embedding_flag_fallback_when_no_catalog_param(monkeypatch):
    class FakeStore:
        def get_active_engine_version(self, engine):
            return {"version": "v1"}

    monkeypatch.setattr(
        "backend.models.config.get_version_entry",
        lambda store, eng, ver: {
            "sections": [{"params": [{"key": "ctx_size", "flags": ["--ctx-size"]}]}]
        },
    )
    n = set_embedding_flag(None, model_format="gguf", store=FakeStore())
    assert n["engines"]["llama_cpp"]["embedding"] is True


def test_set_embedding_flag_non_embedding_key_sets_alias_and_embedding(monkeypatch):
    class FakeStore:
        def get_active_engine_version(self, engine):
            return {"version": "v1"}

    monkeypatch.setattr(
        "backend.models.config.get_version_entry",
        lambda store, eng, ver: {
            "sections": [
                {
                    "params": [
                        {
                            "key": "embeddings_only",
                            "flags": ["--embeddings-only"],
                            "type": "bool",
                        }
                    ]
                }
            ]
        },
    )
    n = set_embedding_flag(None, model_format="gguf", store=FakeStore())
    assert n["engines"]["llama_cpp"]["embeddings_only"] is True
    assert n["engines"]["llama_cpp"]["embedding"] is True


def test_merge_strips_empty_strings():
    existing = normalize_model_config({"engine": "llama_cpp", "engines": {"llama_cpp": {}}})
    merged = merge_model_config_put(existing, {"model_alias": ""})
    assert "model_alias" not in merged["engines"]["llama_cpp"]
    assert "model_alias" not in merged


def test_model_level_names_stay_global_across_engine_changes():
    existing = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {
                    "ctx_size": 4096,
                    "model_alias": "assistant",
                    "swap_aliases": ["chat"],
                },
                "ik_llama": {"ctx_size": 2048},
            },
        }
    )
    assert existing["model_alias"] == "assistant"
    assert existing["swap_aliases"] == ["chat"]
    assert "model_alias" not in existing["engines"]["llama_cpp"]
    assert "model_alias" not in existing["engines"]["ik_llama"]

    switched = merge_model_config_put(existing, {"engine": "ik_llama"})
    assert switched["model_alias"] == "assistant"
    assert switched["swap_aliases"] == ["chat"]

    section_update = merge_model_config_put(
        switched,
        {"engines": {"ik_llama": {"ctx_size": 8192}, "llama_cpp": {"ctx_size": 2048}}},
    )
    assert section_update["model_alias"] == "assistant"
    assert section_update["swap_aliases"] == ["chat"]
    assert section_update["engines"]["ik_llama"]["ctx_size"] == 8192

    renamed = merge_model_config_put(
        section_update,
        {
            "model_alias": "renamed",
            "swap_aliases": ["renamed-chat"],
            "set_params_by_id": [{"sub_id": "fast", "params": {"x": 1}}],
        },
    )
    assert renamed["model_alias"] == "renamed"
    assert renamed["swap_aliases"] == ["renamed-chat"]
    assert renamed["set_params_by_id"] == [{"sub_id": "fast", "params": {"x": 1}}]
    assert "set_params_by_id" not in renamed["engines"]["ik_llama"]

    cleared = merge_model_config_put(
        renamed,
        {
            "model_alias": "",
            "swap_aliases": [],
            "engines": {
                "ik_llama": {
                    "set_params_by_id": [],
                    "ctx_size": 4096,
                }
            },
        },
    )
    assert "model_alias" not in cleared
    assert "swap_aliases" not in cleared
    assert "set_params_by_id" not in cleared
    assert "model_alias" not in cleared["engines"]["ik_llama"]
    assert cleared["engines"]["ik_llama"]["ctx_size"] == 4096


def test_normalize_prefers_model_names_and_falls_back_across_legacy_sections():
    normalized = normalize_model_config(
        {
            "engine": "llama_cpp",
            "model_alias": "model-level",
            "engines": {
                "llama_cpp": {"ctx_size": 4096, "swap_aliases": ["active-alias"]},
                "ik_llama": {"model_alias": "other-engine", "set_params_by_id": []},
            },
        }
    )
    assert normalized["model_alias"] == "model-level"
    assert normalized["swap_aliases"] == ["active-alias"]
    assert normalized["set_params_by_id"] == []
    for section in normalized["engines"].values():
        assert not set(("model_alias", "swap_aliases", "set_params_by_id")) & set(section)

    fallback = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {"ctx_size": 4096},
                "ik_llama": {"model_alias": "legacy-other", "set_params_by_id": []},
            },
        }
    )
    assert fallback["model_alias"] == "legacy-other"
    assert fallback["set_params_by_id"] == []
    assert "model_alias" not in fallback["engines"]["ik_llama"]


def test_merge_legacy_engine_names_hoists_to_model_level():
    existing = normalize_model_config({"engine": "llama_cpp", "engines": {"llama_cpp": {}}})
    merged = merge_model_config_put(
        existing,
        {"engines": {"llama_cpp": {"model_alias": "legacy", "swap_aliases": ["old"]}}},
    )
    assert merged["model_alias"] == "legacy"
    assert merged["swap_aliases"] == ["old"]
    assert "model_alias" not in merged["engines"]["llama_cpp"]
    assert "swap_aliases" not in merged["engines"]["llama_cpp"]


def test_merge_preserves_explicit_null_for_optional_params():
    existing = normalize_model_config({"engine": "llama_cpp", "engines": {"llama_cpp": {}}})
    merged = merge_model_config_put(
        existing,
        {"engines": {"llama_cpp": {"temperature": None, "threads": 8}}},
    )
    assert merged["engines"]["llama_cpp"]["temperature"] is None
    assert merged["engines"]["llama_cpp"]["threads"] == 8


def test_merge_preserves_null_in_nested_options():
    existing = normalize_model_config({"engine": "audio_cpp", "engines": {"audio_cpp": {}}})
    merged = merge_model_config_put(
        existing,
        {
            "engine": "audio_cpp",
            "engines": {
                "audio_cpp": {
                    "session_options": {"temperature": None},
                }
            },
        },
    )
    assert merged["engines"]["audio_cpp"]["session_options"]["temperature"] is None


def test_merge_ignores_nan_float():
    existing = normalize_model_config({"engine": "llama_cpp", "engines": {"llama_cpp": {}}})
    merged = merge_model_config_put(existing, {"temperature": float("nan")})
    assert "temperature" not in merged["engines"]["llama_cpp"]


def test_normalize_preserves_legacy_environment_and_native_aliases():
    result = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {
                    "swap_env": {"OLD": "preserved"},
                    "swap_env_unset": ["REMOVE"],
                    "runtime_env": {"NEW": "wins"},
                    "set_params_by_id": [{"sub_id": "fast", "params": {"enable_thinking": False}}],
                    "swap_aliases": ["fast"],
                    "ctx_size": 8192,
                }
            },
        }
    )
    assert result["set_params_by_id"] == [{"sub_id": "fast", "params": {"enable_thinking": False}}]
    assert result["swap_aliases"] == ["fast"]
    assert result["engines"]["llama_cpp"] == {
        "runtime_env": {"NEW": "wins"},
        "runtime_env_unset": ["REMOVE"],
        "ctx_size": 8192,
    }
    assert "model_alias" not in result["engines"]["llama_cpp"]
    legacy = normalize_model_config({"engines": {"llama_cpp": {"swap_env": {"OLD": "preserved"}}}})
    assert legacy["engines"]["llama_cpp"]["runtime_env"] == {"OLD": "preserved"}
