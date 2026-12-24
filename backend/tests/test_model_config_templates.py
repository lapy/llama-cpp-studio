"""Model config template extract/apply and API helpers."""

import pytest

from backend.data_store import DataStore
from backend.models.config import normalize_model_config
from backend.model_config_templates import (
    apply_template_to_config,
    extract_template_config,
    new_template_record,
)


def test_extract_template_omits_routing_by_default():
    raw = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {
                    "temperature": 0.7,
                    "model_alias": "my-app",
                    "swap_aliases": ["extra"],
                },
                "ik_llama": {"temperature": 0.5},
            },
        }
    )
    snap = extract_template_config(raw, include_routing=False, engines_scope="all")
    assert "model_alias" not in snap
    assert "swap_aliases" not in snap
    assert snap["engines"]["llama_cpp"]["temperature"] == 0.7
    assert "model_alias" not in snap["engines"]["llama_cpp"]
    assert "swap_aliases" not in snap["engines"]["llama_cpp"]
    assert snap["engines"]["ik_llama"]["temperature"] == 0.5


def test_extract_template_active_engine_only():
    raw = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {"temperature": 0.7},
                "ik_llama": {"temperature": 0.5},
            },
        }
    )
    snap = extract_template_config(raw, engines_scope="active")
    assert list(snap["engines"].keys()) == ["llama_cpp"]


def test_apply_template_active_engine_keeps_target_engine():
    existing = normalize_model_config(
        {
            "engine": "ik_llama",
            "engines": {
                "ik_llama": {"temperature": 0.1, "model_alias": "keep-me"},
                "llama_cpp": {"temperature": 0.9},
            },
        }
    )
    template = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {"llama_cpp": {"temperature": 0.7, "n_gpu_layers": 32}},
        }
    )
    merged = apply_template_to_config(
        existing, template, include_routing=False, apply_engines="active"
    )
    assert merged["engine"] == "ik_llama"
    assert merged["model_alias"] == "keep-me"
    assert merged["engines"]["ik_llama"]["temperature"] == 0.7
    assert merged["engines"]["ik_llama"]["n_gpu_layers"] == 32
    assert "model_alias" not in merged["engines"]["ik_llama"]
    assert merged["engines"]["llama_cpp"]["temperature"] == 0.9


def test_apply_template_set_engine():
    existing = normalize_model_config({"engine": "ik_llama", "engines": {"ik_llama": {}}})
    template = normalize_model_config(
        {"engine": "llama_cpp", "engines": {"llama_cpp": {"temperature": 0.5}}}
    )
    merged = apply_template_to_config(existing, template, apply_engines="set_engine")
    assert merged["engine"] == "llama_cpp"
    assert merged["engines"]["llama_cpp"]["temperature"] == 0.5


def test_apply_template_routing_only_keeps_engine_settings():
    existing = normalize_model_config(
        {
            "engine": "ik_llama",
            "engines": {
                "ik_llama": {
                    "temperature": 0.1,
                    "model_alias": "keep-me",
                    "set_params_by_id": [{"sub_id": "old", "params": {"thinking": True}}],
                }
            },
        }
    )
    template = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {
                    "temperature": 0.9,
                    "n_gpu_layers": 99,
                    "model_alias": "from-template",
                    "swap_aliases": ["template-alias"],
                    "set_params_by_id": [
                        {"sub_id": "thinking", "params": {"thinking_effort": "low"}}
                    ],
                }
            },
        }
    )
    merged = apply_template_to_config(
        existing,
        template,
        include_routing=False,
        apply_engines="routing",
    )
    section = merged["engines"]["ik_llama"]
    assert merged["engine"] == "ik_llama"
    assert merged["model_alias"] == "from-template"
    assert merged["swap_aliases"] == ["template-alias"]
    assert merged["set_params_by_id"] == [
        {"sub_id": "thinking", "params": {"thinking_effort": "low"}}
    ]
    assert section["temperature"] == 0.1
    assert "n_gpu_layers" not in section
    assert "model_alias" not in section
    assert "swap_aliases" not in section
    assert "set_params_by_id" not in section


def test_template_names_are_model_level_and_follow_routing_inclusion():
    source = normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {
                "llama_cpp": {
                    "temperature": 0.7,
                    "model_alias": "source-name",
                    "swap_aliases": ["source-alias"],
                    "set_params_by_id": [{"sub_id": "fast", "params": {"x": 1}}],
                }
            },
        }
    )
    snap = extract_template_config(source, include_routing=True, engines_scope="all")
    assert snap["model_alias"] == "source-name"
    assert snap["swap_aliases"] == ["source-alias"]
    assert snap["set_params_by_id"] == [{"sub_id": "fast", "params": {"x": 1}}]
    assert all("model_alias" not in section for section in snap["engines"].values())

    target = normalize_model_config(
        {
            "engine": "ik_llama",
            "engines": {"ik_llama": {"temperature": 0.2, "model_alias": "target-name"}},
        }
    )
    without_names = apply_template_to_config(
        target, snap, include_routing=False, apply_engines="active"
    )
    assert without_names["model_alias"] == "target-name"
    assert "swap_aliases" not in without_names
    assert without_names["set_params_by_id"] == [{"sub_id": "fast", "params": {"x": 1}}]

    with_names = apply_template_to_config(
        target, snap, include_routing=True, apply_engines="active"
    )
    assert with_names["model_alias"] == "source-name"
    assert with_names["swap_aliases"] == ["source-alias"]
    assert with_names["set_params_by_id"] == [{"sub_id": "fast", "params": {"x": 1}}]
    assert "model_alias" not in with_names["engines"]["ik_llama"]


def test_new_template_record_requires_name():
    with pytest.raises(ValueError, match="name"):
        new_template_record(
            name="  ",
            config=normalize_model_config(
                {"engine": "llama_cpp", "engines": {"llama_cpp": {"temperature": 1}}}
            ),
        )


def test_data_store_config_templates_roundtrip(tmp_path):
    store = DataStore(config_dir=str(tmp_path / "config"))
    record = new_template_record(
        name="Reasoning defaults",
        description="test",
        config=normalize_model_config(
            {"engine": "llama_cpp", "engines": {"llama_cpp": {"temperature": 0.8}}}
        ),
    )
    store.add_config_template(record)
    listed = store.list_config_templates()
    assert len(listed) == 1
    assert store.get_config_template(record["id"])["name"] == "Reasoning defaults"
    assert store.delete_config_template(record["id"])
    assert store.list_config_templates() == []
