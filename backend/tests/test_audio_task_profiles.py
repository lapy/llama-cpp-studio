"""Unified task profile facade tests."""

import pytest

from backend.audio.families.align import is_align_task
from backend.audio.families.analysis import is_analysis_task, is_diar_task, is_vad_task
from backend.audio.families.gen import is_gen_task
from backend.audio.families.sep import is_sep_task
from backend.audio.families.vc import is_vc_task
from backend.audio.families.asr import is_asr_task
from backend.audio.families.tts import is_tts_task

from backend.audio.task_profiles import (
    api_endpoint_for,
    api_example_hint_for,
    is_profiled_task,
    request_defaults_key_for,
    request_field_groups_for,
    task_profile_for,
)
from backend.engines.audio_cpp.integration.constants import TASKS_RUN_ALIAS
from backend.tests.audio_profile_fixtures import (
    AUDIO_TASK_CONTRACTS,
    assert_profile_shape,
)


@pytest.mark.parametrize(
    ("task", "family"),
    AUDIO_TASK_CONTRACTS,
)
def test_generic_task_profile_without_a_family_catalog(task, family):
    assert is_profiled_task(task, family)
    profile = task_profile_for(task, family)
    assert profile is not None
    assert_profile_shape(profile)

    assert request_field_groups_for(task, family) == []
    assert profile.get("generic") is True

    # Without engine metadata, every task uses the generic v1 task transport.
    assert request_defaults_key_for(task, family) == "task_defaults"
    assert api_endpoint_for(task, family) == TASKS_RUN_ALIAS
    hint = api_example_hint_for(task, family)
    assert TASKS_RUN_ALIAS in hint
    assert "generic" in hint.lower()


def test_family_case_insensitive():
    profile = task_profile_for("tts", "POCKET_TTS")
    assert profile is not None
    assert profile["generic"] is True
    assert profile["label"] == task_profile_for("tts", "pocket_tts")["label"]


def test_task_does_not_select_a_per_operation_route_without_metadata():
    """Speech tasks are not special-cased: the v1 descriptor owns the route."""
    assert request_defaults_key_for("tts", "vevo2") == "task_defaults"
    assert api_endpoint_for("tts", "vevo2") == TASKS_RUN_ALIAS
    assert request_defaults_key_for("vc", "vevo2") == "task_defaults"
    assert api_endpoint_for("vc", "vevo2") == TASKS_RUN_ALIAS


def test_api_example_hint_is_generic_for_every_task():
    for task, family in (("tts", "pocket_tts"), ("asr", "nemotron_asr"), ("gen", "ace_step")):
        hint = api_example_hint_for(task, family)
        assert TASKS_RUN_ALIAS in hint
        assert "generic" in hint.lower()


def test_merge_request_field_groups_prefers_scanned():
    from backend.audio.task_profiles import merge_request_field_groups

    merged = merge_request_field_groups(
        [
            {
                "id": "curated",
                "label": "Curated",
                "fields": [
                    {"key": "text", "label": "Text"},
                    {"key": "engine_only", "label": "Should keep"},
                ],
            }
        ],
        [
            {
                "id": "scanned",
                "label": "Scanned",
                "fields": [
                    {"key": "temperature", "label": "Temperature"},
                    {"key": "text", "label": "Engine Text"},
                ],
            }
        ],
    )
    assert merged[0]["id"] == "scanned"
    keys = [field["key"] for group in merged for field in group["fields"]]
    assert keys[0] == "temperature"
    assert "text" in keys
    assert keys.count("text") == 1
    assert "engine_only" in keys


def test_unknown_family_with_scanned_sections_gets_fields():
    groups = request_field_groups_for(
        "tts",
        "brand_new_tts",
        profile_sections=[
            {
                "id": "request",
                "params": [
                    {
                        "key": "temperature",
                        "label": "Temperature",
                        "scope": "request_option",
                        "type": "float",
                    }
                ],
            }
        ],
    )
    assert groups
    assert any(
        field.get("key") == "temperature" for group in groups for field in group.get("fields") or []
    )


def test_speech_and_conversion_tasks_share_the_generic_transport():
    assert request_defaults_key_for("clon", "chatterbox") == "task_defaults"
    assert request_defaults_key_for("vdes", "qwen3_tts") == "task_defaults"
    assert api_endpoint_for("clon", "chatterbox") == TASKS_RUN_ALIAS
    assert api_endpoint_for("vdes", "qwen3_tts") == TASKS_RUN_ALIAS
    assert request_defaults_key_for("svc", "seed_vc") == "task_defaults"
    assert request_defaults_key_for("s2s", "vevo2") == "task_defaults"
    assert api_endpoint_for("svc", "seed_vc") == TASKS_RUN_ALIAS
    assert api_endpoint_for("s2s", "vevo2") == TASKS_RUN_ALIAS


def test_diar_uses_the_task_route():
    assert api_endpoint_for("diar", "sortformer") == TASKS_RUN_ALIAS
    assert request_field_groups_for("diar", "sortformer") == []


def test_metadata_resolves_through_the_composed_policy():
    """With engine metadata, the composed v1 per-model policy owns the endpoint."""
    inspection = {"family": "vevo2", "tasks": [{"task": "tts", "modes": ["offline"]}]}
    assert api_endpoint_for("tts", "vevo2", inspection=inspection) == "/v1/tasks/run"
    assert request_defaults_key_for("tts", "vevo2", inspection=inspection) == "task_defaults"
    # Metadata does not re-enable per-operation endpoints: the v1 policy always
    # composes the generic tasks_run operation.
    for family, task in (("seed_vc", "vc"), ("personaplex", "s2s"), ("firered_audio", "asr")):
        assert api_endpoint_for(task, family, inspection={"family": family}) == "/v1/tasks/run"
    assert not is_profiled_task(None, None)
    assert not is_profiled_task("", "")


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("align", True),
        ("asr", False),
        ("tts", False),
    ],
)
def test_is_align_task(task, expected):
    assert is_align_task(task) is expected


@pytest.mark.parametrize(
    ("task", "fn", "expected"),
    [
        ("vad", is_vad_task, True),
        ("diar", is_diar_task, True),
        ("asr", is_vad_task, False),
        ("vad", is_analysis_task, True),
        ("diar", is_analysis_task, True),
        ("gen", is_analysis_task, False),
    ],
)
def test_analysis_task_classifiers(task, fn, expected):
    assert fn(task) is expected


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("gen", True),
        ("GEN", True),
        ("tts", False),
        ("", False),
        (None, False),
    ],
)
def test_is_gen_task(task, expected):
    assert is_gen_task(task) is expected


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("sep", True),
        ("gen", False),
        ("vc", False),
    ],
)
def test_is_sep_task(task, expected):
    assert is_sep_task(task) is expected


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("vc", True),
        ("svc", True),
        ("s2s", True),
        ("tts", False),
        ("asr", False),
    ],
)
def test_is_vc_task(task, expected):
    assert is_vc_task(task) is expected


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("asr", True),
        ("tts", False),
        ("align", False),
    ],
)
def test_is_asr_task(task, expected):
    assert is_asr_task(task) is expected


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("tts", True),
        ("clon", True),
        ("vdes", True),
        ("vc", False),
        ("svc", False),
        ("s2s", False),
        ("asr", False),
        ("gen", False),
    ],
)
def test_is_tts_task(task, expected):
    assert is_tts_task(task) is expected
