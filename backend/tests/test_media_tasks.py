"""OpenAI-style media task endpoints and model task-handler configuration.

Covers the settled contract for ``/v1/images/generations`` and
``/v1/videos/generations`` on both Studio origins:

* model-config normalization/merge/validation and config templates;
* the manifest-derived ``GET /api/engines`` handler signal;
* resolution of handler/preset/GPU profile and OpenAI -> ``MediaJobCreate``
  request mapping;
* URL and ``b64_json`` response envelopes plus typed error mapping;
* ``MediaService.wait_for_job`` against the durable store;
* native dataplane interception before engine acquisition/accounting, with the
  plain-forward guarantee when no handler is configured;
* management-origin pass-through to the native proxy (forwarding only).
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.concurrency import run_blocking
from backend.main import app
from backend.media import openai_proxy, openai_tasks, openai_videos
from backend.media.capabilities import CapabilityReport
from backend.media.contracts import MediaJobCreate, utc_now
from backend.media.manifest import (
    JobManifestRegistry,
    MediaEngineManifest,
    default_manifest_registry,
)
from backend.media.openai_tasks import (
    MEDIA_TASK_WAIT_HEADROOM_SECONDS,
    MediaTaskError,
    MediaTaskOutcome,
    MediaTaskPlan,
    aspect_ratio_for_size,
    map_media_task_request,
    media_task_descriptor,
    media_task_kinds_descriptor,
    resolve_media_task,
    run_openai_media_task,
    validate_media_task_config,
)
from backend.media.service import MediaService
from backend.media.store import MediaJobStore
from backend.models.config import (
    MediaTaskConfigError,
    config_api_response,
    effective_model_config,
    effective_model_config_from_raw,
    merge_model_config_put,
    normalize_model_config,
)
from backend.proxy.studio.dataplane import ResolvedModel, StudioDataPlane

JOB_ID = "a" * 32
DEFAULT_ARTIFACT_URL = f"/api/media/artifacts/{JOB_ID}"
_MISSING = object()


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #


def _handler_config() -> dict[str, Any]:
    """A synthetic one_shot_jobs manifest (no engine identity involved)."""
    return {
        "timeout_seconds": 42,
        "gpu_profiles": {
            "gpu_a": {"label": "GPU A", "devices": [0], "flags": [], "safety_floor_mib": 16},
            "gpu_b": {"label": "GPU B", "devices": [0, 1], "flags": [], "safety_floor_mib": 16},
        },
        "kinds": {
            "image": {
                "label": "Still image",
                "prompt_binding": {"flag": "--prompt", "label": "Prompt", "max_length": 120},
                "bindings": {"references": {"flag": "--ref-image", "max": 2}},
                "parameters": {
                    "size": {"type": "enum", "choices": ["64x64", "128x128"], "default": "64x64"},
                    "style": {"type": "string", "default": "plain", "max_length": 40},
                    "seed": {"type": "integer", "min": 0, "max": 100, "default": 1},
                },
                "presets": {
                    "alpha": {
                        "label": "Alpha preset",
                        "model_path": "/models/alpha",
                        "allowed_gpu_profiles": ["gpu_a", "gpu_b"],
                    },
                    "beta": {
                        "label": "Beta preset",
                        "model_path": "/models/beta",
                        "allowed_gpu_profiles": ["gpu_b"],
                    },
                },
            },
            "video": {
                "label": "Clip",
                "prompt_binding": {"flag": "--prompt", "max_length": 80},
                "parameters": {
                    "aspect_ratio": {
                        "type": "enum",
                        "choices": ["16:9", "9:16", "1:1"],
                        "default": "16:9",
                    },
                    "duration": {"type": "integer", "min": 1, "max": 10, "default": 3},
                },
                "presets": {
                    "clip": {
                        "label": "Clip preset",
                        "model_path": "/models/clip",
                        "allowed_gpu_profiles": ["gpu_b"],
                    }
                },
            },
            "audio": {
                "label": "Audio",
                "prompt_binding": {"flag": "--prompt"},
                "parameters": {},
                "presets": {"voice": {"label": "Voice", "model_path": "/models/voice"}},
            },
        },
    }


def _synthetic_registry() -> JobManifestRegistry:
    first = MediaEngineManifest(
        engine_id="fake_handler",
        engine_label="Fake Handler",
        config=_handler_config(),
    )
    second = MediaEngineManifest(
        engine_id="second_handler",
        engine_label="Second Handler",
        config={
            "timeout_seconds": 9,
            "gpu_profiles": {"gpu_x": {"label": "GPU X", "devices": [0]}},
            "kinds": {
                "image": {
                    "label": "Image",
                    "prompt_binding": {"flag": "--prompt"},
                    "parameters": {
                        "seed": {"type": "integer", "min": 0, "max": 9, "default": 0},
                    },
                    "presets": {
                        "gamma": {
                            "label": "Gamma",
                            "model_path": "/models/gamma",
                            "allowed_gpu_profiles": ["gpu_x"],
                        }
                    },
                }
            },
        },
    )
    return JobManifestRegistry(engines=(first, second))


def _model(
    handler: str | None = "1catrt",
    *,
    presets: dict[str, str] | None = None,
    gpu_profiles: dict[str, str] | None = None,
) -> dict[str, Any]:
    config: dict[str, Any] = {"engine": "llama_cpp", "engines": {}}
    if handler is not None:
        config["media_task_handler"] = handler
    if presets:
        config["media_task_presets"] = dict(presets)
    if gpu_profiles:
        config["media_task_gpu_profiles"] = dict(gpu_profiles)
    return {"proxy_name": "demo-model", "config": config}


def _plan(kind: str = "video", *, models: list[dict[str, Any]] | None = None) -> MediaTaskPlan:
    plan = resolve_media_task("demo-model", kind, models=models or [_model()])
    assert plan is not None
    return plan


def _job_row(
    status: str = "completed",
    *,
    job_id: str = JOB_ID,
    error: str | None = None,
    media_meta: Any = None,
    artifact_url: Any = _MISSING,
) -> dict[str, Any]:
    if artifact_url is _MISSING:
        artifact_url = DEFAULT_ARTIFACT_URL if status == "completed" else None
    return {
        "id": job_id,
        "status": status,
        "error": error,
        "media_meta": media_meta,
        "artifact_url": artifact_url,
        "params": {"prompt": "A teapot", "ref_asset_ids": []},
    }


class _FakeMediaService:
    def __init__(
        self,
        *,
        final_job: Any = None,
        create_error: Exception | None = None,
        wait_error: Exception | None = None,
        artifact_path: str | None = None,
        artifact_mime: str = "image/png",
    ) -> None:
        self.final_job = final_job
        self.create_error = create_error
        self.wait_error = wait_error
        self.artifact_path = artifact_path
        self.artifact_mime = artifact_mime
        self.created: list[MediaJobCreate] = []
        self.wait_calls: list[tuple[str, float]] = []
        self.artifact_calls: list[str] = []

    async def create_job(self, request: MediaJobCreate) -> dict[str, Any]:
        if self.create_error is not None:
            raise self.create_error
        self.created.append(request)
        return {"id": JOB_ID, "status": "queued", "params": request.to_param_payload()}

    async def wait_for_job(self, job_id: str, timeout: float = 30.0) -> Any:
        self.wait_calls.append((job_id, timeout))
        if self.wait_error is not None:
            raise self.wait_error
        return self.final_job

    async def artifact_response(self, job_id: str) -> tuple[str, str]:
        self.artifact_calls.append(job_id)
        if self.artifact_path is None:
            raise HTTPException(status_code=404, detail="Media artifact is not ready")
        return self.artifact_path, self.artifact_mime


class _ReadyCapabilities:
    async def get(self, engine_id: str, *, force: bool = False) -> CapabilityReport:
        engine = default_manifest_registry().engine(engine_id)
        assert engine is not None
        return CapabilityReport(
            engine_id=engine.engine_id,
            engine_label=engine.engine_label,
            ready=True,
            probed_at=utc_now(),
            checks=[],
        )

    async def get_all(self, *, force: bool = False) -> list[CapabilityReport]:
        return [await self.get(engine.engine_id) for engine in default_manifest_registry().engines]


class _NoopRunner:
    def notify(self) -> None:
        return None


def _real_service(root: Path) -> tuple[MediaService, MediaJobStore]:
    manifests = default_manifest_registry()
    store = MediaJobStore(root)
    service = MediaService(
        root=str(root),
        store=store,
        manifests=manifests,
        capabilities=_ReadyCapabilities(),
        runner=_NoopRunner(),
    )
    return service, store


async def _complete_first_queued(
    store: MediaJobStore,
    artifact_name: str,
    payload: bytes,
    media_meta: dict[str, Any],
    captured: dict[str, Any],
) -> None:
    for _ in range(500):
        rows, _total = store.list_jobs(status="queued")
        if rows:
            job_id = str(rows[0]["id"])
            job_dir = store.job_dir(job_id)
            (job_dir / artifact_name).write_bytes(payload)
            store.update_artifact(job_id, artifact_name, media_meta)
            store.set_status(job_id, "completed")
            captured["job_id"] = job_id
            return
        await asyncio.sleep(0.01)
    raise AssertionError("no queued media job appeared")


class _Store:
    def __init__(self, models: list[dict[str, Any]]) -> None:
        self._models = list(models)

    def list_models(self) -> list[dict[str, Any]]:
        return list(self._models)


class _ExplodingRegistry:
    """Proves a handled request never reaches engine acquisition."""

    def __init__(self) -> None:
        self.acquire_calls = 0

    async def acquire(self, model_id: str) -> Any:
        self.acquire_calls += 1
        raise AssertionError("engine must not be acquired for a handled media task")

    def release(self, generation: Any) -> None:
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        return []


class _ForwardingRegistry:
    def __init__(self) -> None:
        self.acquired: list[str] = []
        self.released: list[Any] = []

    async def acquire(self, model_id: str) -> Any:
        self.acquired.append(model_id)
        return SimpleNamespace(
            upstream="http://engine.test",
            engine_id="sglang",
            revision="r1",
            engine_install_id="",
        )

    def release(self, generation: Any) -> None:
        self.released.append(generation)

    def snapshot(self) -> list[dict[str, Any]]:
        return []


class _RecordingAccounting:
    def __init__(self) -> None:
        self.begun: list[dict[str, Any]] = []
        self.finished: list[dict[str, Any]] = []
        self.live: dict[str, Any] = {}
        self._pending: list[Any] = []
        self.reserve_calls: list[Any] = []

    def begin(self, trace: dict[str, Any]) -> None:
        self.begun.append(trace)

    async def reserve_async(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.reserve_calls.append((args, kwargs))
        raise AssertionError("accounting must not reserve a handled media task")

    def finish(self, trace: dict[str, Any]) -> None:
        self.finished.append(trace)

    def flush(self, *args: Any) -> None:
        return None


def _capture_trace(monkeypatch: pytest.MonkeyPatch, plane: StudioDataPlane) -> list[dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    original = plane._handle

    async def handle(scope, receive, send):
        traces.append(scope["studio.trace"])
        return await original(scope, receive, send)

    monkeypatch.setattr(plane, "_handle", handle)
    return traces


# --------------------------------------------------------------------------- #
# 1. Model config: normalize / effective / API response / merge
# --------------------------------------------------------------------------- #


def test_legacy_model_configs_remain_byte_compatible():
    raw = {
        "engine": "llama_cpp",
        "engines": {"llama_cpp": {"ctx_size": 4096}},
        "model_alias": "legacy",
    }
    normalized = normalize_model_config(raw)
    assert normalized == {
        "engine": "llama_cpp",
        "model_alias": "legacy",
        "engines": {"llama_cpp": {"ctx_size": 4096}},
    }
    assert [key for key in normalized] == ["engine", "model_alias", "engines"]
    assert "media_task_handler" not in normalized
    assert "media_task_presets" not in normalized
    assert "media_task_gpu_profiles" not in normalized

    effective = effective_model_config(normalized)
    assert effective == {
        "engine": "llama_cpp",
        "ctx_size": 4096,
        "model_alias": "legacy",
    }
    api = config_api_response(normalized)
    assert api == {
        "engine": "llama_cpp",
        "ctx_size": 4096,
        "model_alias": "legacy",
        "engines": {"llama_cpp": {"ctx_size": 4096}},
    }
    assert all(key not in api for key in ("media_task_handler", "media_task_presets"))

    merged = merge_model_config_put(raw, {"temperature": 0.2})
    assert merged == {
        "engine": "llama_cpp",
        "model_alias": "legacy",
        "engines": {"llama_cpp": {"ctx_size": 4096, "temperature": 0.2}},
    }
    # Empty/default raw configs keep their existing shape too.
    assert normalize_model_config(None) == {"engine": "llama_cpp", "engines": {}}
    assert normalize_model_config({"engine": "llama_cpp", "engines": {}}) == {
        "engine": "llama_cpp",
        "engines": {},
    }


def test_media_task_fields_round_trip_normalize_effective_and_api_response():
    merged = merge_model_config_put(
        {"engine": "llama_cpp", "engines": {"llama_cpp": {"ctx_size": 2048}}},
        {
            "media_task_handler": " 1catrt ",
            "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
            "media_task_gpu_profiles": {"video": "v100_tp2"},
        },
    )
    assert merged["media_task_handler"] == "1catrt"
    assert merged["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert merged["media_task_gpu_profiles"] == {"video": "v100_tp2"}
    # The fields are model-level: they must not land inside an engine section.
    assert merged["engines"]["llama_cpp"] == {"ctx_size": 2048}

    normalized = normalize_model_config(merged)
    assert normalized == merged
    effective = effective_model_config(normalized)
    assert effective["media_task_handler"] == "1catrt"
    assert effective["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert effective["media_task_gpu_profiles"] == {"video": "v100_tp2"}
    assert effective["ctx_size"] == 2048

    api = config_api_response(normalized)
    assert api["media_task_handler"] == "1catrt"
    assert api["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert api["media_task_gpu_profiles"] == {"video": "v100_tp2"}
    assert "media_task_handler" not in api["engines"]["llama_cpp"]

    raw = {
        "engine": "llama_cpp",
        "engines": {"llama_cpp": {"ctx_size": 2048}},
        "media_task_handler": "1catrt",
        "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
        "media_task_gpu_profiles": {"video": "v100_tp2"},
    }
    from_raw = effective_model_config_from_raw(raw)
    assert from_raw["media_task_handler"] == "1catrt"
    assert from_raw["media_task_gpu_profiles"] == {"video": "v100_tp2"}
    assert normalize_model_config(raw) == merged


@pytest.mark.parametrize(
    "clear",
    [
        {"media_task_handler": ""},
        {"media_task_handler": None},
        {
            "media_task_handler": "",
            "media_task_presets": {},
            "media_task_gpu_profiles": {},
        },
    ],
)
def test_clearing_handler_removes_handler_and_override_maps(clear):
    configured = merge_model_config_put(
        {"engine": "llama_cpp", "engines": {"llama_cpp": {"ctx_size": 4096}}},
        {
            "media_task_handler": "1catrt",
            "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
            "media_task_gpu_profiles": {"video": "v100_tp2"},
        },
    )
    assert configured["media_task_handler"] == "1catrt"
    cleared = merge_model_config_put(configured, clear)
    assert cleared == {
        "engine": "llama_cpp",
        "engines": {"llama_cpp": {"ctx_size": 4096}},
    }
    assert all(
        key not in cleared
        for key in ("media_task_handler", "media_task_presets", "media_task_gpu_profiles")
    )
    # Normalizing a raw document where an empty handler sits beside stale maps
    # also drops the maps, so plain-forward configs are canonical.
    stale_raw = {
        "engine": "llama_cpp",
        "engines": {},
        "media_task_handler": "",
        "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
        "media_task_gpu_profiles": {"video": "v100_tp2"},
    }
    assert normalize_model_config(stale_raw) == {"engine": "llama_cpp", "engines": {}}


def test_empty_override_maps_mean_defaults_not_clear_of_handler():
    configured = merge_model_config_put(
        {},
        {
            "media_task_handler": "1catrt",
            "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
            "media_task_gpu_profiles": {"video": "v100_tp2"},
        },
    )
    defaulted = merge_model_config_put(
        configured,
        {
            "media_task_handler": "1catrt",
            "media_task_presets": {},
            "media_task_gpu_profiles": {},
        },
    )
    assert defaulted["media_task_handler"] == "1catrt"
    assert "media_task_presets" not in defaulted
    assert "media_task_gpu_profiles" not in defaulted
    # Omitting the handler keeps it while still replacing supplied maps.
    kept = merge_model_config_put(configured, {"media_task_gpu_profiles": {}})
    assert kept["media_task_handler"] == "1catrt"
    assert kept["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert "media_task_gpu_profiles" not in kept


def test_handler_change_resets_old_overrides_and_accepts_new_ones(monkeypatch):
    registry = _synthetic_registry()
    monkeypatch.setattr(openai_tasks, "default_manifest_registry", lambda: registry)
    configured = merge_model_config_put(
        {},
        {
            "media_task_handler": "fake_handler",
            "media_task_presets": {"image": "beta"},
            "media_task_gpu_profiles": {"image": "gpu_b"},
        },
    )
    switched = merge_model_config_put(configured, {"media_task_handler": "second_handler"})
    assert switched["media_task_handler"] == "second_handler"
    assert "media_task_presets" not in switched
    assert "media_task_gpu_profiles" not in switched
    with_maps = merge_model_config_put(
        switched,
        {
            "media_task_handler": "second_handler",
            "media_task_presets": {"image": "gamma"},
            "media_task_gpu_profiles": {"image": "gpu_x"},
        },
    )
    assert with_maps["media_task_presets"] == {"image": "gamma"}
    assert with_maps["media_task_gpu_profiles"] == {"image": "gpu_x"}
    # Merge is pure field preservation: a map that turns out to be stale for
    # the new handler is kept here and rejected by save-time validation.
    switched_stale = merge_model_config_put(
        with_maps,
        {"media_task_handler": "fake_handler", "media_task_presets": {"image": "gamma"}},
    )
    assert switched_stale["media_task_presets"] == {"image": "gamma"}
    with pytest.raises(MediaTaskConfigError):
        validate_media_task_config(switched_stale)
    # The old map survives only when the handler stays the same.
    unchanged = merge_model_config_put(with_maps, {"media_task_presets": {"image": "gamma"}})
    assert unchanged["media_task_handler"] == "second_handler"
    # Empty values remove individual override entries; clearing handler keeps none.
    stripped = merge_model_config_put(
        with_maps,
        {"media_task_presets": {"image": ""}, "media_task_gpu_profiles": {}},
    )
    assert "media_task_presets" not in stripped
    assert "media_task_gpu_profiles" not in stripped


@pytest.mark.parametrize(
    "fields, needle",
    [
        ({"media_task_handler": "ghost"}, "one_shot_jobs"),
        ({"media_task_handler": "llama_cpp"}, "one_shot_jobs"),
        (
            {"media_task_handler": "1catrt", "media_task_presets": {"video": "ghost"}},
            "preset",
        ),
        (
            {
                "media_task_handler": "1catrt",
                # This preset belongs to the image kind, not video.
                "media_task_presets": {"video": "minimax_h3_image"},
            },
            "preset",
        ),
        (
            {"media_task_handler": "1catrt", "media_task_presets": {"audio": "ghost"}},
            "kind",
        ),
        (
            {"media_task_handler": "1catrt", "media_task_gpu_profiles": {"video": "ghost"}},
            "GPU profile",
        ),
        (
            {
                "media_task_handler": "1catrt",
                "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
                "media_task_gpu_profiles": {"video": "v100_tp9"},
            },
            "GPU profile",
        ),
    ],
)
def test_invalid_media_task_handler_selection_is_rejected(fields, needle):
    with pytest.raises(MediaTaskConfigError) as excinfo:
        validate_media_task_config(fields)
    assert needle.lower() in str(excinfo.value).lower()


def test_validate_media_task_config_accepts_empty_and_valid_selection():
    validate_media_task_config({})
    validate_media_task_config({"media_task_handler": ""})
    validate_media_task_config({"media_task_handler": "1catrt"})
    validate_media_task_config(
        {
            "media_task_handler": "1catrt",
            "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
            "media_task_gpu_profiles": {"video": "v100_tp2"},
        }
    )


def test_save_time_validation_uses_declared_preset_profiles(monkeypatch):
    registry = _synthetic_registry()
    monkeypatch.setattr(openai_tasks, "default_manifest_registry", lambda: registry)
    # beta only allows gpu_b; alpha allows gpu_a and gpu_b.
    validate_media_task_config(
        {
            "media_task_handler": "fake_handler",
            "media_task_presets": {"image": "beta"},
            "media_task_gpu_profiles": {"image": "gpu_b"},
        },
        manifests=registry,
    )
    with pytest.raises(MediaTaskConfigError) as excinfo:
        validate_media_task_config(
            {
                "media_task_handler": "fake_handler",
                "media_task_presets": {"image": "beta"},
                "media_task_gpu_profiles": {"image": "gpu_a"},
            },
            manifests=registry,
        )
    assert "gpu_a" in str(excinfo.value)
    with pytest.raises(MediaTaskConfigError):
        validate_media_task_config(
            {"media_task_handler": "fake_handler", "media_task_presets": {"video": "alpha"}},
            manifests=registry,
        )


def test_merge_rejects_malformed_media_task_fields_but_preserves_selection():
    base = {"engine": "llama_cpp", "engines": {}}
    with pytest.raises(MediaTaskConfigError):
        merge_model_config_put(base, {"media_task_handler": 12})
    with pytest.raises(MediaTaskConfigError):
        merge_model_config_put(base, {"media_task_handler": "1catrt", "media_task_presets": ["x"]})
    with pytest.raises(MediaTaskConfigError):
        merge_model_config_put(
            base,
            {"media_task_handler": "1catrt", "media_task_gpu_profiles": {"video": 3}},
        )
    # Merge keeps any string handler/preset/profile; save-time validation is
    # what rejects a selection that does not resolve against a manifest.
    preserved = merge_model_config_put(
        base,
        {
            "media_task_handler": "some_handler",
            "media_task_presets": {"video": "p"},
            "media_task_gpu_profiles": {"video": "g"},
        },
    )
    assert preserved["media_task_handler"] == "some_handler"
    assert preserved["media_task_presets"] == {"video": "p"}
    assert preserved["media_task_gpu_profiles"] == {"video": "g"}
    with pytest.raises(MediaTaskConfigError):
        validate_media_task_config(preserved)
    assert normalize_model_config(
        {
            "engine": "llama_cpp",
            "engines": {},
            "media_task_handler": 12,
            "media_task_presets": ["bad"],
        }
    ) == {"engine": "llama_cpp", "engines": {}}


@pytest.fixture
def config_client(monkeypatch, tmp_path):
    """TestClient over a temp store; skips Windows-incompatible history fsync."""
    from backend import data_store
    import backend.config_history as config_history

    monkeypatch.setattr(config_history, "record_document_snapshot", lambda **kwargs: None)
    store = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", store)
    store.add_model(
        {
            "id": "demo-model",
            "name": "Demo Model",
            "display_name": "Demo Model",
            "huggingface_id": "org/demo",
            "quantization": "Q4_K_M",
            "format": "gguf",
            "config": {"engine": "llama_cpp", "engines": {"llama_cpp": {"ctx_size": 4096}}},
        }
    )
    monkeypatch.setattr(
        "backend.routes.models._mark_runtime_changed",
        lambda: None,
    )
    return TestClient(app), store


def test_model_config_put_round_trips_and_validates_media_task_selection(config_client):
    client, store = config_client
    model_path = quote("demo-model", safe="")
    legacy = client.get(f"/api/models/{model_path}/config")
    assert legacy.status_code == 200
    assert all(
        key not in legacy.json()
        for key in ("media_task_handler", "media_task_presets", "media_task_gpu_profiles")
    )
    configured = {
        "media_task_handler": "1catrt",
        "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
        "media_task_gpu_profiles": {"video": "v100_tp2"},
    }
    saved = client.put(f"/api/models/{model_path}/config", json=configured)
    assert saved.status_code == 200, saved.text
    body = saved.json()
    assert body["media_task_handler"] == "1catrt"
    assert body["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert body["media_task_gpu_profiles"] == {"video": "v100_tp2"}
    assert "media_task_handler" not in body["engines"]["llama_cpp"]

    loaded = client.get(f"/api/models/{model_path}/config")
    assert loaded.status_code == 200
    assert loaded.json()["media_task_handler"] == "1catrt"
    assert loaded.json()["media_task_gpu_profiles"] == {"video": "v100_tp2"}
    # The settings form echoes the whole GET payload (flattened top-level
    # fields + engines map) back on save; media fields must stay top-level.
    echoed = client.put(
        f"/api/models/{model_path}/config",
        json={
            **loaded.json(),
            "engines": {**loaded.json()["engines"], "llama_cpp": {"ctx_size": 3072}},
        },
    )
    assert echoed.status_code == 200, echoed.text
    assert echoed.json()["media_task_handler"] == "1catrt"
    assert echoed.json()["media_task_gpu_profiles"] == {"video": "v100_tp2"}
    assert echoed.json()["engines"]["llama_cpp"] == {"ctx_size": 3072}
    assert "media_task_handler" not in echoed.json()["engines"]["llama_cpp"]

    stored = normalize_model_config(store.get_model("demo-model")["config"])
    assert stored["media_task_handler"] == "1catrt"
    assert stored["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}

    invalid_handler = client.put(
        f"/api/models/{model_path}/config", json={"media_task_handler": "ghost"}
    )
    assert invalid_handler.status_code == 422
    assert "one_shot_jobs" in invalid_handler.json()["detail"]
    invalid_preset = client.put(
        f"/api/models/{model_path}/config",
        json={"media_task_presets": {"video": "not-a-preset"}},
    )
    assert invalid_preset.status_code == 422
    assert "preset" in invalid_preset.json()["detail"]
    invalid_profile = client.put(
        f"/api/models/{model_path}/config",
        json={"media_task_gpu_profiles": {"video": "v100_tp99"}},
    )
    assert invalid_profile.status_code == 422
    assert "GPU profile" in invalid_profile.json()["detail"]

    # Rejected writes leave the previously valid selection untouched.
    assert (
        normalize_model_config(store.get_model("demo-model")["config"])["media_task_handler"]
        == "1catrt"
    )

    cleared = client.put(
        f"/api/models/{model_path}/config",
        json={
            "media_task_handler": "",
            "media_task_presets": {},
            "media_task_gpu_profiles": {},
        },
    )
    assert cleared.status_code == 200
    cleared_body = cleared.json()
    assert all(
        key not in cleared_body
        for key in ("media_task_handler", "media_task_presets", "media_task_gpu_profiles")
    )
    assert "media_task_handler" not in normalize_model_config(
        store.get_model("demo-model")["config"]
    )


def test_save_validation_hook_rejects_invalid_media_task_selection():
    from backend.models.config_validation import validate_model_runtime_config

    # Existing request-alias validation still runs through the extracted hook.
    with pytest.raises(HTTPException) as alias_error:
        validate_model_runtime_config(
            None,
            {},
            {
                "engine": "llama_cpp",
                "engines": {
                    "llama_cpp": {
                        "set_params_by_id": [{"sub_id": "x", "params": {"model": "other"}}]
                    }
                },
            },
        )
    assert alias_error.value.status_code == 422
    assert "model parameter is managed" in alias_error.value.detail

    with pytest.raises(HTTPException) as excinfo:
        validate_model_runtime_config(
            None,
            {},
            {
                "engine": "llama_cpp",
                "engines": {},
                "media_task_handler": "ghost",
            },
        )
    assert excinfo.value.status_code == 422
    assert "one_shot_jobs" in excinfo.value.detail

    validate_model_runtime_config(
        None,
        {},
        {
            "engine": "llama_cpp",
            "engines": {},
            "media_task_handler": "1catrt",
            "media_task_gpu_profiles": {"video": "v100_tp2"},
        },
    )


def test_config_templates_carry_and_preserve_media_task_selection():
    from backend.model_config_templates import apply_template_to_config, extract_template_config

    selected = merge_model_config_put(
        {"engine": "llama_cpp", "engines": {"llama_cpp": {"ctx_size": 4096}}},
        {
            "media_task_handler": "1catrt",
            "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
            "media_task_gpu_profiles": {"video": "v100_tp2"},
        },
    )
    snapshot = extract_template_config(selected)
    assert snapshot["media_task_handler"] == "1catrt"
    assert snapshot["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert snapshot["media_task_gpu_profiles"] == {"video": "v100_tp2"}

    # A legacy template without media keys keeps the model's existing handler.
    legacy_template = {"engine": "llama_cpp", "engines": {"llama_cpp": {"ctx_size": 2048}}}
    applied = apply_template_to_config(selected, legacy_template)
    assert applied["media_task_handler"] == "1catrt"
    assert applied["media_task_presets"] == {"video": "minimax_h3_ref2va_turbo8"}
    assert applied["engines"]["llama_cpp"] == {"ctx_size": 2048}

    # A template carrying a selection replaces it.
    other = merge_model_config_put(
        {"engine": "llama_cpp", "engines": {}},
        {"media_task_handler": "1catrt"},
    )
    applied_other = apply_template_to_config(selected, extract_template_config(other))
    assert applied_other["media_task_handler"] == "1catrt"
    assert "media_task_presets" not in applied_other

    # Applying a template with a stale handler is validated (typed error).
    with pytest.raises(MediaTaskConfigError):
        extract_template_config(
            {"engine": "llama_cpp", "engines": {}, "media_task_handler": "ghost"},
        )


# --------------------------------------------------------------------------- #
# 2. Engine descriptor signal
# --------------------------------------------------------------------------- #


def test_media_task_descriptor_is_derived_from_one_shot_manifest():
    registry = _synthetic_registry()
    handler = registry.engine("fake_handler")
    assert handler is not None
    signal = media_task_descriptor(handler)
    assert signal is not None
    assert signal["media_task_handler"] is True
    kinds = signal["media_task_kinds"]
    # The un-mappable 'audio' kind is skipped gracefully.
    assert [kind["id"] for kind in kinds] == ["image", "video"]
    image = kinds[0]
    assert image == {
        "id": "image",
        "label": "Still image",
        "endpoint": "/v1/images/generations",
        "presets": [
            {"id": "alpha", "label": "Alpha preset"},
            {"id": "beta", "label": "Beta preset"},
        ],
        "gpu_profiles": [
            {"id": "gpu_a", "label": "GPU A"},
            {"id": "gpu_b", "label": "GPU B"},
        ],
    }
    video = kinds[1]
    assert video["endpoint"] == "/v1/videos/generations"
    assert video["presets"] == [{"id": "clip", "label": "Clip preset"}]
    assert video["gpu_profiles"] == [{"id": "gpu_b", "label": "GPU B"}]
    assert media_task_descriptor(None) is None
    assert "media_task_handler" not in media_task_kinds_descriptor(handler)[0]


def test_engines_api_adds_signal_only_for_engines_with_one_shot_jobs():
    client = TestClient(app)
    engines = {entry["id"]: entry for entry in client.get("/api/engines").json()["engines"]}
    handler = engines["1catrt"]
    assert handler["media_task_handler"] is True
    kinds = {kind["id"]: kind for kind in handler["media_task_kinds"]}
    assert set(kinds) == {"video", "image"}
    assert kinds["video"]["endpoint"] == "/v1/videos/generations"
    assert kinds["image"]["endpoint"] == "/v1/images/generations"
    assert kinds["video"]["label"] == "Video"
    assert kinds["image"]["label"] == "Image"
    assert kinds["video"]["presets"] == [
        {"id": "minimax_h3_ref2va_turbo8", "label": "MiniMax H3 Ref2VA · Turbo 8"}
    ]
    assert kinds["image"]["presets"] == [
        {"id": "minimax_h3_image", "label": "MiniMax H3 Image"},
        {"id": "minimax_h3_image_nvfp4", "label": "MiniMax H3 Image · NVFP4"},
    ]
    assert kinds["video"]["gpu_profiles"] == [
        {"id": "v100_tp4", "label": "4× V100 TP4"},
        {"id": "v100_tp2", "label": "2× V100 TP2"},
    ]
    assert kinds["image"]["gpu_profiles"] == kinds["video"]["gpu_profiles"]

    non_handlers = {
        engine_id: entry for engine_id, entry in engines.items() if engine_id != "1catrt"
    }
    assert non_handlers
    for engine_id, entry in non_handlers.items():
        assert "media_task_handler" not in entry, engine_id
        assert "media_task_kinds" not in entry, engine_id


# --------------------------------------------------------------------------- #
# 3. Resolution
# --------------------------------------------------------------------------- #


def test_resolution_selects_default_preset_and_first_allowed_gpu_profile():
    video = resolve_media_task("demo-model", "video", models=[_model()])
    assert video is not None
    assert video.handler_engine_id == "1catrt"
    assert video.preset_id == "minimax_h3_ref2va_turbo8"
    assert video.gpu_profile == "v100_tp4"
    assert video.timeout_seconds == 3600
    assert video.prompt_max_length == 4000
    assert video.requested_model == "demo-model"

    image = resolve_media_task("demo-model", "image", models=[_model()], requested_model="alias")
    assert image is not None
    assert image.preset_id == "minimax_h3_image"
    assert image.gpu_profile == "v100_tp4"
    assert image.requested_model == "alias"
    assert image.kind == "image"


def test_resolution_honours_preset_and_gpu_profile_overrides():
    models = [
        _model(
            presets={"video": "minimax_h3_ref2va_turbo8"},
            gpu_profiles={"video": "v100_tp2", "image": "v100_tp2"},
        )
    ]
    video = resolve_media_task("demo-model", "video", models=models)
    assert video is not None
    assert video.preset_id == "minimax_h3_ref2va_turbo8"
    assert video.gpu_profile == "v100_tp2"
    image = resolve_media_task("demo-model", "image", models=models)
    assert image is not None
    assert image.preset_id == "minimax_h3_image"
    assert image.gpu_profile == "v100_tp2"


def test_resolution_is_manifest_generic(monkeypatch):
    registry = _synthetic_registry()
    models = [
        _model(
            handler="fake_handler",
            presets={"image": "beta"},
            gpu_profiles={"image": "gpu_b"},
        )
    ]
    plan = resolve_media_task(
        "demo-model", "image", manifests=registry, models=models, requested_model="demo"
    )
    assert plan is not None
    assert plan.preset_id == "beta"
    assert plan.gpu_profile == "gpu_b"
    assert plan.timeout_seconds == 42
    assert plan.prompt_max_length == 120

    defaulted = resolve_media_task(
        "demo-model", "image", manifests=registry, models=[_model("fake_handler")]
    )
    assert defaulted is not None
    assert defaulted.preset_id == "alpha"
    assert defaulted.gpu_profile == "gpu_a"

    video = resolve_media_task(
        "demo-model", "video", manifests=registry, models=[_model("fake_handler")]
    )
    assert video is not None
    assert video.preset_id == "clip"
    assert video.gpu_profile == "gpu_b"

    # Stale override: beta only allows gpu_b.
    stale = [_model("fake_handler", presets={"image": "beta"}, gpu_profiles={"image": "gpu_a"})]
    called = None
    monkeypatch.setattr(openai_tasks, "default_manifest_registry", lambda: registry)
    called = _capture_error(lambda: resolve_media_task("demo-model", "image", models=stale))
    assert called is not None
    assert called.status_code == 503
    assert called.code == "media_task_misconfigured"
    assert called.detail["reason"].startswith("GPU profile")


def _capture_error(fn):
    try:
        fn()
    except MediaTaskError as exc:
        return exc
    raise AssertionError("expected MediaTaskError")


def test_resolution_returns_none_for_plain_forward_cases():
    assert resolve_media_task("demo-model", "image", models=[_model("")]) is None
    assert resolve_media_task("demo-model", "video", models=[_model(None)]) is None
    assert resolve_media_task("missing-model", "video", models=[_model()]) is None
    assert resolve_media_task("demo-model", "image", models=[]) is None


@pytest.mark.parametrize(
    "model, kind, needle",
    [
        (_model("ghost"), "video", "one_shot_jobs"),
        (_model("1catrt", presets={"video": "ghost"}), "video", "preset"),
        (
            _model("1catrt", presets={"video": "minimax_h3_image"}),
            "video",
            "preset",
        ),
        (_model("1catrt", gpu_profiles={"video": "ghost"}), "video", "GPU profile"),
    ],
)
def test_resolution_reports_stale_configuration_as_typed_503(model, kind, needle):
    with pytest.raises(MediaTaskError) as excinfo:
        resolve_media_task("demo-model", kind, models=[model])
    error = excinfo.value
    assert error.status_code == 503
    assert error.code == "media_task_misconfigured"
    assert error.detail["model_id"] == "demo-model"
    assert error.detail["kind"] == kind
    assert needle.lower() in error.detail["reason"].lower()


def test_resolution_ignores_stale_overrides_for_other_kinds():
    # A stale video override must not break a valid image request; each
    # endpoint resolves only its own kind.
    models = [_model(presets={"video": "ghost"})]
    plan = resolve_media_task("demo-model", "image", models=models)
    assert plan is not None
    assert plan.preset_id == "minimax_h3_image"
    with pytest.raises(MediaTaskError):
        resolve_media_task("demo-model", "video", models=models)


# --------------------------------------------------------------------------- #
# 4. OpenAI request mapping
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "size, expected",
    [
        ("1280x720", "16:9"),
        ("1920x1080", "16:9"),
        ("1280X720", "16:9"),
        ("720x1280", "9:16"),
        ("1024x1024", "1:1"),
        ("2560x1080", "21:9"),
        ("800x600", None),
        ("not-a-size", None),
        ("0x720", None),
        ("1280x720x2", None),
        (None, None),
        (1280, None),
    ],
)
def test_aspect_ratio_for_size_maps_reduced_ratio(size, expected):
    assert aspect_ratio_for_size(size, ["16:9", "9:16", "1:1", "21:9"]) == expected


def test_video_request_maps_declared_params_aliases_and_ignores_metadata():
    plan = _plan("video")
    body = {
        "model": "demo-model",
        "prompt": "A red ceramic teapot on a wooden table",
        "seconds": 8,
        "steps": 6,
        "megapixels": 0.75,
        "sol_vae": False,
        "size": "1280x720",
        "user": "someone",
        "quality": "high",
        "style": "cinematic",
        "stream": False,
        "metadata": {"trace": "x"},
        "seed": 11,
        "unknown_field": "ignored",
    }
    mapped = map_media_task_request(plan, json.dumps(body).encode())
    assert mapped.response_format == "url"
    assert mapped.job.preset_id == "minimax_h3_ref2va_turbo8"
    assert mapped.job.gpu_profile == "v100_tp4"
    assert mapped.job.prompt == body["prompt"]
    assert mapped.job.ref_asset_ids == []
    assert mapped.job.params == {
        "aspect_ratio": "16:9",
        "megapixels": 0.75,
        "duration": 8,
        "steps": 6,
        "sol_vae": False,
    }
    payload = mapped.job.to_param_payload()
    assert "model" not in payload and "user" not in payload and "size" not in payload
    assert payload["prompt"] == body["prompt"]
    assert payload["duration"] == 8

    # An explicit duration wins over the seconds alias; explicit aspect_ratio
    # wins over the size alias.
    explicit = map_media_task_request(
        plan,
        json.dumps(
            {
                "prompt": "clip",
                "seconds": 8,
                "duration": 4,
                "size": "1280x720",
                "aspect_ratio": "9:16",
            }
        ).encode(),
    )
    assert explicit.job.params["duration"] == 4
    assert explicit.job.params["aspect_ratio"] == "9:16"

    # An unmatched size is ignored rather than forwarded.
    ignored = map_media_task_request(
        plan, json.dumps({"prompt": "clip", "size": "1000x600"}).encode()
    )
    assert "aspect_ratio" not in ignored.job.params
    assert "size" not in ignored.job.params


def test_image_request_maps_declared_params_and_response_format():
    plan = _plan("image")
    mapped = map_media_task_request(
        plan,
        json.dumps(
            {
                "model": "demo-model",
                "prompt": "A small red teapot",
                "size": "1344x768",
                "seed": 99,
                "literal_prompt": True,
                "seconds": 7,
                "n": 1,
                "response_format": "b64_json",
                "user": "someone",
                "quality": "hd",
                "metadata": {"origin": "test"},
            }
        ).encode(),
    )
    assert mapped.response_format == "b64_json"
    assert mapped.job.preset_id == "minimax_h3_image"
    assert mapped.job.gpu_profile == "v100_tp4"
    assert mapped.job.params == {"size": "1344x768", "seed": 99, "literal_prompt": True}
    # 'seconds' is not a declared image parameter (no duration) and is ignored.
    assert "duration" not in mapped.job.params


def test_mapping_is_manifest_driven_with_synthetic_parameters(monkeypatch):
    registry = _synthetic_registry()
    monkeypatch.setattr(openai_tasks, "default_manifest_registry", lambda: registry)
    plan = resolve_media_task(
        "demo-model", "image", manifests=registry, models=[_model("fake_handler")]
    )
    assert plan is not None
    mapped = map_media_task_request(
        plan,
        json.dumps(
            {
                "prompt": "A landscape",
                "size": "128x128",
                "style": "poster",
                "seed": 7,
                "quality": "ultra",  # not declared by this manifest -> ignored
                "ref_asset_ids": ["b" * 32],
            }
        ).encode(),
    )
    assert mapped.job.params == {"size": "128x128", "style": "poster", "seed": 7}
    assert mapped.job.ref_asset_ids == ["b" * 32]
    assert mapped.job.preset_id == "alpha"
    assert mapped.job.gpu_profile == "gpu_a"


def test_ref_asset_ids_are_passed_through_and_shape_validated():
    plan = _plan("video")
    mapped = map_media_task_request(
        plan,
        json.dumps({"prompt": "clip", "ref_asset_ids": ["a" * 32, "b" * 32]}).encode(),
    )
    assert mapped.job.ref_asset_ids == ["a" * 32, "b" * 32]
    assert mapped.job.to_param_payload()["ref_asset_ids"] == ["a" * 32, "b" * 32]

    with pytest.raises(MediaTaskError) as excinfo:
        map_media_task_request(
            plan, json.dumps({"prompt": "clip", "ref_asset_ids": "nope"}).encode()
        )
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "media_task_invalid_request"

    with pytest.raises(MediaTaskError) as excinfo:
        map_media_task_request(
            plan, json.dumps({"prompt": "clip", "ref_asset_ids": [1, 2]}).encode()
        )
    assert excinfo.value.status_code == 400

    # Pydantic's universal 9-reference ceiling surfaces as invalid request.
    with pytest.raises(MediaTaskError) as excinfo:
        map_media_task_request(
            plan, json.dumps({"prompt": "clip", "ref_asset_ids": ["a" * 32] * 10}).encode()
        )
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "media_task_invalid_request"


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{not json",
        b"[]",
        b'"string"',
    ],
)
def test_invalid_json_bodies_are_400(body):
    plan = _plan("image")
    with pytest.raises(MediaTaskError) as excinfo:
        map_media_task_request(plan, body)
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "media_task_invalid_request"


@pytest.mark.parametrize(
    "payload, needle",
    [
        ({}, "prompt"),
        ({"prompt": ""}, "prompt"),
        ({"prompt": "   "}, "prompt"),
        ({"prompt": 12}, "prompt"),
        ({"prompt": "x" * 4001}, "prompt"),
        ({"prompt": "bad\x00prompt"}, "prompt"),
        ({"prompt": "ok", "n": 0}, "n must be"),
        ({"prompt": "ok", "n": -1}, "n must be"),
        ({"prompt": "ok", "n": "1"}, "n must be"),
        ({"prompt": "ok", "n": True}, "n must be"),
        ({"prompt": "ok", "response_format": "png"}, "response_format"),
        ({"prompt": "ok", "response_format": 1}, "response_format"),
    ],
)
def test_invalid_prompt_n_and_response_format_are_400(payload, needle):
    plan = _plan("image")
    with pytest.raises(MediaTaskError) as excinfo:
        map_media_task_request(plan, json.dumps(payload).encode())
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "media_task_invalid_request"
    assert needle in excinfo.value.error


def test_n_greater_than_one_has_dedicated_code():
    plan = _plan("video")
    with pytest.raises(MediaTaskError) as excinfo:
        map_media_task_request(plan, json.dumps({"prompt": "clip", "n": 2}).encode())
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "media_task_n_unsupported"
    assert excinfo.value.detail == {"n": 2}

    # n=1 is accepted explicitly; absent defaults to 1.
    assert map_media_task_request(plan, b'{"prompt":"clip","n":1}').job.prompt == "clip"
    assert map_media_task_request(plan, b'{"prompt":"clip"}').response_format == "url"


# --------------------------------------------------------------------------- #
# 5. Execution responses and error mapping (fake service)
# --------------------------------------------------------------------------- #


async def test_run_media_task_returns_url_envelope_for_completed_job():
    service = _FakeMediaService(final_job=_job_row(media_meta={"width": 64, "duration": 0.25}))
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        requested_model="demo-alias",
        body=json.dumps({"prompt": "A teapot", "seconds": 5}).encode(),
        service=service,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 200
    assert outcome.code == ""
    payload = outcome.payload
    assert isinstance(payload["created"], int)
    assert payload["data"] == [{"url": DEFAULT_ARTIFACT_URL}]
    assert payload["model"] == "demo-alias"
    assert payload["job_id"] == JOB_ID
    assert payload["media_meta"] == {"width": 64, "duration": 0.25}
    assert len(service.created) == 1
    created = service.created[0]
    assert isinstance(created, MediaJobCreate)
    assert created.preset_id == "minimax_h3_ref2va_turbo8"
    assert created.gpu_profile == "v100_tp4"
    assert created.params == {"duration": 5}
    assert service.wait_calls == [(JOB_ID, 3600.0 + MEDIA_TASK_WAIT_HEADROOM_SECONDS)]
    assert service.artifact_calls == []


async def test_run_media_task_returns_b64_json_from_artifact(tmp_path):
    artifact = tmp_path / "output.png"
    raw = b"\x89PNG\r\n\x1a\n" + b"artifact-bytes"
    artifact.write_bytes(raw)
    service = _FakeMediaService(
        final_job=_job_row(media_meta=None),
        artifact_path=str(artifact),
    )
    outcome = await run_openai_media_task(
        kind="image",
        model_id="demo-model",
        body=json.dumps({"prompt": "A cup", "response_format": "b64_json"}).encode(),
        service=service,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 200
    payload = outcome.payload
    assert payload["data"] == [{"b64_json": base64.b64encode(raw).decode("ascii")}]
    assert "url" not in payload["data"][0]
    assert payload["media_meta"] == {}
    assert payload["model"] == "demo-model"
    assert service.artifact_calls == [JOB_ID]


@pytest.mark.parametrize(
    "status, error",
    [("failed", "engine exited with code 1"), ("cancelled", "Cancelled by user")],
)
async def test_run_media_task_maps_failed_or_cancelled_job_to_502(status, error):
    service = _FakeMediaService(final_job=_job_row(status, error=error, artifact_url=None))
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps({"prompt": "clip"}).encode(),
        service=service,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 502
    assert outcome.code == "media_task_failed"
    assert outcome.payload == {
        "error": error,
        "code": "media_task_failed",
        "job_id": JOB_ID,
    }


async def test_run_media_task_maps_wait_timeout_to_504():
    service = _FakeMediaService(final_job=_job_row("running", artifact_url=None))
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps({"prompt": "clip"}).encode(),
        service=service,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 504
    assert outcome.code == "media_task_timeout"
    assert outcome.payload["job_id"] == JOB_ID
    assert outcome.payload["code"] == "media_task_timeout"
    assert outcome.payload["detail"]["status"] == "running"
    assert outcome.payload["detail"]["timeout_seconds"] == (
        3600.0 + MEDIA_TASK_WAIT_HEADROOM_SECONDS
    )


async def test_run_media_task_maps_missing_job_or_artifact_to_502():
    missing = _FakeMediaService(final_job=None)
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps({"prompt": "clip"}).encode(),
        service=missing,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 502
    assert outcome.code == "media_task_failed"
    assert outcome.payload["job_id"] == JOB_ID

    no_artifact = _FakeMediaService(final_job=_job_row("completed", artifact_url=None))
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps({"prompt": "clip"}).encode(),
        service=no_artifact,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 502
    assert outcome.code == "media_task_failed"

    missing_artifact = _FakeMediaService(final_job=_job_row("completed"), artifact_path=None)
    outcome = await run_openai_media_task(
        kind="image",
        model_id="demo-model",
        body=json.dumps({"prompt": "cup", "response_format": "b64_json"}).encode(),
        service=missing_artifact,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 502
    assert outcome.code == "media_task_failed"
    assert outcome.payload["job_id"] == JOB_ID


async def test_run_media_task_maps_service_unavailable_and_validation_errors():
    capability = {
        "message": "1CatRT media runner is unavailable: binary missing",
        "code": "MEDIA_ENGINE_UNAVAILABLE",
        "capability": {"ready": False},
    }
    unavailable = _FakeMediaService(create_error=HTTPException(503, detail=capability))
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps({"prompt": "clip"}).encode(),
        service=unavailable,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 503
    assert outcome.code == "media_task_unavailable"
    assert outcome.payload["code"] == "media_task_unavailable"
    assert outcome.payload["error"] == capability["message"]
    assert outcome.payload["detail"] == capability

    errors = [
        {
            "loc": ["duration"],
            "msg": "Input should be greater than or equal to 3",
            "type": "greater_than_equal",
        }
    ]
    invalid = _FakeMediaService(create_error=HTTPException(422, detail=errors))
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps({"prompt": "clip", "seconds": 1}).encode(),
        service=invalid,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 422
    assert outcome.code == "media_task_invalid_request"
    assert outcome.payload["code"] == "media_task_invalid_request"
    assert outcome.payload["detail"] == errors
    assert "duration" in outcome.payload["error"]

    string_detail = _FakeMediaService(
        create_error=HTTPException(422, detail="GPU profile is not allowed")
    )
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps({"prompt": "clip"}).encode(),
        service=string_detail,
        models=[_model()],
    )
    assert outcome is not None
    assert outcome.status_code == 422
    assert outcome.payload["error"] == "Invalid media task request: GPU profile is not allowed"


async def test_run_media_task_does_not_touch_service_when_unconfigured_or_stale():
    service = _FakeMediaService(final_job=_job_row())
    plain = await run_openai_media_task(
        kind="image",
        model_id="demo-model",
        body=json.dumps({"prompt": "cup"}).encode(),
        service=service,
        models=[_model("")],
    )
    assert plain is None
    assert service.created == [] and service.wait_calls == []

    stale = await run_openai_media_task(
        kind="image",
        model_id="demo-model",
        body=json.dumps({"prompt": "cup"}).encode(),
        service=service,
        models=[_model("ghost")],
    )
    assert stale is not None
    assert stale.status_code == 503
    assert stale.code == "media_task_misconfigured"
    assert service.created == []

    bad_request = await run_openai_media_task(
        kind="image",
        model_id="demo-model",
        body=b"not json",
        service=service,
        models=[_model()],
    )
    assert bad_request is not None
    assert bad_request.status_code == 400
    assert bad_request.code == "media_task_invalid_request"
    assert service.created == []

    n_unsupported = await run_openai_media_task(
        kind="image",
        model_id="demo-model",
        body=json.dumps({"prompt": "cup", "n": 2}).encode(),
        service=service,
        models=[_model()],
    )
    assert n_unsupported is not None
    assert n_unsupported.status_code == 400
    assert n_unsupported.code == "media_task_n_unsupported"
    assert service.created == []


# --------------------------------------------------------------------------- #
# 6. Real MediaService wait_for_job and end-to-end job completion
# --------------------------------------------------------------------------- #


async def test_wait_for_job_polls_store_and_reports_timeout(tmp_path):
    service, store = _real_service(tmp_path / "media")
    job = await run_blocking(
        store.create_job,
        "minimax_h3_ref2va_turbo8",
        "video",
        "1catrt",
        "v100_tp4",
        {"prompt": "clip", "ref_asset_ids": []},
    )
    started = time.monotonic()
    active = await service.wait_for_job(job["id"], timeout=0.15)
    assert time.monotonic() - started >= 0.12
    assert active is not None
    assert active["status"] == "queued"
    assert active["artifact_url"] is None
    assert active["gpu_profile_label"] == "4× V100 TP4"

    assert await service.wait_for_job("f" * 32, timeout=0.05) is None

    captured: dict[str, Any] = {}
    completion = asyncio.create_task(
        _complete_first_queued(store, "output.mp4", b"video-bytes", {"width": 64}, captured)
    )
    completed = await service.wait_for_job(job["id"], timeout=5.0)
    await completion
    assert captured["job_id"] == job["id"]
    assert completed is not None
    assert completed["status"] == "completed"
    assert completed["artifact_url"] == f"/api/media/artifacts/{job['id']}"
    assert completed["gpu_profile_label"] == "4× V100 TP4"
    assert completed["media_meta"] == {"width": 64}


async def test_run_media_task_with_real_service_completes_url_and_b64(tmp_path):
    service, store = _real_service(tmp_path / "media")
    models = [_model()]
    video_artifact = b"fake-mp4-artifact-bytes"
    captured: dict[str, Any] = {}
    completion = asyncio.create_task(
        _complete_first_queued(
            store, "output.mp4", video_artifact, {"width": 64, "has_audio": True}, captured
        )
    )
    outcome = await run_openai_media_task(
        kind="video",
        model_id="demo-model",
        body=json.dumps(
            {"prompt": "A teapot", "seconds": 8, "size": "1280x720", "steps": 6}
        ).encode(),
        service=service,
        models=models,
    )
    await completion
    assert outcome is not None
    assert outcome.status_code == 200, outcome.payload
    job_id = captured["job_id"]
    assert outcome.payload["data"] == [{"url": f"/api/media/artifacts/{job_id}"}]
    assert outcome.payload["job_id"] == job_id
    assert outcome.payload["model"] == "demo-model"
    assert outcome.payload["media_meta"] == {"width": 64, "has_audio": True}
    stored = await run_blocking(store.get_job, job_id)
    assert stored is not None
    assert stored["params"] == {
        "prompt": "A teapot",
        "ref_asset_ids": [],
        "aspect_ratio": "16:9",
        "megapixels": 0.5,
        "duration": 8,
        "steps": 6,
        "sol_vae": True,
    }
    assert stored["preset_id"] == "minimax_h3_ref2va_turbo8"
    assert stored["gpu_profile"] == "v100_tp4"

    # Image + b64_json reads the completed artifact through artifact_response.
    image_artifact = b"\x89PNG\r\n\x1a\nimage-bytes"
    captured_image: dict[str, Any] = {}
    image_completion = asyncio.create_task(
        _complete_first_queued(
            store, "output.png", image_artifact, {"width": 64, "height": 64}, captured_image
        )
    )
    outcome = await run_openai_media_task(
        kind="image",
        model_id="demo-model",
        body=json.dumps(
            {"prompt": "A teapot", "size": "1344x768", "seed": 7, "response_format": "b64_json"}
        ).encode(),
        service=service,
        models=models,
    )
    await image_completion
    assert outcome is not None
    assert outcome.status_code == 200, outcome.payload
    assert outcome.payload["job_id"] == captured_image["job_id"]
    assert outcome.payload["data"] == [
        {"b64_json": base64.b64encode(image_artifact).decode("ascii")}
    ]
    assert outcome.payload["media_meta"] == {"width": 64, "height": 64}
    image_stored = await run_blocking(store.get_job, captured_image["job_id"])
    assert image_stored is not None
    assert image_stored["preset_id"] == "minimax_h3_image"
    assert image_stored["params"]["size"] == "1344x768"
    assert image_stored["params"]["seed"] == 7


# --------------------------------------------------------------------------- #
# 7. Native dataplane: plain-forward and interception
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "path, payload",
    [
        (
            "/v1/images/generations",
            {"model": "demo-model", "prompt": "A cat", "size": "1024x1024", "n": 1},
        ),
        (
            "/v1/videos/generations",
            {"model": "demo-model", "prompt": "A clip", "seconds": 5, "size": "1280x720"},
        ),
        (
            "/v1/videos",
            {"model": "demo-model", "prompt": "A clip", "seconds": 5, "size": "1280x720"},
        ),
    ],
)
async def test_dataplane_plain_forwards_media_endpoints_without_handler(monkeypatch, path, payload):
    models = [_model("")]
    monkeypatch.setattr(openai_tasks, "get_store", lambda: _Store(models))

    def no_service():
        raise AssertionError("media task service must not run when no handler is configured")

    monkeypatch.setattr(openai_tasks, "get_media_service", no_service)

    registry = _ForwardingRegistry()
    seen: dict[str, Any] = {}

    def upstream(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["query"] = request.url.query
        seen["body"] = json.loads(request.content)
        seen["model_header"] = request.headers.get("x-studio-model")
        content = json.dumps({"created": 1, "data": [{"url": "http://engine.test/out"}]}).encode()
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=httpx.ByteStream(content),
        )

    plane = StudioDataPlane(
        registry,
        lambda name: ResolvedModel(name, engine_id="sglang") if name == "demo-model" else None,
    )
    await plane.client.aclose()
    plane.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            response = await client.post(path, json=payload, headers={"Origin": "https://app.test"})
    finally:
        await plane.close()

    assert response.status_code == 200
    assert response.json() == {"created": 1, "data": [{"url": "http://engine.test/out"}]}
    assert response.headers["access-control-allow-origin"] == "*"
    assert registry.acquired == ["demo-model"]
    assert len(registry.released) == 1
    assert seen["method"] == "POST"
    assert seen["path"] == path
    assert seen["body"] == payload
    assert seen["model_header"] == "demo-model"


async def test_dataplane_handler_runs_before_engine_and_accounting(monkeypatch):
    final = _job_row(media_meta={"width": 64})
    service = _FakeMediaService(final_job=final)
    monkeypatch.setattr(openai_tasks, "get_store", lambda: _Store([_model()]))
    monkeypatch.setattr(openai_tasks, "get_media_service", lambda: service)

    registry = _ExplodingRegistry()
    accounting = _RecordingAccounting()
    identity = {
        "id": "key-1",
        "name": "Test key",
        "models": ["demo-model"],
        "scopes": ["inference"],
        "max_concurrent_requests": 2,
        "input_tokens_per_minute": 1000,
    }
    plane = StudioDataPlane(
        registry,
        lambda name: ResolvedModel(name, engine_id="llama_cpp") if name == "demo-model" else None,
        accounting=accounting,
        identity_resolver=lambda headers: identity if headers.get("authorization") else None,
    )
    traces = _capture_trace(monkeypatch, plane)

    def no_budget(*args, **kwargs):
        raise AssertionError("accounting budget rewrite must not run for a handled media task")

    monkeypatch.setattr(plane, "_budget_body", no_budget)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            response = await client.post(
                "/v1/images/generations",
                headers={
                    "Authorization": "Bearer sk-test",
                    "Origin": "https://app.test",
                },
                json={
                    "model": "demo-model",
                    "prompt": "A cat",
                    "size": "1344x768",
                    "seed": 9,
                },
            )
    finally:
        await plane.close()

    assert response.status_code == 200, response.text
    assert response.json()["data"] == [{"url": DEFAULT_ARTIFACT_URL}]
    assert response.json()["job_id"] == JOB_ID
    assert response.headers["access-control-allow-origin"] == "*"
    assert response.headers["x-request-id"] == traces[0]["id"]
    assert len(service.created) == 1
    created = service.created[0]
    assert created.preset_id == "minimax_h3_image"
    assert created.gpu_profile == "v100_tp4"
    assert created.params == {"size": "1344x768", "seed": 9}
    assert service.wait_calls[0][0] == JOB_ID
    assert registry.acquire_calls == 0
    assert accounting.reserve_calls == []
    assert accounting.begun and accounting.finished
    trace = traces[0]
    assert trace["status"] == 200
    assert trace["state"] == "completed"
    assert trace["model"] == "demo-model"
    assert trace["requested_model"] == "demo-model"
    assert trace.get("error") is None
    assert not trace.get("dispatched")


async def test_dataplane_media_interception_requires_auth_and_model_scope(monkeypatch):
    service = _FakeMediaService(final_job=_job_row())
    monkeypatch.setattr(openai_tasks, "get_store", lambda: _Store([_model()]))
    monkeypatch.setattr(openai_tasks, "get_media_service", lambda: service)
    registry = _ExplodingRegistry()
    identity = {
        "id": "key-1",
        "name": "Scoped key",
        "models": ["other-model"],
        "scopes": ["inference"],
    }
    plane = StudioDataPlane(
        registry,
        lambda name: ResolvedModel(name, engine_id="llama_cpp") if name == "demo-model" else None,
        identity_resolver=lambda headers: identity if headers.get("authorization") else None,
    )
    body = {"model": "demo-model", "prompt": "A cat"}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            unauthenticated = await client.post("/v1/images/generations", json=body)
            out_of_scope = await client.post(
                "/v1/images/generations",
                json=body,
                headers={"Authorization": "Bearer sk-test"},
            )
            rejected_jobs = len(service.created)
            identity["models"] = ["demo-model"]
            permitted = await client.post(
                "/v1/images/generations",
                json=body,
                headers={"Authorization": "Bearer sk-test"},
            )
    finally:
        await plane.close()

    assert unauthenticated.status_code == 401
    assert out_of_scope.status_code == 403
    assert "not permitted" in out_of_scope.json()["error"]
    assert rejected_jobs == 0
    assert permitted.status_code == 200
    assert len(service.created) == 1
    assert registry.acquire_calls == 0


async def test_dataplane_returns_typed_503_for_stale_media_handler(monkeypatch):
    models = [_model(presets={"video": "ghost"})]
    service = _FakeMediaService(final_job=_job_row())
    monkeypatch.setattr(openai_tasks, "get_store", lambda: _Store(models))
    monkeypatch.setattr(openai_tasks, "get_media_service", lambda: service)
    registry = _ExplodingRegistry()
    plane = StudioDataPlane(
        registry,
        lambda name: ResolvedModel(name, engine_id="llama_cpp") if name == "demo-model" else None,
    )
    traces = _capture_trace(monkeypatch, plane)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            response = await client.post(
                "/v1/videos/generations",
                headers={"Origin": "https://app.test"},
                json={"model": "demo-model", "prompt": "A clip"},
            )
    finally:
        await plane.close()

    assert response.status_code == 503
    payload = response.json()
    assert payload["code"] == "media_task_misconfigured"
    assert payload["detail"]["model_id"] == "demo-model"
    assert payload["detail"]["kind"] == "video"
    assert "preset" in payload["detail"]["reason"]
    assert response.headers["access-control-allow-origin"] == "*"
    assert service.created == []
    assert registry.acquire_calls == 0
    trace = traces[0]
    assert trace["status"] == 503
    assert trace["state"] == "rejected"
    assert trace["error"] == "media_task_misconfigured"


async def test_dataplane_maps_invalid_media_request_to_400(monkeypatch):
    service = _FakeMediaService(final_job=_job_row())
    monkeypatch.setattr(openai_tasks, "get_store", lambda: _Store([_model()]))
    monkeypatch.setattr(openai_tasks, "get_media_service", lambda: service)
    registry = _ExplodingRegistry()
    plane = StudioDataPlane(
        registry,
        lambda name: ResolvedModel(name, engine_id="llama_cpp") if name == "demo-model" else None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            response = await client.post(
                "/v1/images/generations",
                json={"model": "demo-model", "prompt": "A cat", "n": 3},
            )
    finally:
        await plane.close()

    assert response.status_code == 400
    assert response.json()["code"] == "media_task_n_unsupported"
    assert response.json()["detail"] == {"n": 3}
    assert service.created == []
    assert registry.acquire_calls == 0


# --------------------------------------------------------------------------- #
# 8. Management-origin pass-through
# --------------------------------------------------------------------------- #


class _FakeUpstreamResponse:
    def __init__(
        self,
        status_code: int,
        *,
        content: bytes = b"",
        json_body: Any = None,
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
    ) -> None:
        if json_body is not None:
            content = json.dumps(json_body).encode()
            headers = {**(headers or {}), "content-type": "application/json"}
        self.status_code = status_code
        self.headers = httpx.Headers(headers or {})
        self.content = content
        self.chunks = list(chunks) if chunks is not None else [content]
        self.closed = False

    async def aiter_raw(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _install_fake_proxy_client(monkeypatch, handler, seen: dict[str, Any]):
    from backend.media import openai_proxy as proxy

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen["timeout"] = kwargs.get("timeout")

        def build_request(self, method: str, url: str, **kwargs: Any) -> SimpleNamespace:
            return SimpleNamespace(
                method=method, url=url, kwargs=kwargs, headers=kwargs.get("headers")
            )

        async def send(self, request: SimpleNamespace, stream: bool = False):
            seen["stream"] = stream
            return await handler(request, request.kwargs)

        async def aclose(self) -> None:
            seen["client_closed"] = True

    monkeypatch.setattr(proxy.httpx, "AsyncClient", FakeClient)


@pytest.mark.parametrize("path", ["/v1/images/generations", "/v1/videos/generations"])
def test_management_origin_forwards_media_endpoint_to_native_proxy(monkeypatch, path):
    from backend.inference_auth import internal_service_key
    from backend.media import openai_proxy as proxy

    monkeypatch.setattr(proxy, "_get_proxy_port", lambda: 2000)
    seen: dict[str, Any] = {}
    payload = b'{"model": "demo-model", "prompt": "A cat"}'
    upstream_response = _FakeUpstreamResponse(
        200,
        json_body={
            "created": 5,
            "data": [{"url": "/api/media/artifacts/x"}],
            "model": "demo-model",
            "job_id": "x",
            "media_meta": {},
        },
        headers={"x-request-id": "upstream-id"},
    )

    async def handler(request, kwargs):
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["headers"] = dict(kwargs["headers"])
        seen["content"] = kwargs["content"]
        return upstream_response

    _install_fake_proxy_client(monkeypatch, handler, seen)
    client = TestClient(app)
    response = client.post(
        path + "?trace=1&model=demo-model",
        content=payload,
        headers={
            "Authorization": "Bearer sk-client",
            "Content-Type": "application/json",
            "X-Studio-Service-Key": "attacker-supplied",
            "X-Custom": "yes",
            "Origin": "https://app.test",
        },
    )

    assert response.status_code == 200
    assert response.json()["data"] == [{"url": "/api/media/artifacts/x"}]
    assert response.headers["x-request-id"] == "upstream-id"
    assert seen["method"] == "POST"
    assert seen["url"] == f"http://127.0.0.1:2000{path}?trace=1&model=demo-model"
    assert seen["content"] == payload
    assert seen["stream"] is True
    headers = {key.lower(): value for key, value in seen["headers"].items()}
    assert headers["authorization"] == "Bearer sk-client"
    assert headers["x-custom"] == "yes"
    assert headers["x-studio-service-key"] == internal_service_key()
    assert headers["x-studio-service-key"] != "attacker-supplied"
    assert list(key.lower() for key in seen["headers"]).count("x-studio-service-key") == 1
    assert "host" not in headers
    assert "content-length" not in headers
    assert upstream_response.closed is True
    assert seen["client_closed"] is True


def test_management_origin_streams_chunks_and_preserves_native_error(monkeypatch):
    from backend.media import openai_proxy as proxy

    monkeypatch.setattr(proxy, "_get_proxy_port", lambda: 2000)
    seen: dict[str, Any] = {}
    chunks = [b'{"created":', b' 7, "data": [{"url": "/x"}]}']
    upstream = _FakeUpstreamResponse(
        200, chunks=chunks, headers={"content-type": "application/json"}
    )

    async def handler(request, kwargs):
        return upstream

    _install_fake_proxy_client(monkeypatch, handler, seen)
    client = TestClient(app)
    ok = client.post(
        "/v1/images/generations",
        json={"model": "demo-model", "prompt": "A cat"},
    )
    assert ok.status_code == 200
    assert ok.content == b"".join(chunks)

    error_payload = {
        "error": "Media task handler is misconfigured",
        "code": "media_task_misconfigured",
    }
    error_upstream = _FakeUpstreamResponse(503, json_body=error_payload)
    seen.clear()

    async def error_handler(request, kwargs):
        return error_upstream

    _install_fake_proxy_client(monkeypatch, error_handler, seen)
    failed = client.post(
        "/v1/videos/generations",
        json={"model": "demo-model", "prompt": "A clip"},
    )
    assert failed.status_code == 503
    assert failed.json() == error_payload


def test_management_origin_returns_502_when_native_proxy_unreachable(monkeypatch):
    from backend.media import openai_proxy as proxy

    monkeypatch.setattr(proxy, "_get_proxy_port", lambda: 2000)
    seen: dict[str, Any] = {}

    async def handler(request, kwargs):
        raise httpx.ConnectError("connection refused")

    _install_fake_proxy_client(monkeypatch, handler, seen)
    client = TestClient(app)
    response = client.post(
        "/v1/images/generations",
        json={"model": "demo-model", "prompt": "A cat"},
    )
    assert response.status_code == 502
    assert "unavailable" in response.json()["detail"].lower()
    assert seen["client_closed"] is True


def test_management_origin_routes_are_in_openapi():
    schema = app.openapi()
    paths = schema["paths"]
    for path in ("/v1/images/generations", "/v1/videos/generations"):
        assert "post" in paths[path], path
    operation_ids = [
        paths[path]["post"].get("operationId")
        for path in ("/v1/images/generations", "/v1/videos/generations")
    ]
    assert all(operation_ids)
    assert len(set(operation_ids)) == 2


@pytest.mark.parametrize(
    "method,path,upstream_path,status",
    [
        ("POST", "/v1/videos", "/v1/videos", 200),
        ("GET", "/v1/videos?limit=2", "/v1/videos", 200),
        ("GET", f"/v1/videos/{JOB_ID}", f"/v1/videos/{JOB_ID}", 200),
        ("GET", f"/v1/videos/{JOB_ID}/content", f"/v1/videos/{JOB_ID}/content", 200),
        ("POST", f"/v1/videos/{JOB_ID}/cancel", f"/v1/videos/{JOB_ID}/cancel", 200),
        ("DELETE", f"/v1/videos/{JOB_ID}", f"/v1/videos/{JOB_ID}", 200),
    ],
)
def test_management_origin_forwards_video_job_routes(
    monkeypatch, method, path, upstream_path, status
):
    from backend.inference_auth import internal_service_key
    from backend.media import openai_proxy as proxy

    monkeypatch.setattr(proxy, "_get_proxy_port", lambda: 2000)
    seen: dict[str, Any] = {}
    upstream = _FakeUpstreamResponse(
        status,
        json_body={"id": JOB_ID, "object": "video", "status": "queued"},
        headers={"content-type": "application/json"},
    )

    async def handler(request, kwargs):
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["headers"] = dict(kwargs["headers"])
        seen["content"] = kwargs["content"]
        return upstream

    _install_fake_proxy_client(monkeypatch, handler, seen)
    client = TestClient(app)
    response = client.request(
        method,
        path,
        content=b'{"model": "demo-model", "prompt": "A clip"}' if method == "POST" else None,
        headers={
            "Authorization": "Bearer sk-client",
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == status
    assert seen["method"] == method
    assert seen["url"] == f"http://127.0.0.1:2000{upstream_path}" + (
        "?limit=2" if "?limit=2" in path else ""
    )
    headers = {key.lower(): value for key, value in seen["headers"].items()}
    assert headers["authorization"] == "Bearer sk-client"
    assert headers["x-studio-service-key"] == internal_service_key()
    assert upstream.closed is True
    assert seen["client_closed"] is True


def test_management_origin_video_content_streams_bytes_and_headers(monkeypatch):
    from backend.media import openai_proxy as proxy

    monkeypatch.setattr(proxy, "_get_proxy_port", lambda: 2000)
    seen: dict[str, Any] = {}
    upstream = _FakeUpstreamResponse(
        206,
        chunks=[b"\x00\x00", b"video"],
        headers={
            "content-type": "video/mp4",
            "content-range": "bytes 0-6/100",
            "accept-ranges": "bytes",
        },
    )

    async def handler(request, kwargs):
        seen["method"] = request.method
        return upstream

    _install_fake_proxy_client(monkeypatch, handler, seen)
    client = TestClient(app)
    response = client.get(
        f"/v1/videos/{JOB_ID}/content",
        headers={"Range": "bytes=0-6"},
    )
    assert response.status_code == 206
    assert response.content == b"\x00\x00video"
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["content-range"] == "bytes 0-6/100"
    assert seen["method"] == "GET"
    assert upstream.closed is True


def test_management_origin_video_routes_are_in_openapi():
    schema = app.openapi()
    paths = schema["paths"]
    expected = {
        "/v1/videos": {"post", "get"},
        "/v1/videos/{video_id}": {"get", "delete"},
        "/v1/videos/{video_id}/content": {"get", "head"},
        "/v1/videos/{video_id}/cancel": {"post"},
    }
    operation_ids: list[str] = []
    for path, methods in expected.items():
        assert path in paths, path
        for method in methods:
            assert method in paths[path], (path, method)
            operation_ids.append(paths[path][method]["operationId"])
    assert all(operation_ids)
    assert len(set(operation_ids)) == len(operation_ids)


def test_structured_engine_config_ignores_model_level_media_task_keys():
    """Media task routing keys are model-level; they must never become engine flags."""

    from backend.proxy.commands import _emit_structured_tokens

    media_fields = {
        "media_task_handler": "demo-handler",
        "media_task_presets": {"image": "demo-preset"},
        "media_task_gpu_profiles": {"video": "demo-profile"},
    }
    assert _emit_structured_tokens(media_fields, engine="demo-engine", param_index={}) == []

    # A genuinely unknown engine key is still rejected with the original error.
    with pytest.raises(ValueError, match="Unknown structured config keys"):
        _emit_structured_tokens(
            {**media_fields, "not_an_engine_option": True},
            engine="demo-engine",
            param_index={},
        )


# --------------------------------------------------------------------------- #
# 8. OpenAI-style asynchronous video jobs (/v1/videos)
# --------------------------------------------------------------------------- #


def _video_plane(
    monkeypatch: pytest.MonkeyPatch,
    service: Any,
    *,
    identity: dict[str, Any] | None = None,
    task_generation: bool = True,
    registry: Any = None,
) -> tuple[StudioDataPlane, dict[str, Any]]:
    current = {
        "identity": identity or {"id": "key-video", "name": "Video key", "scopes": ["inference"]}
    }
    monkeypatch.setattr(openai_tasks, "get_store", lambda: _Store([_model()]))
    monkeypatch.setattr(openai_tasks, "get_media_service", lambda: service)
    plane = StudioDataPlane(
        registry or _ExplodingRegistry(),
        lambda name: (
            ResolvedModel(name, engine_id="1catrt", task_generation=task_generation)
            if name == "demo-model"
            else None
        ),
        identity_resolver=lambda headers: (
            current["identity"] if headers.get("authorization") else None
        ),
    )
    return plane, current


def _complete_video_job(
    store: MediaJobStore,
    job_id: str,
    payload: bytes = b"\x00\x00\x00\x18ftypmp42video-bytes",
    *,
    media_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    job_dir = store.job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "output.mp4").write_bytes(payload)
    store.update_artifact(job_id, "output.mp4", media_meta or {"width": 960, "height": 544})
    store.set_status(job_id, "completed")
    job = store.get_job(job_id)
    assert job is not None
    return job


async def test_dataplane_openai_video_job_lifecycle(monkeypatch, tmp_path):
    service, store = _real_service(tmp_path)
    plane, _current = _video_plane(monkeypatch, service)
    traces = _capture_trace(monkeypatch, plane)
    headers = {"Authorization": "Bearer sk-video", "Origin": "https://app.test"}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            missing = await client.post("/v1/videos", headers=headers, json={"model": "demo-model"})
            assert missing.status_code == 400
            assert missing.json()["error"]["code"] == "media_task_invalid_request"
            assert store.list_jobs()[1] == 0

            unsupported_ref = await client.post(
                "/v1/videos",
                headers=headers,
                json={
                    "model": "demo-model",
                    "prompt": "A cat",
                    "input_reference": {"image_url": "https://example.test/cat.png"},
                },
            )
            assert unsupported_ref.status_code == 400
            assert unsupported_ref.json()["error"]["code"] == "unsupported_input_reference"
            assert store.list_jobs()[1] == 0

            created = await client.post(
                "/v1/videos",
                headers=headers,
                json={
                    "model": "demo-model",
                    "prompt": "A teal kite rises over a misty lake",
                    "seconds": 5,
                    "size": "1280x720",
                },
            )
            assert created.status_code == 200, created.text
            video = created.json()
            job_id = video["id"]
            assert video["object"] == "video"
            assert video["status"] == "queued"
            assert video["progress"] == 0
            assert video["model"] == "demo-model"
            assert video["seconds"] == "5"
            assert video["prompt"] == "A teal kite rises over a misty lake"
            assert video["job_id"] == job_id
            assert video["completed_at"] is None
            stored = store.get_job(job_id)
            assert stored is not None
            assert stored["params"]["duration"] == 5
            assert stored["params"]["aspect_ratio"] == "16:9"
            assert stored["params"]["megapixels"] == 0.5
            assert stored["preset_id"] == "minimax_h3_ref2va_turbo8"
            assert stored["gpu_profile"] == "v100_tp4"

            queued = await client.get(f"/v1/videos/{job_id}", headers=headers)
            assert queued.status_code == 200
            assert queued.json()["status"] == "queued"
            not_ready = await client.get(f"/v1/videos/{job_id}/content", headers=headers)
            assert not_ready.status_code == 409
            assert not_ready.json()["error"]["code"] == "video_not_ready"

            _complete_video_job(store, job_id, media_meta={"width": 960, "height": 544})
            done = await client.get(f"/v1/videos/{job_id}", headers=headers)
            assert done.status_code == 200
            body = done.json()
            assert body["status"] == "completed"
            assert body["progress"] == 100
            assert body["seconds"] == "5"
            assert body["size"] == "960x544"
            assert isinstance(body["completed_at"], int)
            assert body["error"] is None

            content = await client.get(f"/v1/videos/{job_id}/content", headers=headers)
            assert content.status_code == 200
            assert content.headers["content-type"].startswith("video/mp4")
            assert content.content == b"\x00\x00\x00\x18ftypmp42video-bytes"
            head = await client.head(f"/v1/videos/{job_id}/content", headers=headers)
            assert head.status_code == 200
            assert head.content == b""

            listed = await client.get("/v1/videos", headers=headers)
            assert listed.status_code == 200
            listing = listed.json()
            assert listing["object"] == "list"
            assert [item["id"] for item in listing["data"]] == [job_id]
            assert listing["first_id"] == job_id
            assert listing["last_id"] == job_id
            assert listing["has_more"] is False

            deleted = await client.delete(f"/v1/videos/{job_id}", headers=headers)
            assert deleted.status_code == 200
            assert deleted.json() == {
                "id": job_id,
                "object": "video.deleted",
                "deleted": True,
            }
            gone = await client.get(f"/v1/videos/{job_id}", headers=headers)
            assert gone.status_code == 404
            assert gone.json()["error"]["code"] == "video_not_found"
    finally:
        await plane.close()

    assert len(traces) >= 8
    assert all(trace.get("dispatched") is None for trace in traces)
    assert all("model" not in trace or trace["model"] == "demo-model" for trace in traces)


async def test_dataplane_video_jobs_scope_list_cancel_and_delete(monkeypatch, tmp_path):
    service, store = _real_service(tmp_path)
    plane, current = _video_plane(monkeypatch, service)
    headers = {"Authorization": "Bearer sk-video"}
    created: list[str] = []
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            for index in range(3):
                response = await client.post(
                    "/v1/videos",
                    headers=headers,
                    json={"model": "demo-model", "prompt": f"Clip {index}"},
                )
                assert response.status_code == 200, response.text
                created.append(response.json()["id"])

            page = await client.get("/v1/videos?limit=2&order=asc", headers=headers)
            assert page.status_code == 200
            first_page = page.json()
            assert [item["id"] for item in first_page["data"]] == created[:2]
            assert first_page["has_more"] is True
            next_page = await client.get(
                "/v1/videos?limit=2&order=asc&after=" + first_page["last_id"],
                headers=headers,
            )
            assert [item["id"] for item in next_page.json()["data"]] == created[2:]
            assert next_page.json()["has_more"] is False

            # A scoped key cannot see or start another model's videos.
            current["identity"] = {
                "id": "key-other",
                "name": "Other key",
                "models": ["other-model"],
                "scopes": ["inference"],
            }
            denied_post = await client.post(
                "/v1/videos",
                headers=headers,
                json={"model": "demo-model", "prompt": "Not mine"},
            )
            assert denied_post.status_code == 403
            denied_get = await client.get(f"/v1/videos/{created[0]}", headers=headers)
            assert denied_get.status_code == 404
            denied_content = await client.get(f"/v1/videos/{created[0]}/content", headers=headers)
            assert denied_content.status_code == 404
            hidden_list = await client.get("/v1/videos", headers=headers)
            assert hidden_list.status_code == 200
            assert hidden_list.json()["data"] == []

            current["identity"] = {
                "id": "key-video",
                "name": "Video key",
                "models": ["demo-model"],
                "scopes": ["inference"],
            }
            # Cancelled jobs become failed Video objects; active DELETEs are refused.
            active_delete = await client.delete(f"/v1/videos/{created[1]}", headers=headers)
            assert active_delete.status_code == 409
            assert active_delete.json()["error"]["code"] == "video_not_terminal"
            cancelled = await client.post(f"/v1/videos/{created[1]}/cancel", headers=headers)
            assert cancelled.status_code == 200, cancelled.text
            assert cancelled.json()["status"] == "failed"
            assert cancelled.json()["error"]["code"] == "cancelled"
            deleted_cancelled = await client.delete(f"/v1/videos/{created[1]}", headers=headers)
            assert deleted_cancelled.status_code == 200
            assert deleted_cancelled.json()["deleted"] is True

            _complete_video_job(store, created[0])
            deleted_done = await client.delete(f"/v1/videos/{created[0]}", headers=headers)
            assert deleted_done.status_code == 200
            assert deleted_done.json()["object"] == "video.deleted"
    finally:
        await plane.close()


async def test_task_generation_model_cannot_start_on_serving_route(monkeypatch):
    plane, current = _video_plane(monkeypatch, _FakeMediaService(final_job=_job_row()))
    registry = _ExplodingRegistry()
    plane.registry = registry
    traces = _capture_trace(monkeypatch, plane)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=plane), base_url="http://proxy"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-video"},
                json={
                    "model": "demo-model",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
    finally:
        await plane.close()
    assert response.status_code == 400
    assert response.json()["code"] == "task_generation_model_requires_media_endpoint"
    assert "OpenAI media endpoints" in response.json()["error"]
    assert registry.acquire_calls == 0
    assert traces[0]["error"] == "task_generation_model_requires_media_endpoint"


async def test_video_job_object_maps_active_progress_and_cancel_error():
    job = _job_row(status="running")
    job.update(
        {
            "created_at": "2026-12-28T20:00:00.000000Z",
            "started_at": "2026-12-28T20:00:01.000000Z",
            "finished_at": None,
            "params": {"prompt": "A clip", "duration": 8, "ref_asset_ids": []},
            "progress": {"stage": "muxing", "elapsed_s": 12.0},
        }
    )
    active = openai_videos.video_job_object(job, model_id="demo-model")
    assert active["status"] == "in_progress"
    assert active["progress"] == 95
    assert active["seconds"] == "8"
    assert active["completed_at"] is None
    assert active["error"] is None

    cancelled = dict(job, status="cancelled", error="Cancelled by user")
    result = openai_videos.video_job_object(cancelled, model_id="demo-model")
    assert result["status"] == "failed"
    assert result["error"]["code"] == "cancelled"
    assert result["error"]["message"] == "Cancelled by user"


def test_compiled_proxy_model_marks_task_generation_records(monkeypatch):
    from backend.proxy import launch_spec
    from backend.proxy.launch_spec import EnvSpec, LaunchSpec, compile_model_runtime

    monkeypatch.setattr(
        launch_spec,
        "_compile_launch",
        lambda model, config, stable_id, engine: LaunchSpec(
            model_id=stable_id,
            engine_id=engine,
            engine_install_id="",
            executable="/bin/true",
            argv=[],
            cwd=None,
            env=EnvSpec(),
        ),
    )
    base = {
        "id": "taskgen-demo",
        "proxy_name": "taskgen-demo",
        "config": {"engine": "llama_cpp", "engines": {}},
    }
    task_model = compile_model_runtime({**base, "task_generation": {"managed": True}})
    assert task_model.task_generation is True
    assert task_model.proxy.task_generation is True
    normal = compile_model_runtime(base)
    assert normal.task_generation is False
    assert normal.proxy.task_generation is False
