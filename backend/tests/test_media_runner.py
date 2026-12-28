"""End-to-end software tests for the generic media job runner.

A fake CLI (the current Python interpreter executing a tiny inline script)
replaces the installed engine binary. The real store, asset store, event hub,
worker, process supervision and artifact verification run.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from backend.engines.scan.clap_help import parse_clap_help_to_sections
from backend.media.assets import MediaAssetStore
from backend.media.capabilities import CapabilityReport
from backend.media.events import MediaEventHub
from backend.media.manifest import JobManifestRegistry, MediaEngineManifest
from backend.media.runner import MediaJobRunner
from backend.media.service import MediaService
from backend.media.store import MediaJobStore

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "param_scans"
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

VIDEO_SCRIPT = r"""
import json, os, subprocess, sys
args = sys.argv[1:]
def value(flag):
    return args[args.index(flag) + 1]
out = value('--out')
print(json.dumps({'load_ms': 3}), flush=True)
print('denoise 1/2', flush=True)
print('denoise 2/2', flush=True)
os.makedirs(os.path.dirname(out), exist_ok=True)
subprocess.run([
    shutil_ffmpeg, '-y', '-loglevel', 'error',
    '-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=24',
    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=32000',
    '-t', '0.25', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
    '-shortest', out,
], check=True)
print(json.dumps({'encode_ms': 1, 'denoise_ms': 2, 'video_decode_ms': 3, 'audio_decode_ms': 4, 'mux_ms': 5, 'total_ms': 9}), flush=True)
print('model args:', value('--model'), value('--steps'), value('--aspect-ratio'), flush=True)
"""

IMAGE_SCRIPT = r"""
import json, os, sys
args = sys.argv[1:]
def value(flag):
    return args[args.index(flag) + 1]
out = value('--out')
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'p0-0.png'), 'wb') as handle:
    handle.write(PNG)
print(json.dumps({'load_ms': 2, 'encode_ms': 1, 'denoise_ms': 5, 'with_png_ms': 4}), flush=True)
"""

SLEEP_SCRIPT = r"""
import sys, time
print('starting sleepy job', flush=True)
time.sleep(60)
"""


def _video_script() -> str:
    return "import shutil\nshutil_ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'\n" + VIDEO_SCRIPT


def _image_script() -> str:
    return IMAGE_SCRIPT.replace("PNG", repr(PNG_1X1))


class _Capabilities:
    def __init__(self, sections: dict[str, list]):
        self.report = CapabilityReport(
            engine_id="demo_engine",
            engine_label="Demo engine",
            ready=True,
            probed_at="2026-01-01T00:00:00Z",
            checks=[{"id": "binary", "label": "Binary", "status": "ok", "detail": "ok"}],
            binary_path=sys.executable,
            scans={kind: {"sections": rows, "argv": []} for kind, rows in sections.items()},
        )

    async def get(self, engine_id: str, *, force: bool = False):
        return self.report

    async def get_all(self, *, force: bool = False):
        return [self.report]


class _Leases:
    def __init__(self):
        self.acquired = []
        self.prepared = []
        self.released = []

    async def acquire(self, devices, *, owner=""):
        lease = {"devices": list(devices), "owner": owner, "id": "lease-1"}
        self.acquired.append(lease)
        return lease

    async def prepare(self, lease, *, safety_floor_mib=0, **_kwargs):
        self.prepared.append({"lease": lease, "floor": safety_floor_mib})
        return {"evicted": ["resident-model"]}

    async def release(self, lease):
        self.released.append(lease)
        return True

    def conflicts(self, devices):
        return {"evicts": ["resident-model"], "leased": False}


def _manifest_registry(video_script: str, image_script: str, *, timeout: int = 30):
    video_sections = parse_clap_help_to_sections(
        (FIXTURES / "onecat_video_help.txt").read_text(encoding="utf-8")
    )
    image_sections = parse_clap_help_to_sections(
        (FIXTURES / "onecat_image_help.txt").read_text(encoding="utf-8")
    )
    config = {
        "timeout_seconds": timeout,
        "executable": {"kind": "native_artifact", "name": "server_binary_path"},
        "readiness": {"probes": [{"id": "version", "argv": ["--version"]}]},
        "gpu_profiles": {
            "gpu0": {
                "label": "Test dual GPU",
                "devices": [2, 3],
                "flags": [],
                "safety_floor_mib": 64,
            },
            "gpu_tp2": {
                "label": "Test compact GPU",
                "devices": [1],
                "flags": ["--compact"],
                "safety_floor_mib": 32,
            },
        },
        "kinds": {
            "video": {
                "label": "Video",
                "description": "Test video kind",
                "subcommand": ["-c", video_script],
                "scan": {"argv": ["video", "--help"]},
                "prompt_binding": {"flag": "--prompt", "label": "Prompt", "max_length": 500},
                "bindings": {
                    "model": {"flag": "--model", "source": "model_path", "required": True},
                    "lora": {"flag": "--lora", "source": "lora_path", "optional": True},
                    "output": {"flag": "--out", "mode": "file", "artifact": "output.mp4"},
                    "references": {"flag": "--ref-image", "max": 9},
                },
                "parameters": {
                    "aspect_ratio": {
                        "label": "Aspect ratio",
                        "type": "enum",
                        "choices": ["16:9", "9:16", "1:1", "21:9"],
                        "default": "16:9",
                        "flag": "--aspect-ratio",
                    },
                    "megapixels": {
                        "label": "Megapixels",
                        "type": "number",
                        "min": 0.2,
                        "max": 1.5,
                        "step": 0.05,
                        "default": 0.5,
                        "flag": "--megapixels",
                    },
                    "duration": {
                        "label": "Duration",
                        "type": "integer",
                        "min": 3,
                        "max": 15,
                        "default": 5,
                        "flag": "--duration",
                    },
                    "steps": {
                        "label": "Steps",
                        "type": "integer",
                        "min": 1,
                        "max": 50,
                        "default": 2,
                        "flag": "--steps",
                    },
                    "sol_vae": {
                        "label": "Sol VAE",
                        "type": "boolean",
                        "default": True,
                        "flag": "--sol-vae",
                    },
                },
                "stages": {
                    "loading": "Loading model",
                    "encoding": "Encoding",
                    "denoise": "Denoising",
                    "sol_vae_decode": "Decoding",
                    "muxing": "Muxing",
                    "postprocessing": "Verifying output",
                },
                "progress": {
                    "rules": [
                        {"stage": "loading", "regex": '"load_ms"\\s*:'},
                        {"stage": "encoding", "regex": '"encode_ms"\\s*:'},
                        {
                            "stage": "denoise",
                            "regex": r"(?i)denoise\s+(?P<step>\d+)\s*/\s*(?P<total_steps>\d+)",
                        },
                        {"stage": "muxing", "regex": '"mux_ms"\\s*:'},
                    ]
                },
                "presets": {
                    "demo_video": {
                        "label": "Demo video",
                        "description": "Test preset",
                        "model_path": "/models/demo-video",
                        "lora_path": "/models/demo-lora",
                        "allowed_gpu_profiles": ["gpu0", "gpu_tp2"],
                        "defaults": {"steps": 2},
                    }
                },
            },
            "image": {
                "label": "Image",
                "description": "Test image kind",
                "subcommand": ["-c", image_script],
                "scan": {"argv": ["image", "--help"]},
                "prompt_binding": {"flag": "--prompt", "label": "Prompt", "max_length": 500},
                "bindings": {
                    "model": {"flag": "--model", "source": "model_path", "required": True},
                    "output": {
                        "flag": "--out",
                        "mode": "directory",
                        "artifact": "output.png",
                        "pattern": "*.png",
                    },
                },
                "parameters": {
                    "size": {
                        "label": "Size",
                        "type": "enum",
                        "choices": ["1024x1024", "1344x768"],
                        "default": "1024x1024",
                        "flag": "--size",
                    },
                    "seed": {
                        "label": "Seed",
                        "type": "integer",
                        "min": 0,
                        "max": 1000,
                        "default": 42,
                        "flag": "--seed",
                    },
                    "literal_prompt": {
                        "label": "Literal prompt",
                        "type": "boolean",
                        "default": False,
                        "flag": "--literal-prompt",
                    },
                },
                "stages": {
                    "loading": "Loading model",
                    "encoding": "Encoding",
                    "denoise": "Denoising",
                    "saving": "Saving PNG",
                    "postprocessing": "Verifying output",
                },
                "progress": {
                    "rules": [
                        {"stage": "loading", "regex": '"load_ms"\\s*:'},
                        {"stage": "encoding", "regex": '"encode_ms"\\s*:'},
                        {"stage": "denoise", "regex": '"denoise_ms"\\s*:'},
                        {"stage": "saving", "regex": '"with_png_ms"\\s*:'},
                    ]
                },
                "presets": {
                    "demo_image": {
                        "label": "Demo image",
                        "model_path": "/models/demo-image",
                        "allowed_gpu_profiles": ["gpu0", "gpu_tp2"],
                        "defaults": {"literal_prompt": True},
                    }
                },
            },
        },
    }
    engine = MediaEngineManifest(
        engine_id="demo_engine",
        engine_label="Demo engine",
        config=config,
    )
    return JobManifestRegistry(engines=(engine,)), {
        "video": video_sections,
        "image": image_sections,
    }


async def _build_service(
    tmp_path: Path, *, video_script: str, image_script: str, timeout: int = 30
):
    registry, section_map = _manifest_registry(video_script, image_script, timeout=timeout)
    store = MediaJobStore(tmp_path / "media")
    assets = MediaAssetStore(tmp_path / "media")
    events = MediaEventHub()
    leases = _Leases()
    capabilities = _Capabilities(section_map)
    runner = MediaJobRunner(
        store=store,
        manifests=registry,
        capabilities=capabilities,
        assets=assets,
        events=events,
        leases=leases,
        ffprobe_bin="ffprobe",
    )

    def _active_row(engine_id: str):
        return {"version": "test", "server_binary_path": sys.executable}

    runner._active_row = _active_row
    service = MediaService(
        root=str(tmp_path / "media"),
        store=store,
        assets=assets,
        events=events,
        manifests=registry,
        capabilities=capabilities,
        leases=leases,
        runner=runner,
    )
    return service, runner, leases, store


async def _wait_done(service: MediaService, job_id: str, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = await service.get_job(job_id)
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        await asyncio.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


@pytest.mark.asyncio
async def test_video_job_runs_to_completion_and_records_reproducible_evidence(
    tmp_path, monkeypatch
):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe are required for artifact verification")
    service, runner, leases, store = await _build_service(
        tmp_path, video_script=_video_script(), image_script=_image_script()
    )
    await service.startup()
    try:
        created = await service.create_job(
            {
                "preset_id": "demo_video",
                "gpu_profile": "gpu0",
                "prompt": "Slow pan over a red ceramic teapot",
                "params": {"steps": 3, "aspect_ratio": "9:16", "duration": 4},
            }
        )
        assert created["status"] == "queued"
        assert created["kind"] == "video"
        assert created["gpu_profile_label"] == "Test dual GPU"
        job = await _wait_done(service, created["id"])
        assert job["status"] == "completed", job
        assert job["pid"] and job["pgid"]
        assert job["artifact_path"] == f"jobs/{job['id']}/output.mp4"
        assert job["artifact_url"] == f"/api/media/artifacts/{job['id']}"
        assert job["error"] is None
        assert job["params"]["steps"] == 3
        assert job["params"]["aspect_ratio"] == "9:16"
        assert job["params"]["duration"] == 4
        assert job["media_meta"]["width"] == 64
        assert job["media_meta"]["height"] == 48
        assert job["media_meta"]["audio_sample_rate"] == 32000
        assert job["media_meta"]["duration"] > 0
        assert job["progress"]["stage"] == "completed"
        assert job["progress"]["elapsed_s"] >= 0

        job_dir = store.job_dir(job["id"])
        artifact = job_dir / "output.mp4"
        assert artifact.is_file() and artifact.stat().st_size > 0
        request = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
        assert request["argv"][0] == sys.executable
        assert request["argv"][-1] == "--sol-vae"
        assert "--steps" in request["argv"] and "3" in request["argv"]
        assert request["env"]["set"]["CUDA_VISIBLE_DEVICES"] == "2,3"
        assert request["params"]["prompt"] == "Slow pan over a red ceramic teapot"
        log = (job_dir / "run.log").read_text(encoding="utf-8")
        assert "denoise 1/2" in log
        assert "denoise 2/2" in log
        assert "model args: /models/demo-video 3 9:16" in log

        # The worker held the exclusive lease, evicted residents, then released.
        assert leases.acquired[0]["devices"] == [2, 3]
        assert leases.acquired[0]["owner"] == f"media:{job['id']}"
        assert leases.prepared[0]["floor"] == 64
        assert leases.released and leases.released[0]["id"] == "lease-1"

        # Replay from the event hub: initial log ring and terminal done snapshot.
        snapshot = service.events.snapshot(job["id"])
        assert snapshot["terminal"] is True
        assert any("denoise 2/2" in entry["line"] for entry in snapshot["logs"])
        assert snapshot["progress"]["stage"] == "completed"
        assert snapshot["done"]["status"] == "completed"
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_image_job_promotes_directory_output_and_records_dimensions(tmp_path):
    service, runner, leases, store = await _build_service(
        tmp_path, video_script=_video_script(), image_script=_image_script()
    )
    await service.startup()
    try:
        created = await service.create_job(
            {
                "preset_id": "demo_image",
                "gpu_profile": "gpu_tp2",
                "prompt": "A small red teapot",
            }
        )
        job = await _wait_done(service, created["id"])
        assert job["status"] == "completed", job
        assert job["artifact_path"] == f"jobs/{job['id']}/output.png"
        assert job["media_meta"]["width"] == 1
        assert job["media_meta"]["height"] == 1
        assert job["media_meta"]["format"] == "png"
        assert job["params"]["literal_prompt"] is True
        assert job["params"]["size"] == "1024x1024"
        job_dir = store.job_dir(job["id"])
        assert (job_dir / "output.png").read_bytes() == PNG_1X1
        request = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
        assert "--compact" in request["argv"]
        assert request["env"]["set"]["CUDA_VISIBLE_DEVICES"] == "1"
        assert leases.prepared[0]["floor"] == 32
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_failed_cli_records_stderr_tail_and_releases_lease(tmp_path):
    failing = "import sys\nprint('fatal: model file is corrupt', file=sys.stderr, flush=True)\nsys.exit(7)\n"
    service, runner, leases, store = await _build_service(
        tmp_path, video_script=failing, image_script=_image_script()
    )
    await service.startup()
    try:
        created = await service.create_job(
            {"preset_id": "demo_video", "gpu_profile": "gpu0", "prompt": "This should fail"}
        )
        job = await _wait_done(service, created["id"])
        assert job["status"] == "failed"
        assert "exited with code 7" in job["error"]
        assert "model file is corrupt" in job["error"]
        assert job["artifact_path"] is None
        assert job["finished_at"] is not None
        assert leases.released and leases.released[0]["id"] == "lease-1"
        log = (store.job_dir(job["id"]) / "run.log").read_text(encoding="utf-8")
        assert "model file is corrupt" in log
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_cancel_running_job_terminates_process_group_and_releases_lease(tmp_path):
    service, runner, leases, store = await _build_service(
        tmp_path, video_script=SLEEP_SCRIPT, image_script=_image_script()
    )
    await service.startup()
    try:
        created = await service.create_job(
            {"preset_id": "demo_video", "gpu_profile": "gpu0", "prompt": "Sleep until cancelled"}
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            row = await service.get_job(created["id"])
            if row["status"] == "running" and row.get("pgid"):
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("job never reached running")
        cancelled = await service.cancel_job(created["id"])
        assert cancelled["status"] == "cancelled"
        assert cancelled["error"] == "Cancelled by user"
        assert cancelled["finished_at"] is not None
        assert leases.released and leases.released[-1]["id"] == "lease-1"
        # The worker is ready for the next job after the group is reaped.
        assert runner.active_job_id is None
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_job_timeout_fails_and_terminates(tmp_path):
    service, runner, leases, store = await _build_service(
        tmp_path, video_script=SLEEP_SCRIPT, image_script=_image_script(), timeout=1
    )
    await service.startup()
    try:
        created = await service.create_job(
            {"preset_id": "demo_video", "gpu_profile": "gpu0", "prompt": "This will time out"}
        )
        job = await _wait_done(service, created["id"], timeout=20)
        assert job["status"] == "failed"
        assert "timed out after 1s" in job["error"]
        assert leases.released and leases.released[-1]["id"] == "lease-1"
    finally:
        await service.shutdown()


@pytest.mark.asyncio
async def test_startup_marks_interrupted_rows_failed(tmp_path):
    service, runner, leases, store = await _build_service(
        tmp_path, video_script=_video_script(), image_script=_image_script()
    )
    row = store.create_job(
        "demo_video", "video", "demo_engine", "gpu0", {"prompt": "interrupted"}, status="running"
    )
    store.update_job(row["id"], pid=999999, pgid=0)
    try:
        await service.startup()
        recovered = await service.get_job(row["id"])
        assert recovered["status"] == "failed"
        assert recovered["error"] == "Gateway restarted during execution"
        assert recovered["finished_at"] is not None
    finally:
        await service.shutdown()
