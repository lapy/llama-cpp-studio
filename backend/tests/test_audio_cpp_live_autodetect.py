"""Live autodetection against a real audiocpp_cli + prepared model.

Skipped unless AUDIO_CPP_CLI (and optionally AUDIO_CPP_MODEL /
AUDIO_CPP_FAMILY) point at a working install. Local Studio checkouts can also
auto-discover a CPU build under data/audio-cpp/src/build/ and a Nemotron bundle
under data/models/audio-cpp/.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from backend.engines.scan.help_parsers import (
    parse_audio_cpp_help_to_sections,
    parse_audio_cpp_inspection,
)
from backend.engines.scan.scanner import scan_audio_cpp_model_profile

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CLI = (
    _REPO_ROOT
    / "data"
    / "audio-cpp"
    / "src"
    / "build"
    / "linux-cpu-release"
    / "bin"
    / "audiocpp_cli"
)
_DEFAULT_SOURCE = _REPO_ROOT / "data" / "audio-cpp" / "src"
_DEFAULT_MODEL = _REPO_ROOT / "data" / "models" / "audio-cpp" / "nemotron-3.5-asr-streaming-0.6b"
_DEFAULT_FAMILY = "nemotron_asr"


def _live_cli() -> Path | None:
    env = str(os.environ.get("AUDIO_CPP_CLI") or "").strip()
    if env:
        path = Path(env)
        return path if path.is_file() else None
    return _DEFAULT_CLI if _DEFAULT_CLI.is_file() else None


def _live_model() -> Path | None:
    env = str(os.environ.get("AUDIO_CPP_MODEL") or "").strip()
    if env:
        path = Path(env)
        return path if path.exists() else None
    return _DEFAULT_MODEL if _DEFAULT_MODEL.is_dir() else None


def _live_family() -> str:
    return str(os.environ.get("AUDIO_CPP_FAMILY") or _DEFAULT_FAMILY).strip()


def _live_source() -> str | None:
    env = str(os.environ.get("AUDIO_CPP_SOURCE") or "").strip()
    if env and Path(env).is_dir():
        return env
    if _DEFAULT_SOURCE.is_dir() and (_DEFAULT_SOURCE / "model_specs").is_dir():
        return str(_DEFAULT_SOURCE)
    return None


pytestmark = pytest.mark.skipif(
    _live_cli() is None or _live_model() is None,
    reason="Set AUDIO_CPP_CLI + AUDIO_CPP_MODEL (or use local data/audio-cpp build)",
)


class _Store:
    def __init__(self, tmp_path: Path):
        self._lock = threading.RLock()
        self._config_dir = str(tmp_path)

    def _write_yaml(self, path, data):
        import yaml

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False)


def test_live_scan_audio_cpp_version_includes_server_process_options():
    cli = _live_cli()
    source = _live_source()
    if cli is None:
        pytest.skip("Need local audiocpp_cli")
    server = cli.parent / "audiocpp_server"
    if not server.is_file():
        pytest.skip("Need local audiocpp_server")

    from backend.engines.scan.scanner import scan_audio_cpp_version

    entry = scan_audio_cpp_version(
        {
            "version": "live-cpu",
            "cli_binary_path": str(cli),
            "server_binary_path": str(server),
            "source_path": source,
        }
    )
    assert not entry.get("scan_error"), entry.get("scan_error")
    families = (entry.get("capabilities") or {}).get("families") or []
    assert _live_family() in families
    assert len(families) == len(set(families))
    process_keys = {
        param["key"]
        for section in entry.get("sections") or []
        for param in section.get("params") or []
        if param.get("scope") == "process"
    }
    assert {"host", "port", "backend", "threads"}.issubset(process_keys)


def test_live_audiocpp_help_advertises_session_options():
    cli = _live_cli()
    model = _live_model()
    family = _live_family()
    source = _live_source()
    assert cli is not None and model is not None

    import subprocess

    argv = [str(cli), "--model", str(model), "--family", family, "--help"]
    if source:
        argv[1:1] = ["--model-spec-override", str(Path(source) / "model_specs")]
    help_proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=source or str(cli.parent),
    )
    help_text = (help_proc.stdout or "") + (help_proc.stderr or "")
    assert help_proc.returncode == 0, help_text
    assert "Model session options:" in help_text

    sections = parse_audio_cpp_help_to_sections(help_text, source="cli")
    scoped = {
        (param["scope"], param["key"]): param for section in sections for param in section["params"]
    }
    session_keys = {key for scope, key in scoped if scope == "session_option"}
    assert session_keys, "expected session_option rows from live model help"
    # Nemotron advertises these; other families just need any session options.
    if family == "nemotron_asr":
        assert "nemotron_asr.weight_type" in session_keys
        weight = scoped[("session_option", "nemotron_asr.weight_type")]
        assert weight["type"] == "select"
        assert [opt["value"] for opt in weight["options"]] == [
            "native",
            "f32",
            "f16",
            "bf16",
            "q8_0",
        ]
        mem = scoped[("session_option", "nemotron_asr.mem_saver")]
        assert mem["type"] == "bool"
        assert scoped[("request_option", "language")]["read_only"] is True


def test_live_scan_fills_qwen3_asr_unadvertised_session_options(tmp_path):
    """Qwen3 ASR help omits session options; the model spec overlay fills them."""
    cli = _live_cli()
    source = _live_source()
    model_path = _REPO_ROOT / "data" / "models" / "audio-cpp" / "Qwen3-ASR-0.6B"
    if cli is None or source is None or not model_path.is_dir():
        pytest.skip("Need local audiocpp_cli, source tree, and Qwen3-ASR-0.6B")

    profile = scan_audio_cpp_model_profile(
        _Store(tmp_path),
        {
            "version": "live-qwen3",
            "cli_binary_path": str(cli),
            "server_binary_path": str(cli.parent / "audiocpp_server"),
            "source_path": source,
        },
        {
            "id": "audio-cpp--qwen3-asr-live",
            "family": "qwen3_asr",
            "task": "asr",
            "artifact": {"path": str(model_path), "package_kind": "prepared_bundle"},
            "config": {"engines": {"audio_cpp": {"family": "qwen3_asr", "task": "asr"}}},
        },
        force=True,
    )
    assert not profile.get("scan_error"), profile.get("scan_error")
    assert profile.get("model_spec_source"), "spec overlay must record its source"
    session_keys = {
        param["key"]
        for section in profile.get("sections") or []
        for param in section.get("params") or []
        if param.get("scope") == "session_option"
    }
    assert "qwen3_asr.forced_aligner_path" in session_keys
    assert "qwen3_asr.vad_path" in session_keys
    assert "qwen3_asr.weight_type" in session_keys


def test_live_scan_audio_cpp_model_profile_persists_session_options(tmp_path):
    cli = _live_cli()
    model_path = _live_model()
    family = _live_family()
    source = _live_source()
    assert cli is not None and model_path is not None

    version_row = {
        "version": "live-test",
        "cli_binary_path": str(cli),
        "server_binary_path": str(cli.parent / "audiocpp_server"),
        "source_path": source,
    }
    model = {
        "id": f"audio-cpp--live-{family}",
        "family": family,
        "task": "asr",
        "artifact": {"path": str(model_path), "package_kind": "prepared_bundle"},
        "config": {"engines": {"audio_cpp": {"family": family, "task": "asr"}}},
    }
    profile = scan_audio_cpp_model_profile(_Store(tmp_path), version_row, model, force=True)
    assert not profile.get("scan_error"), profile.get("scan_error")
    inspection = profile.get("inspection") or {}
    assert inspection.get("family") == family

    scoped = {
        (param["scope"], param["key"]): param
        for section in profile.get("sections") or []
        for param in section.get("params") or []
    }
    session_keys = {key for scope, key in scoped if scope == "session_option"}
    assert session_keys
    if family == "nemotron_asr":
        assert "nemotron_asr.mem_saver" in session_keys
        assert scoped[("session_option", "nemotron_asr.mem_saver")]["type"] == "bool"

    # Inspection parse stays aligned with --inspect output.
    import subprocess

    argv = [
        str(cli),
        "--model",
        str(model_path),
        "--family",
        family,
        "--inspect",
    ]
    if source:
        argv[1:1] = ["--model-spec-override", str(Path(source) / "model_specs")]
    inspect_proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=source or str(cli.parent),
    )
    parsed = parse_audio_cpp_inspection((inspect_proc.stdout or "") + (inspect_proc.stderr or ""))
    assert parsed.get("family") == family
    assert "asr" in (parsed.get("task_names") or [])


def test_live_server_model_discovery_matches_installed_spec(tmp_path):
    """The live /v1/models discovery payload composes the same v1 spec Studio loads."""
    cli = _live_cli()
    model = _live_model()
    family = _live_family()
    source = _live_source()
    assert cli is not None and model is not None
    server = cli.parent / "audiocpp_server"
    if not server.is_file():
        pytest.skip("Need local audiocpp_server")

    import socket
    import subprocess
    import time

    from backend.engines.audio_cpp.contracts import load_family_contract, normalize_contract
    from backend.engines.audio_cpp.integration import (
        fetch_upstream_health,
        fetch_upstream_models,
    )

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    inspect_argv = [str(cli), "--model", str(model), "--family", family, "--inspect"]
    spec_override = str(Path(source) / "model_specs") if source else ""
    if spec_override and Path(spec_override).is_dir():
        inspect_argv[1:1] = ["--model-spec-override", spec_override]
    inspected = subprocess.run(
        inspect_argv,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=source or str(cli.parent),
    )
    parsed = parse_audio_cpp_inspection((inspected.stdout or "") + (inspected.stderr or ""))
    task_rows = [
        row for row in parsed.get("tasks") or [] if isinstance(row, dict) and row.get("task")
    ]
    if not task_rows:
        pytest.skip(f"audio.cpp inspection exposed no task for {family}")
    task = str(task_rows[0]["task"])
    modes = [str(mode) for mode in task_rows[0].get("modes") or [] if mode]
    mode = "offline" if "offline" in modes or not modes else modes[0]
    model_id = f"studio-live-{family}"
    argv = [
        str(server),
        "--model",
        str(model),
        "--family",
        family,
        "--task",
        task,
        "--mode",
        mode,
        "--model-id",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--backend",
        "cpu",
        "--threads",
        "2",
    ]
    if spec_override and Path(spec_override).is_dir():
        argv[1:1] = ["--model-spec-override", spec_override]

    log_path = tmp_path / "audiocpp-server.log"
    log_handle = log_path.open("wb")
    process = subprocess.Popen(
        argv,
        cwd=source or str(cli.parent),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        health = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                log_handle.flush()
                pytest.fail(
                    "audiocpp_server exited early "
                    f"({process.returncode}): {log_path.read_text(errors='replace')[-2000:]}"
                )
            health = fetch_upstream_health(base_url)
            if health:
                break
            time.sleep(0.2)
        assert health, (
            f"audiocpp_server did not become ready: {log_path.read_text(errors='replace')[-2000:]}"
        )

        entries = fetch_upstream_models(base_url)
        assert entries, "GET /v1/models returned no discovery entries"
        entry = next((row for row in entries if row.get("id") == model_id), entries[0])
        assert entry.get("family") == family
        if "spec" not in entry:
            pytest.skip(
                "running audio.cpp predates GET /v1/models discovery fields (audio.cpp#1722)"
            )
        assert isinstance(entry.get("params"), list)
        assert isinstance(entry.get("session_params"), list)
        from_spec = normalize_contract(entry["spec"], family_hint=family, source="server")
        assert from_spec["family"] == family
        if source:
            local = load_family_contract(source, family)
            if local:
                assert from_spec["tasks"] == local["tasks"]
                assert from_spec["modes"] == local["modes"]
                # JSON numbers may lose their float spelling on the server
                # roundtrip (1.0 -> 1); compare values, not raw spec hashes.
                assert from_spec["options"] == local["options"]
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        log_handle.close()
