"""Shared fixtures and expectations for audio.cpp profile tests."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

# Live capture of ``audiocpp_cli --list-loaders --json`` shape from the v0.9.1
# line. The activation route gate parses this JSON before an engine version may
# become active, so tests that activate through the real gate need a CLI binary
# able to answer it.
V091_LIST_LOADERS_JSON = {
    "schema_version": 1,
    "loaders": [
        {
            "family": "omnivoice",
            "tasks": [{"id": "tts", "modes": ["offline", "streaming"]}],
            "api_endpoints": ["/v1/audio/speech"],
            "instructions_policy": "soft_tags",
        },
        {
            "family": "qwen3_asr",
            "tasks": [{"id": "asr", "modes": ["offline"]}],
            "api_endpoints": ["/v1/audio/transcriptions"],
        },
    ],
}

_FAKE_CLI_TEMPLATE = """#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = "--json" ]; then
    printf '%s' {payload!r}
    exit 0
  fi
done
printf 'Usage: audiocpp_cli [options]\\n  --model <path>  Model path\\n'
"""


def write_fake_v091_cli(path: Path, *, payload: dict | None = None) -> Path:
    """Create an executable sh stand-in answering ``--list-loaders --json``."""
    body = _FAKE_CLI_TEMPLATE.format(payload=json.dumps(payload or V091_LIST_LOADERS_JSON))
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


#: Minimal OpenAPI 3.1 document accepted by Studio's mandatory contract seam:
#: it documents the generic ``POST /v1/tasks/run`` plus the speech/transcribe
#: routes the fixtures advertise.
FAKE_OPENAPI_CONTRACT = {
    "openapi": "3.1.0",
    "info": {"title": "audio.cpp server", "version": "0.9.8"},
    "paths": {
        "/health": {
            "get": {
                "operationId": "get_v1_health",
                "responses": {"200": {"content": {"application/json": {}}}},
            }
        },
        "/v1/audio/speech": {
            "post": {
                "operationId": "post_v1_audio_speech",
                "requestBody": {"content": {"application/json": {}}},
                "responses": {"200": {"content": {"audio/wav": {}}}},
            }
        },
        "/v1/audio/transcriptions": {
            "post": {
                "operationId": "post_v1_audio_transcriptions",
                "requestBody": {"content": {"multipart/form-data": {}}},
                "responses": {"200": {"content": {"application/json": {}}}},
            }
        },
        "/v1/tasks/run": {
            "post": {
                "operationId": "post_v1_tasks_run",
                "requestBody": {"content": {"application/json": {}}},
                "responses": {"200": {"content": {"application/json": {}}}},
            }
        },
    },
}


def write_openapi_contract(root: Path, *, document: dict | None = None) -> Path:
    """Write a usable ``server_contract.json`` under *root* for scan/activation."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "server_contract.json"
    path.write_text(
        json.dumps(document if document is not None else FAKE_OPENAPI_CONTRACT),
        encoding="utf-8",
    )
    return path


def fake_audio_binaries(tmp_path: Path) -> tuple[str, str]:
    """Executable server+cli pair accepted by the activation route gate.

    The pair sits next to a minimal OpenAPI 3.1 ``server_contract.json`` so the
    activation gate's mandatory contract check passes for a supported build.
    """
    server = tmp_path / "audiocpp_server"
    server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    server.chmod(server.stat().st_mode | stat.S_IXUSR | os.X_OK)
    cli = write_fake_v091_cli(tmp_path / "audiocpp_cli")
    write_openapi_contract(tmp_path)
    return str(server), str(cli)


# One representative per audio task; family identity is engine-owned. Without
# engine-observed metadata every task resolves to the generic task transport:
# the version's v1 OpenAPI descriptor is the only operation source.
AUDIO_TASK_CONTRACTS = [
    ("tts", "unseen_tts"),
    ("clon", "unseen_clone"),
    ("vdes", "unseen_voice"),
    ("asr", "unseen_asr"),
    ("gen", "unseen_gen"),
    ("vc", "unseen_vc"),
    ("svc", "unseen_vc"),
    ("s2s", "unseen_vc"),
    ("vad", "unseen_analysis"),
    ("diar", "unseen_analysis"),
    ("sep", "unseen_sep"),
    ("align", "unseen_align"),
]


def assert_profile_shape(profile: dict) -> None:
    assert isinstance(profile, dict)
    assert profile.get("label")
    assert isinstance(profile.get("workflows"), list)
    assert profile.get("summary")
