"""OpenAPI 3.1 upstream contract seam for audio.cpp (upstream PR #1486).

OpenAPI 3.1 is mandatory: the composed descriptor is always
``audio-cpp.studio-contract/v1`` with ``operation_source="upstream"`` and an
operation table derived from the version's document. A document whose
``POST /v1/tasks/run`` is missing or unusable raises
:class:`AudioContractUnavailable` with the actionable message; there is no
legacy ``v0`` registry table, custom ``{"operations": [...]}`` document, CLI
probe, or opt-in flag.

Every documented ``/v1`` operation is served through the native proxy's ``/v1``
prefix routing (no registry lookup); ``/health`` stays unserved/upstream-only
because it is readiness, not a generic API route.
"""

from __future__ import annotations

import copy
import json
import os

import pytest

from backend.audio.request_policy import build_request_policy
from backend.engines.audio_cpp.integration import (
    AudioContractUnavailable,
    DYNAMIC_CONTRACT_SCHEMA,
    OPENAPI_CONTRACT_SCHEMA,
    TASKS_RUN_ALIAS,
    compose_model_contract,
    compose_version_contract,
    contract_unavailable_message,
    fetch_upstream_contract,
    fetch_upstream_health,
    fetch_upstream_models,
    is_native_api_path,
    normalize_openapi_contract,
)
from backend.engines.audio_cpp.integration import upstream_adapter

#: Per-operation schema metadata every composed operation row exposes. The full
#: component schemas stay in ``upstream_openapi.schemas``.
_SCHEMA_METADATA_FIELDS = (
    "request_schema",
    "request_fields",
    "request_envelope_fields",
    "sse_events",
    "response_schema",
)

#: Exact row shape of a composed operation. There is no registry-derived field
#: (``upstream_available`` etc.) and no legacy v0 row shape.
_OPERATION_ROW_FIELDS = {
    "id",
    "native_path",
    "studio_path",
    "method",
    "encodings",
    "responses",
    "errors",
    "serves_tasks",
    "provenance",
    "served",
    "upstream_only",
    "request_defaults_key",
    "body_shape",
    *_SCHEMA_METADATA_FIELDS,
}


def _openapi_document() -> dict:
    """A synthetic subset of the real 3.1 document, plus one unknown path.

    ``operationId`` values use the upstream generated shape
    (``post_v1_audio_speech``) so id derivation is exercised.
    """
    return {
        "openapi": "3.1.0",
        "info": {"title": "audio.cpp server", "version": "0.9.6"},
        "paths": {
            "/health": {
                "get": {
                    "operationId": "get_v1_health",
                    "summary": "Liveness",
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/audio/speech": {
                "post": {
                    "operationId": "post_v1_audio_speech",
                    "summary": "Speech synthesis",
                    "requestBody": {"content": {"application/json": {}}},
                    "responses": {
                        "200": {"content": {"audio/wav": {}, "application/json": {}}},
                        "400": {"content": {"application/json": {}}},
                    },
                }
            },
            "/v1/audio/transcriptions": {
                "post": {
                    "operationId": "post_v1_audio_transcriptions",
                    "requestBody": {"content": {"multipart/form-data": {}, "application/json": {}}},
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/models": {
                "get": {
                    "operationId": "get_v1_models",
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/tasks/run": {
                "post": {
                    "operationId": "post_v1_tasks_run",
                    "requestBody": {"content": {"application/json": {}}},
                    "responses": {
                        "200": {"content": {"application/json": {}, "text/event-stream": {}}}
                    },
                }
            },
            "/v1/experimental/widgets": {
                "post": {
                    "operationId": "createWidget",
                    "summary": "Studio knows no such endpoint",
                    "requestBody": {"content": {"application/json": {}}},
                    "responses": {"201": {"content": {"application/json": {}}}},
                }
            },
        },
    }


def _rich_openapi_document() -> dict:
    """A 3.1 document exercising parameters, bodies, responses, SSE, and refs."""
    return {
        "openapi": "3.1.0",
        "info": {"title": "audio.cpp Server API", "version": "1.0.0"},
        "paths": {
            "/v1/audio/speech": {
                "parameters": [
                    {
                        "name": "X-Request-Id",
                        "in": "header",
                        "required": False,
                        "description": "Trace id.",
                        "schema": {"type": "string"},
                    }
                ],
                "post": {
                    "operationId": "post_v1_audio_speech",
                    "summary": "Generate speech or stream audio",
                    "tags": ["speech", "streaming"],
                    "parameters": [
                        {
                            "name": "model",
                            "in": "query",
                            "required": False,
                            "description": "Registered model id.",
                            "schema": {"$ref": "#/components/schemas/ModelParam"},
                        }
                    ],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/SpeechRequest"}
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Audio or SSE.",
                            "content": {
                                "audio/wav": {"schema": {"type": "string", "format": "binary"}},
                                "text/event-stream": {"schema": {"type": "string"}},
                            },
                        },
                        "default": {"$ref": "#/components/responses/Error"},
                    },
                    "x-sse-events": [
                        {"$ref": "#/components/schemas/SpeechDelta"},
                        {"$ref": "#/components/schemas/SpeechDone"},
                    ],
                },
            },
            "/v1/experimental/gizmos": {
                "post": {"summary": "No operationId here", "responses": {"204": {}}}
            },
            "/v1/experimental/widgets": {
                "get": {
                    "operationId": "listWidgets",
                    "summary": "List widgets",
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/Widget"},
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "operationId": "createWidget",
                    "summary": "Create a widget",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/Widget"}}
                        },
                    },
                    "responses": {
                        "201": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Widget"}
                                }
                            }
                        }
                    },
                },
            },
            "/v1/tasks/run": {
                "post": {
                    "operationId": "post_v1_tasks_run",
                    "summary": "Run a generic task",
                    "tags": ["tasks"],
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/TaskRequest"}
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {"schema": {"type": "object"}},
                                "text/event-stream": {"schema": {"type": "string"}},
                            }
                        }
                    },
                    "x-sse-events": [
                        {"$ref": "#/components/schemas/TaskStreamEvent"},
                        {"$ref": "#/components/schemas/StreamError"},
                    ],
                }
            },
        },
        "components": {
            "schemas": {
                "ModelParam": {"type": "string"},
                "SpeechRequest": {
                    "type": "object",
                    "properties": {
                        "model": {"type": "string"},
                        "voice": {"$ref": "#/components/schemas/VoiceRef"},
                        "options": {"$ref": "#/components/schemas/SpeechOptions"},
                    },
                },
                "SpeechOptions": {
                    "type": "object",
                    "properties": {
                        "voice_ref": {"$ref": "#/components/schemas/VoiceRef"},
                        "missing": {"$ref": "#/components/schemas/DoesNotExist"},
                    },
                },
                "VoiceRef": {"type": "object"},
                "SpeechDelta": {"type": "object"},
                "SpeechDone": {"type": "object"},
                "TaskRequest": {"type": "object"},
                "TaskStreamEvent": {"type": "object"},
                "StreamError": {"type": "object"},
                "Widget": {"type": "object"},
                "Unreferenced": {"type": "object"},
            },
            "responses": {"Error": {"description": "Error response"}},
        },
    }


def _dynamic_openapi_document() -> dict:
    """Rule-shaped document: ids, request media types, and reachability cases."""
    return {
        "openapi": "3.1.0",
        "info": {"title": "audio.cpp server", "version": "1.0.0"},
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
            "/v1/audio/speech/live": {
                "post": {
                    "operationId": "post_v1_audio_speech_live",
                    "requestBody": {"content": {"application/octet-stream": {}}},
                    "responses": {"200": {"content": {"text/event-stream": {}}}},
                }
            },
            "/v1/audio/transcriptions": {
                "post": {
                    "operationId": "post_v1_audio_transcriptions",
                    "requestBody": {"content": {"multipart/form-data": {}}},
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/audio/voices": {
                "get": {
                    "operationId": "get_v1_audio_voices",
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/tasks/run": {
                "post": {
                    "operationId": "post_v1_tasks_run",
                    "requestBody": {"content": {"application/json": {}}},
                    "responses": {
                        "200": {"content": {"application/json": {}, "text/event-stream": {}}}
                    },
                }
            },
            "/v1/tasks/unload_models": {
                "post": {
                    "operationId": "post_v1_tasks_unload_models",
                    "requestBody": {"content": {"application/json": {}}},
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
        },
    }


class _FakeHttpResponse:
    """Minimal context-manager response for monkeypatched ``urlopen``."""

    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def read(self):
        return self._body


def _operation(descriptor: dict, op_id: str) -> dict:
    return next(op for op in descriptor["operations"] if op["id"] == op_id)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def test_normalize_openapi_contract_projects_the_rich_document():
    normalized = normalize_openapi_contract(_rich_openapi_document())

    assert normalized is not None
    assert normalized["schema"] == OPENAPI_CONTRACT_SCHEMA
    assert normalized["openapi"] == "3.1.0"
    assert normalized["info"] == {"title": "audio.cpp Server API", "version": "1.0.0"}
    assert normalized["path_count"] == 4
    assert normalized["operation_count"] == 5

    operations = normalized["operations"]
    # Sorted paths; the fixed GET/POST/PUT/DELETE/PATCH order inside a path.
    assert [(op["method"], op["native_path"]) for op in operations] == [
        ("POST", "/v1/audio/speech"),
        ("POST", "/v1/experimental/gizmos"),
        ("GET", "/v1/experimental/widgets"),
        ("POST", "/v1/experimental/widgets"),
        ("POST", "/v1/tasks/run"),
    ]
    # Document-derived ids only: operationId first, http:METHOD path last.
    assert [op["id"] for op in operations] == [
        "post_v1_audio_speech",
        "http:POST /v1/experimental/gizmos",
        "listWidgets",
        "createWidget",
        "post_v1_tasks_run",
    ]
    assert all(op["provenance"] == "upstream" for op in operations)
    assert all(op["studio_path"] == op["native_path"] for op in operations)
    # No registry projection: no serves_tasks/defaults/upstream-only claims.
    assert all("serves_tasks" not in op for op in operations)
    assert all("request_defaults_key" not in op for op in operations)
    assert all("upstream_only" not in op for op in operations)

    speech = operations[0]
    assert speech["operation_id"] == "post_v1_audio_speech"
    assert speech["summary"] == "Generate speech or stream audio"
    assert speech["tags"] == ["speech", "streaming"]
    assert speech["encodings"] == ["application/json"]
    assert speech["responses"] == ["200", "default"]
    assert speech["parameters"] == [
        {
            "name": "X-Request-Id",
            "in": "header",
            "required": False,
            "schema": {"type": "string"},
            "description": "Trace id.",
        },
        {
            "name": "model",
            "in": "query",
            "required": False,
            "schema": {"$ref": "#/components/schemas/ModelParam"},
            "description": "Registered model id.",
        },
    ]
    assert speech["request_body"] == {
        "required": True,
        "content": {"application/json": {"$ref": "#/components/schemas/SpeechRequest"}},
    }
    assert speech["response_content"] == {
        "200": {
            "audio/wav": {"type": "string", "format": "binary"},
            "text/event-stream": {"type": "string"},
        },
        "default": {},
    }
    assert speech["sse_events"] == [
        {"$ref": "#/components/schemas/SpeechDelta"},
        {"$ref": "#/components/schemas/SpeechDone"},
    ]

    gizmos = operations[1]
    assert gizmos["operation_id"] is None
    assert gizmos["encodings"] == []
    assert gizmos["parameters"] == []
    assert gizmos["request_body"] is None
    assert gizmos["sse_events"] == []

    tasks_run = operations[-1]
    assert tasks_run["response_content"]["200"] == {
        "application/json": {"type": "object"},
        "text/event-stream": {"type": "string"},
    }


def test_normalize_openapi_contract_collects_referenced_schemas_transitively():
    normalized = normalize_openapi_contract(_rich_openapi_document())

    # SpeechRequest -> VoiceRef/SpeechOptions is transitive; the unreferenced
    # component and every missing ref are not persisted.
    assert sorted(normalized["schemas"]) == [
        "ModelParam",
        "SpeechDelta",
        "SpeechDone",
        "SpeechOptions",
        "SpeechRequest",
        "StreamError",
        "TaskRequest",
        "TaskStreamEvent",
        "VoiceRef",
        "Widget",
    ]
    assert "Unreferenced" not in normalized["schemas"]
    assert "DoesNotExist" not in normalized["schemas"]
    assert normalized["schemas"]["SpeechRequest"]["properties"]["voice"] == {
        "$ref": "#/components/schemas/VoiceRef"
    }


def test_normalize_openapi_contract_is_deterministic_and_hashes_content():
    document = _rich_openapi_document()

    first = normalize_openapi_contract(document)
    second = normalize_openapi_contract(copy.deepcopy(document))

    assert first == second
    assert first["schema_hash"] == second["schema_hash"]
    assert len(first["schema_hash"]) == 64
    int(first["schema_hash"], 16)
    changed = copy.deepcopy(document)
    changed["paths"]["/v1/audio/speech"]["post"]["summary"] = "Changed summary"
    assert normalize_openapi_contract(changed)["schema_hash"] != first["schema_hash"]


def test_normalize_openapi_contract_accepts_wrapper_and_bare_documents():
    document = _rich_openapi_document()
    wrapper = {
        "openapi": document,
        "schema": OPENAPI_CONTRACT_SCHEMA,
        "source": "/checkout/app/server/server_contract.json",
    }

    assert normalize_openapi_contract(wrapper) == normalize_openapi_contract(document)


def test_normalize_openapi_contract_is_none_for_unusable_or_legacy_documents():
    assert normalize_openapi_contract(None) is None
    assert normalize_openapi_contract({}) is None
    # Legacy custom #852 documents are not a contract format Studio supports.
    assert normalize_openapi_contract({"operations": [{"id": "x", "native_path": "/x"}]}) is None
    assert normalize_openapi_contract({"openapi": "3.0.3", "paths": {"/x": {"get": {}}}}) is None
    assert normalize_openapi_contract({"openapi": "3.1.0"}) is None
    assert normalize_openapi_contract({"openapi": "3.1.0", "paths": {}}) is None
    assert normalize_openapi_contract({"openapi": "3.1.0", "paths": []}) is None
    assert normalize_openapi_contract({"openapi": "  ", "paths": {"/x": {"get": {}}}}) is None


def test_normalize_openapi_contract_tolerates_malformed_documents():
    document = {
        "openapi": "3.1.0",
        "paths": {
            "/bad/path-item": "not-a-dict",
            "/bad/operation": {"post": "not-a-dict"},
            "/no-symbol": {"post": {"summary": 42, "responses": {"204": {}}}},
            "/weird": {
                "post": {
                    "operationId": 7,
                    "tags": "nope",
                    "parameters": "nope",
                    "requestBody": {"required": "yes", "content": "nope"},
                    "responses": {"200": "nope"},
                    "x-sse-events": [
                        {"$ref": "#/components/schemas/Broken"},
                        "nope",
                    ],
                }
            },
        },
        "components": {"schemas": {"Broken": "not-a-schema", "Kept": {"type": "object"}}},
    }

    normalized = normalize_openapi_contract(document)

    assert normalized is not None
    assert normalized["operation_count"] == 2
    by_path = {op["native_path"]: op for op in normalized["operations"]}
    assert by_path["/no-symbol"]["id"] == "http:POST /no-symbol"
    assert by_path["/no-symbol"]["summary"] == "42"
    assert by_path["/weird"]["operation_id"] == "7"
    assert by_path["/weird"]["id"] == "7"
    assert by_path["/weird"]["tags"] == []
    assert by_path["/weird"]["parameters"] == []
    assert by_path["/weird"]["request_body"] is None
    assert by_path["/weird"]["response_content"] == {"200": {}}
    assert by_path["/weird"]["sse_events"] == [{"$ref": "#/components/schemas/Broken"}]
    assert normalized["schemas"] == {}

    partial = normalize_openapi_contract(
        {"openapi": "3.1.0", "paths": {"/x": {"get": {}}}, "components": []}
    )
    assert partial is not None
    assert partial["schemas"] == {}
    assert partial["operation_count"] == 1


def test_normalize_openapi_contract_bounds_collected_schemas():
    document = _rich_openapi_document()
    document["paths"] = {
        "/chain": {
            "post": {
                "operationId": "chain",
                "requestBody": {
                    "content": {
                        "application/json": {"schema": {"$ref": "#/components/schemas/Chain0"}}
                    }
                },
            }
        }
    }
    schemas = {f"Chain{index}": {"type": "object"} for index in range(250)}
    for index in range(249):
        schemas[f"Chain{index}"]["properties"] = {
            "next": {"$ref": f"#/components/schemas/Chain{index + 1}"}
        }
    document["components"] = {"schemas": schemas}

    normalized = normalize_openapi_contract(document)

    assert len(normalized["schemas"]) == 200
    assert set(normalized["schemas"]) == {f"Chain{index}" for index in range(200)}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _write_contract(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    "relative",
    ("app/server/server_contract.json", "server_contract.json"),
)
def test_openapi_file_discovery_reads_checkout_and_install_candidates(tmp_path, relative):
    root = tmp_path / "install"
    _write_contract(root / relative, _openapi_document())

    document = fetch_upstream_contract({"install_dir": str(root)})

    assert document is not None
    assert document["schema"] == OPENAPI_CONTRACT_SCHEMA
    assert document["source"].endswith(relative.replace("/", os.sep))


def test_openapi_file_discovery_has_no_opt_in_flag(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _write_contract(root / "app" / "server" / "server_contract.json", _openapi_document())
    # The deleted compatibility knob must not gate OpenAPI discovery.
    monkeypatch.setenv("AUDIO_CPP_UPSTREAM_CONTRACT", "0")

    document = fetch_upstream_contract({"source_path": str(root)})

    assert document is not None
    assert document["schema"] == OPENAPI_CONTRACT_SCHEMA


def test_openapi_file_discovery_rejects_custom_and_older_documents(tmp_path):
    root = tmp_path / "checkout"

    _write_contract(root / "server_contract.json", {"operations": [{"id": "speech"}]})
    assert fetch_upstream_contract({"install_dir": str(root)}) is None

    _write_contract(
        root / "server_contract.json",
        {"openapi": "3.0.3", "paths": {"/v1/tasks/run": {"post": {}}}},
    )
    assert fetch_upstream_contract({"install_dir": str(root)}) is None

    _write_contract(root / "server_contract.json", {"openapi": "3.1.0"})
    assert fetch_upstream_contract({"install_dir": str(root)}) is None


def test_openapi_file_discovery_returns_none_without_a_document(tmp_path):
    assert fetch_upstream_contract({}) is None
    assert fetch_upstream_contract({"source_path": str(tmp_path / "missing")}) is None
    assert fetch_upstream_contract({"install_dir": str(tmp_path)}) is None


def test_base_url_probe_reads_openapi_json(monkeypatch):
    requested = []

    def fake_urlopen(request, timeout=None):
        requested.append((request.full_url, timeout))
        return _FakeHttpResponse(_openapi_document())

    monkeypatch.setattr(upstream_adapter.urllib.request, "urlopen", fake_urlopen)

    document = fetch_upstream_contract({}, base_url="http://127.0.0.1:9/")

    assert document is not None
    assert document["schema"] == OPENAPI_CONTRACT_SCHEMA
    assert document["source"] == "http://127.0.0.1:9/openapi.json"
    assert requested == [
        ("http://127.0.0.1:9/openapi.json", upstream_adapter._PROBE_TIMEOUT_SECONDS)
    ]


def test_base_url_probe_failure_falls_back_to_the_local_file(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    _write_contract(root / "app" / "server" / "server_contract.json", _openapi_document())

    def failing_urlopen(request, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(upstream_adapter.urllib.request, "urlopen", failing_urlopen)

    document = fetch_upstream_contract({"source_path": str(root)}, base_url="http://127.0.0.1:9")

    assert document is not None
    assert document["source"].endswith("server_contract.json")


def test_fetch_upstream_health_returns_the_version_subset(monkeypatch):
    payload = {
        "version": "0.9.8",
        "git": "abc123",
        "git_date": "2026-12-01",
        "backend": "cpu",
        "models": 2,
        "ui": True,
        "ui_management": False,
        "extra": "dropped",
    }

    monkeypatch.setattr(
        upstream_adapter.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeHttpResponse(payload),
    )

    health = fetch_upstream_health("http://127.0.0.1:9/")

    assert health == {
        "version": "0.9.8",
        "git": "abc123",
        "git_date": "2026-12-01",
        "backend": "cpu",
        "models": 2,
        "ui": True,
        "ui_management": False,
    }


def test_fetch_upstream_health_returns_none_on_failure(monkeypatch):
    assert fetch_upstream_health(None) is None
    assert fetch_upstream_health("  ") is None

    def failing_urlopen(request, timeout=None):
        raise OSError("down")

    monkeypatch.setattr(upstream_adapter.urllib.request, "urlopen", failing_urlopen)
    assert fetch_upstream_health("http://127.0.0.1:9") is None

    monkeypatch.setattr(
        upstream_adapter.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeHttpResponse(["not", "a", "mapping"]),
    )
    assert fetch_upstream_health("http://127.0.0.1:9") is None


def test_fetch_upstream_models_requests_all_discovery_flags(monkeypatch):
    spec = {
        "family": "pocket_tts",
        "tasks": ["tts", "clone"],
        "modes": ["offline", "streaming"],
        "options": {
            "request": [{"name": "speed", "type": "float", "default": 1.0}],
            "session": [
                {
                    "name": "weight_type",
                    "type": "enum",
                    "preset": "weight_type",
                    "default": "native",
                }
            ],
        },
    }
    entry = {
        "id": "pocket",
        "object": "model",
        "owned_by": "audio.cpp",
        "family": "pocket_tts",
        "task": "tts",
        "mode": "offline",
        "loaded": False,
        "configured": True,
        "device": 0,
        "path": "/models/pocket",
        "session_options": {"weight_type": "f16"},
        "params": [{"name": "speed", "type": "float", "default": 1.0}],
        "session_params": [
            {
                "name": "weight_type",
                "type": "enum",
                "default": "native",
                "values": ["native", "f32", "f16"],
            }
        ],
        "spec": spec,
        "extra": "preserved",
    }
    requested = []

    def fake_urlopen(request, timeout=None):
        requested.append((request.full_url, timeout))
        return _FakeHttpResponse(
            {"object": "list", "data": [entry, "not-an-entry"]},
        )

    monkeypatch.setattr(upstream_adapter.urllib.request, "urlopen", fake_urlopen)

    models = fetch_upstream_models("http://127.0.0.1:9/")

    assert requested == [
        (
            "http://127.0.0.1:9/v1/models?include_session_options=true"
            "&include_params=true&include_session_params=true&include_spec=true",
            upstream_adapter._PROBE_TIMEOUT_SECONDS,
        )
    ]
    assert models == [entry]
    from backend.engines.audio_cpp.contracts import normalize_contract

    contract = normalize_contract(
        models[0]["spec"], family_hint=models[0]["family"], source="server"
    )
    assert contract["family"] == "pocket_tts"
    assert contract["tasks"] == ["tts", "clone"]
    assert contract["options"] == spec["options"]


def test_fetch_upstream_models_accepts_pre_1722_entries(monkeypatch):
    basic = {
        "id": "pocket",
        "object": "model",
        "owned_by": "audio.cpp",
        "family": "pocket_tts",
        "task": "tts",
        "mode": "offline",
        "loaded": True,
        "configured": True,
        "device": 0,
    }
    monkeypatch.setattr(
        upstream_adapter.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeHttpResponse({"object": "list", "data": [basic]}),
    )

    assert fetch_upstream_models("http://127.0.0.1:9") == [basic]


def test_fetch_upstream_models_returns_none_on_failure(monkeypatch):
    assert fetch_upstream_models(None) is None
    assert fetch_upstream_models("  ") is None

    def failing_urlopen(request, timeout=None):
        raise OSError("down")

    monkeypatch.setattr(upstream_adapter.urllib.request, "urlopen", failing_urlopen)
    assert fetch_upstream_models("http://127.0.0.1:9") is None

    monkeypatch.setattr(
        upstream_adapter.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeHttpResponse(["not", "a", "mapping"]),
    )
    assert fetch_upstream_models("http://127.0.0.1:9") is None

    monkeypatch.setattr(
        upstream_adapter.urllib.request,
        "urlopen",
        lambda request, timeout=None: _FakeHttpResponse({"object": "list", "data": {}}),
    )
    assert fetch_upstream_models("http://127.0.0.1:9") is None


def test_models_discovery_fields_survive_openapi_composition():
    document = copy.deepcopy(_openapi_document())
    model_schema = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "params": {"type": "array", "items": {"type": "object"}},
            "session_options": {"type": "object"},
            "session_params": {"$ref": "#/components/schemas/Model/properties/params"},
            "spec": {"type": "object", "additionalProperties": True},
        },
    }
    document["components"] = {"schemas": {"Model": model_schema}}
    parameters = [
        {
            "name": name,
            "in": "query",
            "required": False,
            "schema": {"type": "string", "enum": ["true", "1"]},
        }
        for name in (
            "include_session_options",
            "include_params",
            "include_session_params",
            "include_spec",
        )
    ]
    document["paths"]["/v1/models"]["get"]["parameters"] = parameters
    document["paths"]["/v1/models"]["get"]["responses"] = {
        "200": {
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "data": {
                                "type": "array",
                                "items": {"$ref": "#/components/schemas/Model"},
                            }
                        },
                    }
                }
            }
        }
    }

    normalized = normalize_openapi_contract(document)
    models = next(op for op in normalized["operations"] if op["native_path"] == "/v1/models")

    assert [param["name"] for param in models["parameters"]] == [
        "include_session_options",
        "include_params",
        "include_session_params",
        "include_spec",
    ]
    assert all(
        param["schema"] == {"type": "string", "enum": ["true", "1"]}
        for param in models["parameters"]
    )
    assert normalized["schemas"]["Model"] == model_schema
    assert (
        normalized["schemas"]["Model"]["properties"]["session_params"]["$ref"]
        == "#/components/schemas/Model/properties/params"
    )

    descriptor = compose_version_contract({}, upstream=document)
    upstream = descriptor["upstream_openapi"]
    assert any(
        op["native_path"] == "/v1/models" and op["parameters"] == models["parameters"]
        for op in upstream["operations"]
    )
    assert upstream["schemas"]["Model"]["properties"]["spec"] == {
        "type": "object",
        "additionalProperties": True,
    }
    assert _operation(descriptor, "models")["response_schema"] == {
        "type": "object",
        "properties": {"data": {"type": "array", "items": {"$ref": "#/components/schemas/Model"}}},
    }


# ---------------------------------------------------------------------------
# Composer
# ---------------------------------------------------------------------------


def test_composer_derives_the_operation_table_from_openapi():
    normalized = normalize_openapi_contract(_openapi_document())
    descriptor = compose_version_contract({}, upstream=_openapi_document())

    assert descriptor["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert descriptor["operation_source"] == "upstream"
    assert descriptor["execution"] == "generic"
    assert len(descriptor["operations"]) == normalized["operation_count"] == 6
    assert [op["id"] for op in descriptor["operations"]] == [
        "health",
        "speech",
        "transcriptions",
        "createWidget",
        "models",
        "tasks_run",
    ]
    # Registry-only operations are absent unless the document documents them.
    emitted_ids = {op["id"] for op in descriptor["operations"]}
    for registry_only in (
        "alignments",
        "transcriptions_details",
        "batch_transcriptions",
        "tasks_stream",
        "speech_live",
        "voices",
    ):
        assert registry_only not in emitted_ids
    # Exact row shape: no registry audit fields, no legacy v0 keys.
    assert all(set(op) == _OPERATION_ROW_FIELDS for op in descriptor["operations"])
    assert all("upstream_available" not in op for op in descriptor["operations"])
    assert descriptor["provenance"] == {op_id: "upstream" for op_id in emitted_ids}
    assert descriptor["defaults_keys"] == {"tasks_run": "task_defaults"}
    assert descriptor["task_routing"] == {}
    assert all(op["serves_tasks"] == [] for op in descriptor["operations"])
    tasks_run = _operation(descriptor, "tasks_run")
    assert tasks_run["served"] is True
    assert tasks_run["upstream_only"] is False
    assert tasks_run["studio_path"] == TASKS_RUN_ALIAS
    speech = _operation(descriptor, "speech")
    assert speech["served"] is True
    assert speech["upstream_only"] is False
    assert speech["studio_path"] == "/v1/audio/speech"
    health = _operation(descriptor, "health")
    assert health["served"] is False
    assert health["upstream_only"] is True


def test_composer_stores_the_full_normalized_upstream_contract():
    document = _rich_openapi_document()
    normalized = normalize_openapi_contract(document)

    composed = compose_version_contract(
        {},
        upstream={
            "openapi": document,
            "schema": OPENAPI_CONTRACT_SCHEMA,
            "source": "/checkout/app/server/server_contract.json",
        },
    )

    openapi = composed["upstream_openapi"]
    assert openapi["operations"] == normalized["operations"]
    assert openapi["schemas"] == normalized["schemas"]
    assert openapi["schema_hash"] == normalized["schema_hash"]
    assert openapi["info"] == normalized["info"]
    assert openapi["path_count"] == 4
    assert openapi["operation_count"] == 5
    assert openapi["execution"] == "generic"
    # Only the document's own count, never registry matched/missing/unknown.
    assert openapi["transport"] == {"mode": "dynamic", "operation_count": 5}
    assert set(openapi["transport"]) == {"mode", "operation_count"}

    assert composed["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert [op["id"] for op in composed["operations"]] == [
        "speech",
        "experimental_gizmos",
        "listWidgets",
        "createWidget",
        "tasks_run",
    ]
    speech = _operation(composed, "speech")
    assert speech["encodings"] == ["application/json"]
    assert speech["responses"] == ["200", "default"]
    assert speech["body_shape"] == "openai-json"
    assert "upstream_available" not in speech
    assert "transcriptions" not in {op["id"] for op in composed["operations"]}


def test_composer_requires_a_usable_tasks_run_route():
    message = (
        "audio.cpp v0.9.5 does not publish a usable OpenAPI 3.1 "
        "POST /v1/tasks/run; this Studio build requires v0.9.8+ "
        "(OpenAPI-capable)"
    )

    with pytest.raises(AudioContractUnavailable) as excinfo:
        compose_version_contract({}, upstream=None, version="v0.9.5")
    assert str(excinfo.value) == message

    # A pathless document, a custom #852 document, a pre-3.1 document, and a
    # document that documents only another method are all unsupported.
    with pytest.raises(AudioContractUnavailable):
        compose_version_contract(
            {},
            upstream={"openapi": {"openapi": "3.1.0", "paths": {}}},
            version="v0.9.5",
        )
    with pytest.raises(AudioContractUnavailable):
        compose_version_contract(
            {},
            upstream={"operations": [{"id": "speech", "native_path": "/v1/audio/speech"}]},
            version="v0.9.5",
        )
    with pytest.raises(AudioContractUnavailable):
        compose_version_contract(
            {},
            upstream={
                "openapi": "3.0.3",
                "paths": {"/v1/tasks/run": {"post": {"operationId": "post_v1_tasks_run"}}},
            },
            version="v0.9.5",
        )
    with pytest.raises(AudioContractUnavailable):
        compose_version_contract(
            {},
            upstream={
                "openapi": "3.1.0",
                "paths": {"/v1/tasks/run": {"get": {"operationId": "readTask"}}},
            },
            version="v0.9.5",
        )


def test_contract_unavailable_message_is_actionable():
    message = contract_unavailable_message("source-main-deadbeef")
    assert "source-main-deadbeef" in message
    assert "OpenAPI 3.1" in message
    assert "POST /v1/tasks/run" in message
    assert "v0.9.8+" in message
    assert "OpenAPI-capable" in message
    assert "unknown" in contract_unavailable_message(None)


def test_composer_fingerprint_tracks_the_upstream_contract_and_is_stable():
    wrapper = {
        "openapi": _rich_openapi_document(),
        "schema": OPENAPI_CONTRACT_SCHEMA,
        "source": "/checkout/app/server/server_contract.json",
    }
    first = compose_version_contract({}, upstream=wrapper)
    second = compose_version_contract({}, upstream=copy.deepcopy(wrapper))
    changed_document = copy.deepcopy(wrapper["openapi"])
    changed_document["info"]["version"] = "1.0.1"
    changed = compose_version_contract({}, upstream={**wrapper, "openapi": changed_document})

    assert first["descriptor_fingerprint"] == second["descriptor_fingerprint"]
    assert first["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert first["operation_source"] == "upstream"
    assert first["upstream_openapi"]["transport"]["mode"] == "dynamic"
    assert len(first["descriptor_fingerprint"]) == 64
    int(first["descriptor_fingerprint"], 16)
    assert first["upstream_openapi"]["schema_hash"] == changed["upstream_openapi"]["schema_hash"]
    assert first["descriptor_fingerprint"] != changed["descriptor_fingerprint"]


def test_composer_generic_execution_routes_upstream_declared_tasks_through_tasks_run():
    capabilities = {
        "families": ["omnivoice", "qwen3_asr"],
        "family_tasks": {"omnivoice": ["tts", "VC"], "qwen3_asr": ["asr"]},
        "family_contract_tasks": {"brand_new": ["gen", "diar", "gen"]},
    }

    descriptor = compose_version_contract(
        capabilities,
        upstream={"openapi": _openapi_document(), "schema": OPENAPI_CONTRACT_SCHEMA},
    )

    assert descriptor["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert descriptor["execution"] == "generic"
    assert descriptor["upstream_openapi"]["execution"] == "generic"
    # Only tasks the engine's own model metadata declares, all on tasks_run;
    # duplicate and mixed-case declarations collapse deterministically.
    assert descriptor["task_routing"] == {
        "tts": "tasks_run",
        "vc": "tasks_run",
        "asr": "tasks_run",
        "gen": "tasks_run",
        "diar": "tasks_run",
    }
    # Registry claims never leak into generic routing.
    for task in (
        "vdes",
        "clon",
        "transcribe_details",
        "align",
        "alignment",
        "batch_transcribe",
        "s2s",
    ):
        assert task not in descriptor["task_routing"]
    assert all(op["serves_tasks"] == [] for op in descriptor["operations"])


def test_dynamic_operations_follow_id_body_shape_and_reachability_rules():
    document = _dynamic_openapi_document()
    normalized = normalize_openapi_contract(document)
    descriptor = compose_version_contract({}, upstream=document)

    assert descriptor["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert descriptor["operation_source"] == "upstream"
    assert len(descriptor["operations"]) == normalized["operation_count"] == 7
    # Sorted paths, fixed method order; operationId derivation strips
    # get_/post_, v1_, and audio_, and the generic route wins by path.
    assert [op["id"] for op in descriptor["operations"]] == [
        "health",
        "speech",
        "speech_live",
        "transcriptions",
        "voices",
        "tasks_run",
        "tasks_unload_models",
    ]
    by_id = {op["id"]: op for op in descriptor["operations"]}
    assert {op_id: op["body_shape"] for op_id, op in by_id.items()} == {
        "health": "none",
        "speech": "openai-json",
        "speech_live": "raw-pcm",
        "transcriptions": "multipart-form",
        "voices": "none",
        "tasks_run": "tasks-run",
        "tasks_unload_models": "openai-json",
    }
    assert by_id["transcriptions"]["method"] == "POST"
    assert by_id["transcriptions"]["encodings"] == ["multipart/form-data"]
    assert by_id["transcriptions"]["responses"] == ["200"]
    assert by_id["speech_live"]["encodings"] == ["application/octet-stream"]
    for op_id, op in by_id.items():
        assert op["errors"] == "openai-envelope"
        assert op["serves_tasks"] == []
        assert op["provenance"] == "upstream"
        assert op["request_defaults_key"] == "task_defaults"
        if op_id == "health":
            assert op["served"] is False
            assert op["upstream_only"] is True
            assert op["studio_path"] == op["native_path"]
        elif op_id == "tasks_run":
            assert op["served"] is True
            assert op["upstream_only"] is False
            assert op["studio_path"] == TASKS_RUN_ALIAS
        else:
            assert op["served"] is True
            assert op["upstream_only"] is False
            assert op["studio_path"] == op["native_path"]


def test_dynamic_operation_at_a_new_v1_path_is_served_without_a_registry_entry():
    document = {
        "openapi": "3.1.0",
        "info": {"title": "audio.cpp server", "version": "1.0.0"},
        "paths": {
            "/health": {
                "get": {
                    "operationId": "get_v1_health",
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/brand-new": {
                "post": {
                    "operationId": "post_v1_brand_new",
                    "requestBody": {"content": {"application/json": {}}},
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

    descriptor = compose_version_contract({}, upstream=document)
    brand_new = _operation(descriptor, "brand_new")
    assert brand_new["native_path"] == "/v1/brand-new"
    assert brand_new["studio_path"] == "/v1/brand-new"
    assert brand_new["method"] == "POST"
    assert brand_new["served"] is True
    assert brand_new["upstream_only"] is False

    # The predicate accepts any safe /v1 path and never consults a table.
    assert is_native_api_path("/v1/brand-new") is True
    assert is_native_api_path("/v1/anything-new") is True
    assert is_native_api_path("/v1/recipes") is True
    assert is_native_api_path("/audioapi/v1/tasks/run") is False
    assert is_native_api_path("/health") is False
    assert is_native_api_path("/v1/../etc/passwd") is False
    assert is_native_api_path("/v1/brand-new?x=1") is False
    assert is_native_api_path("/v1/brand-new#fragment") is False
    assert is_native_api_path("/v1//brand-new") is False

    health = _operation(descriptor, "health")
    assert health["served"] is False
    assert health["upstream_only"] is True


def test_dynamic_operation_ids_deduplicate_deterministically():
    document = {
        "openapi": "3.1.0",
        "paths": {
            "/v1/audio/speech": {
                "get": {"operationId": "get_v1_audio_speech"},
                "post": {"operationId": "post_v1_audio_speech"},
            },
            "/v1/experimental/widgets": {"get": {}, "post": {}},
            "/v1/tasks/run": {"post": {"operationId": "post_v1_tasks_run"}},
        },
    }

    first = compose_version_contract({}, upstream=document)
    second = compose_version_contract({}, upstream=copy.deepcopy(document))

    assert [op["id"] for op in first["operations"]] == [
        "speech",
        "speech-2",
        "experimental_widgets",
        "experimental_widgets-2",
        "tasks_run",
    ]
    assert first["descriptor_fingerprint"] == second["descriptor_fingerprint"]


def test_dynamic_generic_tasks_run_keeps_its_contractual_id_on_collision():
    document = {
        "openapi": "3.1.0",
        "paths": {
            "/v1/tasks/run": {
                "get": {"operationId": "get_v1_tasks_run"},
                "post": {"operationId": "post_v1_tasks_run"},
            },
        },
    }

    descriptor = compose_version_contract({}, upstream=document)
    by_id = {op["id"]: op for op in descriptor["operations"]}

    assert by_id["tasks_run"]["method"] == "POST"
    assert by_id["tasks_run"]["studio_path"] == TASKS_RUN_ALIAS
    assert by_id["tasks_run"]["served"] is True
    assert by_id["tasks_run-2"]["method"] == "GET"
    assert by_id["tasks_run-2"]["served"] is True
    assert by_id["tasks_run-2"]["upstream_only"] is False
    assert by_id["tasks_run-2"]["studio_path"] == "/v1/tasks/run"


def test_dynamic_operation_ids_fall_back_to_the_path_without_an_operation_id():
    document = {
        "openapi": "3.1.0",
        "paths": {
            "/v1/experimental/gizmos": {"post": {"summary": "no operationId"}},
            "/v1/models/{model_id}/probe": {"get": {}},
            "/v1/tasks/run": {"post": {}},
        },
    }

    descriptor = compose_version_contract({}, upstream=document)

    assert [op["id"] for op in descriptor["operations"]] == [
        "experimental_gizmos",
        "models_probe",
        "tasks_run",
    ]
    assert _operation(descriptor, "models_probe")["native_path"] == "/v1/models/{model_id}/probe"


def test_dynamic_family_routing_matches_openapi_native_paths():
    capabilities = {
        "families": ["omnivoice", "qwen3_asr", "future_family", "unknown_family"],
        "family_tasks": {
            "omnivoice": ["tts"],
            "qwen3_asr": ["asr"],
            "future_family": ["gen"],
            "unknown_family": ["align"],
        },
        "family_endpoints": {
            "omnivoice": ["/v1/audio/speech"],
            "qwen3_asr": ["/v1/audio/transcriptions"],
            "future_family": ["/v1/tasks/run"],
            "unknown_family": ["/v1/audio/alignments"],
        },
    }

    descriptor = compose_version_contract(capabilities, upstream=_dynamic_openapi_document())

    assert descriptor["task_routing"] == {
        "tts": "tasks_run",
        "asr": "tasks_run",
        "gen": "tasks_run",
        "align": "tasks_run",
    }
    omnivoice = descriptor["family_routing"]["omnivoice"]
    assert omnivoice["operation_id"] == "speech"
    assert omnivoice["studio_path"] == "/v1/audio/speech"
    assert omnivoice["request_defaults_key"] == "task_defaults"
    assert omnivoice["tasks"] == ["tts"]
    assert omnivoice["endpoints"] == ["/v1/audio/speech"]
    assert descriptor["family_routing"]["qwen3_asr"]["operation_id"] == "transcriptions"
    future = descriptor["family_routing"]["future_family"]
    assert future["operation_id"] == "tasks_run"
    assert future["studio_path"] == TASKS_RUN_ALIAS
    # A family endpoint the document omits keeps its tasks/endpoints but gets no
    # operation fields and is reported as drift.
    unknown = descriptor["family_routing"]["unknown_family"]
    assert unknown["tasks"] == ["align"]
    assert unknown["endpoints"] == ["/v1/audio/alignments"]
    assert "operation_id" not in unknown
    assert "studio_path" not in unknown
    assert "request_defaults_key" not in unknown
    assert any("/v1/audio/alignments" in warning for warning in descriptor["drift_warnings"])


def test_dynamic_family_routing_still_executes_through_tasks_run():
    descriptor = compose_version_contract(
        {
            "families": ["omnivoice"],
            "family_tasks": {"omnivoice": ["tts"]},
            "family_endpoints": {"omnivoice": ["/v1/audio/speech"]},
        },
        upstream=_dynamic_openapi_document(),
    )

    composed = compose_model_contract(
        descriptor,
        family="omnivoice",
        task="tts",
        inspection={"preferred_api_endpoint": "/v1/audio/speech"},
        family_endpoints=["/v1/audio/speech"],
    )

    assert composed["operation_id"] == "tasks_run"
    assert composed["api_endpoint"] == "/v1/tasks/run"
    assert composed["native_path"] == "/v1/tasks/run"
    assert composed["studio_path"] == TASKS_RUN_ALIAS
    assert composed["body_shape"] == "tasks-run"
    assert composed["upstream_only"] is False
    assert composed["errors"] == "openai-envelope"
    assert composed["encodings"] == ["application/json"]
    assert composed["responses"] == ["200"]
    assert descriptor["family_routing"]["omnivoice"]["operation_id"] == "speech"


def _generic_execution_descriptor() -> dict:
    return compose_version_contract(
        {
            "families": ["omnivoice"],
            "family_tasks": {"omnivoice": ["tts", "vc"]},
        },
        upstream={"openapi": _openapi_document(), "schema": OPENAPI_CONTRACT_SCHEMA},
    )


def test_compose_model_contract_ignores_specialized_endpoints():
    descriptor = _generic_execution_descriptor()
    generic_operation = _operation(descriptor, "tasks_run")

    composed = compose_model_contract(
        descriptor,
        family="omnivoice",
        task="tts",
        inspection={
            "family": "omnivoice",
            "preferred_api_endpoint": "/v1/audio/speech",
            "tasks": [{"task": "tts", "preferred_api_endpoint": "/v1/audio/speech"}],
            "instructions_policy": "soft_tags",
            "instructions_vocabulary": ["calm", "bright"],
        },
        family_endpoints=["/v1/audio/transcriptions"],
        family_policy="caption_option",
        spec={"preferred_api_endpoint": "/v1/audio/speech"},
    )

    assert composed["operation_id"] == "tasks_run"
    assert composed["api_endpoint"] == "/v1/tasks/run"
    assert composed["native_path"] == "/v1/tasks/run"
    assert composed["studio_path"] == TASKS_RUN_ALIAS
    assert composed["body_shape"] == "tasks-run"
    assert composed["request_defaults_key"] == "task_defaults"
    assert composed["upstream_only"] is False
    assert composed["endpoint_provenance"] == "upstream-generic"
    assert composed["encodings"] == generic_operation["encodings"]
    assert composed["responses"] == generic_operation["responses"]
    assert composed["instructions_policy"] == "soft_tags"
    assert composed["instructions_policy_source"] == "engine"
    assert composed["instructions_vocabulary"] == ["calm", "bright"]


def test_compose_model_contract_defaults_to_generic_transport_without_a_descriptor():
    composed = compose_model_contract(
        None, task="tts", declared_option_keys=["instructions", "temperature"]
    )

    assert composed["operation_id"] == "tasks_run"
    assert composed["api_endpoint"] == "/v1/tasks/run"
    assert composed["studio_path"] == TASKS_RUN_ALIAS
    assert composed["body_shape"] == "tasks-run"
    assert composed["endpoint_provenance"] == "upstream-generic"
    assert composed["instructions_policy"] == "openai_instruct"
    assert composed["instructions_policy_source"] == "engine_options"


def test_build_request_policy_uses_tasks_run_for_every_task():
    descriptor = _generic_execution_descriptor()
    active_version = {
        "contract": descriptor,
        "capabilities": {
            "family_endpoints": {"omnivoice": ["/v1/audio/speech"]},
            "family_policies": {"omnivoice": "caption_option"},
        },
    }

    policy = build_request_policy(
        task="tts",
        family="omnivoice",
        inspection={"family": "omnivoice", "preferred_api_endpoint": "/v1/audio/speech"},
        active_version=active_version,
    )

    assert policy["operation_id"] == "tasks_run"
    assert policy["body_shape"] == "tasks-run"
    assert policy["studio_path"] == TASKS_RUN_ALIAS
    assert policy["api_endpoint"] == "/v1/tasks/run"
    assert policy["request_defaults_key"] == "task_defaults"
    assert policy["endpoint_provenance"] == "upstream-generic"
    assert policy["encodings"] == ["application/json"]


# ---------------------------------------------------------------------------
# Dynamic operation schema metadata
# ---------------------------------------------------------------------------


def _task_run_paths() -> dict:
    """Minimal documented generic route so a fixture is composable."""
    return {
        "/v1/tasks/run": {
            "post": {
                "operationId": "post_v1_tasks_run",
                "requestBody": {"content": {"application/json": {}}},
                "responses": {"200": {"content": {"application/json": {}}}},
            }
        }
    }


def _schema_metadata_document() -> dict:
    """Refs, ``oneOf``/``allOf`` request variants, SSE refs, JSON 200 response."""
    return {
        "openapi": "3.1.0",
        "info": {"title": "audio.cpp server", "version": "1.0.0"},
        "paths": {
            "/v1/tasks/run": {
                "post": {
                    "operationId": "post_v1_tasks_run",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/RunRequest"}
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/RunResult"}
                                },
                                "text/event-stream": {"schema": {"type": "string"}},
                            }
                        }
                    },
                    "x-sse-events": [
                        {"$ref": "#/components/schemas/TaskStreamEvent"},
                        {"$ref": "#/components/schemas/StreamError"},
                        {"$ref": "#/components/schemas/TaskStreamEvent"},
                        {"title": "InlineDelta", "type": "object"},
                        {"type": "object"},
                    ],
                }
            },
            "/v1/models": {
                "get": {
                    "operationId": "get_v1_models",
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
        },
        "components": {
            "schemas": {
                "RunRequest": {
                    "oneOf": [
                        {"$ref": "#/components/schemas/NestedRunRequest"},
                        {"$ref": "#/components/schemas/FlatRunRequest"},
                    ]
                },
                "NestedRunRequest": {
                    "type": "object",
                    "properties": {
                        "busy_timeout_ms": {"type": "integer"},
                        "model": {"type": "string"},
                        "request": {"$ref": "#/components/schemas/EmbeddedRequest"},
                    },
                },
                "FlatRunRequest": {
                    "allOf": [
                        {"$ref": "#/components/schemas/FlatRunBase"},
                        {
                            "type": "object",
                            "properties": {
                                "input": {"type": "object"},
                                "task": {"type": "string"},
                            },
                        },
                    ]
                },
                "FlatRunBase": {
                    "type": "object",
                    "properties": {"model": {"type": "string"}},
                },
                "EmbeddedRequest": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
                "RunResult": {
                    "type": "object",
                    "properties": {"result": {"type": "object"}},
                },
                "TaskStreamEvent": {"type": "object"},
                "StreamError": {"type": "object"},
            }
        },
    }


def _degraded_schema_document() -> dict:
    """Missing refs, a cyclic pair, and malformed variants for degradation."""
    return {
        "openapi": "3.1.0",
        "paths": {
            **_task_run_paths(),
            "/v1/models": {
                "get": {
                    "operationId": "get_v1_models",
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/audio/speech": {
                "post": {
                    "operationId": "post_v1_audio_speech",
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/DoesNotExist"}
                            }
                        }
                    },
                    "responses": {"200": {"content": {"application/json": {}}}},
                }
            },
            "/v1/experimental/cyclic": {
                "post": {
                    "operationId": "post_v1_experimental_cyclic",
                    "requestBody": {
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/CycleA"}}
                        }
                    },
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/CycleA"}
                                }
                            }
                        }
                    },
                    "x-sse-events": [
                        {"$ref": "#/components/schemas/CycleA"},
                        "not-a-schema",
                        {"title": "InlineEvent", "type": "object"},
                        {},
                    ],
                }
            },
            "/v1/experimental/malformed": {
                "post": {
                    "operationId": "post_v1_experimental_malformed",
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "oneOf": [
                                        {"$ref": "#/components/schemas/DoesNotExist"},
                                        "not-a-schema",
                                        {"type": "object", "properties": "not-a-map"},
                                        {"type": "string"},
                                        {
                                            "type": "object",
                                            "properties": {"kept": {"type": "string"}},
                                        },
                                    ]
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    }
                                }
                            }
                        }
                    },
                }
            },
        },
        "components": {
            "schemas": {
                "CycleA": {"allOf": [{"$ref": "#/components/schemas/CycleB"}]},
                "CycleB": {"oneOf": [{"$ref": "#/components/schemas/CycleA"}]},
            }
        },
    }


def _media_preference_document() -> dict:
    """Media-type selection: JSON wins over the first media type when present."""
    return {
        "openapi": "3.1.0",
        "paths": {
            **_task_run_paths(),
            "/v1/audio/speech": {
                "post": {
                    "operationId": "post_v1_audio_speech",
                    "responses": {
                        "200": {
                            "content": {
                                "audio/wav": {"schema": {"type": "string", "format": "binary"}}
                            }
                        }
                    },
                }
            },
            "/v1/audio/transcriptions": {
                "post": {
                    "operationId": "post_v1_audio_transcriptions",
                    "requestBody": {
                        "content": {
                            "multipart/form-data": {
                                "schema": {"$ref": "#/components/schemas/TranscriptionForm"}
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "content": {
                                "application/octet-stream": {"schema": {"type": "string"}},
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Transcript"}
                                },
                            }
                        }
                    },
                }
            },
            "/v1/experimental/widgets": {
                "post": {
                    "operationId": "createWidget",
                    "requestBody": {
                        "content": {
                            "*/*": {
                                "schema": {
                                    "type": "object",
                                    "properties": {"discarded": {"type": "string"}},
                                }
                            },
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/WidgetRequest"}
                            },
                        }
                    },
                    "responses": {
                        "201": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {"id": {"type": "string"}},
                                    }
                                }
                            }
                        }
                    },
                }
            },
        },
        "components": {
            "schemas": {
                "TranscriptionForm": {
                    "type": "object",
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "model": {"type": "string"},
                    },
                },
                "Transcript": {"type": "object", "properties": {"text": {"type": "string"}}},
                "WidgetRequest": {"type": "object", "properties": {"name": {"type": "string"}}},
            }
        },
    }


def test_dynamic_operation_rows_expose_schema_metadata():
    descriptor = compose_version_contract({}, upstream=_schema_metadata_document())
    tasks_run = _operation(descriptor, "tasks_run")

    assert tasks_run["request_schema"] == {"$ref": "#/components/schemas/RunRequest"}
    assert "properties" not in tasks_run["request_schema"]
    assert tasks_run["request_fields"] == [
        "busy_timeout_ms",
        "input",
        "model",
        "request",
        "task",
    ]
    assert tasks_run["request_envelope_fields"] == ["busy_timeout_ms", "model", "request"]
    assert tasks_run["sse_events"] == [
        "TaskStreamEvent",
        "StreamError",
        "InlineDelta",
        "inline",
    ]
    assert tasks_run["response_schema"] == {"$ref": "#/components/schemas/RunResult"}
    assert descriptor["upstream_openapi"]["schemas"]["RunRequest"] == {
        "oneOf": [
            {"$ref": "#/components/schemas/NestedRunRequest"},
            {"$ref": "#/components/schemas/FlatRunRequest"},
        ]
    }

    models = _operation(descriptor, "models")
    assert models["request_schema"] is None
    assert models["request_fields"] == []
    assert models["request_envelope_fields"] == []
    assert models["sse_events"] == []
    assert models["response_schema"] is None

    assert all(set(_SCHEMA_METADATA_FIELDS) <= set(op) for op in descriptor["operations"])
    json.dumps(descriptor["operations"])


def test_dynamic_operation_schema_metadata_degrades_gracefully():
    descriptor = compose_version_contract({}, upstream=_degraded_schema_document())

    models = _operation(descriptor, "models")
    assert models["request_schema"] is None
    assert models["request_fields"] == []

    speech = _operation(descriptor, "speech")
    assert speech["request_schema"] == {"$ref": "#/components/schemas/DoesNotExist"}
    assert speech["request_fields"] == []
    assert speech["request_envelope_fields"] == []

    cyclic = _operation(descriptor, "experimental_cyclic")
    assert cyclic["request_schema"] == {"$ref": "#/components/schemas/CycleA"}
    assert cyclic["response_schema"] == {"$ref": "#/components/schemas/CycleA"}
    assert cyclic["request_fields"] == []
    assert cyclic["request_envelope_fields"] == []
    assert cyclic["sse_events"] == ["CycleA", "InlineEvent", "inline"]

    malformed = _operation(descriptor, "experimental_malformed")
    assert malformed["request_fields"] == ["kept"]
    assert malformed["request_envelope_fields"] == []
    assert malformed["response_schema"] == {
        "type": "array",
        "items": {"type": "string"},
    }

    json.dumps(descriptor["operations"])


def test_dynamic_operation_schemas_keep_refs_and_prefer_json_media():
    descriptor = compose_version_contract({}, upstream=_media_preference_document())

    transcriptions = _operation(descriptor, "transcriptions")
    assert transcriptions["request_schema"] == {"$ref": "#/components/schemas/TranscriptionForm"}
    assert transcriptions["request_fields"] == ["file", "model"]
    assert transcriptions["response_schema"] == {"$ref": "#/components/schemas/Transcript"}

    widgets = _operation(descriptor, "createWidget")
    assert widgets["request_schema"] == {"$ref": "#/components/schemas/WidgetRequest"}
    assert widgets["request_fields"] == ["name"]
    assert widgets["response_schema"] == {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    }

    speech = _operation(descriptor, "speech")
    assert speech["response_schema"] == {"type": "string", "format": "binary"}
    assert speech["request_schema"] is None
    assert speech["request_fields"] == []


# ---------------------------------------------------------------------------
# Status and contract surfaces
# ---------------------------------------------------------------------------


@pytest.fixture
def store(client, monkeypatch, tmp_path):
    from backend import data_store

    isolated = data_store.DataStore(config_dir=str(tmp_path / "config"))
    monkeypatch.setattr(data_store, "_store", isolated)
    return isolated


def _add_audio_version(store, tmp_path, version: str, **overrides) -> dict:
    binaries = tmp_path / "binaries" / version
    binaries.mkdir(parents=True, exist_ok=True)
    server = binaries / "audiocpp_server"
    cli = binaries / "audiocpp_cli"
    server.write_text("", encoding="utf-8")
    cli.write_text("", encoding="utf-8")
    store.update_engine_build_settings(
        "audio_cpp",
        {
            "tracking_ref": "main",
            "repository_url": "https://github.com/0xShug0/audio.cpp.git",
            "backend": "cpu",
        },
    )
    row = {
        "version": version,
        "server_binary_path": str(server),
        "cli_binary_path": str(cli),
        "repository_source": "audio.cpp",
        **overrides,
    }
    store.add_engine_version("audio_cpp", row)
    store.set_active_engine_version("audio_cpp", version)
    return row


def test_status_reports_the_composed_contract_not_a_live_probe(
    client, store, tmp_path, monkeypatch
):
    _add_audio_version(store, tmp_path, "v0.9.8")
    descriptor = compose_version_contract({}, upstream=_openapi_document(), version="v0.9.8")
    # No file is written; status must read the persisted composed contract.
    assert fetch_upstream_contract({"install_dir": str(tmp_path)}) is None
    monkeypatch.setattr(
        "backend.engines.audio_cpp.service.get_version_entry",
        lambda *_args, **_kwargs: {"contract": descriptor},
    )

    response = client.get("/api/engines/audio_cpp/status")

    assert response.status_code == 200
    data = response.json()
    assert data["upstream_contract_available"] is True
    assert data["contract_error"] is None
    assert data["contract_schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert data["upstream_openapi"] == {
        "schema": "3.1.0",
        "path_count": 6,
        "operation_count": 6,
        "schema_hash": descriptor["upstream_openapi"]["schema_hash"],
    }


def test_status_reports_unavailable_with_the_actionable_message(
    client, store, tmp_path, monkeypatch
):
    _add_audio_version(store, tmp_path, "v0.9.5")
    message = contract_unavailable_message("v0.9.5")
    monkeypatch.setattr(
        "backend.engines.audio_cpp.service.get_version_entry",
        lambda *_args, **_kwargs: {"scan_error": message},
    )

    response = client.get("/api/engines/audio_cpp/status")

    assert response.status_code == 200
    data = response.json()
    assert data["upstream_contract_available"] is False
    assert data["contract_error"] == message
    assert data["upstream_openapi"] is None
    assert data["contract_schema"] is None


def test_status_omits_upstream_openapi_without_a_composed_contract(client, store, tmp_path):
    _add_audio_version(store, tmp_path, "v0.9.5")

    response = client.get("/api/engines/audio_cpp/status")

    assert response.status_code == 200
    data = response.json()
    assert data["upstream_openapi"] is None
    assert data["upstream_contract_available"] is False
    assert "requires v0.9.8+" in data["contract_error"]


def test_contract_endpoint_without_an_active_contract_returns_409(client, store):
    response = client.get("/api/engines/audio_cpp/audio/contract")

    assert response.status_code == 409
    assert "requires v0.9.8+" in response.json()["detail"]


def test_contract_endpoint_returns_the_composed_descriptor(client, store, tmp_path, monkeypatch):
    _add_audio_version(store, tmp_path, "v0.9.8")
    descriptor = compose_version_contract(
        {
            "families": ["omnivoice"],
            "family_tasks": {"omnivoice": ["tts"]},
            "family_endpoints": {"omnivoice": ["/v1/audio/speech"]},
        },
        upstream=_openapi_document(),
        version="v0.9.8",
    )
    monkeypatch.setattr(
        "backend.engines.audio_cpp.service.get_version_entry",
        lambda *_args, **_kwargs: {
            "contract": descriptor,
            "contract_fingerprint": "c" * 64,
            "contract_changed": False,
            "scanned_at": "2026-12-01T00:00:00Z",
        },
    )

    response = client.get("/api/engines/audio_cpp/audio/contract")

    assert response.status_code == 200
    data = response.json()
    assert data["schema"] == DYNAMIC_CONTRACT_SCHEMA
    assert data["engine_version"] == "v0.9.8"
    assert data["contract_fingerprint"] == "c" * 64
    assert data["operation_source"] == "upstream"
    assert data["execution"] == "generic"
    assert data["family_routing"]["omnivoice"]["operation_id"] == "speech"
    assert data["generic_studio_path"] == TASKS_RUN_ALIAS
    assert "tasks_run" in {op["id"] for op in data["operations"]}
