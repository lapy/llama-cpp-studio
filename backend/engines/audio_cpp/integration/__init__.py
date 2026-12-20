"""Single-source audio.cpp integration contract (OpenAPI 3.1 only).

- :mod:`constants` — the few Studio-owned transport facts (proxy alias, native
  audio base, launch-owned flags, native-path predicate). There is no operation
  table here; every operation's semantics come from the composed descriptor.
- :mod:`composer` — composes the OpenAPI-derived ``audio-cpp.studio-contract/v1``
  descriptor and raises :class:`AudioContractUnavailable` when a version does not
  publish a usable ``POST /v1/tasks/run``.
- :mod:`upstream_adapter` — discovers and normalizes the OpenAPI 3.1 document
  from audio.cpp#1486 (checkout/install ``server_contract.json`` or
  ``GET /openapi.json``), and reads the live-server surface audio.cpp#1722
  added (``GET /v1/models`` discovery flags and ``GET /health`` identity).
  There is no custom-document or CLI fallback.
"""

from __future__ import annotations

from backend.engines.audio_cpp.integration.composer import (
    AudioContractUnavailable,
    DYNAMIC_CONTRACT_SCHEMA,
    MINIMUM_OPENAPI_ENGINE_VERSION,
    compose_model_contract,
    compose_version_contract,
    contract_unavailable_message,
    normalize_instructions_policy,
    policy_from_declared_options,
)
from backend.engines.audio_cpp.integration.constants import (
    NATIVE_AUDIO_BASE,
    STUDIO_OWNED_FLAGS,
    TASKS_RUN_ALIAS,
    is_native_api_path,
)
from backend.engines.audio_cpp.integration.upstream_adapter import (
    OPENAPI_CONTRACT_SCHEMA,
    fetch_upstream_contract,
    fetch_upstream_health,
    fetch_upstream_models,
    normalize_openapi_contract,
)

__all__ = [
    "DYNAMIC_CONTRACT_SCHEMA",
    "MINIMUM_OPENAPI_ENGINE_VERSION",
    "NATIVE_AUDIO_BASE",
    "OPENAPI_CONTRACT_SCHEMA",
    "STUDIO_OWNED_FLAGS",
    "TASKS_RUN_ALIAS",
    "AudioContractUnavailable",
    "compose_model_contract",
    "compose_version_contract",
    "contract_unavailable_message",
    "fetch_upstream_contract",
    "fetch_upstream_health",
    "fetch_upstream_models",
    "is_native_api_path",
    "normalize_instructions_policy",
    "normalize_openapi_contract",
    "policy_from_declared_options",
]
