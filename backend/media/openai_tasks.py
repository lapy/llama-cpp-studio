"""OpenAI-style media task endpoints backed by the generic one-shot job runner.

``POST /v1/images/generations`` and ``POST /v1/videos/generations`` either run
a one-shot media job on the model's configured ``media_task_handler`` engine or
leave the request for the existing plain-forward path (a native serving engine
keeps receiving those routes unchanged).

Everything here is manifest-driven: kind -> endpoint mapping, presets, allowed
GPU profiles, prompt limits and tunable parameters come from the selected
handler's ``one_shot_jobs`` declaration.  No engine ID is named in this module.

Configuration lives at the top level of the model config (beside ``engine``):

* ``media_task_handler``: engine id with a ``one_shot_jobs`` manifest; empty or
  absent means plain-forward.
* ``media_task_presets``: optional ``{kind_id: preset_id}`` overrides.
* ``media_task_gpu_profiles``: optional ``{kind_id: gpu_profile_id}`` overrides.

Save-time validation lives in :func:`validate_media_task_config`; execution
re-resolves the same declarations and reports stale/invalid configuration as
HTTP 503 ``media_task_misconfigured`` instead of crashing or forwarding.

Request/response contract (both endpoints):

* Body: JSON object with required ``prompt``; declared manifest parameters are
  forwarded to ``params``; ``seconds`` maps to a declared ``duration`` and a
  video ``size`` of ``WIDTHxHEIGHT`` maps to a declared ``aspect_ratio`` choice.
  ``ref_asset_ids`` passes through. ``n`` must be 1. ``response_format`` is
  ``"url"`` (default) or ``"b64_json"``; other fields are ignored.
* Success (HTTP 200): ``{created, data: [{url} | {b64_json}], model, job_id,
  media_meta}``. ``url`` is the stored relative ``job["artifact_url"]``
  (``/api/media/artifacts/<job_id>``, served by the management origin); clients
  using the native proxy origin must resolve it against the Studio management
  origin or ask for ``b64_json``.
* Errors: 400 ``media_task_invalid_request`` (invalid JSON/prompt/params,
  including manifest-bound failures forwarded from the job service as 422 with
  the same code); 400 ``media_task_n_unsupported`` for ``n > 1``; 503
  ``media_task_misconfigured`` for a stale handler/preset/GPU profile; 503
  ``media_task_unavailable`` when the handler capability is not ready; 502
  ``media_task_failed`` carrying ``job_id`` for failed/cancelled jobs; 504
  ``media_task_timeout`` carrying ``job_id`` when the manifest timeout plus
  headroom expires first.
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from fastapi import HTTPException
from pydantic import ValidationError

from backend.concurrency import run_blocking
from backend.data_store import get_store, resolve_model_id
from backend.media.contracts import MediaJobCreate, is_terminal_status
from backend.media.manifest import (
    JobManifestRegistry,
    ManifestError,
    MediaEngineManifest,
    PresetSelection,
    default_manifest_registry,
)
from backend.media.service import get_media_service
from backend.models.config import (
    MEDIA_TASK_DEFAULTS_KEY,
    MEDIA_TASK_GPU_PROFILES_KEY,
    MEDIA_TASK_HANDLER_KEY,
    MEDIA_TASK_PRESETS_KEY,
    MEDIA_TASK_REFERENCE_LIMIT_KEY,
    MediaTaskConfigError,
    effective_model_config_from_raw,
)

#: The only OpenAI-style media endpoints this integration exposes.
KIND_ENDPOINTS: dict[str, str] = {
    "image": "/v1/images/generations",
    "video": "/v1/videos/generations",
}
ENDPOINT_KINDS: dict[str, str] = {endpoint: kind for kind, endpoint in KIND_ENDPOINTS.items()}
#: Also available under the historical private name used by the dataplane.
TASK_ENDPOINT_KINDS = ENDPOINT_KINDS

#: Added to the manifest job timeout before a request reports HTTP 504.
MEDIA_TASK_WAIT_HEADROOM_SECONDS = 60.0

#: Body fields owned by the endpoint contract; never forwarded as parameters.
_SYSTEM_BODY_KEYS = frozenset({"model", "prompt", "n", "response_format", "ref_asset_ids"})
_SIZE_PATTERN = re.compile(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$")
_RATIO_CHOICE_PATTERN = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*$")
_ASPECT_RATIO_TOLERANCE = 0.02


class MediaTaskError(Exception):
    """Typed failure for a handled media task request."""

    def __init__(
        self,
        status_code: int,
        code: str,
        error: str,
        *,
        detail: Any = None,
        job_id: Optional[str] = None,
    ) -> None:
        super().__init__(error)
        self.status_code = int(status_code)
        self.code = code
        self.error = error
        self.detail = detail
        self.job_id = job_id

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"error": self.error, "code": self.code}
        if self.detail is not None:
            body["detail"] = self.detail
        if self.job_id is not None:
            body["job_id"] = self.job_id
        return body


@dataclass(frozen=True)
class MediaTaskOutcome:
    """What the native dataplane should write back for a handled request."""

    status_code: int
    payload: dict[str, Any]
    code: str = ""


@dataclass(frozen=True)
class MediaTaskPlan:
    """Resolved handler/preset/profile selection for one endpoint kind."""

    model_id: str
    requested_model: str
    handler_engine_id: str
    kind: str
    preset_id: str
    gpu_profile: str
    selection: PresetSelection
    timeout_seconds: int
    prompt_max_length: int
    defaults: Mapping[str, Any]
    reference_limit: Optional[int]


@dataclass(frozen=True)
class MediaTaskRequest:
    """Validated OpenAI request mapped onto a generic media job."""

    job: MediaJobCreate
    response_format: str = "url"


# --------------------------------------------------------------------------- #
# Engine descriptor signal (GET /api/engines)
# --------------------------------------------------------------------------- #


def media_task_kinds_descriptor(manifest: MediaEngineManifest) -> list[dict[str, Any]]:
    """Declared handler kinds/presets/GPU profiles for the model-config UI."""
    rows: list[dict[str, Any]] = []
    for kind_id in manifest.kind_ids():
        endpoint = KIND_ENDPOINTS.get(kind_id)
        if endpoint is None:
            # Only endpoint-mappable kinds are offered; other declared kinds are
            # skipped gracefully.
            continue
        kind = manifest.kind(kind_id)
        raw_presets = kind.get("presets")
        presets: list[dict[str, str]] = []
        profile_ids: list[str] = []
        if isinstance(raw_presets, Mapping):
            for preset_id, preset in raw_presets.items():
                if not isinstance(preset, Mapping):
                    continue
                presets.append(
                    {"id": str(preset_id), "label": str(preset.get("label") or preset_id)}
                )
                allowed = preset.get("allowed_gpu_profiles")
                names = allowed if isinstance(allowed, (list, tuple)) else manifest.gpu_profiles
                for name in names:
                    profile_id = str(name)
                    if profile_id in manifest.gpu_profiles and profile_id not in profile_ids:
                        profile_ids.append(profile_id)
        gpu_profiles: list[dict[str, str]] = []
        for profile_id in profile_ids:
            spec = manifest.gpu_profiles.get(profile_id)
            label = spec.get("label") if isinstance(spec, Mapping) else None
            gpu_profiles.append({"id": profile_id, "label": str(label or profile_id)})
        rows.append(
            {
                "id": kind_id,
                "label": str(kind.get("label") or kind_id.replace("_", " ").title()),
                "endpoint": endpoint,
                "presets": presets,
                "gpu_profiles": gpu_profiles,
            }
        )
    return rows


def media_task_descriptor(
    manifest: Optional[MediaEngineManifest],
) -> Optional[dict[str, Any]]:
    """Additive ``GET /api/engines`` fields for one-shot handler engines.

    Returns ``None`` for engines without a ``one_shot_jobs`` manifest so their
    descriptors are byte-for-byte unchanged.
    """
    if manifest is None:
        return None
    return {
        "media_task_handler": True,
        "media_task_kinds": media_task_kinds_descriptor(manifest),
    }


# --------------------------------------------------------------------------- #
# Configuration validation and resolution
# --------------------------------------------------------------------------- #


def _preset_map(handler: MediaEngineManifest, kind_id: str) -> dict[str, Mapping[str, Any]]:
    raw = handler.kind(kind_id).get("presets")
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(preset_id): preset for preset_id, preset in raw.items() if isinstance(preset, Mapping)
    }


def _selection(
    handler: MediaEngineManifest,
    kind_id: str,
    preset_id: str,
    preset: Mapping[str, Any],
) -> PresetSelection:
    return PresetSelection(
        preset_id=preset_id,
        engine=handler,
        kind_id=kind_id,
        kind=handler.kind(kind_id),
        preset=preset,
    )


def validate_media_task_config(
    config: Mapping[str, Any],
    *,
    manifests: Optional[JobManifestRegistry] = None,
) -> None:
    """Validate a normalized media task selection for save-time errors.

    Raises :class:`MediaTaskConfigError` (HTTP 422 from the management API)
    when the handler is not an engine with a ``one_shot_jobs`` manifest, an
    override names an unknown kind, a preset does not belong to the handler for
    that kind, or a GPU profile is not allowed by the chosen preset.  An
    empty/absent handler is valid and means plain-forward.
    """
    if not isinstance(config, Mapping):
        raise MediaTaskConfigError("Model configuration must be an object")
    handler_id = str(config.get(MEDIA_TASK_HANDLER_KEY) or "").strip()
    if not handler_id:
        return
    registry = manifests or default_manifest_registry()
    handler = registry.engine(handler_id)
    if handler is None or not handler.kinds:
        raise MediaTaskConfigError(
            f"media_task_handler {handler_id!r} is not an engine with a one_shot_jobs manifest"
        )
    raw_presets = config.get(MEDIA_TASK_PRESETS_KEY)
    raw_profiles = config.get(MEDIA_TASK_GPU_PROFILES_KEY)
    if raw_presets is not None and not isinstance(raw_presets, Mapping):
        raise MediaTaskConfigError("media_task_presets must be an object mapping kind ids to ids")
    if raw_profiles is not None and not isinstance(raw_profiles, Mapping):
        raise MediaTaskConfigError(
            "media_task_gpu_profiles must be an object mapping kind ids to ids"
        )
    preset_overrides = {str(key): str(value) for key, value in (raw_presets or {}).items()}
    profile_overrides = {str(key): str(value) for key, value in (raw_profiles or {}).items()}
    available_kinds = ", ".join(handler.kind_ids()) or "none"
    selected_kinds = list(dict.fromkeys([*preset_overrides, *profile_overrides])) or list(
        handler.kind_ids()
    )
    selections: list[PresetSelection] = []
    for kind_id in selected_kinds:
        if kind_id not in handler.kinds:
            raise MediaTaskConfigError(
                f"media task kind {kind_id!r} is not declared by handler {handler_id!r}; "
                f"available kinds: {available_kinds}"
            )
        selections.append(
            _validate_kind_selection(handler, kind_id, preset_overrides, profile_overrides)
        )

    raw_defaults = config.get(MEDIA_TASK_DEFAULTS_KEY)
    if raw_defaults is not None and not isinstance(raw_defaults, Mapping):
        raise MediaTaskConfigError("media_task_defaults must be an object of parameter values")
    defaults = {str(key): value for key, value in (raw_defaults or {}).items()}
    raw_limit = config.get(MEDIA_TASK_REFERENCE_LIMIT_KEY)
    if raw_limit is not None and (
        isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 0
    ):
        raise MediaTaskConfigError("media_task_reference_limit must be a non-negative integer")
    from backend.media.command import MediaParamValidationError, validate_job_params

    for selection in selections:
        if defaults:
            try:
                validate_job_params(selection, defaults)
            except MediaParamValidationError as exc:
                details = "; ".join(
                    f"{'.'.join(str(part) for part in item.get('loc', ()))}: {item.get('msg')}"
                    for item in exc.errors
                )
                raise MediaTaskConfigError(
                    f"media_task_defaults are invalid for preset {selection.preset_id!r}: {details}"
                ) from None
        if raw_limit is not None and raw_limit > selection.max_reference_images:
            raise MediaTaskConfigError(
                f"media_task_reference_limit {raw_limit} exceeds preset "
                f"{selection.preset_id!r}'s maximum of {selection.max_reference_images} reference images"
            )


def _validate_kind_selection(
    handler: MediaEngineManifest,
    kind_id: str,
    preset_overrides: Mapping[str, str],
    profile_overrides: Mapping[str, str],
) -> PresetSelection:
    presets = _preset_map(handler, kind_id)
    available_presets = ", ".join(presets) or "none"
    preset_id = str(preset_overrides.get(kind_id) or "").strip()
    if not preset_id:
        preset_id = next(iter(presets), "")
    if not preset_id:
        raise MediaTaskConfigError(
            f"media task kind {kind_id!r} of handler {handler.engine_id!r} declares no preset"
        )
    preset = presets.get(preset_id)
    if preset is None:
        raise MediaTaskConfigError(
            f"media task preset {preset_id!r} is not declared by handler {handler.engine_id!r} "
            f"for kind {kind_id!r}; available presets: {available_presets}"
        )
    allowed = _selection(handler, kind_id, preset_id, preset).allowed_gpu_profiles
    profile_id = str(profile_overrides.get(kind_id) or "").strip()
    if not allowed:
        raise MediaTaskConfigError(
            f"media task preset {preset_id!r} of handler {handler.engine_id!r} "
            "declares no allowed GPU profile"
        )
    if profile_id:
        if profile_id not in allowed or profile_id not in handler.gpu_profiles:
            raise MediaTaskConfigError(
                f"GPU profile {profile_id!r} is not allowed for media task preset "
                f"{preset_id!r} of handler {handler.engine_id!r}; "
                f"allowed: {', '.join(allowed)}"
            )
    elif allowed[0] not in handler.gpu_profiles:
        raise MediaTaskConfigError(
            f"media task preset {preset_id!r} of handler {handler.engine_id!r} allows "
            f"unknown GPU profile {allowed[0]!r}"
        )
    return _selection(handler, kind_id, preset_id, preset)


def _misconfigured(model_id: str, handler_id: str, kind: str, reason: str) -> MediaTaskError:
    return MediaTaskError(
        503,
        "media_task_misconfigured",
        f"Media task handler is misconfigured for model {model_id!r}: {reason}",
        detail={"model_id": model_id, "handler": handler_id, "kind": kind, "reason": reason},
    )


def _find_model_record(
    model_id: str, models: Optional[Iterable[Mapping[str, Any]]]
) -> Optional[Mapping[str, Any]]:
    rows = list(models) if models is not None else list(get_store().list_models() or [])
    for row in rows:
        if isinstance(row, Mapping) and resolve_model_id(row) == model_id:
            return row
    return None


def resolve_media_task(
    model_id: str,
    kind: str,
    *,
    manifests: Optional[JobManifestRegistry] = None,
    models: Optional[Iterable[Mapping[str, Any]]] = None,
    requested_model: str = "",
) -> Optional[MediaTaskPlan]:
    """Resolve the one-shot task selection for ``model_id`` and endpoint ``kind``.

    Returns ``None`` when the model has no media task handler (the caller must
    keep the existing plain-forward path untouched) or when the model is not in
    the catalog.  Raises :class:`MediaTaskError` (HTTP 503
    ``media_task_misconfigured``) for stale or invalid handler selections.
    """
    if kind not in KIND_ENDPOINTS:
        raise MediaTaskError(
            503,
            "media_task_misconfigured",
            f"Unsupported media task kind {kind!r}",
            detail={"kind": kind},
        )
    record = _find_model_record(model_id, models)
    if record is None:
        return None
    config = effective_model_config_from_raw(record.get("config"))
    handler_id = str(config.get(MEDIA_TASK_HANDLER_KEY) or "").strip()
    if not handler_id:
        return None
    registry = manifests or default_manifest_registry()
    handler = registry.engine(handler_id)
    if handler is None or not handler.kinds:
        raise _misconfigured(
            model_id,
            handler_id,
            kind,
            f"media_task_handler {handler_id!r} is not an engine with a one_shot_jobs manifest",
        )
    if kind not in handler.kinds:
        raise _misconfigured(
            model_id,
            handler_id,
            kind,
            f"handler {handler_id!r} does not declare one-shot kind {kind!r}; "
            f"available kinds: {', '.join(handler.kind_ids()) or 'none'}",
        )
    presets = _preset_map(handler, kind)
    preset_overrides = config.get(MEDIA_TASK_PRESETS_KEY)
    preset_overrides = preset_overrides if isinstance(preset_overrides, Mapping) else {}
    preset_id = str(preset_overrides.get(kind) or "").strip()
    if not preset_id:
        preset_id = next(iter(presets), "")
    preset = presets.get(preset_id)
    if preset is None:
        raise _misconfigured(
            model_id,
            handler_id,
            kind,
            f"media task preset {preset_id!r} is not declared by handler {handler_id!r} "
            f"for kind {kind!r}; available presets: {', '.join(presets) or 'none'}",
        )
    selection = _selection(handler, kind, preset_id, preset)
    allowed = selection.allowed_gpu_profiles
    profile_overrides = config.get(MEDIA_TASK_GPU_PROFILES_KEY)
    profile_overrides = profile_overrides if isinstance(profile_overrides, Mapping) else {}
    gpu_profile = str(profile_overrides.get(kind) or "").strip()
    if not gpu_profile:
        gpu_profile = allowed[0] if allowed else ""
    if not gpu_profile:
        raise _misconfigured(
            model_id,
            handler_id,
            kind,
            f"media task preset {preset_id!r} declares no allowed GPU profile",
        )
    if gpu_profile not in allowed:
        raise _misconfigured(
            model_id,
            handler_id,
            kind,
            f"GPU profile {gpu_profile!r} is not allowed for preset {preset_id!r}; "
            f"allowed: {', '.join(allowed) or 'none'}",
        )
    try:
        handler.gpu_profile(gpu_profile)
    except ManifestError as exc:
        raise _misconfigured(model_id, handler_id, kind, str(exc)) from None
    binding = selection.prompt_binding()
    try:
        prompt_max_length = int(binding.get("max_length") or 4000)
    except (TypeError, ValueError):
        prompt_max_length = 4000
    raw_defaults = config.get(MEDIA_TASK_DEFAULTS_KEY)
    declared_parameters = selection.parameters()
    defaults = (
        {str(key): value for key, value in raw_defaults.items() if str(key) in declared_parameters}
        if isinstance(raw_defaults, Mapping)
        else {}
    )
    raw_limit = config.get(MEDIA_TASK_REFERENCE_LIMIT_KEY)
    reference_limit = (
        min(raw_limit, selection.max_reference_images)
        if isinstance(raw_limit, int) and not isinstance(raw_limit, bool) and raw_limit >= 0
        else None
    )
    return MediaTaskPlan(
        model_id=model_id,
        requested_model=str(requested_model or model_id),
        handler_engine_id=handler_id,
        kind=kind,
        preset_id=preset_id,
        gpu_profile=gpu_profile,
        selection=selection,
        timeout_seconds=handler.timeout_seconds,
        prompt_max_length=max(1, prompt_max_length),
        defaults=defaults,
        reference_limit=reference_limit,
    )


# --------------------------------------------------------------------------- #
# OpenAI request -> MediaJobCreate mapping
# --------------------------------------------------------------------------- #


def _invalid(message: str, *, detail: Any = None) -> MediaTaskError:
    return MediaTaskError(400, "media_task_invalid_request", message, detail=detail)


def parse_media_task_body(body: Any) -> dict[str, Any]:
    """Parse an OpenAI-style JSON object body; invalid JSON is a 400."""
    if body is None or body == b"" or body == "":
        raise _invalid("Request body must be a JSON object with a prompt")
    try:
        if isinstance(body, (bytes, bytearray)):
            payload = json.loads(bytes(body).decode("utf-8"))
        elif isinstance(body, str):
            payload = json.loads(body)
        elif isinstance(body, Mapping):
            payload = dict(body)
        else:
            raise ValueError("unsupported body type")
    except (ValueError, UnicodeDecodeError):
        raise _invalid("Request body must be valid JSON") from None
    if not isinstance(payload, dict):
        raise _invalid("Request body must be a JSON object")
    return payload


def aspect_ratio_for_size(size: Any, choices: Iterable[Any]) -> Optional[str]:
    """Map a ``WIDTHxHEIGHT`` size to the matching declared aspect-ratio choice.

    The reduced ratio matches a choice exactly, or within a small relative
    tolerance for nominal labels (``2560x1080`` -> ``21:9``).  Unmatched or
    malformed sizes return ``None`` so the caller ignores ``size``.
    """
    if not isinstance(size, str):
        return None
    match = _SIZE_PATTERN.match(size)
    if match is None:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        return None
    ratio = width / height
    best: Optional[str] = None
    best_error = 0.0
    for choice in choices:
        if not isinstance(choice, str):
            continue
        ratio_match = _RATIO_CHOICE_PATTERN.match(choice)
        if ratio_match is None:
            continue
        choice_width, choice_height = int(ratio_match.group(1)), int(ratio_match.group(2))
        if choice_width <= 0 or choice_height <= 0:
            continue
        if choice_width * height == choice_height * width:
            return choice
        error = abs(ratio - choice_width / choice_height) / (choice_width / choice_height)
        if error <= _ASPECT_RATIO_TOLERANCE and (best is None or error < best_error):
            best, best_error = choice, error
    return best


def _validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    return [
        {
            "loc": [str(part) for part in error.get("loc", ())],
            "msg": str(error.get("msg") or "invalid value"),
            "type": str(error.get("type") or "value_error"),
        }
        for error in exc.errors()
    ]


def map_media_task_request(plan: MediaTaskPlan, body: Any) -> MediaTaskRequest:
    """Map an OpenAI-style body onto ``MediaJobCreate`` for the resolved preset."""
    payload = parse_media_task_body(body)

    raw_n = payload.get("n", 1)
    if raw_n is None:
        raw_n = 1
    if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1:
        raise _invalid("n must be a positive integer")
    if raw_n != 1:
        raise MediaTaskError(
            400,
            "media_task_n_unsupported",
            "Only n=1 is supported by the media task endpoints",
            detail={"n": raw_n},
        )

    response_format = payload.get("response_format", "url")
    if response_format is None:
        response_format = "url"
    if not isinstance(response_format, str) or response_format not in ("url", "b64_json"):
        raise _invalid("response_format must be 'url' or 'b64_json'")

    prompt = payload.get("prompt")
    if not isinstance(prompt, str):
        raise _invalid("prompt is required and must be a non-empty string")
    if not prompt.strip():
        raise _invalid("prompt must not be empty")
    if len(prompt) > plan.prompt_max_length:
        raise _invalid(f"prompt exceeds the {plan.prompt_max_length} character limit")
    if "\x00" in prompt:
        raise _invalid("prompt contains a NUL byte")

    raw_refs = payload.get("ref_asset_ids")
    if raw_refs is None:
        refs: list[Any] = []
    elif isinstance(raw_refs, list):
        refs = raw_refs
    else:
        raise _invalid("ref_asset_ids must be a list of asset id strings")
    if plan.reference_limit is not None and len(refs) > plan.reference_limit:
        raise _invalid(
            f"ref_asset_ids has {len(refs)} entries; this model allows at most "
            f"{plan.reference_limit} reference image(s)"
        )

    parameters = plan.selection.parameters()
    declared = {str(key) for key in parameters}
    params: dict[str, Any] = dict(plan.defaults)
    for key in parameters:
        name = str(key)
        if name in _SYSTEM_BODY_KEYS or name not in payload:
            continue
        params[name] = payload[name]

    # OpenAI video APIs use ``seconds``; the manifest parameter is ``duration``.
    if "duration" in declared and "duration" not in payload and "seconds" in payload:
        params["duration"] = payload["seconds"]

    # OpenAI video APIs use ``size``; map it to the declared aspect-ratio enum
    # only when the manifest has no ``size`` parameter of its own.
    if (
        plan.kind == "video"
        and "aspect_ratio" in declared
        and "size" not in declared
        and "aspect_ratio" not in payload
    ):
        aspect_spec = parameters.get("aspect_ratio")
        choices = aspect_spec.get("choices") if isinstance(aspect_spec, Mapping) else ()
        choice = aspect_ratio_for_size(payload.get("size"), choices or ())
        if choice is not None:
            params["aspect_ratio"] = choice

    try:
        job = MediaJobCreate(
            preset_id=plan.preset_id,
            gpu_profile=plan.gpu_profile,
            prompt=prompt,
            ref_asset_ids=refs,
            params=params,
        )
    except ValidationError as exc:
        errors = _validation_errors(exc)
        summary = "; ".join(f"{'.'.join(item['loc'])}: {item['msg']}" for item in errors)
        raise _invalid(f"Invalid media task request: {summary}", detail=errors) from None
    return MediaTaskRequest(job=job, response_format=response_format)


# --------------------------------------------------------------------------- #
# Execution and error mapping
# --------------------------------------------------------------------------- #


def _detail_message(detail: Any) -> str:
    if isinstance(detail, Mapping):
        message = detail.get("message") or detail.get("error")
        if message:
            return str(message)
    if isinstance(detail, list):
        parts: list[str] = []
        for item in detail:
            if isinstance(item, Mapping):
                loc = ".".join(str(part) for part in item.get("loc", ()) or ())
                msg = str(item.get("msg") or item.get("message") or item)
                parts.append(f"{loc}: {msg}" if loc else msg)
            else:
                parts.append(str(item))
        if parts:
            return "; ".join(parts)
    return str(detail)


def _error_from_service(exc: HTTPException) -> MediaTaskError:
    status = int(exc.status_code)
    detail = exc.detail
    message = _detail_message(detail)
    if status == 422:
        return MediaTaskError(
            422,
            "media_task_invalid_request",
            f"Invalid media task request: {message}",
            detail=detail,
        )
    if 400 <= status < 500:
        return MediaTaskError(status, "media_task_invalid_request", message, detail=detail)
    if status == 503:
        return MediaTaskError(503, "media_task_unavailable", message, detail=detail)
    return MediaTaskError(502, "media_task_failed", message, detail=detail)


def _read_artifact_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


async def _artifact_b64(service: Any, job_id: str) -> str:
    try:
        path, _mime_type = await service.artifact_response(job_id)
    except HTTPException as exc:
        raise MediaTaskError(
            502,
            "media_task_failed",
            _detail_message(exc.detail),
            job_id=job_id,
        ) from None
    try:
        raw = await run_blocking(_read_artifact_bytes, str(path))
    except OSError as exc:
        raise MediaTaskError(
            502,
            "media_task_failed",
            f"Could not read the media artifact: {exc}",
            job_id=job_id,
        ) from None
    return base64.b64encode(raw).decode("ascii")


def _outcome(error: MediaTaskError) -> MediaTaskOutcome:
    return MediaTaskOutcome(error.status_code, error.payload(), error.code)


async def run_openai_media_task(
    *,
    kind: str,
    model_id: str,
    body: Any,
    requested_model: str = "",
    service: Any = None,
    manifests: Optional[JobManifestRegistry] = None,
    models: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Optional[MediaTaskOutcome]:
    """Run a one-shot media task for an OpenAI-style request.

    Returns ``None`` when the resolved model has no ``media_task_handler``: the
    caller must then run the existing plain-forward path unchanged.  Every
    handled request returns an outcome (success or typed error JSON).
    """
    try:
        plan = resolve_media_task(
            model_id,
            kind,
            manifests=manifests,
            models=models,
            requested_model=requested_model,
        )
        if plan is None:
            return None
        mapped = map_media_task_request(plan, body)
        task_service = service if service is not None else get_media_service()
        try:
            job = await task_service.create_job(mapped.job)
        except HTTPException as exc:
            raise _error_from_service(exc) from None
        job_id = str((job or {}).get("id") or "")
        if not job_id:
            raise MediaTaskError(502, "media_task_failed", "Media job was not created")
        timeout = float(plan.timeout_seconds) + MEDIA_TASK_WAIT_HEADROOM_SECONDS
        final = await task_service.wait_for_job(job_id, timeout=timeout)
        if final is None:
            raise MediaTaskError(
                502,
                "media_task_failed",
                "Media job disappeared before completion",
                job_id=job_id,
            )
        status = str(final.get("status") or "")
        if not is_terminal_status(status):
            raise MediaTaskError(
                504,
                "media_task_timeout",
                f"Media job {job_id} did not finish within {int(timeout)} seconds",
                detail={"status": status, "timeout_seconds": timeout},
                job_id=job_id,
            )
        if status != "completed":
            error = str(final.get("error") or f"Media job ended with status {status}")
            raise MediaTaskError(502, "media_task_failed", error, job_id=job_id)
        artifact_url = final.get("artifact_url")
        if not isinstance(artifact_url, str) or not artifact_url:
            raise MediaTaskError(
                502,
                "media_task_failed",
                "Media job completed without an artifact",
                job_id=job_id,
            )
        if mapped.response_format == "b64_json":
            data_entry: dict[str, str] = {"b64_json": await _artifact_b64(task_service, job_id)}
        else:
            data_entry = {"url": artifact_url}
        media_meta = final.get("media_meta")
        if not isinstance(media_meta, Mapping):
            media_meta = {}
        payload = {
            "created": int(time.time()),
            "data": [data_entry],
            "model": plan.requested_model,
            "job_id": job_id,
            "media_meta": dict(media_meta),
        }
        return MediaTaskOutcome(200, payload)
    except MediaTaskError as exc:
        return _outcome(exc)


async def handle_sync_media_route(
    *,
    method: str,
    path: str,
    model_id: str,
    requested_model: str,
    body: Any,
    service: Any = None,
    manifests: Optional[JobManifestRegistry] = None,
    models: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Optional[MediaTaskOutcome]:
    """Run the synchronous image/video-generation route if this is one."""
    kind = TASK_ENDPOINT_KINDS.get(path) if method == "POST" else None
    if kind is None:
        return None
    return await run_openai_media_task(
        kind=kind,
        model_id=model_id,
        requested_model=requested_model,
        body=body,
        service=service,
        manifests=manifests,
        models=models,
    )


__all__ = [
    "ENDPOINT_KINDS",
    "KIND_ENDPOINTS",
    "MEDIA_TASK_WAIT_HEADROOM_SECONDS",
    "TASK_ENDPOINT_KINDS",
    "MediaTaskError",
    "MediaTaskOutcome",
    "MediaTaskPlan",
    "MediaTaskRequest",
    "aspect_ratio_for_size",
    "handle_sync_media_route",
    "map_media_task_request",
    "media_task_descriptor",
    "media_task_kinds_descriptor",
    "parse_media_task_body",
    "resolve_media_task",
    "run_openai_media_task",
    "validate_media_task_config",
]
