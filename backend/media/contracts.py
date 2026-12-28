"""Pydantic v2 contracts for the engine-neutral media job runner.

The models mirror the API section of ``docs/media-job-runner.md``.  Manifest
derived response models allow extra fields so engine-declared metadata can
travel to the client untouched.  :class:`MediaJobCreate` additionally accepts
canonical manifest parameter keys as top-level extras beside the explicit
``params`` object.

This module has no dependency on any other ``backend.media`` module, so the
contracts can be imported by routes, the service, the command builder and the
test suite without constructing a store or probing an engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------- #
# Shared literals, status sets and time helpers
# --------------------------------------------------------------------------- #

MediaParamType = Literal["string", "integer", "number", "boolean", "enum"]
MediaOutputMode = Literal["file", "directory"]
MediaOutputKind = Literal["video", "image"]
MediaCheckStatus = Literal["ok", "failed", "skipped"]

MediaJobStatus = Literal[
    "queued",
    "evicting_gpus",
    "running",
    "postprocessing",
    "completed",
    "failed",
    "cancelled",
]
#: Alias kept for callers that import the shorter name.
JobStatus = MediaJobStatus

JOB_STATUSES: tuple[str, ...] = (
    "queued",
    "evicting_gpus",
    "running",
    "postprocessing",
    "completed",
    "failed",
    "cancelled",
)
#: Phases during which the worker owns a process or a GPU lease.
ACTIVE_JOB_STATUSES: tuple[str, ...] = ("evicting_gpus", "running", "postprocessing")
#: Phases after which the job row and its folder are immutable history.
TERMINAL_JOB_STATUSES: tuple[str, ...] = ("completed", "failed", "cancelled")
#: Short aliases for callers that omit the ``_JOB`` segment.
ACTIVE_STATUSES = ACTIVE_JOB_STATUSES
TERMINAL_STATUSES = TERMINAL_JOB_STATUSES

#: Request fields that are never manifest parameter values.
RESERVED_REQUEST_FIELDS: frozenset[str] = frozenset(
    {"preset_id", "gpu_profile", "prompt", "ref_asset_ids"}
)


def utc_now() -> str:
    """Current UTC time as the lexicographically sortable ``...Z`` ISO form."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def format_utc(value: datetime) -> str:
    """Format a datetime in the same ``...Z`` form as :func:`utc_now` (naive = UTC)."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def is_terminal_status(status: Any) -> bool:
    """Whether ``status`` is one of the immutable terminal job phases."""
    return isinstance(status, str) and status in TERMINAL_JOB_STATUSES


#: Standard fields of a progress object and their empty defaults.
PROGRESS_DEFAULTS: dict[str, Any] = {
    "stage": "",
    "step": None,
    "total_steps": None,
    "elapsed_s": 0.0,
    "message": None,
}


def empty_progress(stage: str = "") -> dict[str, Any]:
    """Return a fresh, complete progress payload."""
    return {**PROGRESS_DEFAULTS, "stage": stage}


def normalize_progress(value: Any = None) -> dict[str, Any]:
    """Return a complete progress payload for ``value``.

    Every standard :class:`MediaProgress` field is present (missing ones take
    their defaults) and any extra keys published by the runner are preserved.
    """
    if isinstance(value, BaseModel):
        value = value.model_dump()
    result = empty_progress()
    if isinstance(value, Mapping):
        for key, item in value.items():
            result[key] = item
    if result.get("stage") is None:
        result["stage"] = ""
    return result


# --------------------------------------------------------------------------- #
# Manifest-derived models (presets, capabilities, GPU profiles)
# --------------------------------------------------------------------------- #


class MediaParamSpec(BaseModel):
    """One manifest-declared tunable parameter rendered by the composer."""

    model_config = ConfigDict(extra="allow")

    key: str
    label: str = ""
    type: MediaParamType
    default: Any = None
    choices: list[Any] = Field(default_factory=list)
    min: float | int | None = None
    max: float | int | None = None
    step: float | int | None = None
    description: str = ""
    placeholder: str = ""
    unit: str | None = None


class MediaPromptSpec(BaseModel):
    """Prompt binding declared by the manifest's ``prompt_binding``."""

    model_config = ConfigDict(extra="allow")

    label: str = "Prompt"
    required: bool = True
    max_length: int = Field(default=4000, ge=1)
    placeholder: str = ""


class MediaOutputSpec(BaseModel):
    """Output contract for a preset: a single file or a promoted directory entry."""

    model_config = ConfigDict(extra="allow")

    mode: MediaOutputMode
    artifact: str
    mime_type: str
    media_kind: MediaOutputKind
    pattern: str | None = None


class MediaStage(BaseModel):
    """A manifest-declared progress stage."""

    model_config = ConfigDict(extra="allow")

    id: str
    label: str


class MediaPreset(BaseModel):
    """A composer-selectable one-shot preset from the manifest projection."""

    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    description: str = ""
    kind: str
    kind_label: str = ""
    engine_id: str
    engine_label: str = ""
    subcommand: list[str] = Field(default_factory=list)
    defaults: dict[str, Any] = Field(default_factory=dict)
    params: list[MediaParamSpec] = Field(default_factory=list)
    allowed_gpu_profiles: list[str] = Field(default_factory=list)
    max_reference_images: int = 0
    prompt: MediaPromptSpec = Field(default_factory=MediaPromptSpec)
    output: MediaOutputSpec
    stages: list[MediaStage] = Field(default_factory=list)


class MediaCapabilityCheck(BaseModel):
    """One readiness probe result for an engine."""

    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    status: MediaCheckStatus
    detail: str = ""


class MediaCapabilities(BaseModel):
    """Cached capability-probe result for one engine's one-shot job support."""

    model_config = ConfigDict(extra="allow")

    engine_id: str
    engine_label: str
    ready: bool = False
    probed_at: str | float | None = None
    checks: list[MediaCapabilityCheck] = Field(default_factory=list)
    binary_path: str | None = None
    timeout: float | None = None


class MediaGpuProfile(BaseModel):
    """A manifest GPU profile enriched with live lease state."""

    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    engine_id: str
    devices: list[int] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    safety_floor_mib: int = 0
    evicts: list[str] = Field(default_factory=list)
    leased: bool = False


class MediaPresetsResponse(BaseModel):
    """Body of ``GET /api/media/presets``."""

    model_config = ConfigDict(extra="allow")

    ready: bool
    capabilities: list[MediaCapabilities] = Field(default_factory=list)
    presets: list[MediaPreset] = Field(default_factory=list)
    gpu_profiles: list[MediaGpuProfile] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Assets
# --------------------------------------------------------------------------- #


class MediaAssetResponse(BaseModel):
    """Metadata returned for a content-addressed uploaded asset."""

    model_config = ConfigDict(extra="allow")

    asset_id: str
    url: str
    sha256: str
    mime_type: str
    size: int
    filename: str


# --------------------------------------------------------------------------- #
# Job creation, progress and job responses
# --------------------------------------------------------------------------- #


class MediaJobCreate(BaseModel):
    """Body of ``POST /api/media/jobs``.

    Canonical manifest parameter keys may be supplied either inside ``params``
    or as top-level extras.  :meth:`resolved_request_params` merges the two
    with explicit ``params`` winning on conflicts; request fields
    (``preset_id``, ``gpu_profile``, ``prompt``, ``ref_asset_ids``) are never
    treated as parameter values.  :meth:`to_param_payload` produces the
    persisted ``params`` object: prompt, reference asset IDs and all resolved
    parameter values.
    """

    model_config = ConfigDict(extra="allow")

    preset_id: str = Field(min_length=1, max_length=128)
    gpu_profile: str = Field(min_length=1, max_length=128)
    prompt: str = Field(min_length=1, max_length=4000)
    ref_asset_ids: list[str] = Field(default_factory=list, max_length=9)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ref_asset_ids")
    @classmethod
    def _validate_ref_asset_ids(cls, value: list[str]) -> list[str]:
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("ref_asset_ids must contain non-empty strings")
        return value

    def resolved_request_params(self) -> dict[str, Any]:
        """Return manifest parameter values from top-level extras and ``params``.

        Explicit ``params`` wins over a same-named top-level extra.  Reserved
        request fields are excluded from both sources, so a ``prompt`` inside
        ``params`` can never override the request's prompt.
        """
        extras = {
            key: value
            for key, value in (self.model_extra or {}).items()
            if key not in RESERVED_REQUEST_FIELDS
        }
        explicit = {
            key: value for key, value in self.params.items() if key not in RESERVED_REQUEST_FIELDS
        }
        return {**extras, **explicit}

    def to_param_payload(self) -> dict[str, Any]:
        """Build the persisted ``params`` payload: prompt, refs and parameters."""
        payload: dict[str, Any] = {
            "prompt": self.prompt,
            "ref_asset_ids": list(self.ref_asset_ids),
        }
        payload.update(self.resolved_request_params())
        return payload


class MediaProgress(BaseModel):
    """Latest progress snapshot for a job."""

    model_config = ConfigDict(extra="allow")

    stage: str
    step: int | None = None
    total_steps: int | None = None
    elapsed_s: float = 0.0
    message: str | None = None


class MediaJobResponse(BaseModel):
    """Full job representation returned by the media API.

    Raw database columns (``params_json``, ``progress_json``,
    ``media_meta_json``) are preserved next to their parsed convenience forms.
    ``gpu_profile_label`` is supplied by the service from the manifest; the
    store leaves it ``None``.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    kind: str
    status: MediaJobStatus
    preset_id: str
    engine_id: str
    gpu_profile: str
    gpu_profile_label: str | None = None
    params_json: str
    params: dict[str, Any] = Field(default_factory=dict)
    progress_json: str | None = None
    progress: MediaProgress = Field(default_factory=lambda: MediaProgress(stage=""))
    pid: int | None = None
    pgid: int | None = None
    artifact_path: str | None = None
    artifact_url: str | None = None
    media_meta_json: str | None = None
    media_meta: dict[str, Any] | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    events_url: str


class MediaJobListResponse(BaseModel):
    """Body of ``GET /api/media/jobs`` (newest first)."""

    model_config = ConfigDict(extra="allow")

    items: list[MediaJobResponse] = Field(default_factory=list)
    total: int = 0
    limit: int = 50
    offset: int = 0


__all__ = [
    "ACTIVE_JOB_STATUSES",
    "ACTIVE_STATUSES",
    "JOB_STATUSES",
    "PROGRESS_DEFAULTS",
    "RESERVED_REQUEST_FIELDS",
    "TERMINAL_JOB_STATUSES",
    "TERMINAL_STATUSES",
    "JobStatus",
    "MediaAssetResponse",
    "MediaCapabilities",
    "MediaCapabilityCheck",
    "MediaCheckStatus",
    "MediaGpuProfile",
    "MediaJobCreate",
    "MediaJobListResponse",
    "MediaJobResponse",
    "MediaJobStatus",
    "MediaOutputKind",
    "MediaOutputMode",
    "MediaOutputSpec",
    "MediaParamSpec",
    "MediaParamType",
    "MediaPreset",
    "MediaPresetsResponse",
    "MediaProgress",
    "MediaPromptSpec",
    "MediaStage",
    "empty_progress",
    "format_utc",
    "is_terminal_status",
    "normalize_progress",
    "utc_now",
]
