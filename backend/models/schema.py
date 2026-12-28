"""Versioned model-record normalization helpers."""

from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.engines.registry import (
    ENGINE_REGISTRY,
    get_engine_spec,
    inferred_engines_for_artifact_format,
)
from backend.models.files import normalize_model_files


MODEL_SCHEMA_VERSION = 2

_PIPELINE_TASK_ALIASES = {
    "automatic-speech-recognition": "asr",
    "text-to-speech": "tts",
    "text-to-audio": "gen",
    "audio-to-audio": "s2s",
    "voice-activity-detection": "vad",
    "audio-classification": "audio-classification",
    "text-generation": "text-generation",
    "text2text-generation": "text2text-generation",
    "feature-extraction": "embeddings",
    "sentence-similarity": "embeddings",
}

_TASK_MODALITIES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "asr": (("audio",), ("text", "segments")),
    "tts": (("text", "audio"), ("audio",)),
    "gen": (("text", "audio"), ("audio",)),
    "s2s": (("audio",), ("audio",)),
    "vc": (("audio",), ("audio",)),
    "svc": (("audio",), ("audio",)),
    "clon": (("text", "audio"), ("audio",)),
    "vdes": (("text",), ("audio",)),
    "vad": (("audio",), ("events",)),
    "diar": (("audio",), ("segments",)),
    "sep": (("audio",), ("audio",)),
    "align": (("audio", "text"), ("segments",)),
    "spk": (("audio",), ("embedding",)),
    "pipeline": (("text", "audio"), ("text", "audio", "segments", "events")),
    "text-generation": (("text",), ("text",)),
    "text2text-generation": (("text",), ("text",)),
    "embeddings": (("text",), ("embedding",)),
    "reranking": (("text",), ("score",)),
    "text-to-image": (("text",), ("image",)),
    "text-to-video": (("text", "image"), ("video", "audio")),
}


def _unique_strings(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for value in values:
        item = str(value or "").strip()
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def canonical_task(value: Any) -> str:
    task = str(value or "").strip().lower()
    return _PIPELINE_TASK_ALIASES.get(task, task)


def _tasks_for_record(record: Dict[str, Any]) -> List[str]:
    raw = record.get("tasks")
    if isinstance(raw, (list, tuple, set)):
        tasks = _unique_strings(canonical_task(item) for item in raw)
    else:
        tasks = []
    if not tasks and record.get("task"):
        tasks = _unique_strings([canonical_task(record.get("task"))])
    if not tasks and record.get("pipeline_tag"):
        tasks = _unique_strings([canonical_task(record.get("pipeline_tag"))])
    return tasks


def _modalities_for_tasks(tasks: Iterable[str]) -> Tuple[List[str], List[str]]:
    inputs: List[str] = []
    outputs: List[str] = []
    for task in tasks:
        task_inputs, task_outputs = _TASK_MODALITIES.get(task, ((), ()))
        inputs.extend(task_inputs)
        outputs.extend(task_outputs)
    return _unique_strings(inputs), _unique_strings(outputs)


def _record_format(record: Dict[str, Any]) -> str:
    artifact = record.get("artifact")
    if isinstance(artifact, dict) and artifact.get("format"):
        return str(artifact["format"]).strip().lower()
    return str(record.get("format") or "").strip().lower()


def _default_package_kind(record: Dict[str, Any], artifact_format: str) -> str:
    # R76/R87: which formats an engine stores as a prepared bundle is declared
    # on its spec (`model_compat.prepared_bundle_formats`). The DECLARATION
    # decides for any format it lists; the legacy "record has a family" rule
    # keeps the historical mixed/original behavior for undeclared engines.
    bundle_formats = set()
    spec = get_engine_spec(str(record.get("engine") or ""))
    if spec is not None:
        bundle_formats = {
            str(item).lower()
            for item in (dict(spec.model_compat).get("prepared_bundle_formats") or ())
        }
    if artifact_format in bundle_formats:
        return "prepared_bundle"
    if record.get("family") and artifact_format in {"mixed", "original"}:
        return "prepared_bundle"
    if artifact_format == "ninfer":
        return "single_file"
    if artifact_format == "gguf":
        weight_files = [
            entry
            for entry in normalize_model_files(record.get("files"))
            if entry.get("role") in {"weight", "shard"}
        ]
        return "sharded_bundle" if len(weight_files) > 1 else "single_file"
    if artifact_format == "safetensors":
        return "hf_snapshot"
    return "prepared_bundle" if record.get("local_path") else "unknown"


def compatible_engines_for_record(record: Dict[str, Any]) -> List[str]:
    """Return verified/derivable engine compatibility for a model record.

    Audio compatibility is never inferred from ``safetensors`` alone.  It must be
    explicitly recorded by the curated package installer or local inspection.

    Generic Hugging Face snapshots keep any stored engines and also pick up
    engines later registered for the same artifact format.  Otherwise a model
    saved when only LMDeploy existed would hide vLLM and SGLang forever.
    """
    artifact_format = _record_format(record)
    inferred = inferred_engines_for_artifact_format(artifact_format)

    explicit = record.get("compatible_engines")
    explicit_ids = (
        [item for item in _unique_strings(explicit or []) if item in ENGINE_REGISTRY]
        if isinstance(explicit, (list, tuple, set))
        else []
    )

    artifact = record.get("artifact") if isinstance(record.get("artifact"), dict) else {}
    package_kind = (
        str(artifact.get("package_kind") or record.get("package_kind") or "").strip().lower()
    )
    if not package_kind:
        package_kind = _default_package_kind(record, artifact_format)

    if package_kind in {"prepared_bundle", "builtin", "media_bundle"}:
        return explicit_ids

    return _unique_strings([*explicit_ids, *inferred])


def normalize_model_record(model: Dict[str, Any]) -> Dict[str, Any]:
    """Return a schema-v2 record with source, artifact, and compatibility filled in."""
    record = copy.deepcopy(model if isinstance(model, dict) else {})
    record["schema_version"] = MODEL_SCHEMA_VERSION

    source = record.get("source")
    if not isinstance(source, dict):
        source = {}
    source = dict(source)
    if not source.get("provider") and record.get("huggingface_id"):
        source["provider"] = "huggingface"
    if not source.get("id") and record.get("huggingface_id"):
        source["id"] = record["huggingface_id"]
    if source:
        record["source"] = source

    artifact_format = _record_format(record)
    if artifact_format in {"gguf", "safetensors", "ninfer"}:
        record["files"] = normalize_model_files(record.get("files"))
    artifact = record.get("artifact")
    if not isinstance(artifact, dict):
        artifact = {}
    artifact = dict(artifact)
    if artifact_format:
        artifact.setdefault("format", artifact_format)
    package_kind = _default_package_kind(record, artifact_format)
    if artifact_format == "gguf":
        artifact["package_kind"] = package_kind
    else:
        artifact.setdefault("package_kind", package_kind)
    local_path = record.get("local_path")
    if local_path:
        artifact.setdefault("path", local_path)
    if record.get("file_size") is not None:
        artifact.setdefault("size", record.get("file_size"))
    record["artifact"] = artifact

    tasks = _tasks_for_record(record)
    if tasks:
        record["tasks"] = tasks
        record.setdefault("task", tasks[0])

    existing_inputs = record.get("input_modalities")
    existing_outputs = record.get("output_modalities")
    derived_inputs, derived_outputs = _modalities_for_tasks(tasks)
    record["input_modalities"] = _unique_strings(
        existing_inputs if isinstance(existing_inputs, list) else derived_inputs
    )
    record["output_modalities"] = _unique_strings(
        existing_outputs if isinstance(existing_outputs, list) else derived_outputs
    )

    compatible = compatible_engines_for_record(record)
    record["compatible_engines"] = compatible
    return record
