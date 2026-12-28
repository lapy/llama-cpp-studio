# Studio documentation

Studio documentation describes the behavior available in the repository's current
implementation. Start with the [project README](../README.md) for installation and a
feature overview.

## Using Studio

- [Setup and overview](../README.md): screenshots, deployment, engine matrix, first-model
  workflow, ports, storage, environment variables, and troubleshooting.
- [Complete feature guide](features.md): every workspace, model acquisition, configuration
  and change review, templates, identity/aliases, runtime actions, audio, proxy policies,
  System tools, backup/history, and benchmarks.
- [API reference](api-reference.md): management endpoints and schemas, native inference
  paths, authorization, request examples, and outcome handling.

## Operating inference

- [Proxy operations](proxy-operations.md): live routing, request history, client keys,
  quotas, streaming, queues/timeouts, process supervision, accounting storage, and
  diagnostic tooling.
- [Engine observability flags](engine-observability-flags.md): which logging and metrics
  flags Studio applies automatically, which log destination/suppression flags it reserves,
  and the per-engine rationale.
- [Runtime architecture](launch-manifests-plan.md): configuration state, launch compilation,
  immutable revisions, per-model and sequential batch application, rollback, and
  reconciliation.
- [Runtime behavior cases](launch-manifests-use-cases.md): concrete save/apply, alias,
  process, failure, and recovery behavior.
- [Audio contract and discovery](audio-cpp-discovery.md): structured metadata,
  task/endpoint selection, typed options, assets/voices, model inspection, and audio
  transport boundaries.
- [Audio codec shim](audio-codec-shim.md): engine-agnostic codec negotiation,
  live Opus/MP3/AAC/FLAC/WebM transcoding, streaming request/response transport,
  capability activation, and limits.
- [audio.cpp engine compatibility](audio-cpp-compatibility.md): validated engine-version
  ceiling, the status/contract fields, known upstream ABI changes, source-build fallback,
  and what "unknown" means.
- [NInfer-All engine](ninfer-all-engine.md): the `.ninfer` format, release-archive
  installation, pinned model catalog with companion artifacts, launch profile, parameter
  discovery, and validation limits.
- [1CatRT engine](1catrt-engine.md): the Rust successor to 1Cat-vLLM, prebuilt SM70
  release archive, `onecat` launch profile and tokenization contract, clap help scan,
  managed caches, and the archived `1cat_vllm` Python line.
- [Generic one-shot media job runner](media-job-runner.md): engine-neutral `onecat video` /
  `onecat image` jobs, the unified Media workspace (Audio / Generate / Gallery), persisted
  audio results, the `one_shot_jobs` manifest and CLI checks, shared GPU leases, durable job
  state, OpenAI-style `/v1/images/generations` and `/v1/videos/generations` routing via a
  model's media task handler, the 4× V100 TP4 real-hardware results, and the
  [validation boundary](media-job-runner-validation.md).
- [1Cat media catalog sync](1cat-media-catalog-sync.md): curated task/model catalog scope
  (video Ref2VA, image INT8, image NVFP4), upstream recipe/profile storage map, pinned
  provenance, step-by-step upstream sync runbook, exclusions (FL2VA/FastH3/Z-Image) and
  hardware-validation boundaries.
- [Project Maya engine](project-maya-engine.md): source setup and required model settings,
  generated JSON config import, the direct Python HTTP launch profile, discovery and
  validation limits.

## Current engineering references

These documents describe the current implementation and are maintained alongside
the code. Treat them as the starting point for engineering and operational work.

- [Remote development stack for agents](agent-dev-stack.md): isolated checkout/state/ports,
  optional GPU selection, SSH and JSON/MCP control, guarded patches/tests/logs/reload,
  checkpoints, rollback, and operation history.
- [Self-contained development image](agent-dev-standalone.md): one app container with
  checkout/state/data in named volumes, SSH/MCP control, and no Docker socket or host OS
  changes.
- [Engineering reference](current-engineering-status.md): module responsibilities,
  persistence/authorization boundaries, operation recovery, quality gates, and validation
  scope.
- [Engine behavior parity inventory](engine-parity-inventory.md): generated routes,
  per-engine operation endpoints, response-shape divergences, settings defaults, and
  hardcoded engine-ID literal sites. Regenerate with
  `python scripts/parity-inventory.py`; `npm run lint:engine-literals` fails when literals
  outside `backend/engines/` grow beyond this committed baseline.
- [Adding an engine (definition-only)](engine-onboarding.md): the YAML onboarding path,
  what startup derives, the acceptance test that enforces it, the static
  mechanism/presentation boundaries, generated-asset refresh commands, and the
  launch-contract checklist (public model name, managed logging/request metadata,
  GPU device selection, recipe wiring, end-to-end tests, hardware smoke) that
  must be completed in the onboarding PR.
- [Feature implementation map](studio-native-refactoring-plan.md): feature-to-source and
  validation coverage map.
- [Frontend standards](frontend-standards.md): frontend accessibility, styling, API
  boundary, component, and validation conventions.
- [Third-party notices](../THIRD_PARTY_NOTICES.md): attribution and licensing information.

## Active delivery plans

These documents track work that is still transitional or awaiting a stated exit
condition. Their "remaining work" sections take precedence over older assessments.

- [Delivery map](delivery-map.md): gains, architecture, compatibility, and remaining work
  for the config-driven engine definitions release.
- [Config-driven engine refactoring plan](config-driven-engine-refactoring-plan.md):
  active requirements, boundaries, and completion criteria for definition-driven engines.
- [Launch manifests plan](launch-manifests-plan.md): active runtime publication and
  reconciliation design; use the runtime behavior cases above for concrete scenarios.

## Verification evidence and history

These are dated records of a particular review, migration, or validation run. They
provide useful evidence but do not override the current references or active plans
above. Check each document's date and commit before relying on its counts or findings.

- [Change inventory](change-inventory.md): the dependent commit series and exact files.
- [Verification evidence](review-verification-evidence.md): commands, totals, and hardware
  coverage limits.
- [Migration notes](engine-definitions-migration-notes.md): upgrade and rollback behavior
  for existing installations.
- Historical assessments and completed campaign/verification records remain in this
  directory for traceability; filenames containing a date describe that dated snapshot,
  not the repository's current status.

The running service supplies interactive management API documentation at `/docs` and its
machine-readable schema at `/openapi.json`. The
[checked-in schema](../frontend/src/api/openapi.json) provides the repository's generated
API contract.
