# Studio engineering reference

Studio runs a modular Python management service, Vue workspace, native inference dataplane, and supervised engine processes. The reference below describes the implementation boundaries and validation tools.

## Source map

| Area                                                     | Principal implementation                                                  |
| -------------------------------------------------------- | ------------------------------------------------------------------------- |
| Application lifecycle, API registration, static frontend | `backend/main.py`                                                         |
| Engine capability registry                               | `backend/engines/registry.py`                                             |
| Engine-specific installers, scanners, activation         | `backend/engines/` and engine route modules                               |
| Model acquisition, files, configuration, actions         | `backend/routes/models.py`, `backend/model_catalog/`, `backend/services/` |
| Model configuration normalization and templates          | `backend/models/config.py`, `backend/model_config_templates.py`           |
| Native proxy/routing/process ownership                   | `backend/proxy/studio/manager.py`, `dataplane.py`, `registry.py`          |
| GPU admission, estimates and per-device preflight         | `backend/proxy/studio/vram.py`, `vram_estimates.py`                       |
| Shared GPU lease coordinator                              | `backend/proxy/studio/leases.py`; resident integration in `registry.py`, `dataplane.py`, `backend/proxy/launch_spec.py` |
| Storage inventory and guarded cleanup                     | `backend/services/storage_inventory.py`, `storage_cleanup.py`, `routes/storage.py` |
| Metrics and management audit                              | `backend/observability/`, `backend/routes/metrics.py`                     |
| Streaming HTTP transport and usage observation           | `backend/proxy/studio/transport.py`, `usage.py`                           |
| Quotas, request metadata, durable reservations           | `backend/proxy/studio/accounting.py`                                      |
| Launch compiler and command emission                     | `backend/proxy/launch_spec.py`, `commands.py`                             |
| Immutable launch generations and receipts                | `backend/proxy/manifests.py`                                              |
| Runtime planning, selective/batch apply, rollback        | `backend/services/model_runtime_apply.py`, `backend/routes/runtime.py`    |
| Management and inference authorization                   | `backend/access_policy.py`, `backend/inference_auth.py`                   |
| Serialized document persistence                          | `backend/data_store.py`, `backend/store_io.py`                            |
| Portable restore and private history                     | `backend/config_backup.py`, `backend/config_history.py`                   |
| Operations, admission, progress, reconciliation          | `backend/operations/`                                                     |
| Audio integration contract and inspection                | `backend/engines/audio_cpp/integration/`, `backend/audio/`                |
| Generic one-shot media jobs                               | `backend/media/` (`manifest`, `capabilities`, `command`, `progress`, `ffprobe`, `store`, `assets`, `events`, `runner`, `service`, `routes`, `contracts`); `backend/engines/definitions/schema_jobs.py`; `backend/engines/scan/clap_help.py`; `backend/engines/definitions/1catrt.yaml` |
| Workspace views and feature components                   | `frontend/src/views/`, `frontend/src/components/`                         |
| Media workspace                                           | `frontend/src/views/MediaWorkspace.vue`, `frontend/src/components/media/`, `frontend/src/api/media.ts`, `frontend/src/stores/media.js` |
| Shared API contracts and generated schema                | `frontend/src/api/`                                                       |
| Isolated agent development control                       | `devcontrol/`, `scripts/agent-dev/` (not in production images)            |

## Configuration persistence

Configuration mutation holds thread/process serialization across read, validation, mutation, and write. Atomic replacement and bounded write admission establish document-level behavior. Corrupt/unreadable state produces a failure; mutation does not silently create a replacement configuration.

Persistence responses distinguish an uncommitted write, a committed replacement with an acknowledgement/durability failure, and an unknown outcome. Frontend persistence notices retain the draft and expose the appropriate retry, refresh, or reconciliation action. A response timeout alone does not establish whether the filesystem changes.

Portable restore spans settings, templates, and model configuration documents with a durable journal and revision-bound preview. Startup/application reconciliation follows the journal. Private history records bounded configuration snapshots and supplies redacted diffs plus revision-checked restoration of a supported item. Restore changes saved configuration; it does not imply process launch or launch publication.

YAML contains configuration and operation records. SQLite stores native proxy accounting, telemetry, policy reservations, and observation-window state. Portable exports and operational-volume/database backups serve different purposes.

## Runtime and operation guarantees

The compiler builds a structured launch specification with an executable, ordered arguments, working directory, environment set/unset operations, artifact digests, and relevant file identities. A launch revision identifies immutable launch content. Desired configuration, published revision, and verified running revision remain separate.

Per-model application validates review expectations, journals the selected operation, and affects that model. Sequential batch apply uses the same service and stops after a failed outcome. Native route snapshots support live default/group changes while accepted requests retain their target. Request presets resolve to a real process and use JSON parameter filters.

The process registry shares cold starts, tracks startup/drain/ready states, preserves unrelated running processes during selective apply, monitors unexpected exits, retains bounded logs, and owns process-group termination. A cancelled cold-start waiter does not cancel work needed by another waiter. Unused starts can be cancelled when their final waiter leaves.

Durable operation admission and resource fences prevent automatic duplicate side effects when work is busy or uncertain. A confirmation binds an operation/state to the deliberate retry. Startup reconciliation classifies interrupted or uncertain work; it does not equate a missing response with absence of an effect.

## Authorization and privacy boundaries

Management authorization checks local/remote access policy, bearer tokens, or browser sessions/CSRF as applicable. Native proxy administration uses Studio's internal service credential. Inference keys grant scoped inference/catalog access and optional model/policy restrictions; an inference credential does not grant management operations.

Request observations contain bounded metadata and usage rather than prompt/completion bodies or authorization secrets. The local benchmark feature separately records its explicit prompt and output preview. Private configuration history can contain sensitive local state despite displayed redaction. Data-directory access and full-backup handling must reflect those differences.

Quota reservations commit before dispatch, count against concurrent admissions, and survive process interruption. Batched telemetry has a different durability profile. The local accounting database is a single-volume service component, not a distributed multi-host quota store.

## Concurrency model

Studio runs one API process because operation admission, SSE subscribers, and
proxy generations are in-process state. That process has one asyncio event
loop, so blocking calls must not run on it.

- Blocking subprocess probes (including engine and media capability CLI probes),
  install-root/version scans, catalog assembly, and the management routes that rewrite whole documents run on the bounded
  `studio-blocking` pool (`backend/concurrency.py`). The pool is separate from
  the event loop's default executor, so a burst of slow engine or model probes
  does not starve ordinary synchronous routes.
- Independent blocking probes run concurrently. Engine status pages issue one
  probe per installed engine; those probes overlap instead of serializing on the
  event loop.
- Native engine builds and servers use their own subprocess threads/processes.
  CMake builds use every CPU this process may actually use (affinity and cgroup
  quota aware); `STUDIO_BUILD_THREADS` overrides that for hosts that want
  headroom. `STUDIO_BLOCKING_WORKERS` sizes the blocking pool.
- CPython's GIL still bounds pure-Python computation. Threads here provide
  responsiveness and overlap IO/subprocesses; they are not a claim of multi-core
  speedup for Python bytecode.
- One-shot media jobs are serialized by a single worker: one job runs at a time,
  later submissions wait in the durable `queued` state, and the oldest queued job
  is claimed first. Before spawning the engine CLI, the worker takes an exclusive
  GPU lease, evicts overlapping resident generations through the process registry,
  and polls the GPU memory probe every 250 ms for up to 10 s against the profile's
  free-VRAM safety floor. Cancellation, timeout and shutdown use SIGTERM → 5 s →
  SIGKILL on the child process group; the lease is released in `finally` after the
  group is reaped. Startup fails interrupted rows, reaps their recorded process
  groups, and resumes queued work.
- `GpuLeaseManager` is the single admission coordinator for resident starts and
  media jobs. While a media lease holds an overlapping GPU selection, a resident
  cold start is refused with HTTP 503 and `Retry-After: 30` before any process is
  spawned; an already-loaded overlapping resident is evicted by the job before it
  launches. Non-overlapping residents keep running. `GET /api/media/presets` reads
  the same coordinator for its `evicts`/`leased` badges.
- Media state is its own SQLite database and job-folder tree under
  `<data>/media/` (not configuration or the operations journal). Assets are
  content-addressed; each job's `request.json`, `run.log` and artifact are contained
  in its own folder. There is no automatic retention or asset garbage collection.

## API and version contracts

`VERSION` supplies the application version. `scripts/check-version.py` checks consistency with package and backend metadata. `scripts/export-openapi.py` exports a deterministic management schema; the checked-in document is `frontend/src/api/openapi.json`.

The TypeScript boundary in `frontend/src/api/configuration.ts` covers portable backup/restore and history contracts. Benchmark routes expose their Pydantic request/response contract through OpenAPI. The media request/response models (`MediaJobCreate`, `MediaJobResponse`, asset and preset payloads) are also OpenAPI-visible; the SSE stream and artifact file responses are not schema-shaped. Other APIs use their route/service contracts and frontend request implementations. The management schema does not enumerate the separate native inference proxy's forwarded engine APIs.

## Reproducible checks

From an activated Python 3.12 environment with the locked development dependencies and Node.js 24+:

```bash
npm run test:frontend
python -m pytest backend/tests -q
npm run lint
npm run typecheck:api
npm run style:check
npm run format:check
npm run openapi:check
npm run build
npm run test:browser
node frontend/e2e/cold-models-budget.mjs
```

The frontend production build requires the configured PrimeUI license value. Scoped Python/Prettier format checks follow the package/CI command definitions. ESLint and Stylelint cover the configured frontend sources; Ruff covers backend and scripts.

Additional tools include:

```bash
python -m scripts.proxy_conformance --report conformance.json
python -m scripts.proxy_benchmark --fixture --accounting quota --requests 256 --concurrency 32
pip-audit -r requirements.lock
npm audit --omit=dev --audit-level=high
```

CI configuration in `.github/workflows/` defines unit/static/schema checks, audits, browser/navigation jobs, container smoke tests, image scans, SBOM generation, publication, and attestation. Job conditions and repository secrets determine which release/publication steps run.

## What validation establishes

| Check                                 | Scope                                                                                                                                               |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Frontend unit tests                   | View/composable behavior, payloads, persistence states, parameter parsing, and UI state transitions.                                                |
| Backend unit/integration tests        | Configuration, launch compilation, alias/routing semantics, process lifecycle, action admission, restore/history, and API behavior.                 |
| Real CPU process/socket fixtures      | Startup coordination, HTTP/SSE streaming, cancellation, headers, compression, multipart ordering, and process cleanup.                              |
| Browser checks                        | Navigation, responsive layout, role/name/focus behavior, accessibility assertions, configuration save/reload, proxy controls, and request examples. |
| Production build and asset checks     | Bundle generation, configured contracts, and the declared asset budget.                                                                             |
| Container checks                      | Image startup, mounted data/user handling, navigation, shutdown, and image-specific behavior.                                                       |
| Media runner software tests           | Exclusive GPU leases, overlap waiting, resident eviction, fake-probe VRAM drain and `503` + `Retry-After: 30`; `one_shot_jobs` schema and help scans; command argv/path safety; store transitions/restart sweep; process-group cancellation escalation with fakes; asset validation/dedupe; SSE replay/live; artifact Range; Media workspace interactions with mocks. |
| Media hardware validation             | **Not yet recorded:** real 1CatRT 2.1.0 (ABI 20400) `onecat video`/`onecat image` on 2×/4× V100, CUDA kernels, actual VRAM drain/eviction, output verification, timeout and throughput. Software fixtures do not establish these. |
| Device/model smoke and workload tests | Compatibility and resource/performance behavior of the actual engine, model, driver, toolkit, and hardware.                                         |

CPU fixtures do not measure GPU throughput. Browser assertions do not replace a manual screen-reader session. Container/image checks require Docker. A successful build does not certify every engine/model/device combination. Operational rollout uses the checks appropriate to the actual deployment.

For Media, only software/fixture validation is in scope for this change. The real-hardware
acceptance checklist and the upstream v2.1.0 sources behind the 1CatRT manifest are in
[media job runner validation boundary](media-job-runner-validation.md).
