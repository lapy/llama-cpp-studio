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
| OpenAI-style media task routing                           | `backend/media/openai_tasks.py`, `backend/media/openai_videos.py`, `backend/media/openai_proxy.py`, native-proxy dispatch in `backend/proxy/studio/dataplane.py`; engine descriptor metadata in `backend/routes/engines.py`; model-level fields/validation in `backend/models/config.py` and `backend/model_config_templates.py`, accepted through proxy command validation in `backend/proxy/commands.py` |
| Persisted audio results                                   | `backend/media/audio_results.py` (SQLite `media_audio_results` + `audio/` files), `backend/media/audio_routes.py` (upload/list/metadata/audio/delete under `/api/media/audio-results`) |
| Workspace views and feature components                   | `frontend/src/views/`, `frontend/src/components/`                         |
| Media workspace                                           | `frontend/src/views/MediaHubView.vue` (Audio / Generate / Gallery subtabs), `MediaGalleryView.vue`, `MediaWorkspace.vue`, `AudioWorkspace.vue`, `frontend/src/components/media/` (`MediaGalleryCard`, `MediaJobCard`, ...), `frontend/src/api/media.ts`, `frontend/src/stores/media.js`, `frontend/src/stores/audioGallery.js` |
| Media task-handler settings UI                            | `frontend/src/components/models/MediaTaskHandlerSettings.vue`, `frontend/src/utils/modelMediaTaskConfig.js`, `frontend/src/views/ModelConfig.vue` |
| Shared API contracts and generated schema                | `frontend/src/api/`                                                       |
| Isolated agent development control                       | `devcontrol/`, `scripts/agent-dev/` (not in production images)            |

Media stays engine-neutral: generic runner mechanics (executable, readiness probes, GPU
profiles) come from validated `one_shot_jobs` definitions, while task kinds, CLI bindings,
presets, model paths and progress rules come from data-only media model catalog profiles
merged into that manifest; scanned CLI help and API descriptors remain derived views. The
curated catalog covers the full 1CatRT one-shot surface (video Ref2VA Turbo 8, image INT8,
image NVFP4); see [1Cat media catalog sync](1cat-media-catalog-sync.md) for provenance, the
supported/excluded matrix and the upstream sync runbook. The generic runner, OpenAI task
routing, gallery and Media workspace code contain no engine-specific branches or hardcoded
presets/flags.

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
  cold start is refused with HTTP 503 and lease-aware `Retry-After` before any process is
  spawned; an already-loaded overlapping resident is evicted by the job before it
  launches. Non-overlapping residents keep running. `GET /api/media/presets` reads
  the same coordinator for its `evicts`/`leased` badges.
- Lease-busy `Retry-After` is a per-request estimate from media job phase/elapsed,
  same-preset/profile p90 history, overlapping queued work, and the model's
  separately measured p90 engine start-to-ready time (bounded 2-120 s; 30 s fallback).
  The proxy records process-spawn-to-ready as its own data point (snapshot fields,
  request history, summary and Prometheus gauges); regular latency/TTFT percentiles
  and token rates exclude cold-start time, with raw values retained.
- Media state is its own SQLite database and job-folder tree under
  `<data>/media/` (not configuration or the operations journal). Assets are
  content-addressed; each job's `request.json`, `run.log` and artifact are contained
  in its own folder. There is no automatic retention or asset garbage collection.
- Media task weights are data, not engine-definition entries: a versioned
  `backend/media/model_catalogs/<engine>.json` (plus user overrides and
  automatically discovered engine `media-models.json` files) declares reusable
  components and recipes. Search's `media_weights` provider shows only recipes
  whose preset exists in the scanned manifest; install/scan refreshes the catalog
  cache and task-model records. Download verifies pinned SHA-256 files into
  content-addressed blobs, reuses shared components, materializes the preset model
  directories, and registers one library task-generation model per recipe. Its
  config adds `media_task_defaults` and `media_task_reference_limit` to task
  routing; Model Config shows a Task generation section and hides serving-only
  runtime/launch controls. Search is the only acquisition surface.
- Persisted audio results use a separate `audio_results.sqlite3`
  (`media_audio_results`) and `audio/<id>.<ext>` files under the same media root.
  The Audio tab (or any client) uploads them through `/api/media/audio-results`;
  uploads, listing and metadata are dispatched through the blocking pool, WAV
  headers supply duration/sample-rate/channels, and playback/download is an inline
  `FileResponse` with Range/`206` and HEAD. The unified Gallery reads visual jobs
  and audio results from their own APIs.
- `POST /v1/images/generations`, `POST /v1/videos/generations` and the asynchronous
  OpenAI-style video job routes (`POST /v1/videos`, `GET /v1/videos`, `GET
  /v1/videos/{id}`, `GET|HEAD /v1/videos/{id}/content`, `POST /v1/videos/{id}/cancel`,
  `DELETE /v1/videos/{id}`) are handled by the native proxy; the management origin passes
  through so model routing and task logic live once. With a model-level `media_task_handler` selected (an
  engine declaring `one_shot_jobs`, currently `1catrt`), the proxy maps prompt and
  manifest parameters to a normal media job, waits for its terminal state, and
  returns the OpenAI-style result. With no handler the request takes the existing
  plain-forward path unchanged. The synchronous wait does not block the event loop
  and does not create a second worker; the job stays visible to the Media workspace
  and cancellation API for its lifetime. Media task models apply saved
  `media_task_defaults` before explicit request parameters and enforce the
  per-model reference-image cap.

## API and version contracts

`VERSION` supplies the application version. `scripts/check-version.py` checks consistency with package and backend metadata. `scripts/export-openapi.py` exports a deterministic management schema; the checked-in document is `frontend/src/api/openapi.json`.

The TypeScript boundary in `frontend/src/api/configuration.ts` covers portable backup/restore and history contracts. Benchmark routes expose their Pydantic request/response contract through OpenAPI. The media request/response models (`MediaJobCreate`, `MediaJobResponse`, asset and preset payloads) and persisted audio result models (`AudioResultResponse`, `AudioResultListResponse`) are also OpenAPI-visible; the SSE stream, artifact and audio file responses are not schema-shaped. Other APIs use their route/service contracts and frontend request implementations. The management schema does not enumerate the separate native inference proxy's forwarded engine APIs.

The native proxy also owns the OpenAI-style media generation routes. Engine descriptors
expose `media_task_handler` and `media_task_kinds`; model-level `media_task_handler`,
`media_task_presets` and `media_task_gpu_profiles` decide whether
`/v1/images/generations` and `/v1/videos/generations` enqueue a one-shot job or plain-forward
to the serving engine. Task-generation video models additionally expose the asynchronous
`/v1/videos` job lifecycle (create, retrieve, list, content, cancel, delete) via
`backend/media/openai_videos.py`; jobs remain scoped to keys allowed for the producing task
model. Task-generation models are rejected on serving routes (`400
task_generation_model_requires_media_endpoint`) instead of launching their media bundle as a
serving engine. The management-origin routes are passthroughs to the same native handler.

Navigation exposes one **Media** workspace with **Audio**, **Generate** (image and video) and
**Gallery** subtabs, selected by `?view=` (`generate` is the default). `/audio` redirects to
`/media?view=audio`, preserving `model` and `tab`. Audio task outputs are persisted through
`/api/media/audio-results`. Gallery is one newest-first grid mixing those audio results with
completed visual jobs (one total, one Refresh, one loading/empty state; each card keeps its
own controls); the two types keep independent list/delete APIs. Generate hides its inline
gallery: run logs collapse by default and a completed run shows its inline **Result**
preview + **Download result** below the log, while the output also enters Gallery.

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
| Media runner software tests           | Exclusive GPU leases, overlap waiting, resident eviction, fake-probe VRAM drain and `503` + lease-aware `Retry-After`; `one_shot_jobs` schema, ABI 20400/20401 (`healthy: true`) doctor and declared-device `CUDA_VISIBLE_DEVICES` probe, help scans; command argv/path safety; store transitions/restart sweep; process-group cancellation escalation with fakes; asset validation/dedupe; SSE replay/live; artifact Range; OpenAI-style endpoint mapping/response/error handling, `MEDIA_TASK_CONFIG_KEYS` through proxy command validation and no-handler plain forwarding; persisted audio results (magic/type detection, 256 MiB limit, WAV metadata, newest-first list, audio Range/HEAD/delete, containment); unified Media hub with Audio-tab auto-save, preset-owned audio request keys, collapsed **Advanced options**, one mixed newest-first Gallery grid (shared total/Refresh/loading/empty, per-type cards, per-source retry and conditional load-more), inline completed **Result** below the collapsed-by-default run log, Open audio, Reuse Params and `/audio?model&tab` redirect; task-handler selector and ModelConfig 390 px layout interactions with mocks; eight Chromium Playwright Media journeys (Generate, inline Result, Reuse, Gallery, Audio-tab, mobile, image mode, GPU profile; axe scans on Generate/inline Result/Reuse/Gallery/Audio-tab) and a separate model-config Media task-handler Chromium journey (fixture API/EventSource). |
| Media hardware validation             | **Completed 2026-12-28** in an isolated Unraid dev container (4× V100-SXM2-32GB + non-SM70 RTX 3090 Ti; 1CatRT 2.1.0 source build; audio.cpp 0.9.9; production untouched): real readiness, management-origin OpenAI-style image/video and native-origin image, Media UI image/video, real audio TTS persisted to Gallery, and the hardware-found fixes. **Not established:** TP2 / `--compact`, exhaustive parameter matrix, real eviction / `503` / cancel / recovery / timeout, plain-forward hardware, VRAM drain or throughput benchmarks, and real per-step video progress. See [media validation](media-job-runner-validation.md#real-hardware-validation-2026-12-28). |
| Device/model smoke and workload tests | Compatibility and resource/performance behavior of the actual engine, model, driver, toolkit, and hardware.                                         |

CPU fixtures do not measure GPU throughput. Browser assertions do not replace a manual screen-reader session. Container/image checks require Docker. A successful build does not certify every engine/model/device combination. Operational rollout uses the checks appropriate to the actual deployment.

For Media, automated validation is software/fixture plus a completed real-hardware smoke run
on an isolated Unraid dev container on 2026-12-28. Recorded results: ABI 20401/sm70
`healthy: true` on the source build (the official 2.1.0 release reports 20400; readiness now
accepts both) with device visibility 0–3 (all five host GPUs visible is unhealthy because
the RTX 3090 Ti is SM86); management-origin OpenAI image (`url`) 34.75 s and video
(`b64_json`) 67.66 s; Media UI image 34.156 s and video 67.974 s; audio.cpp 0.9.9 PocketTTS
4.56 s / 24 kHz mono WAV persisted to Gallery; a later UI image run took 32.436 s and the
final Gallery held 8 completed outputs (1 audio + 7 visual) in one newest-first grid.
The original hardware run did not touch production; a later production smoke on the
official v2.1.0 release (ABI 20400) completed a 3 s TP4 video job in 74.015 s after readiness
accepted both ABIs (960×544, 3.042 s, H.264 + AAC 32 kHz). Remaining gaps
(TP2, exhaustive parameter matrix, real eviction/`503`/cancel/recovery/timeout,
plain-forward hardware, VRAM/throughput benchmarks, real per-step video progress) and the
upstream v2.1.0 sources are in
[media job runner validation boundary](media-job-runner-validation.md#real-hardware-validation-2026-12-28).
Hardware-run fixes: readiness now accepts official-release ABI 20400 and post-release main
ABI 20401 with `healthy: true`, with probe visibility restricted to declared GPU-profile
devices; `MEDIA_TASK_CONFIG_KEYS` are accepted through
proxy command validation instead of leaking into structured engine arguments;
preset-owned audio request keys (such as `voice_id`) are forwarded when the engine schema
omits them; Audio collapses optional nested fields under **Advanced options**; and
ModelConfig no longer overflows at 390 px. The follow-up UI pass unified Gallery into one
newest-first mixed grid, added the inline **Result** below the collapsed-by-default run log,
and is covered by eight Chromium Media journeys plus the model-config journey.
