# Media job runner validation boundary

Status (2026-12-28): automated coverage is software/fixture plus a completed real-hardware
run in an isolated Unraid dev container (4× Tesla V100-SXM2-32GB + 1× RTX 3090 Ti; 1CatRT
2.1.0 source build; audio.cpp 0.9.9). Real image, video and audio outputs, the
management-origin image/video and native-origin image OpenAI endpoints, the Media hub and
the persisted audio gallery were exercised; production was untouched. This was a
smoke/acceptance run, not an exhaustive matrix or benchmark. See
[real-hardware validation](#real-hardware-validation-2026-12-28) and
[remaining coverage](#remaining-coverage-and-limits).

## Engine-neutral boundary

No engine-specific code, preset, model, flag or feature branch exists in the generic media
runner, OpenAI media task routing, gallery or Media workspace. Engine details come only
from:

- generic `one_shot_jobs` runner mechanics in engine YAML definitions, plus task kinds,
  presets, bindings, parameters, stages/progress and model paths from data-only media model
  catalog profiles merged into the manifest;
- `--version` / `doctor --json` probes and `<kind> --help` scans of the installed binary;
- the API descriptors built from them (`GET /api/media/presets`, `GET /api/engines`).

The `1catrt` YAML + catalog are the first data set consumed by these mechanisms; another
engine needs generic `one_shot_jobs` runner mechanics plus catalog task profiles, not code. Tests exercise synthetic manifests,
presets and parameters, and the UI renders only descriptor-supplied labels, parameters,
presets and GPU profiles.

## Software/fixture scope

The change adds automated coverage for:

- **GPU leases** — exclusive acquisition and overlap waiting, resident-generation eviction,
  VRAM-drain safety floor/timeouts against a fake memory probe, resident-model admission
  rejected while a lease is held (HTTP 503 with a lease-aware `Retry-After`), release in error/cancel
  paths, and the preset conflict snapshot.
- **Manifest and CLI scanning** — `one_shot_jobs` schema acceptance/rejection, catalog
  `task_kinds`/`preset_profile` merge and validation (including adding a profile from a user
  catalog without editing engine YAML), required binding/parameter flags matched against the
  checked-in annotated `onecat video --help` / `onecat image --help` fixtures, readiness checks for version, accepted ABIs (20400 official 2.1.0 release / 20401 post-release main; scalar-or-list expectations) and
  `healthy: true` (with `CUDA_VISIBLE_DEVICES` set to the union of declared GPU-profile
  devices), parameter bounds/types, preset defaults, and output rules.
- **Command construction** — explicit argv, no shell, manifest model/LoRA paths, asset-path
  containment, GPU-profile device/env mapping and `--compact`, and rejection of unknown or
  out-of-bounds values.
- **Store and recovery** — allowed state transitions, SQLite persistence, job-folder
  containment, startup sweep of interrupted rows, recorded-PGID reaping, and queued/active
  cancellation semantics.
- **Runner** — one active job at a time, process-group spawn and kill escalation
  (SIGTERM → 5 s → SIGKILL), timeout handling, progress parsing, log ring, artifact
  verification, and postprocessing with fake engine and ffprobe launchers.
- **API and SSE** — `202` job creation, asset validation/dedupe, `409` state conflicts, `422`
  validation, `503` lease-admission propagation, SSE snapshot/replay plus live events, and
  artifact `FileResponse` Range/206/HEAD serving.
- **OpenAI media endpoints** — model-level media task-handler selection, image/video
  manifest parameter mapping and aliases, `n=1` validation, `url` and `b64_json` responses,
  synchronous wait and error mapping (`400`/`422`/`502`/`503`/`504`), the management-origin
  passthrough, and byte-identical plain forwarding to the serving engine when no handler is
  configured (fake upstream; no media job created). Regression coverage also checks that
  model-level `media_task_handler` keys survive proxy command validation instead of being
  treated as structured engine arguments.
- **OpenAI asynchronous video jobs** — `POST /v1/videos` job creation, `Video` object
  mapping (queued/in-progress/completed/failed, progress, seconds, media-meta size, errors),
  retrieve, list with `limit`/`order`/`after`, completed-MP4 content with Range/HEAD,
  cancel, terminal delete, task-model/kind scoping, model-scoped key isolation (list
  filtering and 404 for other models), management-origin forwarding of all six routes, and
  rejection of `input_reference`/unsupported operations. Task-generation records carry
  `task_generation` into the compiled proxy model and are rejected on serving routes with
  `400 task_generation_model_requires_media_endpoint` before engine acquisition; plain
  `/v1/videos` calls without a handler still forward unchanged. Parsing/logic lives in
  `backend/media/openai_videos.py`; no engine launch is required for these tests.
- **Persisted audio results and the gallery** — audio upload validation (magic bytes and
  content-type/extension fallback, 256 MiB limit, WAV header duration/sample-rate/channels),
  metadata and `input_json` validation, newest-first pagination, audio Range/`HEAD` serving,
  delete and path containment; automatic Audio-tab save, the unified Gallery's one
  newest-first mixed grid (single total, one Refresh, whole-gallery loading/empty state,
  per-source retry, conditional per-family load-more), audio playback/download/Open audio and
  visual Reuse Params.
- **Media workspace and hub** — Audio / Generate / Gallery subtab routing and query state,
  `/audio` redirect, composer/parameter/reference-image behavior, capability gating,
  active-run SSE state, the **Run log** collapsed-by-default summary (expand for full
  output), the inline completed **Result** preview + **Download result** below the log
  (absent for active/failed runs), Audio-tab auto-save, mixed Gallery newest-first ordering
  without type-split tabs/headings, Open audio, Reuse Params, preset-owned audio request-key
  forwarding, collapsed **Advanced options** for optional nested fields, ModelConfig
  narrow-layout overflow, and the media task-handler and per-kind preset/profile selectors
  with API-boundary mocks.

The MediaJobCard unit file has 3 tests (inline image, inline video controls/download, no
result for active/failed + collapsed default); MediaGalleryView has 14 rewritten tests for
the unified mixed grid, MediaWorkspace 38, MediaHubView 9 and AudioWorkspace 31.

These tests run without CUDA, without a real `onecat` binary and without model weights. They
establish argument lists, state machines, API contracts and UI behavior; they do not prove
that 1CatRT loads, generates, or releases GPU memory as expected.

### Chromium browser verification

Eight Playwright Chromium journeys in `frontend/e2e/media.spec.mjs` pass against the fixture
API and EventSource:

1. Generate shows the live run and composer while Gallery lives in its own subtab; the
   **Run log** starts collapsed (one-line line-count summary), expands to show content, and
   tab switching updates the query.
2. A finished generation shows its **Result** inline directly below the run log: a native
   video preview with controls and **Download result**, with no gallery cards on Generate.
3. Gallery **Reuse Params** lands on Generate, hydrates references and advanced settings, and
   submits the exact job.
4. Gallery is one mixed newest-first grid with two audio results and four visual jobs (audio
   first because newest): one `6 completed` total, no type-split filter tabs or per-family
   headings, per-type cards, playback, download and delete confirmation.
5. The Audio subtab keeps the Audio workspace, and `/audio?model=…&tab=…` redirects into the
   Media hub with model/tab intact.
6. Mobile 390 px Generate, active run and unified Gallery stack without overflow.
7. Manifest-driven image mode hides the reference dropzone and swaps advanced fields.
8. Changing GPU profile updates the eviction badge and stage progress.

Axe scans (WCAG 2A/2AA, 2.1 A/AA, 2.2 AA and best-practice tags) pass on the Generate,
inline Result, Reuse, Gallery and Audio-tab journeys. Review screenshots are committed under
`docs/ui-review/`: `media-generate-active-dark-1440.png` (collapsed log),
`media-generate-inline-result-dark-1440.png` (collapsed log + inline Result),
`media-generate-reuse-light-1440.png`, `media-gallery-light-1440.png` (6 completed, mixed
grid), `media-audio-tab-dark-1440.png`, and mobile `media-active-dark-390.png`,
`media-active-run-dark-390.png`, `media-gallery-dark-390.png` (unified).

A separate Chromium journey in `frontend/e2e/model-config-media.spec.mjs` passes for the
descriptor-driven **Media task handler** settings: rendering the saved handler and per-kind
preset/GPU-profile overrides from a synthetic `demo_handler`, then clearing to **None** and
removing the per-kind fields. Its screenshot is
`docs/ui-review/model-config-media-task-1440.png`.

Scope limits: the eight fixture journeys and the model-config journey are **Chromium-only**
browser checks with mocked API/EventSource data; Firefox/WebKit were not exercised. The
real-hardware run also captured its UI screenshots in Chromium against the live backend. The
local review environment has no PrimeVue commercial key, so fixture screenshot capture
suppresses the development-only license watermark with injected CSS; production builds
supply `VITE_PRIMEUI_LICENSE`. Axe scans complement, but do not replace, a manual
keyboard/screen-reader session.

## Real-hardware validation (2026-12-28)

Environment: an isolated Unraid dev container; the production container and data were
untouched (production data was mounted read-only into the dev container). Host GPUs:
4× Tesla V100-SXM2-32GB plus 1× RTX 3090 Ti. Installs: 1CatRT 2.1.0 source build and
audio.cpp 0.9.9. New H3 checkpoints (~80 GB) were staged in the dev container alongside the
existing installs/models. This was a one-off live run: scripts and the dev container are not
committed.

**Weights.** At the time of the run the 1CatRT manifest's defaults were `/models/...` and
this dev container mounted those paths; they remain editable absolute overrides. Today the
defaults use `{data_dir}/models/...` (production `/app/data/models/...`), because production
containers do not provide a writable `/models`. At `/models/MiniMax-H3-Ref2VA`:
`tokenizer.json`,
`diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`,
`loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors`,
`text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` and
`vae/minimax_h3_{video_vae_fp16,sol_vae_fp16,audio_vae_fp32}.safetensors`. The Turbo
8-step LoRA auto-loaded from `loras/`; no `lora_path` was set and no `--lora` was passed.
`/models/MiniMax-H3-Image` followed the 1CatRT docs (tokenizer plus diffusion,
text-encoder and VAE files; the INT8 image set is about 46 GiB). No weights are committed
to the tree. Before Search acquisition existed, this hardware run used manually staged
symmetric links under the preset paths. The committed Media weights recipes now download
those same pinned files through Model Search and materialize them at the preset model
directories; the recorded hardware run predates that installer and was not repeated with it.

The validated files came from pinned public repositories: video weights from
`Comfy-Org/MiniMax-H3` at `7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e`, the Turbo 8-step LoRA
from `lightx2v/Minimax-h3-Turbo` at `ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e`, image weights
from `Comfy-Org/MiniMax-H3-Image` at `bacff39403ac8e4a4cb6e34d5a130455b3da3bf2`, and the
shared tokenizer from the `MiniMaxAI/MiniMax-H3-Image` snapshot at
`8ced60068623def5b74b4d10558117cb61d6482d`. The full Model Library repositories are much
larger and are not needed. The Model Search **Media weights** recipes download exactly these
pinned files; manual staging under the two manifest paths remains possible but is not
required.

**Readiness.** `onecat --version` reported `onecat 2.1.0`; `onecat doctor --json` reported
ABI 20401 (source build) and an sm70 backend. With all five GPUs visible, doctor was unhealthy because the
RTX 3090 Ti is SM86, not SM70; with `CUDA_VISIBLE_DEVICES=0,1,2,3` it reported
`healthy: true` (4× V100). Studio probes use the union of declared GPU-profile devices, so
real `GET /api/media/presets` reported ready with `version`, `doctor`, `help:video` and
`help:image` all `ok`.

**Image (4× V100 TP4).**

- Management-origin `POST /v1/images/generations` (model proxy id, prompt,
  `size: "1024x1024"`, `n: 1`, `response_format: "url"`): **200 in 34.75 s**; PNG 1024×1024,
  1,607,724 B, fetched through `/api/media/artifacts/<job>`; job `53287a95…`.
- Media UI job `8afb2df…`: **34.156 s**, 2,717,596 B; stages
  loading → encoding → saving → completed with live SSE connected.
- A later real UI image run completed in **32.436 s** (1024×1024, three visual stages). With
  the run log collapsed to its 3-line summary, the inline **Result** image and **Download
  result** appeared below it; the final Gallery held 8 completed outputs.
- Native-origin `POST :2000/v1/images/generations` (inference key,
  `response_format: "url"`): **200 in 33.79 s**, 2,023,547 B `image/png`; the relative
  artifact URL resolves on the management origin.

**Video (4× V100 TP4).**

- Management-origin `POST /v1/videos/generations` (`seconds: 3`, `size: "864x480"`,
  `megapixels: 0.4`, `steps: 8`, `response_format: "b64_json"`): **200 in 67.66 s**;
  1,999,490 B valid MP4 decoded from `b64_json`; 864×480, 3.042 s, 24 fps, H.264 + AAC
  32 kHz stereo.
- Media UI job `8d229d5…` (golden retriever prompt, TP4, 3 s, 0.4 MP): **67.974 s**,
  1,124,525 B valid MP4 with the same media properties; the result appeared in Gallery
  with thumbnail and player.
- **Progress caveat:** the real video CLI wrote only the `load` line and final JSON to
  `run.log`; it emitted no intermediate denoise/encode lines, so the UI progressed
  loading → muxing → completed. Do not claim real per-step video progress. The real image
  CLI emitted loading → encoding → saving.

**Audio (Media UI → generic audio task).**

- audio.cpp 0.9.9 PocketTTS English Q8_0 on an idle V100 (the dev model configuration was
  pointed there to avoid the busy RTX 3090 Ti); default voice preset alba.
- Result: **4.56 s, 24 kHz mono WAV, 218,924 B**. It was persisted automatically through
  `/api/media/audio-results`; after a page reload it appeared in Gallery (1 audio + 2 visual
  at that point; the final library was **8 completed = 1 audio + 7 visual**). Audio card
  playback/download/open/delete were rendered, and the audio result panel and metadata were
  displayed. `hardware-media-gallery-audio-dark-1440.png` shows the unified Gallery at 6
  completed after the audio run; `hardware-media-gallery-all-dark-1440.png` shows the final
  8 in the one mixed grid.
- audio.cpp 0.9.9 is newer than the contract validated through 0.9.8 and reported that
  contract warning; the engine still ran TTS.

Hardware-run screenshots committed under `docs/ui-review/`:
`hardware-image-active-dark-1440.png`, `hardware-image-completed-dark-1440.png`,
`hardware-audio-compose-dark-1440.png`, `hardware-audio-ready-dark-1440.png`,
`hardware-audio-result-dark-1440.png`, `hardware-media-gallery-audio-dark-1440.png`,
`hardware-media-gallery-all-dark-1440.png`, `hardware-real-image-1024.png`,
`hardware-real-video-frame.png`. `hardware-image-active-dark-1440.png` is recaptured with the
collapsed run log; `hardware-image-completed-dark-1440.png` shows `Run log 3 lines` collapsed
with the inline Result image and Download result below it.

**Fixes found and made during the run.**

- Readiness accepts the official `v2.1.0` release ABI 20400 and post-release main ABI 20401, and requires `healthy: true`; probes see
  only the union of declared GPU-profile devices (mixed-GPU host fix).
- Top-level `media_task_handler` keys were leaking into structured engine arguments
  (`Unknown structured config keys for 1catrt: media_task_handler`) and the model vanished
  from the native proxy catalog. `MEDIA_TASK_CONFIG_KEYS` are now model-level noncanonical
  keys; real handler endpoints then worked.
- The audio voice preset's `voice_id` was dropped when the engine schema did not declare
  that field, so PocketTTS returned 500 “requires a session voice”. Preset-owned request
  keys are now forwarded even when undeclared; preset text succeeds.
- The Audio tab shows primary fields first and collapses optional nested fields behind
  **Advanced options (12)**; ModelConfig no longer overflows at 390 px.

**Follow-up UI pass (recaptured on real hardware).** Gallery is now one newest-first grid
mixing audio, image and video cards, with no type-split tabs or per-family headings; the
final real library held 8 completed outputs (1 audio + 7 visual), shown in
`hardware-media-gallery-all-dark-1440.png` (and `hardware-media-gallery-audio-dark-1440.png`
at 6 after the audio run). The **Run log** is collapsed by default; a completed run shows its
inline **Result** preview and **Download result** directly below it (latest UI image run:
32.436 s, 1024×1024, 3 stages). This pass is covered by the recaptured eight Chromium Media
journeys and the model-config journey.

## Retry timing and engine-start metric (software-only, after hardware run)

These additions landed after the 2026-12-28 hardware session, so they are covered by
software tests rather than a new live GPU run:

- Lease-busy `Retry-After` is now state-based, not fixed: `backend/media/lease_retry.py`
  combines job phase/elapsed, p90 same-preset/profile history (video work-scaled by
  duration x megapixels x steps), overlapping queued jobs, a short transition probe, a 30 s
  fallback and a 2-120 s clamp. `test_media_lease_retry.py` covers each rule, payload/header
  propagation and service provider registration (12 tests).
- The proxy records process-spawn-to-ready per engine generation as its own data point:
  per-model p50/p90/p95 history on `registry.snapshot()`, `engine_start_to_ready_ms` in
  cold-start request history, summary p50/p95 plus `engine_start_to_ready_samples`, and
  Prometheus gauges. Regular latency/TTFT percentiles and effective throughput exclude
  startup (`latency_excluding_startup_ms`, `ttft_excluding_startup_ms`); raw values remain.
  The busy-hint path adds the requested model's p90 startup once the lease is no longer in
  a short eviction/drain probe. `test_engine_startup_metric.py` covers measurement,
  attribution/derivation, summary aggregation and busy-hint composition (5 tests); proxy
  observation/accounting/lease/Prometheus suites remain green on Linux.
- Not hardware-established: real eviction/lease contention and 503 timing, and real
  cold-start durations for a specific engine/model (the UI now measures them when it runs).

## Search media weight acquisition (software-only, after hardware run)

The task-model acquisition and config changes landed after the 2026-12-28 hardware run.
Covered by software/browser tests, not by a new real download or GPU run:

- **Catalog data, not engine YAML.** `backend/media/model_catalogs/1catrt.json` defines
  reusable H3 components, **three recipes** (video Ref2VA Turbo 8, image INT8, image NVFP4),
  task kinds and model `preset_profile`s. `1catrt.yaml` has no H3 kinds, presets, parameters,
  progress rules or model paths — only generic runner mechanics and GPU profiles. The test
  suite verifies shared tokenizer/Qwen3-VL/image-VAE components, pinned revisions, sizes and
  SHA-256, the NVFP4 recipe and flags, rejects unsafe paths/missing components, merges user
  and engine-provided `media-models.json` sources, adds a new task profile from user catalog
  data without touching YAML, merges catalog profiles into the manifest registry, drops
  recipes whose preset is not in the effective manifest, and checks Search provider
  metadata/facets (`media_weights`, `media_bundle`, `text-to-video`, `text-to-image`, output
  modalities). This follows upstream 1Cat Studio's data-only `creative/components.json` +
  `presets.py` recipe pattern, curated and HF-pinned by Studio. Provenance, the supported and
  excluded model matrix, and the repeatable sync procedure are in
  [1Cat media catalog sync](1cat-media-catalog-sync.md). The NVFP4 image recipe is verified
  by source/HF hashes and CLI/profile/software tests only; it has no GPU run.
- **Installer.** `weight_install.py` downloads pinned URLs into SHA-256-addressed blobs, skips
  already valid blobs/targets, reuses shared content across models, verifies pre-existing
  files, refuses mismatches, materializes symlinks (with hardlink/copy fallback), records
  progress and registers one task-generation model record. Tests inject a fake downloader:
  synthetic recipes install, a shared blob downloads once, model records are created and the
  install route dispatches. The three real recipes represent ~138.2 GB nominal / ~109.9 GB
  unique blobs; tests do not perform that transfer. Production verification is separate: see
  the data-root bullet below.
- **Data-root targets (production permission fix).** Production containers mount only the
  Studio data root (`/app/data`) and do not provide `/models`; the first production H3
  attempt failed with `PermissionError: [Errno 13] Permission denied: '/models'`. Presets now
  default to `{data_dir}/models/...`, resolved at runtime to the writable data root
  (`/app/data/models/...` in the container), while absolute overrides such as `/models/...`
  remain supported. Tests cover token resolution and that an unwritable target fails before
  any download starts. After deploying the fix, the production retry downloaded the 7-file
  Ref2VA Turbo 8 video recipe, materialized all files under
  `/app/data/models/MiniMax-H3-Ref2VA`, and registered
  `taskgen-1catrt-minimax_h3_ref2va_turbo8`. At that time readiness accepted only ABI 20401,
  so the installed official 2.1.0 release (ABI 20400) stayed unready; readiness now accepts
  both 20400 and 20401; the subsequent production smoke job is recorded below. The NVFP4
  image recipe has not been downloaded or run in production yet.
- **Task model configuration and defaults.** Model Config renders a Task generation section
  for `task_generation.managed` records: task kind/preset (limited to presets sharing the
  installed model directory), GPU profile, reference limit, OpenAI routing toggle and every
  declared generation parameter; serving Runtime/Launch tabs and Start/Apply are hidden or
  blocked. Backend validation checks defaults against the selected preset and caps the
  reference limit; OpenAI task mapping applies defaults before explicit request values and
  rejects excess references. Browser/component tests cover Search Download -> Configure ->
  Model Config save.
- **Engine scan/activation.** Scanner and activation invalidate the catalog Search cache;
  scanning refreshes existing task-model records against the current manifest. Engine
  compatibility remains derived from the live manifest rather than a model allowlist.

## Production official-release smoke (2026-12-28, after ABI acceptance)

After readiness was fixed to accept the official release ABI, the production container
(Unraid, official `v2.1.0` prebuilt: `onecat 2.1.0`, C ABI `20400`, sm70, 4× V100-SXM2-32GB)
was refreshed and a real video job was run:

- Before the fix, capabilities failed at `doctor — abi_version=20400 (expected 20401)` because
  readiness accepted only the post-release main ABI 20401. The manifest still requires
  `healthy: true`; `[20400, 20401]` are accepted, other ABIs still fail closed.
- `GET /api/media/presets?refresh=true` returned `ready: true`; `1catrt` checks were `version`
  ok, `doctor` ok, `help:video` ok and `help:image` ok.
- `POST /api/media/jobs` used preset `minimax_h3_ref2va_turbo8`, GPU profile `v100_tp4`,
  prompt *"A calm alpine lake at sunrise with gentle ripples."*, duration 3 s, aspect ratio
  `16:9`, megapixels 0.5, steps 8, `sol_vae: true`.
- Job `002cc2bef516457e9ae6f5a902196b60` completed: created `19:21:54Z`, finished
  `19:23:08Z`, elapsed **74.015 s**, status `completed`, artifact `output.mp4`.
  `ffprobe` metadata: **960×544, 3.042 s, 24 fps, H.264 + AAC 32 kHz stereo, 1,078,574 bytes**.
  Progress went `loading` → `muxing` → `completed` (this CLI emits no per-step lines).
- Scope: this is one TP4 video job on the official release (ABI 20400) confirming the
  readiness fix and official-release compatibility for the validated Ref2VA recipe. It is
  not a TP2/parameter matrix run, and NVFP4 image has not been downloaded or run on GPU.

## Remaining coverage and limits

This was a live smoke/acceptance run, not a benchmark or exhaustive matrix. Not established:

- TP2 (`v100_tp2` / `--compact`): recorded jobs used TP4 only.
- **NVFP4 image** (`minimax_h3_image_nvfp4`, NVFP4 diffusion + AWQ text encoder): added to
  the catalog after the recorded hardware run. File pins, recipe mapping, flags and task
  config are software-verified; no GPU generation run has been recorded.
- All seven aspect ratios, 3 s/15 s duration bounds, 0/1/9 reference images, other image
  sizes and other seeds/parameters were not exhaustively exercised; recorded image runs used
  1024×1024 and recorded video runs used 3 s at 864×480.
- Real GPU eviction/lease contention, the resident `503` + lease-aware `Retry-After` refusal,
  cancellation, queue serialization, restart/recovery and timeout were not run on hardware;
  they remain software/fixture coverage.
- Real VRAM drain/safety floor and throughput/peak-memory measurements were not taken.
- No real plain-forward hardware test was possible (no runnable serving image/video engine
  in the dev snapshot); backend tests cover byte-identical forwarding with a fake upstream.
- Real per-step video progress is unavailable with this CLI (see the caveat above).
- Browser verification is Chromium-only; fixture journeys use the mocked API/EventSource;
  Firefox/WebKit and a manual screen-reader session were not exercised.
- The dev container, live scripts and temporary evidence are excluded from the commit.

## Upstream evidence (1CatRT v2.1.0) and real-host observations

Verified against the upstream `v2.1.0` tag and README on 2026-12-28, plus the real-hardware
run with an installed 1CatRT 2.1.0 on Unraid:

| Fact used by Studio | Upstream source |
| --- | --- |
| 1CatRT 2.1.0 adds MiniMax H3 image and audio-video generation on V100; `onecat image` and `onecat video` run on two or four GPUs; clips are 3–15 s with 32 kHz stereo audio. | [README](https://github.com/1CatAI/1CatRT/blob/v2.1.0/README.md), [release v2.1.0](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) |
| Official `v2.1.0` declares C ABI `20400`; the validated post-release `main` source build (`f026ae75`) reports `abi_version: 20401`, `backend.caps_mask: 25157`, `healthy: true`, `gpu_count: 4` and 4× Tesla V100-SXM2-32GB (31 GiB free each). Studio's doctor probe accepts **both** `20400` and `20401` (`json_expect` allows a scalar or a non-empty list of accepted scalars) and requires `healthy: true`; other ABIs still disable Media. `doctor --json` emits `schema_version`, `engine_version`, `abi_version`, `backend`, `healthy`, `warnings`, `hints`, `gpu_count` and `gpus[]` (SM, clocks, VRAM, ECC, NVLink). | [types.h](https://github.com/1CatAI/1CatRT/blob/v2.1.0/csrc/core/include/onecat/types.h), [doctor.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/doctor.rs), [README](https://github.com/1CatAI/1CatRT/blob/v2.1.0/README.md); Unraid hardware run 2026-12-28 and checked-in `onecat_doctor.json` fixture |
| `onecat video` accepts `--model`, `--prompt`, optional `--size`, `--aspect-ratio` (seven values upstream), `--megapixels` (default 0.5), `--duration` (default 5.0; canonical 3/5/8/10/15, snapped to 17k+5 frames at 24 fps), `--steps` (default 8), `--shift-video`/`--shift-audio`, `--seed`, repeatable `--ref-image` (up to 9), `--ref-video` (up to 3), `--ref-audio` (up to 3), `--ref-image-size`, `--compact`, `--low-vram`, `--dit`, `--lora`, `--no-lora`, `--sol-vae`, and `--out`. | [video.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/video.rs) |
| `onecat video` writes the MP4 at `--out` and a companion `.wav` beside it; muxing is 24 fps H.264 with 32 kHz 16-bit stereo PCM, and the CLI reports `duration_s = frames / 24`. | [video.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/video.rs), [media.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-vision/src/h3_video/media.rs) |
| `onecat image` accepts repeatable `--prompt`, `--literal-prompt`, comma-separated `--size` (256–2048 px per side, default `1024x1024`), `--min-generation-area`, `--seed`, `--repeat`, `--compact`, `--low-vram`, `--nvfp4-dit`, `--nvfp4-text`, and `--out`; `--out` is a directory of fresh numbered `p{p}-{shape}-{w}x{h}-s{seed}-{i}.png` files. | [image.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/image.rs), [h3-image.md](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/h3-image.md) |
| `--compact` selects two GPUs (TP2 with packed weights) instead of four (TP4); `--low-vram` is a separate four-GPU packed mode and conflicts with `--compact`. Upstream documents 2 × V100 32 GB with `--compact` and 4 × V100 32 GB with TP4. | [video.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/video.rs), [image.rs](https://github.com/1CatAI/1CatRT/blob/v2.1.0/crates/onecat-cli/src/image.rs), [h3-image.md](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/h3-image.md), [README](https://github.com/1CatAI/1CatRT/blob/v2.1.0/README.md) |

### Studio manifest surface

The `1catrt` manifest exposes this subset and these overrides of the upstream CLI. All of it
is catalog/manifest data, not engine-ID code: changing it requires no code change. Model paths
are catalog profile defaults (`{data_dir}/models/MiniMax-H3-Ref2VA`,
`{data_dir}/models/MiniMax-H3-Image`, `{data_dir}/models/MiniMax-H3-Image-NVFP4`;
`/app/data/models/...` in the container, with `/models/...` above as an explicit override
used by the historical hardware run) and can be changed in the catalog `preset_profile`.
Provenance and the sync procedure are in [1Cat media catalog sync](1cat-media-catalog-sync.md).

- All seven upstream video aspect ratios are offered: `21:9`, `16:9`, `4:3`, `1:1`, `3:4`,
  `9:16`, `9:21` (default `16:9`).
- Duration is an integer number of seconds (3–15). Upstream's CLI accepts an `f32` and snaps
  the value to `17k+5` frames at 24 fps; the manifest narrows this for the UI.
- Studio binds reference **images** only (up to 9 per job). Upstream `--ref-video` and
  `--ref-audio` are not exposed. The video preset also omits upstream `--size`, `--seed`,
  `--shift-video`, `--shift-audio`, `--ref-image-size`, `--low-vram`, `--dit` and
  `--no-lora`. No preset sets `lora_path`, so Studio does not pass `--lora`; the Turbo 8-step
  LoRA auto-loads from the model directory's `loras/`.
- Studio submits one prompt per job, so the upstream image command's repeatable `--prompt`
  is sent once. `nvfp4_dit`/`nvfp4_text` map to `--nvfp4-dit`/`--nvfp4-text`; both default
  false at kind level and are both true in the `minimax_h3_image_nvfp4` preset. Upstream
  `--repeat`, `--min-generation-area` and `--low-vram` remain unexposed; `--low-vram` is
  likewise not exposed by the GPU profiles. The image `size` enum is a curated five-size
  subset of upstream's wider canvas table (the CLI accepts more sizes).
- `sol_vae` defaults to true in Studio and is emitted as a bare `--sol-vae` flag. Upstream's
  bare flag defaults off; the checked-in help fixture is annotated with
  `[default: true]` to match the manifest default. Its seven aspect-ratio choices now mirror
  the real 2.1.0 help.
- Parameter bounds in the manifest (for example duration 3–15, steps 1–50, megapixels
  0.2–1.5, prompt length 4000) are Studio admission policy; upstream help may advertise a
  wider range or different defaults.

The effective `one_shot_jobs` manifest still requires the scanned help to advertise every flag the
manifest binds; if upstream changes or drops one, the capability is reported not ready.
