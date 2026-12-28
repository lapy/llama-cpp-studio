# Generic one-shot media job runner

Studio serves two kinds of inference work through one GPU admission layer:

- **Resident servers** stay loaded and answer HTTP requests (`/v1/chat/completions`, audio tasks, …).
- **One-shot media jobs** acquire exclusive GPUs, run one engine CLI subcommand until exit,
  verify and persist its artifact, then release the GPUs.

The runner and the `/media` workspace are engine-neutral. Engine names, subcommands, GPU
profiles, preset model paths, tunable parameters, defaults, bounds, flag bindings, readiness
probes, progress patterns and output rules live in the owning engine's YAML definition
(`one_shot_jobs`) plus CLI help scanned from the installed binary. No engine ID may be
branched on in `backend/media/`, `backend/proxy/` or `frontend/` for this feature.

The first consumer is the `1catrt` definition: `onecat video` (MiniMax-H3 Ref2VA) and
`onecat image` (MiniMax-H3 Image). The runner is not an OpenAI-style inference endpoint: it
has no `/v1/media` route and does not serve a model. Requests are durable management jobs.

**Validation status (2026-12-28).** Software/fixture coverage only. No real `onecat 2.1.0` run
on V100 hardware is recorded by this change; see
[media job runner validation boundary](media-job-runner-validation.md) for what software tests
cover and what still requires real GPUs.

## Implementation map

| Piece | Module | Responsibility |
| --- | --- | --- |
| Shared GPU lease coordinator | `backend/proxy/studio/leases.py` | `GpuLeaseManager`, exclusive device leases, overlap/conflict queries, resident eviction, VRAM-drain admission and drain errors. |
| Proxy lease integration | `backend/proxy/studio/registry.py`, `dataplane.py`, `backend/proxy/launch_spec.py` | Registers `ProcessRegistry` with the coordinator; records each generation's CUDA selection; refuses overlapping resident starts with HTTP 503 + `Retry-After: 30`; evicts through the normal stop path. |
| `one_shot_jobs` schema | `backend/engines/definitions/schema_jobs.py` | Strict validation of the definition section and its cross-references (presets ↔ GPU profiles ↔ parameters ↔ stages). |
| Generic clap help scan | `backend/engines/scan/clap_help.py` | Parses `<kind> --help` output and reports required flags the CLI does not advertise. |
| Manifest projection | `backend/media/manifest.py` | Projects validated definitions into presets, parameter/GPU-profile descriptors, stage labels and output contracts. |
| Capability probes | `backend/media/capabilities.py` | Resolves the active executable, runs declared probes and kind help scans, caches per-engine readiness and check details off the event loop. |
| Command builder | `backend/media/command.py` | Validates resolved parameters against the manifest, contains asset paths, and builds explicit argv and environment. Never uses a shell. |
| Progress and artifact checks | `backend/media/progress.py`, `backend/media/ffprobe.py` | Ordered regex progress rules; `ffprobe` JSON metadata for video; PNG/JPEG/WebP header dimensions for image. |
| Durable store | `backend/media/store.py` | SQLite `media_jobs`, job folders, allowed state changes, startup sweep, contained artifact paths. |
| Asset store | `backend/media/assets.py` | Content-addressed PNG/JPEG/WebP uploads, magic-byte validation, deduplication, containment. |
| Event hub | `backend/media/events.py` | Bounded per-job log ring, latest progress, terminal payload and subscriber queues for SSE. |
| Worker | `backend/media/runner.py` | One active job at a time; lease → evict/drain → spawn → stream → verify → release; timeout/cancel group termination; orphan reaping. |
| Service and routes | `backend/media/service.py`, `backend/media/routes.py`, `backend/media/contracts.py` | API orchestration, capability gating, uploads, queue/cancel/delete, SSE, artifact Range serving, Pydantic contracts. |
| Media workspace | `frontend/src/views/MediaWorkspace.vue`, `frontend/src/components/media/`, `frontend/src/api/media.ts`, `frontend/src/stores/media.js` | Composer, live run view and gallery at `/media`. |

`backend/media/` does not import a specific engine definition. Tests inject a manifest
registry, fake binary/probe, asset store and process launcher.

## Engine declaration and CLI scanning

`one_shot_jobs` is an optional schema-v2 engine-definition section. Unknown keys are rejected
at every level, and cross-references are checked at definition load: preset GPU profiles must
exist, preset `defaults` must name declared parameters with valid values, parameter flags and
bindings must not collide, `lora_path` requires a LoRA binding, and progress-rule stages must
be declared (or be `postprocessing`). Definitions without the section simply do not appear in
Media.

A compact excerpt of the `1catrt` declaration:

```yaml
one_shot_jobs:
  timeout_seconds: 3600
  executable: {kind: native_artifact, name: server_binary_path}
  readiness:
    probes:
      - {id: version, argv: [--version], expect_regex: '\b2\.1\.\d+\b'}
      - {id: doctor, argv: [doctor, --json], json_expect: {abi_version: 20400}}
  gpu_profiles:
    v100_tp4: {label: 4× V100 TP4, devices: [0, 1, 2, 3], flags: [], safety_floor_mib: 1024}
    v100_tp2: {label: 2× V100 TP2, devices: [0, 1], flags: [--compact], safety_floor_mib: 1024}
  kinds:
    video:
      subcommand: [video]
      scan: {argv: [video, --help]}
      prompt_binding: {flag: --prompt, label: Prompt, max_length: 4000}
      bindings:
        model: {flag: --model, source: model_path, required: true}
        lora: {flag: --lora, source: lora_path, optional: true}
        output: {flag: --out, mode: file, artifact: output.mp4}
        references: {flag: --ref-image, max: 9}
      parameters:
        aspect_ratio: {type: enum, choices: ['16:9', '9:16', '1:1', '21:9'], default: '16:9'}
        duration: {type: integer, min: 3, max: 15, default: 5}
        # ... megapixels, steps, sol_vae
      stages:
        loading: Loading model
        # ... sol_vae_decode, muxing
        postprocessing: Verifying output
      progress: {rules: [...]}
      presets:
        minimax_h3_ref2va_turbo8:
          model_path: /models/MiniMax-H3-Ref2VA
          lora_path: /models/Minimax-h3-Turbo
          allowed_gpu_profiles: [v100_tp4, v100_tp2]
```

The validator accepts these shapes:

- **Top level:** `timeout_seconds` (default 3600), `executable` (same executable shape as
  runtime profiles), `readiness.probes`, `gpu_profiles` and `kinds`. All except the timeout
  are required.
- **Readiness probe:** `id`, `argv`, and optionally `expect_regex` or `json_expect` (dotted
  JSON paths to scalar expected values).
- **GPU profile:** `label`, non-empty `devices` (non-negative integers), optional `flags`,
  and `safety_floor_mib` (default 1024).
- **Kind:** `label`, `description`, `subcommand`, `scan.argv`, `prompt_binding` (`flag`,
  `label`, `max_length`), `bindings` (required `model` + `output`; optional `lora`,
  `references`), `parameters`, `stages` and optional `progress.rules`, and non-empty
  `presets`.
- **Parameter:** `type` is `enum`, `integer`, `number`, `boolean` or `string`; a `default` is
  required. Enums declare `choices`; integers/numbers declare `min` and `max` and may declare
  `step`; all may declare `label`, `description` and an explicit `flag`. Without a `flag`, the
  long flag is derived from the key (`sol_vae` → `--sol-vae`).
- **Preset:** `label`, optional `description`, absolute server-side `model_path` and optional
  `lora_path`, `allowed_gpu_profiles`, and optional `defaults` overriding kind parameter
  defaults.

### Capability checks

`CapabilityProbe` runs only argv arrays, off the event loop, with the active runtime profile's
environment (managed caches/CUDA paths included):

1. Resolve the active install and its executable (`active_install` / `binary` checks when
   unavailable).
2. Run each `readiness.probes` entry. `1catrt` requires a `onecat --version` match for
   `2.1.x` and a successful `onecat doctor --json` whose `abi_version` is `20400`. The ABI
   probe checks that field only; GPU availability is an admission concern, not a readiness
   probe.
3. Run `<kind> --help` for every declared kind, parse it with the generic clap parser, and
   verify every manifest-bound flag: prompt, model, LoRA, output, reference, parameter and the
   flags of every GPU profile allowed for that kind (for example `--compact`). A missing flag
   fails `help:<kind>` and names the flags.

A capability is `ready` only when every check is `ok`. Reports are cached per engine process;
`?refresh=true` on the presets endpoint re-probes. With no active 1CatRT install, a 2.0.x
binary, a wrong ABI or missing flags, the UI disables Media and shows the failed checks.
Admission (`POST /api/media/jobs`) re-reads the same capability and refuses an unavailable
engine with `503` and `code: "MEDIA_ENGINE_UNAVAILABLE"`.

### Request validation and command construction

- `MediaJobCreate` accepts `preset_id`, `gpu_profile`, `prompt` (1–4000 characters),
  `ref_asset_ids` (up to 9) and `params`. Canonical parameter keys may instead be supplied as
  top-level fields; explicit `params` values win on a conflict, and reserved request fields
  are never overridden by `params`. Unknown parameter keys are rejected.
- The service intersects parameters with the preset manifest: omitted values take the
  preset/kind default; declared types, enum choices, bounds and steps are enforced by a
  manifest-derived Pydantic model. Errors return `422` with a list of
  `{loc, msg, type}` entries.
- The prompt is validated against the manifest `max_length`, must not be blank or contain
  NUL, and is never interpreted by a shell. Reference ids must resolve inside the
  content-addressed asset root (`<media>/assets/<asset_id>.<ext>`) or the request is `422`.
  Preset model/LoRA paths and `--out` paths are server-owned; clients cannot submit paths or
  argv.
- The command builder emits explicit argv: subcommand, model path, prompt, non-boolean
  parameters in manifest order, output (`jobs/<id>/output.mp4`, or
  `jobs/<id>/_output/` in directory mode), LoRA path when present, boolean parameter flags
  when true, repeated reference-image flags, then GPU-profile flags. It refuses any manifest
  flag the scanned help does not advertise and any profile flag missing from help.
- The runtime environment reuses the launch environment contract with
  `gpu_mode: selected`: `CUDA_VISIBLE_DEVICES` is forced to the profile's numeric device list
  and verified before spawn. Engine caches, managed CUDA environment and profile defaults are
  included; secret-named variables are excluded from the recorded baseline.

### Output verification

- `output.mode: file` points the CLI at `jobs/<id>/<artifact>`. `1catrt` video uses
  `output.mp4`. Upstream also writes `output.wav` beside it; it is an engine sidecar in the
  job folder (not the promoted artifact).
- `output.mode: directory` points the CLI at `jobs/<id>/_output/`. After a zero exit, the
  first non-empty file matching the manifest `pattern` is moved to
  `jobs/<id>/<artifact>` (for `1catrt` image: `*.png` → `output.png`). No match fails the job.
- Video is inspected with `ffprobe -print_format json`; the persisted `media_meta` records
  width, height, fps, duration, audio presence/sample rate, codecs, container and size. Image
  metadata is read from PNG/JPEG/WebP headers. A missing, empty, unreadable or malformed
  artifact fails the job; it is never reported `completed`.
- Artifact metadata is recorded with the job before the `completed` transition. Postprocessing
  does not assert 24 fps/32 kHz; it records what the engine produced.

### Current 1CatRT declaration

| Kind | Preset id and label | Model / LoRA | GPU profiles |
| --- | --- | --- | --- |
| Video | `minimax_h3_ref2va_turbo8` — MiniMax H3 Ref2VA · Turbo 8 | `/models/MiniMax-H3-Ref2VA`, `/models/Minimax-h3-Turbo` | `v100_tp4`, `v100_tp2` |
| Image | `minimax_h3_image` — MiniMax H3 Image | `/models/MiniMax-H3-Image` | `v100_tp4`, `v100_tp2` |

- GPU profiles: `v100_tp4` = 4 GPUs `[0,1,2,3]`, no extra flag, TP4; `v100_tp2` = 2 GPUs
  `[0,1]` with `--compact`, TP2. Both use a 1024 MiB safety floor.
- Video parameters: `aspect_ratio` ∈ `16:9 | 9:16 | 1:1 | 21:9` (default `16:9`),
  `megapixels` 0.2–1.5 step 0.05 (default 0.5), `duration` 3–15 (default 5), `steps` 1–50
  (default 8), `sol_vae` boolean (default true). Prompt max 4000 characters; up to 9 reference
  images, exposed as `<Picture N>`.
- Image parameters: `size` ∈ `1024x1024 | 1344x768 | 768x1344 | 1280x720 | 1920x1080` (default
  `1024x1024`), `seed` 0–4294967295 (default 42), `literal_prompt` boolean (default false).
  No reference binding. Prompt max 4000 characters.
- `1catrt` timeout is 3600 s. The timer starts when the CLI is spawned, after lease acquire
  and VRAM drain; waiting to acquire a lease is not counted.

Studio's manifest intentionally narrows the upstream CLI: only the four video aspect ratios
above are offered (upstream also accepts `4:3`, `3:4`, `9:21`), reference **images** only
(upstream also has `--ref-video`/`--ref-audio`), and one prompt per job. These are manifest
data changes, not code changes. See the
[validation boundary](media-job-runner-validation.md#studio-manifest-narrowing) for the
upstream evidence.

## GPU lease lifecycle

The coordinator is a process-wide singleton (`get_gpu_lease_manager()`).
`ProcessRegistry` registers itself weakly by default, so resident servers and one-shot jobs
share leases without the proxy importing media code.

1. The job's preset selects a GPU profile; its manifest device list becomes the lease
   selection (for example `[0,1,2,3]`). The service accepts the job as `queued`; the single
   worker claims the oldest queued job and changes it to `evicting_gpus`.
2. `await leases.acquire(devices, owner=...)` takes an exclusive lease inside a short
   synchronous lock. Overlapping leases wait; waiting never holds the lock across an await.
3. `await leases.prepare(lease, safety_floor_mib=...)` calls every registered process
   registry's `evict_for_lease(lease)`, which stops active (ready) and starting (loading)
   generations whose CUDA selection overlaps the lease through the normal stop path and
   waits for them to exit. Failed/stopped generations and CPU generations are not victims.
   Overlap resolves numeric indices, inherited `"all"` visibility (overlaps every GPU
   selection), and CUDA UUIDs mapped through probe/inventory; an unmapped UUID is treated
   conservatively as overlapping.
4. Prepare then polls the GPU memory probe every 250 ms for up to 10 s. Every target device
   must report `free_mib >= safety_floor_mib`. A drain timeout, missing target device, probe
   failure or eviction failure raises `GpuLeaseDrainError` and never launches. The lease is
   still held and is released by the caller.
5. Only then are `request.json` written and the child spawned in a new session/process group;
   the job becomes `running`. While the lease is active, resident starts that overlap it are
   refused; non-overlapping resident generations stay running.
6. The lease is released in `finally` only after the worker has terminated/reaped the child
   group (success, failure, timeout, cancellation or shutdown). A failed prepare also releases
   it. Release is idempotent and wakes waiters.

`GpuLeaseManager.conflicts(devices)` powers the composer: `evicts` lists resident model ids
that would be stopped by this profile (active + starting only), and `leased` reports an
active overlapping lease. `snapshot()` exposes active leases, waiters and draining lease ids;
`profile_state()` returns just `{evicts, leased}`.

### Resident inference during a lease

`ProcessRegistry.acquire()` and `_load()` check the launch's GPU selection against active
leases before spawning and before returning an existing generation. An overlapping resident
start raises `GpuLeaseBusyError`:

- HTTP `503` through the native proxy with header **`Retry-After: 30`**;
- body `{"error": "<message>", "code": "GPU_LEASE_BUSY", "detail": {"message", "model",
  "lease_id", "owner", "devices", "selection", "retry_after": 30}}`;
- example message: `GPU lease held by 'media:<job id>' on devices [0, 1]; refusing to start
  resident model 'MODEL_ID'.`

No engine process is spawned or auto-loaded while the overlapping lease is held. Requests to
a model that is already loaded on non-overlapping GPUs are unaffected. Ordinary registry
failures remain `502`; VRAM admission remains `409`. After the job releases the lease, a
later request may start the model normally — subject to the usual VRAM admission.

### Recovery and orphan sweep

Startup is also the recovery point:

- `MediaJobStore.mark_interrupted_on_startup()` marks rows still in `evicting_gpus`,
  `running` or `postprocessing` as `failed` with `error = "Gateway restarted during
  execution"` and a `finished_at` stamp. Original `pid`/`pgid`/`started_at` are retained.
- For each swept row, the service calls `reap_orphan_process_group(pgid)`: SIGTERM the group,
  wait up to 5 s, then SIGKILL and wait up to 2 s. Only a still-live recorded process group
  is signalled. The row's event channel is seeded with a terminal `done` payload.
- `queued` rows are left queued and are picked up by the worker after startup; the worker
  also resumes queued work after a graceful restart.
- Graceful shutdown calls `runner.stop()`: the active process group is terminated with the
  same SIGTERM → 5 s → SIGKILL sequence and the active row fails with
  `"Studio shut down during execution"`. Queued rows survive.
- Lease state is in-memory and starts empty in the new process; no lease survives a restart.

## Storage and state

Root: `<STUDIO_DATA_DIR>/media/` (`/app/data/media` in the container; created at startup).

```text
media/
├── media_jobs.sqlite3
├── assets/<first 32 sha256 hex>.<png|jpg|webp>
└── jobs/<32-char uuid hex>/
    ├── request.json      # resolved params, argv, env, device and output contract
    ├── run.log           # merged stdout/stderr, one line at a time
    ├── output.mp4        # or output.png; completed artifact
    ├── output.wav        # 1CatRT video sidecar, when written by the engine
    └── _output/          # image CLI directory before first-match promotion
```

`media_jobs` columns: `id`, `kind`, `status`, `preset_id`, `engine_id`, `gpu_profile`,
`params_json`, `pid`, `pgid`, `progress_json`, `artifact_path`, `media_meta_json`, `error`,
`created_at`, `started_at`, `finished_at`. `artifact_path` is stored relative to the media
root (`jobs/<id>/output.mp4`); artifact paths are validated to stay inside the jobs root.

`params` (and `params_json`) contain `prompt`, `ref_asset_ids` and every resolved parameter
value. `request.json` (schema version 1) additionally records `job_id`, `created_at`, preset,
engine, kind, GPU profile and devices, model/LoRA paths, argv, output contract and the
non-secret environment composition (`set`/`unset`). It is written atomically before spawn and
is the reproduction record for the run.

State transitions:

| From | To | Trigger |
| --- | --- | --- |
| `queued` | `evicting_gpus` | The worker claims the oldest queued job. |
| `queued` | `cancelled` | Cancel before the worker claims it; `error = "Cancelled by user"`. |
| `evicting_gpus` | `running` | Lease acquired, overlapping residents evicted, VRAM floor reached, CLI spawned. |
| `evicting_gpus` | `failed` | Missing capability/install, command-build error, eviction failure, drain timeout, probe failure or missing device. |
| `evicting_gpus` | `cancelled` | Cancel while waiting for the lease or draining. |
| `running` | `postprocessing` | CLI exits zero. |
| `running` | `failed` | Nonzero exit or the manifest timeout. |
| `running` | `cancelled` | Cancel; the worker terminates the process group. |
| `postprocessing` | `completed` | Artifact promoted (directory mode) and verified; metadata persisted. |
| `postprocessing` | `failed` | Artifact missing/empty/malformed, `ffprobe` failure, or other verification error. |

Terminal rows are immutable history and can only be deleted. A cancel request during
`postprocessing` is best-effort: if verification completes first, the job can report
`completed`.

- Jobs are claimed oldest-first; one job runs at a time. New submissions are accepted into
  `queued` (202) even while another job runs.
- `POST /api/media/jobs/{id}/cancel` on a `queued` job atomically marks it `cancelled` with
  `error = "Cancelled by user"` and a `cancelled` progress stage. On an active job it asks the
  worker to stop the group: SIGTERM to the PGID, wait up to 5 s, SIGKILL the group, then
  `cancelled`. Cancelling an already-cancelled job returns it (`200`); cancelling a
  `completed`/`failed` job returns `409`. If the local worker cannot be reached, the service
  terminates the recorded PGID and records `cancelled`.
- The manifest timeout uses the same SIGTERM → 5 s → SIGKILL path and marks the job `failed`
  with the timeout message.
- Any other failure (nonzero exit, output-verification error, drain/probe error, missing
  active install, unexpected exception) marks the job `failed` with the last error text and
  log tail; the error is truncated to 4000 characters.
- `DELETE /api/media/jobs/{id}` is allowed only for terminal rows. `queued` and active rows
  return `409`; a successful delete returns `204` and removes the job row, its folder and its
  event channel. Unknown job ids are `404`, malformed ids are `404`.
- Uploaded assets are content-addressed and shared: deleting a job does not delete assets.
  This change adds no asset-delete endpoint and no automatic retention/GC for jobs or assets.

## API surface

All routes are management routes under `/api/media` with the same management auth/CSRF rules
as the rest of `/api`. Bodies and errors follow the management conventions (`detail`); the
request/response models are in `backend/media/contracts.py`. Full field tables and examples
are in the [API reference](api-reference.md#run-a-media-job).

| Method & route | Contract |
| --- | --- |
| `GET /api/media/presets` | `200` `{ready, capabilities, presets, gpu_profiles, generated_at}`. `ready` is true when any engine capability is ready. `?refresh=true` forces a fresh probe. Each GPU profile includes live `evicts` and `leased`. |
| `POST /api/media/assets` | Multipart `file`; PNG/JPEG/WebP by magic bytes, ≤ 20 MiB. Dedupes by SHA-256; the asset id is the first 32 hex digits. `200` `{asset_id, url, sha256, mime_type, size, filename}`. Empty/unsupported → `400`; too large → `413`. |
| `GET /api/media/assets/{asset_id}` | `200` inline `FileResponse` (immutable cache headers); invalid id → `400`; unknown → `404`. |
| `POST /api/media/jobs` | Body `{preset_id, gpu_profile, prompt, ref_asset_ids?, params?}` (manifest parameter keys also accepted as top-level extras). `202` + job. Unknown preset/invalid profile/parameter or reference → `422`; engine capability not ready → `503` with `code: "MEDIA_ENGINE_UNAVAILABLE"`. |
| `GET /api/media/jobs` | Query `kind`, `status`, `limit` (1–100, default 50), `offset` (≥ 0). `200` `{items, total, limit, offset}`, newest first; invalid status/limit/offset → `422`. |
| `GET /api/media/jobs/{id}` | `200` full job, including parsed `params`, `progress`, `media_meta`, `artifact_url`, `events_url` and `gpu_profile_label`; `404` unknown. |
| `GET /api/media/jobs/{id}/events` | `200` `text/event-stream`; `404` unknown. `snapshot`, then live `progress`/`log`/`status`, then terminal `done`; `: keepalive` comment every 15 s. |
| `POST /api/media/jobs/{id}/cancel` | `200` current/final job. Queued cancels immediately; active waits for the worker's terminal state; `409` for a completed/failed job; already cancelled returns the job; `404` unknown. |
| `DELETE /api/media/jobs/{id}` | `204` for a terminal job (row + folder removed); `409` while queued or active; `404` unknown. |
| `GET`/`HEAD /api/media/artifacts/{id}` | `200` `FileResponse` for a `completed` job's artifact; supports HTTP Range/`206` and HEAD for video scrubbing. `404` when the job is unknown, not completed or the file is missing. |

`GET /api/media/jobs/{id}/events` sends a named `snapshot` event
`{job, progress, logs, done}` (where `done` is a boolean and `logs` is the bounded log array),
then `log` events `{seq, line, ts}` with the sequence as the SSE `id`, `progress` payloads
`{stage, step, total_steps, elapsed_s, message, ...}`, optional `status` payloads from the
event hub, and a terminal `done` carrying the serialized job; the stream then closes. A
terminal job gets a snapshot plus `done` and closes. A reconnect starts a new snapshot; the
service does not resume from `Last-Event-ID`.

## Media workspace

Route `/media`, navigation label **Media**. The workspace is engine-neutral and driven by the
preset/capability response.

- **Composer** (left): mode toggle derived from the offered kinds; preset select; GPU-profile
  select restricted to the preset's `allowed_gpu_profiles`, with live eviction/lease badges
  from `evicts`/`leased`; reference-image dropzone and thumbnails only when the preset
  advertises references (`Picture N` labels, reorder, click-to-insert `<Picture N>` at the
  prompt cursor); prompt field; collapsible advanced fields rendered from `preset.params`
  (enum/number/integer/boolean, labels, bounds, defaults). A failed capability check disables
  submission and shows the failed checks and details.
- **Active run** (right): subscribes to the job's `events_url`; shows the current stage label,
  step progress when reported, elapsed time, cancel, and a collapsible live log; reloads from
  `GET /api/media/jobs/{id}` plus the SSE snapshot after reconnecting or refreshing.
- **Gallery**: completed `<video controls playsinline preload="metadata">` and `<img>` cards
  with metadata badges (duration, audio sample rate, dimensions, GPU profile, wall time),
  Download, Delete with confirmation, and **Reuse Params** (preset, GPU profile, prompt,
  parameter values and the same reference asset ids).
- Capability refresh re-runs the probes; queued/active jobs survive page reload because they
  are read from the durable API, not from client storage.

The workspace follows the shared frontend conventions (API module and store, accessible
names/live regions, keyboard operation, responsive reflow, reduced motion).

## Validation

Software/fixture tests cover lease exclusivity, overlap and eviction, fake-probe VRAM drain
admission, the `503` + `Retry-After: 30` resident refusal, `one_shot_jobs` schema rejection,
clap help scanning against checked-in `onecat` help fixtures, command argv/path safety, store
transitions and restart sweep, process-group cancellation escalation with fake processes,
artifact Range serving, upload validation/deduplication, SSE replay/live events, and Media
workspace interaction with API-boundary mocks.

They do not prove that a real `onecat 2.1.0` binary loads its CUDA backend on V100 GPUs,
generates valid 24 fps/32 kHz media, drains real VRAM, or runs within the manifest timeout.
Those remain real-hardware acceptance checks. See
[media job runner validation boundary](media-job-runner-validation.md) for the software vs
hardware split, the hardware checklist, and the upstream v2.1.0 sources that ground the
1CatRT declaration.
