# Generic one-shot media job runner

Studio serves two kinds of inference work through one GPU admission layer:

- **Resident servers** stay loaded and answer HTTP requests (`/v1/chat/completions`, audio tasks, …).
- **One-shot jobs** acquire GPUs exclusively, run one engine CLI subcommand until exit, verify
  and persist its artifact, then release the GPUs.

The runner and the Media workspace are engine-neutral. Engine names, subcommands, GPU profiles,
preset model paths, tunable parameters, defaults, bounds, flag bindings, readiness probes and
progress patterns live in the owning engine's YAML definition (`one_shot_jobs`) plus the CLI help
discovered from the installed binary. No engine ID may be branched on in `backend/media/`,
`backend/proxy/`, or `frontend/`.

## Runtime pieces

| Piece | Module | Responsibility |
| --- | --- | --- |
| Shared GPU lease manager | `backend/proxy/studio/leases.py` | Exclusive device leases, overlaps, evict registered resident processes, VRAM-drain polling, LLM block/eviction. |
| Manifest projection | `backend/media/manifest.py` | Read `one_shot_jobs` from validated definitions; resolve presets, GPU profiles, param schemas, stage labels and output contract. |
| CLI probing | `backend/media/capabilities.py` | Resolve the installed binary, run declaration-driven probes (`--version`, `doctor --json`, `<kind> --help`), verify ABI + supported flags, cache status. |
| Command builder | `backend/media/command.py` | Validate resolved params against manifest bounds, resolve asset IDs inside the asset root, build explicit `argv`, `cwd`, `env` and request document. Never uses a shell. |
| Durable store | `backend/media/store.py` | SQLite `media_jobs`, job folders, state transitions, orphan recovery. |
| Asset store | `backend/media/assets.py` | Content-hashed PNG/JPEG/WebP uploads, magic-byte validation, dedupe, containment. |
| Event hub | `backend/media/events.py` | Bounded per-job log ring + progress + subscriber queues for SSE. |
| Worker/supervisor | `backend/media/runner.py` | One active job at a time, process-group spawn, stream logs, progress rules, timeout/cancel with SIGTERM→5s→SIGKILL, orphan reaping, postprocessing. |
| Service + routes | `backend/media/service.py`, `backend/media/routes.py` | API orchestration, capability gating, asset upload, job CRUD/cancel, SSE, artifact Range serving. |

`backend/media/` has no import-time dependency on a specific engine definition. Tests inject a
definition/manifest registry, fake binary, fake probe and fake process launcher.

## GPU lease lifecycle

The manager is a process-wide singleton (`get_gpu_lease_manager()`). `ProcessRegistry` registers
itself with it by default, so resident servers and one-shot jobs share the same leases without the
proxy manager importing media code.

1. The job's manifest GPU profile resolves target indices (for example TP4 → `[0,1,2,3]`).
2. `await leases.acquire(devices, owner=job_id)` takes an exclusive lease inside the coordinator
   lock. Overlapping leases wait until released.
3. `await leases.prepare(lease, safety_floor_mib=profile.safety_floor_mib)` evicts every registered
   resident generation whose CUDA selection overlaps the lease (including inherited `"all"` and
   UUID selections), waits for those process groups to stop, then polls the GPU memory probe every
   250 ms up to 10 s. Every target device must report at least `safety_floor_mib` free MiB; a missing
   device or probe failure is an admission failure, never a silent launch. A `--compact`-style
   TP2 flag comes from the profile, while `CUDA_VISIBLE_DEVICES` is always set explicitly to the
   selected indices.
4. While leased, `ProcessRegistry.acquire()` / `_load()` must reject an overlapping resident model
   with a typed `RegistryError` mapped to HTTP **503** and **`Retry-After: 30`**; it must never spawn
   or auto-load on a leased GPU. Existing overlapping generations are stopped by step 3.
5. The service always releases the lease in `finally` after the worker has terminated/reaped the
   child process group (success, failure, timeout, cancellation or shutdown).

`GpuLeaseManager` exposes a snapshot/conflict query so `GET /api/media/presets` can mark each GPU
profile with `evicts: [model ids]` and `leased: bool` for the composer's live eviction badge.

## Manifest shape (`one_shot_jobs`)

`one_shot_jobs` is a schema-v2 engine-definition section. All fields are declarative; unknown keys
are rejected. The first consumer is `backend/engines/definitions/1catrt.yaml`.

```yaml
one_shot_jobs:
  timeout_seconds: 3600              # default 3600
  executable:                        # same executable shape as runtime_profiles
    kind: native_artifact
    name: server_binary_path
  readiness:
    probes:
      - id: version
        argv: [--version]
        expect_regex: '\b2\.1\.\d+\b'
      - id: doctor
        argv: [doctor, --json]
        json_expect: {abi_version: 20400}
  gpu_profiles:
    v100_tp4:
      label: 4× V100 TP4
      devices: [0, 1, 2, 3]
      flags: []
      safety_floor_mib: 1024
    v100_tp2:
      label: 2× V100 TP2
      devices: [0, 1]
      flags: [--compact]
      safety_floor_mib: 1024
  kinds:
    video:
      label: Video
      description: ...
      subcommand: [video]
      scan:
        argv: [video, --help]
      prompt_binding: {flag: --prompt, label: Prompt, max_length: 4000}
      bindings:
        model: {flag: --model, source: model_path, required: true}
        lora: {flag: --lora, source: lora_path, optional: true}
        output: {flag: --out, mode: file, artifact: output.mp4}
        references: {flag: --ref-image, max: 9}
      parameters:
        aspect_ratio: {label: Aspect ratio, type: enum, choices: ['16:9', '9:16', '1:1', '21:9'], default: '16:9'}
        megapixels: {type: number, min: 0.2, max: 1.5, step: 0.05, default: 0.5}
        duration: {type: integer, min: 3, max: 15, default: 5}
        steps: {type: integer, min: 1, max: 50, default: 8}
        sol_vae: {type: boolean, default: true}
      stages:
        loading: Loading model
        encoding: Encoding prompt
        denoise: Denoising
        sol_vae_decode: Decoding latents
        muxing: Muxing audio and video
        postprocessing: Verifying output
      progress:
        rules:
          - {stage: loading, regex: '"load_ms"\s*:'}
          - {stage: denoise, regex: '(?i)denois\w*[^\n]*?(?P<step>\d+)\s*/\s*(?P<total_steps>\d+)'}
      presets:
        minimax_h3_ref2va_turbo8:
          label: MiniMax H3 Ref2VA · Turbo 8
          model_path: /models/MiniMax-H3-Ref2VA
          lora_path: /models/Minimax-h3-Turbo
          allowed_gpu_profiles: [v100_tp4, v100_tp2]
```

Rules:

- Parameter flags are discovered from the scanned `<kind> --help` catalogue by normalizing the
  primary long flag (`--sol-vae` → `sol_vae`); a manifest parameter may carry an explicit `flag`.
  Every prompt/model/LoRA/output/reference/profile flag and every parameter flag must be advertised
  by the scanned help, otherwise the capability is `ready: false` and the UI is disabled.
- Supported parameter types: `enum`, `integer`, `number`, `boolean`, `string`. Bounds/choices/default
  are manifest data. Video's tight bounds are exactly: aspect ratio ∈ `16:9|9:16|1:1|21:9`,
  duration 3–15, steps 1–50, megapixels 0.2–1.5. Image exposes its own scanned parameters (for
  example `size`, `seed`, `literal_prompt`); no media kind shares hardcoded extra flags.
- Preset `defaults` may override kind parameter defaults. All resolved values are persisted.
- `output.mode: file` writes directly to `jobs/<id>/<artifact>`. `output.mode: directory` points
  `--out` at a job-owned directory and promotes the first matching file (e.g. PNG) to the canonical
  `jobs/<id>/<artifact>`. Video postprocessing runs `ffprobe` JSON; image postprocessing validates
  dimensions from the file header. Missing/empty artifacts fail the job.
- The only accepted file inputs from a client are content-hashed asset IDs. Preset paths come from
  the server manifest. Clients cannot submit arbitrary paths or argv.

## Storage and state

Root: `<STUDIO_DATA_DIR>/media/` (`/app/data/media` in the container).

```text
media/
├── media_jobs.sqlite3
├── assets/<sha256-prefix>.<ext>
└── jobs/<job_id>/
    ├── request.json   # exact resolved params + executable/argv/env/cwd
    ├── run.log        # merged stdout/stderr
    ├── output.mp4     # or output.png
    └── output.wav     # optional engine sidecar
```

SQLite `media_jobs`: `id` (UUID hex), `kind`, `status`, `preset_id`, `engine_id`, `gpu_profile`,
`params_json`, `pid`, `pgid`, `progress_json`, `artifact_path` (relative to media root),
`media_meta_json`, `error`, `created_at`, `started_at`, `finished_at`.

State machine: `queued → evicting_gpus → running → postprocessing → completed | failed | cancelled`.
`POST cancel` on a queued job marks it cancelled immediately. Any active phase requests cancellation;
the worker sends SIGTERM to the PGID, waits up to 5 s, then SIGKILL, and marks `cancelled`. Timeouts
use the same termination path and mark `failed`. Shutdown terminates the active group; startup marks
rows still in `evicting_gpus`, `running` or `postprocessing` as failed
(`Gateway restarted during execution`) and reaps any still-live recorded PGID.

`request.json` is written before spawn and includes resolved params, executable, full `argv`, cwd,
selected GPU indices and non-secret environment composition. `run.log` contains every stdout/stderr
line. A bounded in-memory tail supplies failure text and SSE replay.

## API

All management routes sit under `/api/media` (same management auth/CSRF rules as the rest of
`/api`). Errors use `{"detail": ...}` like other management endpoints.

| Method & route | Contract |
| --- | --- |
| `GET /api/media/presets` | `{ready, capabilities, presets, gpu_profiles}`. `capabilities` is a list per engine with `{engine_id, engine_label, ready, probed_at, checks:[{id,label,status,detail}]}`. Each preset carries `id, label, description, kind, kind_label, engine_id, engine_label, subcommand, defaults, params, allowed_gpu_profiles, max_reference_images, prompt, output, stages`. Each GPU profile carries `id,label,engine_id,devices,safety_floor_mib,flags,evicts,leased`. `?refresh=true` forces a fresh probe. |
| `POST /api/media/assets` | Multipart field `file`. Accepts PNG/JPEG/WebP by magic bytes, ≤20 MiB. Deduplicates by SHA-256. Returns `{asset_id,url,sha256,mime_type,size,filename}`. |
| `GET /api/media/assets/{asset_id}` | `FileResponse` of an uploaded asset (for thumbnails), strict ID validation/containment. |
| `POST /api/media/jobs` | Body: `preset_id`, `gpu_profile`, `prompt`, `ref_asset_ids`, `params` (also accepts canonical parameter keys as top-level extras). Validates shape in Pydantic and manifest bounds before enqueue. `202` + job. |
| `GET /api/media/jobs` | Query `kind`, `status`, `limit` (1–100, default 50), `offset`. Returns `{items,total,limit,offset}`, newest first. |
| `GET /api/media/jobs/{id}` | Full job, parsed `params`/`progress`/`media_meta` plus raw `*_json` columns, artifact URL and event URL. |
| `GET /api/media/jobs/{id}/events` | SSE (`text/event-stream`): initial `snapshot` `{job, progress, logs, done}`, live `progress` and `log` events, terminal `done` carrying the job, heartbeat comments. Terminal jobs replay their log tail and finish. |
| `POST /api/media/jobs/{id}/cancel` | Cancel queued/active job; returns the current/final job. Finished jobs return 409. |
| `DELETE /api/media/jobs/{id}` | Delete finished job + its folder; active job returns 409. Returns 204. |
| `GET /api/media/artifacts/{id}` | `FileResponse` for the completed artifact so HTTP Range/206 works for video scrubbing. Supports HEAD. |

Job JSON adds convenience fields (`params`, `progress`, `media_meta`, `artifact_url`,
`events_url`, `gpu_profile_label`). Raw DB column names (`params_json`, etc.) are preserved in the
response for reproducibility/inspection. `params` contains `prompt`, `ref_asset_ids` and all
resolved manifest parameters; this is what "Reuse Params" hydrates.

## Frontend

Route `/media`, nav label `Media`. Engine-neutral components under `frontend/src/components/media/`
and API calls in `frontend/src/api/media.ts`; state in `frontend/src/stores/media.js` (or a
composable following existing conventions).

- **Composer** (left): mode toggle derived from offered kinds, preset select, allowed GPU-profile
  select with live eviction badge, reference-image dropzone (only when the preset advertises a
  reference binding), thumbnails `Picture N` with drag/reorder + click-to-insert `<Picture N>` at
  the prompt cursor, prompt textarea, collapsible Advanced fields rendered from `preset.params`.
  Capability failure disables submission and shows the failed checks.
- **Active run** (right): EventSource subscription, stage pill, step bar, elapsed timer, cancel and
  collapsible live log. Reconnects/reloads from `GET` + SSE snapshot.
- **Gallery**: completed `<video controls playsinline preload="metadata">` or `<img>` cards, badges
  from media metadata (`duration · audio sample rate · GPU profile · wall time`), Download, Delete
  with confirmation, and **Reuse Params** (preset, gpu profile, prompt, parameter values, and the
  same `ref_asset_ids`).

## Validation

Software tests cover lease exclusivity/eviction/drain/LLM-503, schema rejection, CLI scan, command
argv/path safety, store transitions/restart sweep, cancellation PGID escalation with fakes,
artifact Range, upload validation/dedupe, SSE replay/live, and frontend composer/active/gallery
interactions. Hardware validation with real onecat and V100s remains a deployment check; mocked
toolchains do not prove ABI, CUDA kernels, VRAM drain or throughput.
