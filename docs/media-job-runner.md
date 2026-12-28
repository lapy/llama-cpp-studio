# Generic one-shot media job runner

Studio serves two kinds of inference work through one GPU admission layer:

- **Resident servers** stay loaded and answer HTTP requests (`/v1/chat/completions`, audio tasks, …).
- **One-shot media jobs** acquire exclusive GPUs, run one engine CLI subcommand until exit,
  verify and persist its artifact, then release the GPUs.

The runner, its API, the OpenAI media task path, the unified gallery and the `/media`
workspace are engine-neutral. No Python or frontend code for this feature names an engine,
model, preset, GPU profile or CLI flag. Generic runner mechanics (`executable`, readiness
probes, GPU profiles) live in the owning engine's YAML definition. Task kinds, subcommands,
CLI bindings, preset model paths, tunable parameters, defaults, bounds, progress patterns and
output rules live in data-only media model catalog profiles; CLI help scanned from the
installed binary and the API descriptors those produce stay derived views. The `1catrt`
values in this document are the current data those generic mechanisms consume, not code
branches. No engine ID may be branched on in `backend/media/`, `backend/proxy/` or
`frontend/` for this feature.

The first consumer is the `1catrt` definition: `onecat video` (MiniMax-H3 Ref2VA) and
`onecat image` (MiniMax-H3 Image). The runner is not a model-serving API: it has no
`/v1/media` route and does not load a model server. Jobs are durable records, created
through `/api/media/jobs`, the `/media` workspace, or (when a model selects a one-shot
**media task handler**) the OpenAI-style `/v1/images/generations` and
`/v1/videos/generations` endpoints.

**Validation status (2026-12-28).** Automated coverage is software/fixture plus a completed
real-hardware run in an isolated Unraid dev container (4× V100 TP4; 1CatRT 2.1.0 source
build; audio.cpp 0.9.9): real readiness, management-origin OpenAI-style image/video and
native-origin image, Media UI image/video, and real audio TTS saved to Gallery. TP2, an exhaustive
parameter matrix, real eviction/cancel/recovery/timeout, hardware plain-forward and
VRAM/throughput measurements remain unrecorded. See
[media job runner validation boundary](media-job-runner-validation.md#real-hardware-validation-2026-12-28)
for the results and limits.

## Media model catalog and task-generation models

Model profiles and weights are **not** declared in an engine definition. `one_shot_jobs`
stays engine-level for generic runner mechanics only (executable, readiness probes, GPU
profiles; legacy engines may still declare kinds inline). Task kinds, CLI bindings,
parameter schemas, stage/progress grammar, presets and weight recipes live in the same
versioned, data-only **media model catalog**:

- `backend/media/model_catalogs/<engine-id>.json` is the bundled, curated seed. Provenance is
  recorded in the catalog and the full sync runbook lives in
  [1Cat media catalog: curation and upstream sync](1cat-media-catalog-sync.md);
- `<data>/media/model_catalogs/<engine-id>.json` adds or overrides entries without a Studio
  release;
- an installed engine can ship `media-models.json` (or `model-catalog/media-models.json`)
  under its install, source, checkout, workspace or binary directory; those manifests are
  discovered automatically.

The catalog has `task_kinds` (label, description, subcommand, scan argv, prompt/model/IO
bindings, parameter schemas, stages, progress rules), `components` (id, label, pinned files)
and `models` (label, description, kind, preset id, `preset_profile` with label/model path/
allowed GPU profiles, task, component ids). Files carry repository, full pinned revision,
source path, destination, byte size and SHA-256. H3 uses eight reusable components:
tokenizer, Qwen3-VL INT8 text encoder, Ref2VA INT8 diffusion weights, three video/Sol/audio
VAEs, Turbo 8-step LoRA, Image INT8 diffusion weights, the shared image VAE and the Image
NVFP4 weights. The curated catalog carries all models supported by our 1CatRT one-shot
adapter:

| Kind | Model / preset | Variant | Files | Size | Hardware status |
| --- | --- | --- | --- | --- | --- |
| Video | `minimax_h3_ref2va_turbo8` — MiniMax H3 Ref2VA · Turbo 8 | Ref2VA INT8 + Turbo 8-step LoRA | 7 | 59,484,346,203 B (~59.5 GB) | Hardware-validated 2026-12-28 |
| Image | `minimax_h3_image` — MiniMax H3 Image | H3 Image INT8 ConvRot | 4 | 49,296,194,669 B (~49.3 GB) | Hardware-validated 2026-12-28 |
| Image | `minimax_h3_image_nvfp4` — MiniMax H3 Image · NVFP4 | NVFP4 diffusion + AWQ text encoder | 4 | 29,400,275,516 B (~29.4 GB) | Software/recipe verified only; no new GPU run |

The tokenizer is shared by all three; video and INT8 image share the Qwen3-VL INT8 text
encoder; INT8 and NVFP4 image share the image VAE. The union is 11 unique blobs /
109,856,904,118 bytes (~109.9 GB, 102.3 GiB); the tokenizer, text encoder and image VAE are
downloaded once. Upstream 1Cat Studio's `h3_video.py`/`h3_image.py` recipes and
`components.json` are the inspection sources, not runtime imports; the upstream recipes use
`master` revisions and a different file set, so Studio pins each file to a verified HF commit
and SHA-256 (see the [sync runbook](1cat-media-catalog-sync.md)). The catalog mirrors
upstream 1Cat Studio's data-only `creative/components.json` + `presets.py` approach rather
than putting model lists in the engine or parsing prose docs.

**Profiles load the same way as recipes.** `load_manifest_registry()` reads bundled, user
and engine-provided catalogs, merges `task_kinds` and model profiles by id, and validates
the resulting kinds with the same strict schema used for inline declarations. `1catrt.yaml`
therefore contains no H3 kinds, presets, parameters, progress grammar or model paths:
adding or overriding a task model is catalog data, and a user/engine catalog can add a new
kind/preset without editing YAML. A later model override that omits `preset_profile` keeps
the earlier profile (for example a Search label override). Invalid catalog profiles are
logged and skipped rather than breaking startup. Engine parameter scan/activation reloads
the manifest registry in place, invalidates the catalog Search cache and refreshes existing
task-model records; a Search entry is still exposed only when that effective manifest
declares its `preset` and kind. A recipe for a removed or unknown preset disappears.

**Search is the only acquisition surface.** The `Media weights` provider feeds the normal
Model Search result list, with engine, task (`text-to-video` / `text-to-image`), provider,
install-method (`media_bundle`), input/output modality and engine facets. Search for
`MiniMax H3` (or filter provider = Media weights) and choose **Download**. The install task
(`media_weights_install`, single-flight per engine+recipe, cancellable with progress) streams
pinned files into content-addressed blobs under
`<data>/media/weights/blobs/<sha-prefix>/<sha>/`; verified blobs are symlinked into the
preset's `model_path` (hardlink/copy fallback). Existing files are SHA-256 checked: valid
manual staging is accepted, a mismatch is refused rather than overwritten. Shared components
are never downloaded twice. Allow roughly weight size plus 2 GiB for the engine `.1cw` pack
cache; ~200–250 GB free is prudent for all three H3 models. All supported upstream recipes
are listed in the [sync runbook's support matrix](1cat-media-catalog-sync.md#supported-tasks-and-models-in-studio);
FL2VA/keyframe/FastH3/Z-Image tasks are deliberately excluded because the one-shot CLI does
not execute them.

**Preset targets are deployment-relative by default.** `model_path` accepts an absolute
server-side path or a `{data_dir}/...` token resolved at runtime to Studio's writable data
root (`/app/data` in the container). The 1CatRT presets use
`{data_dir}/models/MiniMax-H3-Ref2VA`, `{data_dir}/models/MiniMax-H3-Image` and
`{data_dir}/models/MiniMax-H3-Image-NVFP4`, so a production container that mounts only its
data root (no `/models`) receives `/app/data/models/...` without extra mounts. Deployments that already mount weights at
`/models/...` can keep an explicit absolute override in the catalog `preset_profile`. Before
starting any transfer the installer creates and checks the target directory, and reports an
actionable error if this process cannot write there.

A completed download registers one managed **task-generation model** per recipe
(`taskgen-<engine-id>-<recipe-id>`) in the ordinary model library. Its model record carries
`task_generation` identity (catalog id, preset, kind, model path, components/files) and its
config carries:

- `media_task_handler` / `media_task_presets` / `media_task_gpu_profiles` — task routing;
- `media_task_defaults` — editable defaults for every declared preset parameter (H3 video:
  aspect ratio, megapixels, duration, steps, Sol VAE; image: size, seed, literal prompt, and
  the NVFP4 diffusion/AWQ text-encoder selectors);
- `media_task_reference_limit` — per-model reference-image cap (0–preset maximum).

![Media weights in Model Search](screenshots/search-media-weights.png)

Search's **Configure** action opens the standard `/models/<id>/config` page. Task models hide
serving Runtime/Launch tabs and Start/Apply actions; **Overview** gets a **Task generation**
section for kind, preset, GPU profile, reference limit, OpenAI routing, default parameters and
**Open in Media**, while **Names** keeps the usual routing-alias editing. The model appears in
the library with Configure (not Start), and delete/rename work through the normal lifecycle.
![Task-generation model configuration](screenshots/task-generation-config.png)

Task kind/preset options are limited to presets that use the installed model directory.
Clearing OpenAI routing keeps the model usable from Media; re-enabling restores the handler,
preset and profile for the task kind.

`POST /v1/images/generations` and `/v1/videos/generations` apply saved defaults before request
parameters; explicit request values always win. `media_task_reference_limit` caps
`ref_asset_ids`. **Open in Media** carries the preset and model id into the Generate tab, which
prefills saved defaults, a permitted GPU profile and the reference limit; direct Media preset
selection without a model keeps using the manifest defaults. Saving in Model Config is still
explicit before those values are used.

## Implementation map

| Piece | Module | Responsibility |
| --- | --- | --- |
| Shared GPU lease coordinator | `backend/proxy/studio/leases.py` | `GpuLeaseManager`, exclusive device leases, overlap/conflict queries, resident eviction, VRAM-drain admission and drain errors. |
| Proxy lease integration | `backend/proxy/studio/registry.py`, `dataplane.py`, `backend/proxy/launch_spec.py` | Registers `ProcessRegistry` with the coordinator; records each generation's CUDA selection; refuses overlapping resident starts with HTTP 503 + lease-aware `Retry-After`; evicts through the normal stop path. |
| `one_shot_jobs` schema | `backend/engines/definitions/schema_jobs.py` | Strict validation of generic runner mechanics, merged catalog task kinds/presets and their cross-references (presets ↔ GPU profiles ↔ parameters ↔ stages). |
| Generic clap help scan | `backend/engines/scan/clap_help.py` | Parses `<kind> --help` output and reports required flags the CLI does not advertise. |
| Manifest projection | `backend/media/manifest.py`, `backend/media/model_catalog.py` | Merges catalog `task_kinds` + model `preset_profile` data into the engine's `one_shot_jobs` (`load_media_task_kinds`, in-place registry refresh) and projects presets, parameter/GPU-profile descriptors, stage labels and output contracts. |
| Capability probes | `backend/media/capabilities.py` | Resolves the active executable, runs declared probes and kind help scans, caches per-engine readiness and check details off the event loop. |
| Command builder | `backend/media/command.py` | Validates resolved parameters against the manifest, contains asset paths, and builds explicit argv and environment. Never uses a shell. |
| Progress and artifact checks | `backend/media/progress.py`, `backend/media/ffprobe.py` | Ordered regex progress rules; `ffprobe` JSON metadata for video; PNG/JPEG/WebP header dimensions for image. |
| Durable store | `backend/media/store.py` | SQLite `media_jobs`, job folders, allowed state changes, startup sweep, contained artifact paths. |
| Asset store | `backend/media/assets.py` | Content-addressed PNG/JPEG/WebP uploads, magic-byte validation, deduplication, containment. |
| Event hub | `backend/media/events.py` | Bounded per-job log ring, latest progress, terminal payload and subscriber queues for SSE. |
| Worker | `backend/media/runner.py` | One active job at a time; lease → evict/drain → spawn → stream → verify → release; timeout/cancel group termination; orphan reaping. |
| Service and routes | `backend/media/service.py`, `backend/media/routes.py`, `backend/media/contracts.py` | API orchestration, capability gating, uploads, queue/cancel/delete, SSE, artifact Range serving, Pydantic contracts. |
| OpenAI-style task routing | `backend/media/openai_tasks.py`, `backend/media/openai_videos.py`, `backend/media/openai_proxy.py`, dispatch in `backend/proxy/studio/dataplane.py` | Resolves a model's media task handler, maps `/v1/images/generations` and `/v1/videos/generations` to a media job and waits for the result; maps `/v1/videos` to an asynchronous OpenAI `Video` job with retrieve/list/content/cancel/delete; leaves plain forwarding untouched when no handler is configured; management-origin passthrough; rejects task-generation models on serving routes. |
| Model media-task selection | `backend/models/config.py`, `backend/model_config_templates.py`, `backend/media/openai_tasks.py` | Model-level `media_task_handler` / `media_task_presets` / `media_task_gpu_profiles` fields, save-time validation and template carry-over; `GET /api/engines` handler metadata. |
| Media model catalog | `backend/media/model_catalog.py`, `backend/media/model_catalogs/`, `backend/media/task_models.py`, `backend/media/weight_provider.py` | Curated data-only task kinds + model profiles + components + recipes (H3 Ref2VA video, image INT8 and NVFP4), catalog-source merge (bundled/user/engine manifests), Search provider, task-generation model records and config defaults. Provenance/sync: [1cat-media-catalog-sync.md](1cat-media-catalog-sync.md). |
| Media weights download | `backend/media/weight_install.py` | Cancellable pinned-install task; SHA-256 content-addressed blobs, shared-component reuse, verified symlink materialization and model registration. |
| Task model UI | `frontend/src/components/models/TaskGenerationConfig.vue`, `frontend/src/utils/catalogSearchMetadata.js`, `frontend/src/components/models/ModelConfigOverview.vue`, `ModelCardActions.vue` | Search provider/task filters, Download -> Configure -> Model Config task section; defaults, GPU profile, reference limit and OpenAI routing. |
| Persisted audio results | `backend/media/audio_results.py`, `backend/media/audio_routes.py` | Generic upload/list/metadata/audio/delete store for the Audio tab's saved clips and the unified Gallery. |
| Media workspace | `frontend/src/views/MediaHubView.vue`, `MediaGalleryView.vue`, `MediaWorkspace.vue`, `AudioWorkspace.vue`, `frontend/src/components/media/`, `frontend/src/api/media.ts`, `frontend/src/stores/media.js`, `frontend/src/stores/audioGallery.js` | Unified `/media` hub with Audio, Generate and Gallery subtabs; composer/live run; combined audio + visual gallery. |

`backend/media/` does not import a specific engine definition. Tests inject a manifest
registry, fake binary/probe, asset store and process launcher.

## Engine declaration and CLI scanning

`one_shot_jobs` is an optional schema-v2 engine-definition section. In the engine definition
it declares generic runner mechanics; `kinds` may be empty or omitted because task kinds and
presets are merged from catalog profiles at manifest load. The effective manifest is
validated with the same strict vocabulary: unknown keys are rejected at every level, and
cross-references are checked: preset GPU profiles must exist, preset `defaults` must name
declared parameters with valid values, parameter flags and bindings must not collide,
`lora_path` requires a LoRA binding, and progress-rule stages must be declared (or be
`postprocessing`). Definitions without the section, or with no kinds from either source, do
not appear in Media.

A compact excerpt of the `1catrt` generic runner declaration:

```yaml
one_shot_jobs:
  timeout_seconds: 3600
  executable: {kind: native_artifact, name: server_binary_path}
  readiness:
    probes:
      - {id: version, argv: [--version], expect_regex: '\b2\.1\.\d+\b'}
      - {id: doctor, argv: [doctor, --json], json_expect: {abi_version: [20400, 20401], healthy: true}}
  gpu_profiles:
    v100_tp4: {label: 4× V100 TP4, devices: [0, 1, 2, 3], flags: [], safety_floor_mib: 1024}
    v100_tp2: {label: 2× V100 TP2, devices: [0, 1], flags: [--compact], safety_floor_mib: 1024}
  # No kinds, presets, parameters or model paths here: the media model catalog
  # profiles supply them.
```

A compact sketch of the matching catalog entry
(`backend/media/model_catalogs/1catrt.json`):

```json
{
  "task_kinds": {
    "video": {
      "label": "Video",
      "description": "MiniMax-H3 Ref2VA 8-step Turbo video with native 32 kHz stereo audio.",
      "subcommand": ["video"],
      "scan": {"argv": ["video", "--help"]},
      "prompt_binding": {"flag": "--prompt", "label": "Prompt", "max_length": 4000},
      "bindings": {
        "model": {"flag": "--model", "source": "model_path", "required": true},
        "output": {"flag": "--out", "mode": "file", "artifact": "output.mp4"}
      },
      "parameters": {"duration": {"type": "integer", "min": 3, "max": 15, "default": 5}},
      "stages": {"loading": "Loading model", "postprocessing": "Verifying output"},
      "progress": {"rules": []}
    }
  },
  "models": {
    "minimax_h3_ref2va_turbo8": {
      "label": "MiniMax H3 Ref2VA · Turbo 8",
      "task": "text-to-video",
      "kind": "video",
      "preset": "minimax_h3_ref2va_turbo8",
      "preset_profile": {
        "label": "MiniMax H3 Ref2VA · Turbo 8",
        "description": "Ref2VA video with the Turbo 8-step LoRA, on 4-GPU TP4 or 2-GPU compact TP2.",
        "model_path": "{data_dir}/models/MiniMax-H3-Ref2VA",
        "allowed_gpu_profiles": ["v100_tp4", "v100_tp2"]
      },
      "components": ["h3-tokenizer", "h3-qwen3vl-int8"]
    }
  }
}
```

The optional `lora` binding in the full video kind is not used by the current 1CatRT presets:
no `lora_path` is set, so `--lora` is not passed. The Turbo 8-step LoRA auto-loads from the
model directory's `loras/`. The preset's `model_path` is catalog profile data and can be
changed there (or overridden by a user/engine catalog without editing the engine YAML).
`{data_dir}` resolves to Studio's writable data root (`/app/data` in the container), so
defaults land under `<data>/models/...` instead of assuming a writable `/models` mount. An
absolute path such as `/models/...` remains valid for deployments that mount weights there.

The validator accepts these shapes:

- **Top level:** `timeout_seconds` (default 3600), `executable` (same executable shape as
  runtime profiles), `readiness.probes`, `gpu_profiles` and optional `kinds`. All except
  timeout and `kinds` are required at the engine-definition level; the merged manifest must
  contain non-empty `kinds`.
- **Readiness probe:** `id`, `argv`, and optionally `expect_regex` or `json_expect` (dotted
  JSON paths to a scalar expected value or a non-empty list of accepted scalar values).
- **GPU profile:** `label`, non-empty `devices` (non-negative integers), optional `flags`,
  and `safety_floor_mib` (default 1024).
- **Kind:** `label`, `description`, `subcommand`, `scan.argv`, `prompt_binding` (`flag`,
  `label`, `max_length`), `bindings` (required `model` + `output`; optional `lora`,
  `references`), `parameters`, `stages` and optional `progress.rules`, and non-empty
  `presets`. Catalog `task_kinds` hold everything except `presets`; model entries contribute
  their `preset_profile` to the kind's presets.
- **Parameter:** `type` is `enum`, `integer`, `number`, `boolean` or `string`; a `default` is
  required. Enums declare `choices`; integers/numbers declare `min` and `max` and may declare
  `step`; all may declare `label`, `description` and an explicit `flag`. Without a `flag`, the
  long flag is derived from the key (`sol_vae` → `--sol-vae`).
- **Preset (`preset_profile`):** `label`, optional `description`, server-side `model_path`
  (absolute or `{data_dir}/...`), optional `lora_path` (same forms), `allowed_gpu_profiles`,
  and optional `defaults` overriding kind parameter defaults.

### Capability checks

`CapabilityProbe` runs only argv arrays, off the event loop, with the active runtime profile's
environment (managed caches/CUDA paths included). It sets `CUDA_VISIBLE_DEVICES` to the
union of the manifest's declared GPU-profile devices, so `doctor` reports on the GPUs jobs
can use rather than unrelated cards on a mixed-GPU host. On the 2026-12-28 test host, all
five GPUs visible made `doctor` unhealthy because the RTX 3090 Ti is SM86 while the backend
is sm70; `CUDA_VISIBLE_DEVICES=0,1,2,3` was `healthy: true`.

The probe sequence:

1. Resolve the active install and its executable (`active_install` / `binary` checks when
   unavailable).
2. Run each `readiness.probes` entry. `1catrt` requires a `onecat --version` match for
   `2.1.x` and a successful `onecat doctor --json` whose `abi_version` is `20400` (official
   `v2.1.0` release) or `20401` (post-release `main` builds) and `healthy` is `true`.
   `json_expect` values may be a scalar or a non-empty list of accepted scalars. This is probe visibility only, not a GPU reservation or lease;
   per-job device exclusion and the VRAM safety floor remain admission concerns.
3. Run `<kind> --help` for every declared kind, parse it with the generic clap parser, and
   verify every manifest-bound flag: prompt, model, LoRA, output, reference, parameter and the
   flags of every GPU profile allowed for that kind (for example `--compact`). A missing flag
   fails `help:<kind>` and names the flags.

A capability is `ready` only when every check is `ok`. Reports are cached per engine process;
`?refresh=true` on the presets endpoint re-probes. With no active 1CatRT install, a 2.0.x
binary, a wrong ABI, an unhealthy doctor report or missing flags, the UI disables Media and
shows the failed checks.
Admission (`POST /api/media/jobs`) checks the same capability report and refuses an
unavailable engine with `503` and `code: "MEDIA_ENGINE_UNAVAILABLE"`.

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

| Kind | Preset id and label | Model path (manifest default) | GPU profiles |
| --- | --- | --- | --- |
| Video | `minimax_h3_ref2va_turbo8` — MiniMax H3 Ref2VA · Turbo 8 | `{data_dir}/models/MiniMax-H3-Ref2VA` | `v100_tp4`, `v100_tp2` |
| Image (INT8) | `minimax_h3_image` — MiniMax H3 Image | `{data_dir}/models/MiniMax-H3-Image` | `v100_tp4`, `v100_tp2` |
| Image (NVFP4) | `minimax_h3_image_nvfp4` — MiniMax H3 Image · NVFP4 | `{data_dir}/models/MiniMax-H3-Image-NVFP4` | `v100_tp4`, `v100_tp2` |

- GPU profiles (engine YAML; referenced by catalog `preset_profile`): `v100_tp4` = 4 GPUs
  `[0,1,2,3]`, no extra flag, TP4; `v100_tp2` = 2 GPUs `[0,1]` with `--compact`, TP2. Both
  use a 1024 MiB safety floor.
- Video parameters: `aspect_ratio` ∈ `21:9 | 16:9 | 4:3 | 1:1 | 3:4 | 9:16 | 9:21` (default
  `16:9`), `megapixels` 0.2–1.5 step 0.05 (default 0.5), `duration` 3–15 (default 5), `steps`
  1–50 (default 8), `sol_vae` boolean (default true). Prompt max 4000 characters; up to 9
  reference images, exposed as `<Picture N>`. The Turbo 8-step LoRA auto-loads from
  `<model_path>/loras/`; no `lora_path` is set and `--lora` is not passed.
- Image parameters: `size` ∈ `1024x1024 | 1344x768 | 768x1344 | 1280x720 | 1920x1080` (default
  `1024x1024`), `seed` 0–4294967295 (default 42), `literal_prompt` boolean (default false),
  `nvfp4_dit` and `nvfp4_text` booleans (default false; both true in the
  `minimax_h3_image_nvfp4` preset). The NVFP4 flags select the variant's diffusion and AWQ
  text-encoder files; do not enable them with the INT8 model directory. No reference binding.
  Prompt max 4000 characters.
- Full upstream CLI coverage is intentionally curated: `--min-generation-area`, `--repeat`,
  `--low-vram`, video shifts/seed/`--size` and `--dit`/`--no-lora` are not exposed yet.
  Adding one is a profile/schema change covered by the sync runbook, not a new model.
- `1catrt` timeout is 3600 s. The timer starts when the CLI is spawned, after lease acquire
  and VRAM drain; waiting to acquire a lease is not counted.

The 1CatRT catalog profile exposes all seven upstream video aspect ratios, reference
**images** only (upstream also has `--ref-video`/`--ref-audio`), and one prompt per job. The
preset model paths and the LoRA auto-load are catalog profile defaults — changing them, or
adding other upstream options, is catalog/manifest data rather than code. See the
[validation boundary](media-job-runner-validation.md#studio-manifest-surface) for the
upstream evidence and the real-host observations.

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

- HTTP `503` through the native proxy with a **lease-aware `Retry-After`** header (seconds);
- body `{"error": "<message>", "code": "GPU_LEASE_BUSY", "detail": {"message", "model", "lease_id", "owner", "devices", "selection", "retry_after": <seconds>, ...}}`;
- example message: `GPU lease held by 'media:<job id>' on devices [0, 1]; refusing to start resident model 'MODEL_ID'.`

The `Retry-After` value is a per-request estimate, recomputed on every 503; it is not a fixed
constant. `backend/media/lease_retry.py` reads the active media job and the queued jobs that
overlap the leased devices and estimates:

- **evicting / draining / postprocessing**: a short probe (5 s) so the next retry gets a
  fresh, useful phase estimate;
- **running**: p90 of completed same-preset/same-profile jobs, scaled by the target's video
  work units (duration x megapixels x steps) minus elapsed time, plus the p90 total of
  overlapping queued jobs;
- **unknown history / overrun**: the 30 s fallback; an estimate that ran past its p90 does
  not hot-loop at 5 s;
- **bounds**: 2-120 s. The 120 s ceiling matches common client safety budgets (for example
  Hermes Agent's auto-recovery ladder honours `Retry-After` up to 120 s per cycle); a long
  queue produces repeated bounded hints rather than one multi-minute sleep.

The detail adds `retry_after`, `job_id`, `job_status`, `lease_state`, `elapsed_s`, `eta_s`,
`queue_depth`, `queue_eta_s` and `engine_start_to_ready_ms` when known. The proxy separately
measures each resident engine's **start-to-ready** duration (process spawn to the first
successful `/health` readiness): per-model p50/p90/p95 samples are exposed on proxy engine
snapshots as `p50_engine_start_to_ready_ms`, `p90_engine_start_to_ready_ms`,
`p95_engine_start_to_ready_ms` and `engine_start_to_ready_samples`. For a non-transition
busy hint, the model's measured p90 startup is added to the lease estimate so a retry is
not sent while the engine would still be starting. The value appears as
`detail.engine_start_to_ready_ms`. A cold-start request also records
`engine_start_to_ready_ms` once (p50/p95 `engine_start_to_ready_*` in the proxy summary);
regular `latency_ms` p50/p95, `ttft_ms` p50/p95 (via `latency_excluding_startup_ms` /
`ttft_excluding_startup_ms`) and effective request throughput exclude that startup, and
generation lifetime/rolling throughput windows begin at readiness. Raw `latency_ms` and
`ttft_ms` remain available in request history.

No engine process is spawned or auto-loaded while the overlapping lease is held. Requests to
a model that is already loaded on non-overlapping GPUs are unaffected. Ordinary registry
failures remain `502`; VRAM admission remains `409`. After the job releases the lease, a
later request may start the model normally — subject to the usual VRAM admission.
The client-facing contract is retry-on-503 with the returned `Retry-After`; the hint is an
estimate, not an ETA guarantee, and each retry must re-read it.

### Recovery and orphan sweep

Startup is also the recovery point:

- `MediaJobStore.mark_interrupted_on_startup()` marks rows still in `evicting_gpus`,
  `running` or `postprocessing` as `failed` with
  `error = "Gateway restarted during execution"` and a `finished_at` stamp. Original
  `pid`/`pgid`/`started_at` are retained.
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
├── audio_results.sqlite3
├── audio/<32-char uuid hex>.<ext>   # persisted audio results
├── assets/<first 32 sha256 hex>.<png|jpg|webp>
└── jobs/<32-char uuid hex>/
    ├── request.json      # resolved params, argv, env, device and output contract
    ├── run.log           # merged stdout/stderr, one line at a time
    ├── output.mp4        # or output.png; completed artifact
    ├── output.wav        # 1CatRT video sidecar, when written by the engine
    └── _output/          # image CLI directory before first-match promotion
```

Persisted audio results from the Audio tab use their own `audio_results.sqlite3`
(`media_audio_results`) and `audio/` files; they are independent of `media_jobs` and are
served by `/api/media/audio-results` (upload/list/metadata/audio/delete, WAV/MP3/Ogg/FLAC/
M4A/AAC/WebM, ≤ 256 MiB). See the
[audio results API](api-reference.md#persist-and-browse-audio-results).

`media_jobs` columns: `id`, `kind`, `status`, `preset_id`, `engine_id`, `gpu_profile`,
`params_json`, `pid`, `pgid`, `progress_json`, `artifact_path`, `media_meta_json`, `error`,
`created_at`, `started_at`, `finished_at`. `artifact_path` is stored relative to the media
root (`jobs/<id>/output.mp4`); artifact paths are validated to stay inside the jobs root.

`params` (and `params_json`) contain `prompt`, `ref_asset_ids` and every resolved parameter
value. `request.json` (schema version 1) additionally records `job_id`, `created_at`, preset,
engine, kind, GPU profile and devices, model/LoRA paths, argv, output contract and the
non-secret environment composition (`set`/`unset`). It is written atomically before spawn and
is the reproduction record for the run. The SQLite database uses WAL with
`synchronous=FULL` and a 10 s busy timeout; terminal timestamps are stamped once.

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

## OpenAI-style media endpoints and task-handler selection

`POST /v1/images/generations` and `POST /v1/videos/generations` are available on both the
native inference origin (`:2000`) and the management origin (`:8080`/`:8081`; management
passes through so authorization and task logic live once). A model's configuration decides
what they do:

- **`media_task_handler` absent or `""` (default):** both paths take the native proxy's
  existing plain-forward path unchanged. No media job is created, and native image/video
  generation routes on the serving engine (for example SGLang) keep working.
- **Set to an engine that declares `one_shot_jobs`** (currently `1catrt`): Studio maps the
  OpenAI-style request to a normal media job, enqueues it, waits for terminal state, and
  returns an OpenAI-style result. Image requests carry `size`, `seed` and `literal_prompt`;
  video requests carry `aspect_ratio`, `megapixels`, `duration`, `steps` and `sol_vae`.
  `seconds` aliases `duration`, and a video `size` of `WxH` maps to the matching aspect
  ratio when possible. Optional `ref_asset_ids` attach reference images; `n` must be 1;
  `response_format` is `url` (default) or `b64_json`.
- Optional model-level `media_task_presets` and `media_task_gpu_profiles` maps keyed by kind
  choose the preset and GPU profile. Without them, Studio uses the first declared preset for
  the kind and its first allowed profile. The serving `engine` is unchanged; the same
  engine may serve and handle media (1CatRT) or another engine can serve.
- The synchronous response is
  `{created, data: [{url}] | [{b64_json}], model, job_id, media_meta}`. A `url` is
  `/api/media/artifacts/<job_id>` relative to the Studio management origin; use
  `b64_json` for a self-contained response. The request is not an SSE or polling API, but
  the job is a normal queue row: progress/logs are available in the Media workspace and
  `GET /api/media/jobs/{id}`, and it can be cancelled there.
- Handler-path errors: `400` `media_task_invalid_request`; `400`
  `media_task_n_unsupported` for `n` ≠ 1; `422` `media_task_invalid_request` for manifest
  parameter/reference validation; `503` `media_task_misconfigured` or
  `media_task_unavailable`; `502` `media_task_failed` (with `job_id` and job error); `504`
  `media_task_timeout` after the manifest timeout + 60 s headroom. Errors use the proxy's
  `{error, code, detail?, job_id?}` envelope.

For task-generation video models, `POST /v1/videos` is the asynchronous OpenAI Videos API:
it creates and returns a `Video` job immediately (status `queued`); poll `GET /v1/videos/{id}`
until `completed`, then download `GET /v1/videos/{id}/content` (`video/mp4`, Range supported).
`GET /v1/videos` lists accessible jobs; `POST /v1/videos/{id}/cancel` cancels an active job;
`DELETE /v1/videos/{id}` deletes a terminal job and its files. The job uses the same durable
Media queue, defaults, parameter validation, capability gate and GPU lease as Media runs.
Jobs are scoped to keys permitted for the task-generation model that produced them.
`model` in the `Video` object is the canonical task-generation model id; `seconds` is the
resolved duration and `size` is populated from `media_meta` after completion. Errors use the
nested OpenAI error envelope. `POST /v1/videos/generations` remains synchronous and unchanged.

Task-generation models are media-only: normal serving routes resolve the model and then
return `400 task_generation_model_requires_media_endpoint` before any engine acquisition, so
media bundles are never launched through `onecat serve`.

`GET /api/engines` marks handler candidates with `media_task_handler: true` and exposes
`media_task_kinds` entries (`id`, `label`, `endpoint`, `presets` as `[{id, label}]`,
`gpu_profiles` as `[{id, label}]`). The model configuration's **Overview → Media tasks**
area shows a distinct **Media task handler** selector (None = forward) plus per-kind preset
and GPU-profile selectors. Request fields, the response example and the error table are in the
[API reference](api-reference.md#openai-style-image-and-video-generation). The synchronous
request→job→artifact path uses the same capability checks, durable queue and GPU lease as
direct jobs; it adds no second worker or scheduling path.

## Media workspace

Route `/media`, one navigation entry **Media**, with three query-selected subtabs
(`?view=audio`, `?view=generate` default, `?view=gallery`). The workspace is engine-neutral
and driven by manifest/API descriptors.

- **Audio** embeds the audio model/task UI. Primary fields stay in the form; optional nested
  fields collapse under **Advanced options**, and preset-owned request keys (for example a
  packaged voice id) are forwarded even when the engine schema does not declare them.
  Completed audio clips are saved through the generic `/api/media/audio-results` store and
  appear in Gallery; a failed save warns but leaves playback and download available in the
  result panel. See the
  [feature guide](features.md#media-workspace) and
  [audio results API](api-reference.md#persist-and-browse-audio-results).
- **Generate** embeds this runner's compose and active-run views (no inline gallery):
  - **Composer** (left): mode toggle derived from the offered kinds; preset select;
    GPU-profile select restricted to the preset's `allowed_gpu_profiles`, with live
    eviction/lease badges from `evicts`/`leased`; reference-image dropzone and thumbnails only
    when the preset advertises references (`Picture N` labels, reorder, click-to-insert
    `<Picture N>` at the prompt cursor); prompt field; collapsible advanced fields rendered
    from `preset.params` (enum/number/integer/boolean/string, labels, bounds, defaults). A
    failed capability check disables submission and shows the failed checks and details.
  - **Active run** (right): subscribes to the job's `events_url`; shows the current stage
    label, step progress when reported, elapsed time, cancel, and a **Run log** collapsed
    by default to a one-line line-count summary (expand to show the full output). When the
    current run completes with an artifact, a **Result** section directly below the log
    shows a native image, video or audio preview and **Download result**; active and failed
    runs show no Result. It reloads from `GET /api/media/jobs/{id}` plus the SSE snapshot
    after reconnecting or refreshing.
- **Gallery** is one newest-first grid mixing completed visual jobs and persisted audio
  results: one `N completed` total, one **Refresh gallery**, and a shared whole-gallery
  loading/empty state. There are no type-split filter tabs or per-family headings/containers;
  each card keeps its own player/preview, metadata badges and actions. Audio and visual
  pages load independently, so a load error names and retries its source and a Load more
  control appears only for a family with further pages. Audio cards offer playback,
  Download, Delete and — when saved model/task context exists — **Open audio** (returns to
  Audio with the saved `model` and `tab`). Visual cards offer preview, Download, Delete with
  confirmation and **Reuse Params** (preset, GPU profile, prompt, parameter values and the
  same reference asset ids, switching to Generate prefilled); they show metadata badges
  (duration, audio sample rate, dimensions, GPU profile, wall time) and use
  `<video controls playsinline preload="metadata">` / `<img>`.
- `/audio` deep links redirect to `/media?view=audio`, preserving the `model` and `tab` query
  parameters; `/media` opens Generate.
- Capability refresh re-runs the probes; queued/active jobs survive page reload because they
  are read from the durable API, not from client storage. **Reuse Params** carries the job
  through the hub to Generate; **Open audio** carries the audio result's `model_id`/`task`
  into the Audio query state.

The workspace follows the shared frontend conventions (API module and store, accessible
names/live regions, keyboard operation, responsive reflow, reduced motion).

## Validation

Software/fixture tests cover lease exclusivity, overlap and eviction, fake-probe VRAM drain
admission, the `503` + lease-aware `Retry-After` resident refusal, `one_shot_jobs` schema rejection,
clap help scanning against checked-in `onecat` help fixtures, command argv/path safety, store
transitions and restart sweep, process-group cancellation escalation with fake processes,
artifact Range serving, upload validation/deduplication, SSE replay/live events, persisted
audio results (type/metadata validation, newest-first pagination, audio Range/HEAD/delete),
the unified Media hub (Audio-tab auto-save, one mixed newest-first Gallery grid, shared
loading/empty state, inline completed **Result** below the collapsed-by-default run log,
Open audio, Reuse Params, `/audio` redirect, preset-owned audio request keys, collapsed
**Advanced options**), and Media workspace/task-handler selectors with API-boundary mocks,
plus eight Chromium Playwright Media journeys (Generate, inline Result, Reuse, unified
Gallery, Audio-tab, mobile, image mode, GPU profile; axe scans on Generate, inline Result,
Reuse, Gallery and Audio-tab) and a separate Chromium journey for the model-config Media task
handler. OpenAI-style endpoint coverage includes
manifest parameter mapping and aliases, `url`/`b64_json` responses, `n` and validation
errors, management-origin passthrough, and byte-identical plain forwarding when no media
task handler is selected; model-level media task keys are exercised through proxy command
validation.

**Real hardware (2026-12-28, isolated Unraid dev container, 4× V100 TP4, 1CatRT 2.1.0,
audio.cpp 0.9.9; production untouched).** `onecat --version` was `onecat 2.1.0`; doctor
reported ABI 20401/sm70 `healthy: true` on the source build when restricted to devices 0–3 (all five host GPUs
visible was unhealthy because the RTX 3090 Ti is SM86). Real jobs completed: management-origin
OpenAI image (`url`, 1024×1024) in 34.75 s and video (`b64_json`, 3 s) in 67.66 s; Media UI
image in 34.156 s (a later UI run took 32.436 s) and video in 67.974 s (864×480, 3.042 s,
24 fps, H.264 + AAC 32 kHz stereo); audio.cpp 0.9.9 PocketTTS 4.56 s / 24 kHz mono WAV was
saved through `/api/media/audio-results`. The final Gallery held 8 completed outputs (1 audio
+ 7 visual) in one mixed newest-first grid. The real video CLI emitted only `load` and final
JSON, so the UI progressed loading → muxing → completed (image emitted loading → encoding →
saving); do not claim real per-step video progress. The hardware run also found and fixed
ready/health and probe-device visibility, media task keys through proxy validation,
voice-preset `voice_id` forwarding, compact Audio layout and the 390 px ModelConfig overflow;
the follow-up UI pass unified Gallery and added the inline Result and collapsed-by-default
run log.

Not established by that run: TP2 / `--compact`, exhaustive aspect-ratio/duration/reference
coverage, real lease eviction or `503`/cancel/recovery/timeout, hardware plain-forward (no
runnable serving image/video engine in the dev snapshot), VRAM-drain/throughput benchmarks,
Firefox/WebKit, or a manual screen-reader session. See
[media job runner validation boundary](media-job-runner-validation.md#real-hardware-validation-2026-12-28)
for the full record, remaining checks and upstream v2.1.0 sources.
