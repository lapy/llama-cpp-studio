# 1Cat media catalog: curation and upstream sync

Studio's 1CatRT media models are described by a **curated, data-only catalog**:
`backend/media/model_catalogs/1catrt.json`. The engine definition
(`backend/engines/definitions/1catrt.yaml`) contains only generic runner mechanics
(binary, readiness probes, GPU profiles). Task kinds, CLI bindings, parameter schemas,
stages/progress rules, presets, component files and model paths are catalog data.

This is a deliberate decision, not a temporary shortcut. 1Cat Studio itself keeps its
creative recipes and profiles in checked-in Python/TypeScript modules rather than a
machine-readable catalog, so there is no stable upstream URL from which Studio can
auto-import new models. The [decision record](#why-the-catalog-is-curated) below records
the evidence. This document defines how we keep our catalog correct and how to refresh it
when the 1Cat codebases change.

## Why the catalog is curated

We audited both upstream repositories on 2026-12-28:

| Upstream | What it stores | Why it cannot be auto-imported |
| --- | --- | --- |
| `1CatAI/1cat-studio` `creative/components.json` | Downloadable components, file lists, bytes, SHA-256 | Uses `revision: master` and ModelScope-oriented repo IDs; some repos/revisions are not HF-resolvable, and its file sets differ from our validated HF recipe. |
| `1CatAI/1cat-studio` `creative/h3_video.py`, `h3_image.py`, `presets.py`, `fasth3.py`, `generations.py` | Creative model list, recipe variants, component/file roles, workflow/profile options | Stored as Python lists/functions, not a versioned data contract. The profiles drive 1Cat Studio's resident `video-serve`/image APIs, not our one-shot `onecat video`/`image` runner. |
| `1CatAI/1cat-studio` `creative/schema.py` | Workflows and `Parameters` defaults/bounds | Only the resident creative-app parameter model. |
| `1CatAI/1cat-studio` `data/verified-models-v1.json` | Structured profiles for 49 LLM models | Covers LLM serving tasks only; not the creative/media models. |
| `1CatAI/1CatRT` `crates/onecat-cli/src/video.rs`, `image.rs` | One-shot CLI flags, defaults, choices and emitted progress JSON keys | CLI surface only. No model recipes, component files, weights, SHA-256s or model paths. `--help` is presentation and is not a stable schema for recipes. |

Upstream exposes no catalog endpoint for these recipes/profiles. 1Cat Studio reads
`components.json` from its own package and hardcodes the model/recipe lists in code. Parsing
that code at runtime would be heuristic (Python AST/TS/Rust extraction), could silently
break on a refactor, and still would not produce validated HF-pinned recipes or our runner
profiles. Auto-enabling a misread recipe would risk an ~80 GB download and an invalid GPU
launch.

The reliable path is therefore:

1. **Curate** a small, versioned compatibility catalog in data form.
2. **Sync it deliberately** from pinned upstream revisions using this runbook.
3. **Verify every file** against a pinned Hugging Face commit, size and SHA-256.
4. **Validate every profile** against the installed 1CatRT CLI help and our runner schema.
5. **Mark hardware status honestly**; software validation is not a GPU generation run.

If 1Cat ever publishes a versioned machine-readable manifest, the existing
engine-provided `media-models.json` discovery is the additive path
(`backend/media/model_catalog.py`); until then this catalog stays authoritative.

## Upstream storage map

### Creative model recipes and profiles (`1CatAI/1cat-studio`)

Paths are relative to the repository root. Line references are to the audited revision
`a7dc7211940fabe1526715bd345c4ad419a72f98`.

- `studio/backend/onecat/creative/components.json` — static component catalog. Each item has
  `id`, `repo_id`, `revision`, `files[{path, bytes, sha256}]`, `role`, `bytes` and partition
  metadata. `components.catalog()` simply loads this JSON.
- `studio/backend/onecat/creative/h3_video.py` — `VARIANTS` (`INT8_MODEL_ID`), required
  components, `dit_file`, `text_file`, `lora_src_file`, `lora_dst_file`, `video_vae_file`,
  `audio_vae_file`, `TOKENIZER_SRC_FILE`; `H3_VIDEO_FRAMES`, `H3_VIDEO_SIZES`.
- `studio/backend/onecat/creative/h3_image.py` — image `VARIANTS` (INT8 and NVFP4), required
  components, `dit_file`, `text_file`, `SHARED_VAE_FILE`, `TOKENIZER_SRC_FILE`,
  `H3_IMAGE_SIZES`.
- `studio/backend/onecat/creative/presets.py` — H3 video `RECIPES`, `required(recipe)`.
  `fasth3.py` holds FastH3 recipes.
- `studio/backend/onecat/creative/generations.py` — `MODELS` (the all-video/image model list),
  `H3_VARIANTS`, `configured_models()` (user services from SQLite), `catalog()` (resolves
  components, runtime, hardware, validation) and `validation_status()`.
- `studio/backend/onecat/creative/schema.py` — `WORKFLOWS` and `Parameters`.
- `studio/backend/onecat/creative/output_sizes.py` — size tables and small variants.
- `studio/backend/onecat/creative/api.py` — `GET /api/creative/catalog` composes
  `models`, `workflows`, `presets`, `components` and runtimes for the 1Cat Studio frontend.
- `studio/frontend/src/onecat/creative/page.tsx`, `h3-image-loader.tsx` — frontend defaults
  and option choices for 1Cat Studio's own runtime UI.

### One-shot CLI run profiles (`1CatAI/1CatRT`)

Paths relative to the 1CatRT repository root. Line references audited at
`52387981e00a6bc56c6c2be0b5b3ed14a910f4b5`.

- `crates/onecat-cli/src/video.rs` — `VideoArgs` clap definition (flags, defaults, canonical
  choices, conflicts) and emitted progress JSON keys (`load_ms`, `encode_ms`, `steps_ms`,
  `denoise_ms`, `video_decode_ms`, `audio_decode_ms`, `mux_ms`, `total_ms`). The subcommand
  is **Ref2VA 8-step Turbo video only**.
- `crates/onecat-cli/src/image.rs` — `ImageArgs` clap definition (including `--nvfp4-dit`,
  `--nvfp4-text`, `--min-generation-area`, `--repeat`, `--compact`, `--low-vram`) and emitted
  progress keys (`load_ms`, `encode_ms`, `steps_ms`, `denoise_ms`, `decode_ms`, `render_ms`,
  `with_png_ms`, `file`). The subcommand renders **H3 Image INT8 or NVFP4**.
- `crates/onecat-vision/src/h3_video/`, `h3_image/` — runtime defaults, file layout and
  validation constraints.
- `onecat --help`, `onecat video --help`, `onecat image --help` — the **live** surface used
  by capability probes. The fixture captures are
  `backend/tests/fixtures/param_scans/onecat_{video,image}_help.txt`.

The two upstream sources have different roles for Studio:

- **Assembly recipes/components** come from 1Cat Studio's creative definitions.
- **Our one-shot run profiles** come from 1CatRT's CLI definitions, because that is what our
  runner executes. 1Cat Studio's profiles call resident `video-serve`/image APIs and are not
  interchangeable.

### Differences that make curation necessary

Copying an upstream recipe is not mechanical:

- Upstream `components.json` uses `revision: "master"` throughout, and some `repo_id` values
  are ModelScope-oriented or not HF-resolvable (`MiniMax/MiniMax-H3-Image` returns 401 on
  Hugging Face; the same tokenizer is at `MiniMaxAI/MiniMax-H3-Image`). We resolve every
  needed mirror to a pinned HF commit and verify each LFS SHA-256.
- Upstream's current H3 video `h3_video.VARIANTS` lists five components / six files (Sol and
  audio VAEs, no separate video VAE), whereas Studio's validated video recipe has seven
  files including `vae/minimax_h3_video_vae_fp16.safetensors`. We keep the validated Studio
  recipe and treat upstream's component list as an inspection source, not an automatic
  overwrite.
- Upstream's creative profiles build resident `video-serve`/image API arguments. Studio's
  one-shot `onecat video`/`image` CLI has its own flag/default/stage contract in 1CatRT, so
  the run profile must be reviewed against 1CatRT's CLI (`video.rs`/`image.rs` and
  `--help`) rather than copied from 1Cat Studio.
- Upstream may expose more flags than Studio curates (image `--repeat`,
  `--min-generation-area`, etc.). We expose only parameters with clear validation and
  documented behavior; adding one is a reviewed profile change.

## Supported tasks and models in Studio

"Supported" means the installed 1CatRT one-shot CLI can execute the task/model and Studio's
runner contract can validate, download, launch and verify it. Everything in this table must
exist in `backend/media/model_catalogs/1catrt.json`.

| Kind | Catalog model id | Preset | Upstream model/recipe | Upstream 1CatRT CLI | Files / bytes | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `video` | `minimax_h3_ref2va_turbo8` | `minimax_h3_ref2va_turbo8` | `h3_video.INT8_MODEL_ID` = `h3-video-int8`; Ref2VA INT8 ConvRot + Turbo 8-step LoRA | `onecat video` (Ref2VA) | 7 / 59,484,346,203 | Hardware-validated 2026-12-28: source pin `f026ae75` (ABI 20401); production official-v2.1.0 ABI 20400 smoke also completed (3 s, 960×544, 74.015 s) |
| `image` | `minimax_h3_image` | `minimax_h3_image` | `h3_image.INT8_MODEL_ID` = `h3-image-int8`; H3 Image INT8 ConvRot | `onecat image` | 4 / 49,296,194,669 | Hardware-validated 2026-12-28 (INT8 image set; see validation doc) |
| `image` | `minimax_h3_image_nvfp4` | `minimax_h3_image_nvfp4` | `h3_image.NVFP4_MODEL_ID` = `h3-image-nvfp4`; NVFP4 diffusion + AWQ text encoder | `onecat image --nvfp4-dit --nvfp4-text` | 4 / 29,400,275,516 | **Software/recipe verified only**; no new GPU run |

Each catalog model becomes one managed task-generation model record
(`taskgen-<engine>-<model-id>`) with its own model directory and preset. The INT8 and NVFP4
image recipes are separate models (separate weights/presets), not a runtime toggle on one
installed directory; video and image remain separate tasks. All three models share the
tokenizer. Video and INT8 image share the Qwen3-VL INT8 text encoder; INT8 and NVFP4 image
share the image VAE. The union is **11 unique blobs /
109,856,904,118 bytes (~109.9 GB, 102.3 GiB)**; nominal per-model downloads total
138,180,816,388 bytes. Allow for the engine's `.1cw` pack caches and temporary download
space when sizing storage (roughly 200–250 GB free is prudent for all three).

### Deliberately excluded upstream models/workflows

Do not add these without first extending the one-shot runner/engine adapter and validating
hardware. They are **not** silently treated as supported.

- **H3 FL2VA video variants** (`h3`, `h3-turbo8`, `h3-int8-20step`, 544p small recipes,
  `h3-first`, `h3-last`, `h3-frames`, `h3-t2va`): `onecat video` only supports Ref2VA
  (`video.rs` docstring and `--ref-image` surface); there is no keyframe/FL2VA one-shot CLI.
- **FastH3**: resident/video-serve recipe (`fasth3.RECIPES`), not a one-shot CLI variant.
- **Z-Image and Z-Image Turbo**: 1Cat Studio `image-local`/workbench models; `onecat image`
  is H3 Image only.
- **Image edit / external `image-api`**: 1Cat Studio workflow and external provider path, not
  a local one-shot model.
- **`onecat serve` LLM/vision/audio bridge tasks**: serving runtime, not Media one-shot jobs.
- **NVFP4/H3 variants requiring a different 1CatRT command or flags we do not model**: review
  before adding; do not assume upstream flags exist on older installed binaries.

Also intentionally not exposed as editable job parameters yet (CLI supports them, our
curated profile does not): video `--size`, `--shift-video`, `--shift-audio`, `--seed`,
`--ref-image-size`, `--low-vram`, `--dit`, `--no-lora`; image `--min-generation-area`,
`--repeat`, `--low-vram`. Adding these is a profile/schema change, not a new model; keep
the per-model defaults and the validated launch surface consistent when doing so.

## Catalog data model (what to edit)

`backend/media/model_catalogs/1catrt.json` has:

- `schema_version`: `1`.
- `components`: reusable download components keyed by id. Each file is
  `{repository, revision, path, destination?, size, sha256}`. `destination` defaults to
  `path`; use it for tokenizer (`tokenizer.json`) and LoRA (`loras/<filename>`).
- `task_kinds`: reusable task contracts keyed by kind. Each has `label`, `description`,
  `subcommand`, `scan`, `prompt_binding`, `bindings`, `parameters`, `stages`,
  `progress.rules`. `presets` are supplied by model entries.
- `models`: recipes keyed by model id. Each has `label`, `description`, `task`, `kind`,
  `preset`, `preset_profile` (`label`, `description`, `model_path`,
  `allowed_gpu_profiles`, optional `defaults`), `homepage`, `components`.
Provenance is recorded in this document (upstream revisions, files checked, hardware pin,
  date), not in the runtime catalog JSON. Keep the sections below current on every sync.

`preset_profile.defaults` override task-kind parameter defaults. Example: NVFP4's preset
sets `nvfp4_dit: true` and `nvfp4_text: true`; the INT8 preset uses the kind defaults
`false`. A preset's `model_path` is usually `{data_dir}/models/<model-directory>` and must
match the model directory assembled by the recipe.

## Current provenance (audited 2026-12-28)

| Source | Revision | Use |
| --- | --- | --- |
| `1CatAI/1cat-studio` | `a7dc7211940fabe1526715bd345c4ad419a72f98` | Recipes, components, model/workflow inventory |
| `1CatAI/1CatRT` | `52387981e00a6bc56c6c2be0b5b3ed14a910f4b5` | One-shot CLI flags, defaults, progress keys, supported partitions |
| 1CatRT hardware-validated source pin | `f026ae75` (`onecat 2.1.0`, ABI 20401) | Baseline for the original hardware validation; official `v2.1.0` release reports ABI 20400 and is also accepted by readiness |

Pinned Hugging Face repositories/commits:

| Repository | Commit | Used by |
| --- | --- | --- |
| `Comfy-Org/MiniMax-H3` | `7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e` | video Ref2VA INT8, Qwen3-VL INT8, video/Sol/audio VAEs |
| `MiniMaxAI/MiniMax-H3-Image` | `8ced60068623def5b74b4d10558117cb61d6482d` | tokenizer (upstream `MiniMax/MiniMax-H3-Image` is not HF-resolvable) |
| `lightx2v/Minimax-h3-Turbo` | `ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e` | Turbo 8-step v1.1 768p LoRA |
| `Comfy-Org/MiniMax-H3-Image` | `bacff39403ac8e4a4cb6e34d5a130455b3da3bf2` | image INT8 diffusion, image VAE, image NVFP4 diffusion + AWQ text encoder |

Upstream `revision: "master"` values are **not** copied into our catalog. Resolve the
current HF commit when syncing, pin it, and verify every file's size and SHA-256 against
that revision. Always keep the upstream component's reported SHA-256 as the expected value;
if the HF file differs, stop and investigate rather than accepting the file.

## Sync runbook

Follow this for each upstream update or new model. The result should be a data-only diff
(catalog + tests + docs) unless the change introduces a genuinely new runner mechanism.

### 0. Pin and record upstream revisions

1. Fetch upstream at the commit/tag being reviewed:
   - `1CatAI/1cat-studio` — creative app recipes/profiles/components.
   - `1CatAI/1CatRT` — CLI task/profile surface and ABI/version being targeted.
2. Record both full commit SHAs in the provenance table above (or a new dated section), and
   list the inspected upstream files. Record the installed/validated 1CatRT engine pin
   separately.
3. Do not point runtime code at moving branches. Studio never fetches upstream source at
   runtime; this is an offline inspection step.

### 1. Inventory the upstream model surface

Read the files listed in the [upstream storage map](#upstream-storage-map), especially:

- `creative/generations.py` `MODELS` + `H3_VARIANTS` — all video/image model IDs and kinds.
- `creative/h3_video.py` `VARIANTS` — supported video recipes, component lists and file roles.
- `creative/h3_image.py` `VARIANTS` — image INT8/NVFP4 recipes and file roles.
- `creative/components.json` — files, bytes and SHA-256 for every component ID.
- `creative/presets.py` / `fasth3.py` — other H3/FastH3 recipes.
- `crates/onecat-cli/src/video.rs`, `image.rs` — what the one-shot CLI can actually run.

Build a small support matrix: model ID, kind, required components, CLI command and flags,
whether our runner can execute it. Any row without a 1CatRT one-shot CLI path is **excluded**
and documented in the excluded list; do not add a hope-based entry.

### 2. Check the live/CLI contract

1. Confirm the target binary's `onecat --help`, `onecat video --help`, `onecat image --help`
   advertise every flag your profile will bind. Update the captured help fixtures if the
   CLI text changed and update `required_kind_flags` expectations.
2. Add a task parameter only when:
   - the CLI advertises its flag,
   - the manifest validator can type/validate it (`enum`, `integer`, `number`, `boolean`,
     `string`), and
   - a default plus bounds/choices can be justified from upstream source/help.
3. Add a new `task_kind` only when the CLI has a new subcommand/binding contract. This is
   the rare case that may need `1catrt.yaml`/schema changes; document hardware validation.
4. Keep generic `one_shot_jobs` mechanics (executable, readiness probes, GPU profiles) in
   `1catrt.yaml`; do not put H3 model names/paths/defaults back into YAML.

### 3. Resolve each component to Hugging Face and pin it

Upstream `components.json` is our clue, not a download instruction. For each component a
supported model needs:

1. Take `repo_id`, `revision`, and every `{path, bytes, sha256}` from upstream.
2. Resolve the repository on Hugging Face. Known aliases:
   - `MiniMax/MiniMax-H3-Image` → `MiniMaxAI/MiniMax-H3-Image` (the upstream name is not
     HF-resolvable; same tokenizer SHA-256).
   - `lightx2v/MiniMax-H3-Turbo` → canonical `lightx2v/Minimax-h3-Turbo`.
3. Resolve the HF commit SHA (`https://huggingface.co/api/models/<repo>` → `sha`). Use that
   commit as `revision` everywhere; never use `master`/`main` in the catalog.
4. Fetch the HF tree for that commit
   (`https://huggingface.co/api/models/<repo>/tree/<sha>?recursive=true`) and verify each
   needed path exists with the expected `size` and LFS `oid` (SHA-256). Compare against the
   upstream file entry.
5. If a file is missing or differs: stop. Do not add the model; record the discrepancy for
   review (upstream may have changed or used a ModelScope-only asset).
6. Use the upstream role/mapping to choose `destination`:
   - tokenizer `tokenizer/tokenizer.json` → `tokenizer.json`
   - LoRA source file → upstream `lora_dst_file` (normally `loras/<filename>`)
   - DiT/text-encoder/VAE paths → keep upstream relative paths.
   Our installer materialises all files under the preset `model_path`.

Quick HF verification snippet (run from the repository root):

```python
import json
import urllib.request

catalog = json.load(open("backend/media/model_catalogs/1catrt.json", encoding="utf-8"))
checked = set()
for model in catalog["models"].values():
    for component_id in model["components"]:
        for file in catalog["components"][component_id]["files"]:
            if file["sha256"] in checked:
                continue  # shared blob, already verified from another component
            checked.add(file["sha256"])
            repo, revision, path = file["repository"], file["revision"], file["path"]
            url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
            tree = json.load(urllib.request.urlopen(url, timeout=60))
            row = next(item for item in tree if item["path"] == path)
            assert row["size"] == file["size"], (repo, path)
            lfs = row.get("lfs") or {}
            if lfs.get("oid"):
                assert lfs["oid"] == file["sha256"], (repo, path)
            else:
                print("non-LFS file: verify SHA-256 by downloading", repo, path)
print(f"verified {len(checked)} unique blob pins")
```

For a non-LFS file (small tokenizer/config), download it at the pinned commit and compare
`hashlib.sha256(...).hexdigest()` with the catalog's `sha256`; do not accept only a size
match. Every file in the current catalog is covered by this check (LFS `oid` for large
weights; direct SHA-256 for the tokenizer).

### 4. Add or update catalog data

1. **Component**: add `components.<id>` with `label` and all pinned files. Reuse existing
   components when the same blob is shared (tokenizer, text encoder, VAE). Never duplicate a
   bytestream under two component ids.
2. **Model/preset**:
   - `id`: choose a stable token (we use the upstream recipe/model id).
   - `label` / `description`: user-facing Search text; distinguish variants (INT8 vs NVFP4).
   - `kind`: `video` or `image` (must match the model's task kind).
   - `preset`: preset id (usually equal to model id); `preset_profile.label`,
     `description`, `model_path` (`{data_dir}/models/<Dir>`), `allowed_gpu_profiles`,
     `defaults` for variant-selection flags.
   - `task`: `text-to-video` or `text-to-image`.
   - `components`: ordered component ids; the model's `files` are the union of their files.
3. **Task parameters** (only if new variant selection requires them): add to
   `task_kinds.<kind>.parameters` with `flag` derived from the key or explicit; update model
   preset defaults. Do not reorder existing parameters unnecessarily; presets/defaults are
   reflected in the UI and task-model configs.
4. **Model path**: `{data_dir}/models/...` (production `/app/data/models/...`). Do not
   hardcode `/models`; deployments can override with an absolute path in
   `preset_profile.model_path`.
5. **Provenance**: update the provenance table/revisions and hardware-status note in this
   document.

### 5. Validate and test

Run at least:

```bash
python -m pytest backend/tests/test_media_model_acquisition.py \
  backend/tests/test_media_job_manifest.py \
  backend/tests/test_media_capabilities.py \
  backend/tests/test_media_tasks.py \
  backend/tests/test_media_api.py -q
python scripts/module-size-ratchet.py
python scripts/engine-literals-ratchet.py
python scripts/parity-inventory.py --check
python -m ruff check backend && python -m ruff format --check backend
```

Before merging, also run the full Linux backend suite as `appuser` (or at least the full
media/engine set plus the repository gates in `AGENTS.md`). For every new component/model,
add or update tests that assert:

- the model is in `load_media_model_catalog`, with correct kind/task, file count, component
  list, `size_bytes`, shared SHAs and resolved `model_path`;
- the task profile defaults/overrides and required CLI flags are correct (e.g. NVFP4 flags);
- persistence/registration through `ensure_task_generation_model` works for the new entry;
- Search provider items/facets and the engine `media_task_kinds` descriptor include it.

### 6. Document and release

Update `README.md`, `docs/features.md`, `docs/media-job-runner.md`,
`docs/1catrt-engine.md`, `docs/media-job-runner-validation.md`, `docs/api-reference.md` (if
defaults/contracts change), and this document's support/provenance tables. Add a hardware
validation note for any newly exposed model; a software-validated entry must say so.

### 7. Hardware validation (separate, never implied)

A new model is **software/recipe validated** until a real generation run is recorded:
download via Search, run the actual 1CatRT binary/ABI, record output dimensions/metadata and
any failures. Keep this status explicit in the support table and validation doc. Do not
call a model "hardware validated" because its catalog entry exists or its files match HF.

## Worked example: adding the NVFP4 image model (2026-12-28)

Upstream evidence:

- `h3_image.py`: `NVFP4_MODEL_ID = "h3-image-nvfp4"`; components
  `["h3-image-tokenizer", "h3-image-shared", "h3-image-nvfp4"]`;
  `dit_file = diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors`;
  `text_file = text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`.
- `image.rs`: `--nvfp4-dit` and `--nvfp4-text` select the NVFP4 diffusion/AWQ text encoder.
- `components.json` `h3-image-nvfp4`: 12,537,595,250 bytes / SHA-256 `62006e…7506`;
  15,687,142,551 bytes / SHA-256 `35a88d…f2c6`. Shared image VAE and tokenizer are the same
  blobs as the INT8 recipe.

Our changes:

1. Verified both NVFP4 files in `Comfy-Org/MiniMax-H3-Image@bacff394…` with matching size
   and LFS SHA-256.
2. Added component `h3-image-nvfp4` with two files.
3. Added model/preset `minimax_h3_image_nvfp4` using `h3-tokenizer` + `h3-image-vae` +
   `h3-image-nvfp4`, path `{data_dir}/models/MiniMax-H3-Image-NVFP4`, defaults
   `{nvfp4_dit: true, nvfp4_text: true}`, allowed profiles `v100_tp4`/`v100_tp2`.
4. Added image parameters `nvfp4_dit` (`--nvfp4-dit`) and `nvfp4_text` (`--nvfp4-text`),
   both boolean default `false` at kind level; INT8 preset inherits `false`, NVFP4 overrides
   both to `true`.
5. Left the existing `minimax_h3_image` recipe/label/path untouched (INT8, 4 files).
6. Kept the validated H3 video recipe untouched (still Ref2VA Turbo 8, 7 files).

NVFP4 is software-verified against upstream source/HF hashes and the CLI help fixture; it has
not had a hardware generation run. The 1Cat Runtime image help fixture already advertises
both flags, so no help capture change was needed.

## Current validation boundary

- Video Ref2VA Turbo 8 and image INT8 were exercised in the recorded 2026-12-28 V100 run
  (see `docs/media-job-runner-validation.md`); that run predates the current catalog refresh.
  A later production smoke on the official `v2.1.0` release (ABI 20400) completed a 3 s TP4
  video job (960×544, 74.015 s), covering the video recipe on the release ABI.
- NVFP4 image is new in this catalog revision: files and recipe pins are verified against
  upstream/HF metadata; parameter defaults/commands are covered by software tests; no NVFP4
  GPU run has been recorded. Treat its first production run as unverified hardware.
- Any future model added with this runbook starts in the same "software/recipe verified only"
  state until separately hardware-tested.

## Drift and review triggers

Review this catalog when:

- `1CatAI/1CatRT` adds/changes a model-bearing CLI subcommand or flag, or changes the
  version/ABI/help surface;
- `1CatAI/1cat-studio` changes `creative/h3_video.py`, `h3_image.py`, `presets.py`,
  `fasth3.py`, `generations.py`, `schema.py` or `components.json`;
- an upstream 1CatRT release notes a new supported model/quantization;
- a supported model's Hugging Face repository revision or file hash changes;
- a task-model install reports a missing file, SHA mismatch or unexpected flag.

Check upstream revisions with GitHub (`git ls-remote` or
`GET /repos/1CatAI/{1cat-studio,1CatRT}/commits?path=...`) and compare with the provenance
table. A changed upstream SHA is a review trigger, not an automatic update: re-run the
runbook and update the catalog/diff deliberately.

## Review checklist for a catalog PR

- [ ] Upstream revisions/files recorded in this document's provenance section.
- [ ] Every supported upstream model/workflow is either in the table or in the excluded list
      with a concrete reason.
- [ ] Every file pinned to a full HF commit (no `master`/`main`), with verified size/SHA-256.
- [ ] Shared blobs reuse components; no intentional duplication.
- [ ] `preset_profile.model_path`, allowed GPU profiles, defaults and parameter flags match
      the CLI contract.
- [ ] No H3 model names, paths or parameter defaults leaked into `1catrt.yaml` or Python code.
- [ ] Tests cover catalog shape, CLI flags, defaults, shared blobs, Search descriptors and
      model registration; full relevant suite/gates pass.
- [ ] Docs and hardware status updated; new models marked unverified unless actually run.
- [ ] No runtime fetch of upstream source code or unchecked/executed upstream files.

## Failure modes and guardrails

- **Upstream uses a moving revision or a ModelScope-only repo/revision.** Resolve and verify
  a pinned HF commit; if unavailable, exclude the model until a pinned mirror exists.
- **Upstream adds a model behind a flag our profile does not expose.** Add the flag and
  validation/profile data in a reviewed change; do not silently accept an ignored flag.
- **Upstream changes a recipe's component/files while keeping the model id.** Review the
  diff, re-verify the new files and update the catalog; old task-model configs reference
  the preset/model ids and may need re-download/review when files change.
- **Upstream changes its Python/TS code shape.** We do not parse it at runtime; this only
  affects our manual inspection steps. If repeated drift becomes burdensome, propose a
  machine-readable manifest upstream rather than adding brittle parsers in Studio.
- **A capability/ABI mismatch** (for example installed `onecat` reports an ABI outside the
  accepted set): fix the installed engine pin, not the catalog; Media must remain disabled
  until readiness passes. The current manifest accepts official `v2.1.0` (`20400`) and
  post-release main (`20401`); keep `onecat` and its shared library from the same package.
