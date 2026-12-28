# Studio feature guide

Studio manages local inference engines, model files, model configuration, audio and media workflows, and client access through a browser interface. The application serves a Vue frontend and FastAPI management API, and runs a native inference proxy that owns engine subprocesses. Persistent state lives in the configured Studio data directory.

This guide describes the implementation in the working tree. Engine-specific model formats, request fields, device support, and output formats depend on the selected engine build and model. Studio exposes discovered capabilities and validation messages in the relevant screen.

## Workspaces and navigation

| Workspace           | URL                   | Available work                                                                                                                              |
| ------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Models              | `/models`             | Browse installed models, filter and sort, inspect status and files, configure, connect, start, stop, warm, and delete.                      |
| Search              | `/search`             | Search model providers and the normalized package catalog, inspect artifacts, choose quantizations and companions, and download or install. |
| Media               | `/media`              | Unified hub: **Audio** (models, speech/transcription/generic tasks, voices, references), **Generate** (one-shot video/image jobs), and **Gallery** (persisted audio + visual results). |
| Engines             | `/engines`            | Install, build, activate, scan, update, and remove inference engine versions; edit build and install settings.                              |
| Proxy               | `/proxy`              | Observe traffic and processes, manage inference keys and policies, configure live routing, and control serving limits and lifecycle.        |
| System              | `/system`             | Inspect diagnostics, hardware, CUDA installations, configuration backup, and configuration history.                                         |
| Model configuration | `/models/{id}/config` | Edit engine-specific settings, request defaults, assets, aliases, environment, custom arguments, templates, and runtime application.        |

The header contains the Studio orbital mark, workspace navigator, proxy status, activity access, and theme switch. The navigator supports keyboard search. Desktop and mobile layouts expose the same workspaces. Page headings stay compact; the information control opens page guidance. Configuration fields use information tooltips for descriptions and inline text for engine defaults. Focusable controls, status announcements, unsaved-change prompts, and actionable error states support keyboard workflows.

The footer shows compact application/service status and a link to System. Activity notifications carry progress for downloads, builds, installations, scans, and other background work. Views display freshness and connection state so a last observation is distinguishable from a verified live result.

## Media workspace

**Media** (`/media`) is the single workspace for audio, image, and video generation and their
outputs. Three subtabs share one navigation entry, selected by `?view=audio`,
`?view=generate` (default), or `?view=gallery`:

![One-shot generation with the result shown inline below the collapsed run log](screenshots/media-generate.png)

![Unified Media Gallery mixing audio and visual results](screenshots/media-gallery.png)

| Tab | Behavior |
| --- | --- |
| **Audio** | Embeds the audio model/task UI: model selector, Speech/Transcribe and discovered generic task panels, voice and reference-audio controls, result playback and download. Completed audio clips are saved automatically to Gallery. |
| **Generate** | Embeds the one-shot media composer and active-run view without an inline gallery: preset and GPU profile, prompt, reference images, advanced parameters, live stage/step/log and cancel. The run log is collapsed by default; a completed run shows its **Result** preview + **Download result** inline below the log. |
| **Gallery** | One newest-first grid mixing every completed output: audio results (play, Download, **Open audio** when saved model/task context exists, Delete) and visual jobs (preview, Download, **Reuse Params**, Delete). One `N completed` total, one Refresh, one whole-gallery loading/empty state. |

**Open audio** on an audio card returns to the Audio tab with the saved `model` and `tab`
query values. **Reuse Params** on a visual job switches to Generate prefilled with that
job's preset, GPU profile, prompt, parameters and reference assets.

Gallery has no type-split tabs or per-family headings/containers. Audio, image and video
cards share one grid, ordered newest first; each card keeps its own player/preview, metadata
badges and actions. Empty is one whole-gallery state. Audio and visual pages load
independently, so a load error names and retries the failing source, and a Load more control
appears only for a family that has further pages.

Generate keeps the inline gallery hidden. **Run log** starts as a one-line `Run log N lines`
summary; expanding it reveals the full output. When the current run completes with an
artifact, the **Active run** card shows a **Result** section directly below the log summary
with a native image, video or audio preview and **Download result**. Active and failed runs
show no Result; the completed output also appears in Gallery.

Audio results are stored through the generic `/api/media/audio-results` endpoints:
upload/list/metadata/audio/delete, with playback and download served inline with Range
support. The list is newest-first and exposes `id`, `kind='audio'`, `label`, `filename`,
`mime_type`, `size`, `duration_s`, `model_id`, `model_label`, `task`, `task_label`, `prompt`,
`input`, `sample_rate`, `channels`, `created_at` and `url`. Audio uploads are limited to
256 MiB and WAV/MP3/Ogg/FLAC/M4A/AAC/WebM audio; WAV headers supply duration, sample rate and
channels when available. See [persist and browse audio results](api-reference.md#persist-and-browse-audio-results).

`/audio` deep links redirect to `/media?view=audio`, preserving `model` and `tab`; a plain
`/media` opens Generate. The workspace and audio gallery contain no engine-specific logic:
labels and context come from API metadata and descriptors.

## Inference engines

### Engine matrix

| Engine ID       | Display name      | Model artifacts                                          | Installation and runtime                                                                 |
| --------------- | ----------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `llama_cpp`     | llama.cpp         | GGUF                                                     | Source/CMake build; `llama-server`.                                                      |
| `ik_llama`      | ik_llama.cpp      | GGUF                                                     | Source/CMake build; `llama-server`.                                                      |
| `unsloth_llama` | Unsloth llama.cpp | GGUF                                                     | Published prebuilt distribution; `llama-server`.                                         |
| `lmdeploy`      | LMDeploy          | safetensors/Hugging Face snapshot                        | Managed Python environment; LMDeploy API server.                                         |
| `1cat_vllm`     | 1Cat-vLLM (legacy)| safetensors/Hugging Face snapshot                        | Managed Python environment on upstream `release/v1.6`; vLLM-compatible API server.        |
| `1catrt`        | 1CatRT            | safetensors/Hugging Face snapshot and GGUF               | Prebuilt Linux x86_64 SM70 archive or CMake+Cargo source build; Rust `onecat serve` gateway. |
| `vllm`          | vLLM              | safetensors/Hugging Face snapshot                        | Managed Python environment; vLLM OpenAI API server.                                      |
| `sglang`        | SGLang            | safetensors/Hugging Face snapshot                        | Managed Python environment; SGLang server and discovered runtime profiles.               |
| `sglang_v100`   | SGLang V100       | safetensors/Hugging Face snapshot                        | Source installation in a managed Python environment with a V100-specific build workflow. |
| `sglang_sxm2`   | SGLang SXM2       | safetensors/Hugging Face snapshot                        | Source installation in a managed Python environment with a V100-SXM2 build workflow.     |
| `revolta`       | ReVolta           | safetensors/Hugging Face snapshot                        | Managed Python environment; SM70-only release wheel from `Leonccaa/ReVolta`.            |
| `audio_cpp`     | audio.cpp         | Prepared audio packages and discovered GGUF audio models | Source/CMake build; model-scoped `audiocpp_server`; validated through 0.9.8.             |
| `ninfer_all`    | NInfer-All        | `.ninfer` files from the pinned NInfer-All catalog       | Linux x64 prebuilt release archive with bundled CUDA 12.9/13.4 backends; `ninfer-serve`. |
| `maya`          | Project Maya      | Maya setup-generated JSON config (`maya`)                | Managed Python source setup; upstream `serve/server.py` launches native engines from that config. |

The shared engine registry describes artifact formats, package kinds, tasks, input/output modalities, installation type, scanner type, active path fields, and capability hints. Compatibility requires a suitable installed runtime and model; a registry task label does not certify every model/build combination.

### Installation and versions

Engines shows installed versions, active installations, source/build state, and available actions. Multiple installed versions can coexist. Activation selects the installation used by the runtime compiler. Installation, source synchronization, builds, scans, and removals expose progress and failure details.

audio.cpp reports a compatibility ceiling of `0.9.8`: a newer version still installs and activates unblocked, but Engine status and the version row mark it unsupported (`engine_supported: false`) with a short note instead of implying it was validated. Branch/commit/local builds stay `unknown`. See [audio.cpp engine compatibility](audio-cpp-compatibility.md).

Source-based engines accept repository and tracking-ref settings. Saved build settings control supported CMake flags and engine-specific options. A version can carry its own build configuration; source synchronization uses that configuration when present. Custom repositories retain their own identity and source-sync workflow. Unsloth installations select a published artifact appropriate to the detected host and verify its checksum.

Python engines use Studio-managed environments. Their settings include release/package selection and source repository/ref choices where supported by the installer. Source installation uses the selected repository and engine-specific build environment. The SM70 SGLang engines (`sglang_v100`, `sglang_sxm2`) each use their dedicated source workflow, a managed Python environment, and Studio-managed CUDA 12.8; each installer supplies the selected fork's dependency/build steps while Studio supplies host-tool and CUDA paths.

Runtime JIT compilers (`nvcc` invoked by TileLang, Triton, and torch extensions) ignore the host compiler selected by a build system. For an active Studio-managed CUDA 12 toolkit, Studio therefore pins the launched engine to the newest installed GCC that toolkit supports (for example `g++-14` for CUDA 12.8/12.9) through `CUDAHOSTCXX`, `CC`, `CXX`, and `NVCC_PREPEND_FLAGS`, adding the glibc C23 math shim when the host needs it. CUDA 13 keeps the distro compiler, and an engine profile's own explicit compiler defaults still take precedence.

Engine lifecycle is derived from the definition. A `python_venv` definition uses the shared venv installer; a definition that declares a `native_host` is served by that host through the same generic `/api/engines/{engine_id}` verbs (install, status, cancel, build settings, remove and declared update checks), with `install-source` returning 405 unless a source recipe exists. This gives a future native engine the generic surface without a new engine route or engine-ID branch; the host mechanism itself remains one shared, kind-keyed implementation. See [engine onboarding](engine-onboarding.md).

ReVolta is a release-first V100/SM70 vLLM fork distributed as the `revolta` wheel; its import name and CLI stay `vllm`, so Studio reuses the vLLM runtime mechanism, parameter scanner and managed build environment. A Strata integration is planned, not registered; its Terminal owns engine acquisition, model run-config preparation and a background supervisor, so a future native host must implement that contract before the engine is declared. See [Strata engine: planned integration](strata-engine.md).

NInfer-All is a native CUDA engine for NVIDIA GPUs with its own `.ninfer` artifact format. Its definition declares a GitHub release-archive install (Linux x64 dual-CUDA 12.9/13.4 package, split zstd archive with SHA-256 verification) and a bundled manifest catalog provider. Catalog installs fetch the pinned `.ninfer` file plus any required n-gram/Engram table, base model, loop adapter and recommended launch config, verify size and digest, and record the model with `ninfer_all` configuration. Required companion files are passed through the profile's declared `companion_args`. When a model's `vision` setting is enabled, its compatibility capability metadata includes image input (Ollama `vision`, LM Studio `vlm`); otherwise it stays text-only. The upstream model/config snapshot is pinned in the repository; refreshing upstream additions is a deliberate catalog snapshot update. See [NInfer-All engine](ninfer-all-engine.md) for the contract and validation limits.

1CatRT is the Rust 2024 / AOT CUDA SM70 rewrite of 1Cat-vLLM. The `1catrt` definition installs upstream's prebuilt `onecat` release archive (full bundle with bundled CUDA 12 runtime libraries, verified against the release `.sha256`) or builds it from source through the declared CMake SM70 + Cargo recipe under the shared native host and managed CUDA 12.8/Rust toolchain. It launches `onecat serve` with a local model path and the stable Studio proxy model id as `--served-name`, owns the loopback host and GPU-selected `--devices` arguments, and scans the clap-generated `serve --help` catalog. The definition also declares `one_shot_jobs` runner mechanics, with data-only media catalog profiles for `onecat video` and `onecat image` (MiniMax H3); those run through the Media workspace and GPU lease runner described in [Media generation](#media-generation), and 1CatRT can be selected as a model's **Media task handler** for the OpenAI-style image/video endpoints. The v1 Python engine remains available as `1cat_vllm`; its source default is the archived `release/v1.6` branch and its release lookups are filtered to `v1.` tags, so the v2 Rust release is never selected by the Python installer. See [1CatRT engine](1catrt-engine.md) for the install/launch/usage contract and validation limits.
Project Maya is a source-built suite of native engines behind its own Python HTTP
server. Studio creates a managed Python environment, runs Maya's noninteractive
`maya.py --setup --yes --plain --no-start` with the operator's
`maya_setup_args`, seals the resulting checkout, and records the generated
`maya-*.json` path. An operator then imports that existing config through
`POST /api/model-catalog/import` with `engine_id: maya`; the normal profile
launcher runs `serve/server.py --engine maya --config <path> --host 127.0.0.1`
and binds Studio's port. The JSON config remains authoritative for the model,
tokenizer, companions and native engine arguments; Studio does not flatten it
into ordinary engine parameters. Setup may compile native code or download
large model files according to `maya_setup_args`. See
[Project Maya engine](project-maya-engine.md).

Engine activation and explicit rescanning populate the parameter catalog. Source build, Python package installation, and prebuilt installation have different hardware and dependency requirements; installer errors and build logs provide the concrete result.

### Installation references and removal

Published or retained launch generations can reference an engine installation or model path. Removal checks those references and reports a conflict when the path is still required. Applicable removal requests expose `retire_launch_references` for an explicit retirement decision; a running reference has its own restriction and requires the relevant process to stop. Retirement affects the available launch/recovery generations, so installation deletion is distinct from simply choosing another active version.

### Managed compile and JIT caches

Compilation caches belong to one engine installation, not to the service account's home directory. Studio therefore points every declared cache variable at `<install dir>/caches/<variable-slug>`: Triton, TorchInductor, torch extensions, TileLang, TVM-FFI, FlashInfer, CuTe DSL, DeepGEMM, CUDA driver JIT, tiktoken/model-tokenizer data, and the engines' own roots (SGLang, vLLM). The installer's build and smoke steps use the same paths as the server, so a start reuses the kernels the installation already produced instead of recompiling them.

| Engine family | Managed cache variables |
| --- | --- |
| vLLM, 1Cat-vLLM | The Python JIT baseline plus `VLLM_CACHE_ROOT`, `VLLM_ASSETS_CACHE`, `VLLM_XLA_CACHE_PATH`, `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`, `FLYDSL_RUNTIME_CACHE_DIR`. |
| 1CatRT | `XDG_CACHE_HOME`, `CUDA_CACHE_PATH`, and `ONECAT_CACHE_DIR` for its transparent `.1cw` weight-pack cache. |
| SGLang (upstream and the V100, SXM2, SM70 forks) | The Python JIT baseline plus `SGLANG_CACHE_DIR`, `SGLANG_DIFFUSION_CACHE_ROOT`, `SGLANG_DIFFUSION_HOST_SPILL_DIR`, `SGLANG_CUTE_AOT_CACHE_DIR`, `SGLANG_DG_CACHE_DIR`, `SGLANG_JIT_CACHE_DIR`, `SGLANG_QWEN4_PLE_FILE_DIR`, the SM70/V100 torch-extension build directories, `HUMMING_CACHE_DIR`, `HUMMING_TMP_DIR`. |
| LMDeploy | The Python JIT baseline; LMDeploy has no cache root of its own and relies on the shared stack variables. |
| Project Maya | `XDG_CACHE_HOME` and `CUDA_CACHE_PATH`; upstream owns its checkout-local native build, model and pack files. |
| llama.cpp, ik_llama.cpp, Unsloth llama.cpp, audio.cpp | `XDG_CACHE_HOME` and `CUDA_CACHE_PATH` (driver PTX/cubin cache; audio.cpp also uses the XDG base for its eSpeak extraction cache). Build objects use Studio's `ccache` instead. |

The Python JIT baseline is `XDG_CACHE_HOME`, `TRITON_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `TVM_FFI_CACHE_DIR`, `TILELANG_CACHE_DIR`, `CUTE_DSL_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `OUTLINES_CACHE_DIR`, `DG_JIT_CACHE_DIR`, `TIKTOKEN_CACHE_DIR`, `DATA_GYM_CACHE_DIR`, `KERNELS_CACHE`, and `CUDA_CACHE_PATH`.

The tree is per installation version. An in-place retry/reinstall or a source synchronization removes `caches/` before rebuilding, so a stale kernel from a different source or toolchain cannot be reused; a newly installed version starts empty. Removing the version removes its caches. Model-weight and download caches stay in Studio's shared model storage: when a managed `XDG_CACHE_HOME` is set, Studio pins `HF_HOME`/`TORCH_HOME` to the shared cache so a rebuild flush cannot delete model files. TurboMind's file-based GEMM tuning record (`TM_GEMM_IMPORT`/`TM_GEMM_EXPORT`) is intentionally not managed: it is a single file with import/export state, not a cache directory.

### Parameter discovery

Studio scans executable help and structured engine metadata. Catalog entries describe flags, types, arity, defaults, ranges, enums, sections, and support in the selected build. Model-specific audio profiles and SGLang runtime profiles supply additional configuration fields.

A parameter can be known to the catalog while unsupported by the selected build. The configuration screen labels that state and offers a hide-unsupported control. Parameters with saved overrides remain inspectable. Rescanning refreshes support metadata for the installed executable.

## Discovering and acquiring models

### Search and catalog filters

Search integrates Hugging Face discovery with a normalized model/package catalog. Depending on the selected source, filters include engine, task, input/output modality, feature, provider, source, package kind, install method, release status, language, gated access, and artifact format. Pagination and search results expose repository/package identity and compatible acquisition actions.

GGUF repositories expose quantizations and relevant companion choices. safetensors repositories use logical bundles with model metadata and weight shards. Audio package discovery uses the active engine's package declarations, loader metadata, and model specs. Gated downloads use the configured Hugging Face credential and remain subject to provider access permissions.

**Media weights.** Search also exposes media task-generation recipes through the `Media weights` provider, with the same filters (engine, task, input/output modality, feature, provider, install method, artifact format). For 1CatRT these are **MiniMax H3 Ref2VA · Turbo 8** (video, `text-to-video`), **MiniMax H3 Image** (INT8, `text-to-image`) and **MiniMax H3 Image · NVFP4** (`text-to-image`). A task model is a data-only media model catalog profile (task kind, parameters, preset + components + pinned recipe), separate from the engine definition; engine install/scan reloads profiles, refreshes compatibility and discovers engine-provided `media-models.json` manifests. Only recipes executable by the 1CatRT one-shot CLI are included (currently video Ref2VA Turbo 8, image INT8, image NVFP4); provenance and the upstream sync runbook are in [1Cat media catalog sync](1cat-media-catalog-sync.md). **Download** fetches only the pinned components, verifies size/SHA-256, reuses shared components (the H3 text encoder and tokenizer are downloaded once), and registers a task-generation model. **Configure** opens the normal Model Config page. Search is the only acquisition surface; Media does not download weights.

![Media weights in Model Search](screenshots/search-media-weights.png)

### Downloads and installation

Supported acquisition flows include single-file GGUF downloads, sharded/bundled weights, safetensors snapshots, audio package installation, local prepared-audio directory import, and pinned **Media weights** task-model recipes (task profiles + components + presets in a data-only media catalog; download through Search registers a configurable task-generation model). Background task IDs connect progress, cancellation, and completion state to the initiating workflow.

Models keep file ledgers containing artifact roles, sizes when available, remote identities, and companion selections. Update checks compare recorded artifacts with provider metadata. Refresh downloads changed files and reports remote removals. Companion changes use dedicated actions so a projector or draft can change independently of the main weights.

GGUF companion roles include:

| Companion    | Purpose                                                               |
| ------------ | --------------------------------------------------------------------- |
| `mmproj`     | Vision/projector artifact for compatible multimodal models.           |
| MTP draft    | Draft artifact for a compatible multi-token-prediction configuration. |
| DFlash draft | Draft artifact for a compatible speculative-decoding configuration.   |
| DSpark draft | Draft artifact for DeepSeek DSpark speculative decoding.              |
| Engram table | Swappable n-gram table shard for DeepSeek Engram models.              |

MTP, DFlash and DSpark are mutually exclusive draft selections. Engram tables are listed for manual shard swapping, not selected as a draft. Runtime validation checks the paths and engine flags needed for the selected model and companions.

### Model library

The library groups related model entries and exposes card and table layouts. Search, run-state, engine, task, and sorting controls narrow the visible set. Sorting supports name, size, and recent entries. Active filters are visible and can be cleared.

Each entry exposes available runtime actions and an observed state. Table columns keep model identity, runtime status, file size, and actions separate. File size represents stored artifact information; it is distinct from GPU memory use and parameter count.

Start requests acquire the model through the native proxy. Stop unloads that model's process. Warm/preload actions load a model and can issue a small compatible warm-up request. A cold inference request can also trigger loading. Delete workflows identify affected entries/files and expose background progress where applicable.

Model/group deletion can also encounter retained launch-reference checks. The returned conflict identifies the reference/retirement decision rather than implying every file is already deleted.

The UI distinguishes observed running/stopped states from stale, unreachable, or unknown observation quality. A disconnected proxy does not establish that a model is stopped.

## Configuring a model

### Configuration structure and engine switching

Each model has a selected engine and a separate section for each configured engine:

```json
{
  "engine": "llama_cpp",
  "engines": {
    "llama_cpp": { "ctx_size": 8192 },
    "ik_llama": { "ctx_size": 4096 }
  }
}
```

Switching the selected engine retains the other engine sections. The UI displays the chosen engine's supported fields. Configuration screens separate runtime controls from launch/API settings; audio models also expose assets and request defaults.

Beside the serving engine, a model can select a separate **Media task handler** for
`/v1/images/generations` and `/v1/videos/generations`: an engine that declares one-shot media
jobs (currently `1catrt`). Choosing **None** (or leaving `media_task_handler` empty) keeps
those paths plain-forwarded to the serving engine, preserving native image/video generation
routes. The **Overview** tab of model configuration adds a **Media tasks** area with a
**Media task handler** selector (None = forward) and, for a selected handler, per-kind
preset and GPU-profile selectors; defaults are the first declared preset for the kind and
its first allowed profile. The serving `engine` choice and its engine sections are
unchanged, and selecting 1CatRT for both serving and media is allowed. The corresponding
model-level fields are
`media_task_handler`, `media_task_presets` and `media_task_gpu_profiles`; `GET /api/engines`
advertises selectable handlers and kinds. The handler runs the preset's server-side model
path, so it does not need to be compatible with the model record's serving engine. Changes
appear in **Review changes** under runtime/environment.

An explicit save records configuration review. A downloaded model with generated/default settings can require review before its configuration is treated as user-reviewed.

### Reviewing changes before save

**Review changes** compares the working form with the last saved configuration and groups the differences under routing/aliases, runtime/environment, and engine settings. Each row shows the saved value and the value that will replace it, plus an added/changed/removed marker. The dialog also reports alias validation failures and can save or discard the draft without leaving the page.

Saving writes desired configuration only; it does not mutate a running engine process. The separate runtime plan explains whether a published revision or restart is still required.

![Review changes dialog](screenshots/config-change-review.png)

### Parameters, defaults, and custom arguments

Configuration forms use discovered types and controls. Search adds parameters to the editable set; saved overrides and common controls remain visible. Inline help states an engine default when known, while the information tooltip describes the field. Reset actions return an override to its saved or inherited value according to the control.

Custom arguments append raw CLI tokens to the engine command. Studio owns model identity, weights, binding, and runtime-managed flags; compilation rejects conflicting managed options. Engine command previews show the actual executable and ordered arguments, working directory/runtime details when available, environment changes, revision information, and generated sidecars. Sensitive environment values are redacted in previews.

### Import from command

**More actions → Import command** accepts a complete server command, raw flags, and `KEY=value` environment assignments. The preview separates recognized parameters, environment assignments, managed options, unsupported/deprecated entries, and unrecognized tokens. Users choose the entries to import and can put appropriate leftovers into Custom Arguments.

Arity follows catalog metadata:

- Scalar flags consume one value.
- Boolean flags use their positive/negative forms.
- Multi-value flags consume values until the next option and retain order.
- Repeatable flags, JSON-valued flags, comma-delimited enums, and semicolon-delimited enums use their catalog representation.
- Quoting, inline `--flag=value`, and negative numeric values are supported.

For example, `--cuda-graph-bs-decode 1 2 3` imports three values and compiles to three ordered arguments after that flag. Import changes the form; Save persists the selected values.

### Environment and GPU assignment

`runtime_env` sets process environment variables. `runtime_env_unset` suppresses selected variables. An explicit empty string is a set value; empty set/unset collections clear those collections. Removing an override returns control to the inherited/runtime environment. Reserved `LLAMA_STUDIO_*` variables belong to Studio.

GPU controls expose inherited visibility, selected devices, and CPU intent. Selected device order matters. The raw `CUDA_VISIBLE_DEVICES` value and graphical GPU selection describe the same setting. Device UUIDs and explicitly ordered values retain their identity. CPU intent and explicit GPU selection must agree with the engine's supported execution mode.

A process uses the environment and device allocation in its published launch revision. Editing a form or saving desired settings does not mutate a running process's environment.

### Configuration templates

Templates contain a name, description, selected engine, engine-section snapshots, and model-level request presets. A template can capture all engine sections or only the active engine. Routing-name inclusion is an explicit option for `model_alias` and additional ordinary aliases.

The **Templates** library is searchable and keeps the save form beside the saved-template list. Each template exposes its target engines, routing/request-alias badges, and its own actions. Applying a template supports these scopes:

| API scope    | Behavior                                                                                                  |
| ------------ | --------------------------------------------------------------------------------------------------------- |
| `active`     | Merge the template's active section into the target's active engine section.                              |
| `all`        | Merge each engine section present in the template into its matching target section.                       |
| `set_engine` | Merge the template's active section and select that engine on the target.                                 |
| `routing`    | Copy only model-level `model_alias`, `swap_aliases`, and `set_params_by_id`.                              |

Request presets are model-level and captured in every template snapshot; the routing-only scope includes them as well. **Apply settings** updates the working form; **Apply & save** persists immediately; **Routing only** changes aliases without touching engine parameters. Runtime application remains a separate decision.

Templates also capture a model's media task handler selection (`media_task_handler` and its per-kind overrides) when present. Applying a template that declares a handler replaces the target's selection; a template without one leaves the target's current selection alone, and the routing-only scope never changes it.

![Configuration templates library](screenshots/config-templates.png)

## Model identity and aliases

Studio distinguishes catalog IDs, stable runtime IDs, ordinary API aliases, request presets, and gateway routing aliases. These names serve different purposes.

| Identity                    | Configuration/location                       | Meaning                                                                  |
| --------------------------- | -------------------------------------------- | ------------------------------------------------------------------------ |
| Catalog ID                  | Model record `id`                            | Selects an installed model in management APIs and URLs.                  |
| Stable runtime ID           | Model record `proxy_name` / runtime identity | Identifies the process, manifests, receipts, and runtime state.          |
| Primary API alias           | Model config `model_alias`                   | Friendly name clients send as `model`.                                   |
| Additional ordinary aliases | Model config `swap_aliases`                  | Additional names for the same real model. This is the stored field name. |
| Request-parameter alias     | Model config `set_params_by_id`              | Named overrides for requests to the same real model.                     |
| Live routing alias          | Proxy settings `routing_aliases`             | Dispatches an alias to one or more target IDs/aliases.                   |

These name fields sit at the top level of model config beside `engines`, so changing the selected engine does not change them. Legacy rows that kept names inside engine sections are read from the active section and saved in the model-level shape on the next write. Studio normalizes primary and ordinary API names to safe lower-case names. Request-preset suffixes use letters, numbers, dots, underscores, or hyphens. Model configuration validates name collisions against other catalog entries. **Model configuration → Names** edits the primary API name, ordinary aliases, and request parameter aliases in one place. `GET /v1/models` lists accessible exposed IDs and aliases according to client permissions.

### Request-parameter presets

In **Model configuration → Names → Request parameter aliases**, add a suffix and one or more overrides. Each override chooses **Request** or **Chat template** scope, a value type (text, number, on/off, or JSON), and its value. The chat-template scope prepends `chat_template_kwargs.` automatically, so adding `enable_thinking` produces `chat_template_kwargs.enable_thinking`. The **Add chat template** preset creates that common thinking override in one step.

With primary API alias `assistant`, suffix `no-thinking` exposes `assistant:no-thinking`. The corresponding stored value is:

```json
{
  "sub_id": "no-thinking",
  "params": {
    "chat_template_kwargs.enable_thinking": false,
    "thinking_effort": "low"
  }
}
```

The model config stores presets as a list in `set_params_by_id`. An empty suffix selects the base routing name. An empty list removes the presets. Each suffix is unique within that model's preset list.

A request to `assistant:no-thinking` resolves to the same real process as `assistant`. Matching preset values override the incoming JSON request fields. The base name and other aliases keep their own values. The native proxy rewrites the upstream model identity as required by the engine adapter.

Dotted keys address nested request fields; `chat_template_kwargs.enable_thinking` targets one member of `chat_template_kwargs`. A backslash escapes a literal dot in a key. A key ending in `?` applies only when that field is absent. A JSON object supplied as a field value replaces that field's value; dotted keys provide control over individual nested members. `false`, zero, empty strings, arrays, and nested JSON values retain their JSON types. Studio manages the `model` field.

The editor validates suffix syntax, duplicate suffixes, duplicate parameter names, the reserved `model` field, numeric input, and JSON values before save. Presets apply to subsequent JSON inference requests when saved and share the real model's running process. Parameter names and values must be supported by the target engine/model. Native engine-specific audio passthrough explicitly rejects parameter presets because it forwards the request through a concrete-model transport.

![Structured request parameter aliases](screenshots/request-aliases.png)

### Live multi-target routing

The Proxy page's **Settings & routing** tab edits the default model and routing aliases. An alias maps to a target string or ordered target list:

```json
{
  "default_model": "balanced",
  "routing_aliases": {
    "balanced": ["assistant:thinking", "assistant:no-thinking"]
  }
}
```

The proxy selects successive targets round-robin. A selected request preset applies its own overrides. A single-target alias forwards to that target. A configured default can select an exposed model or routing alias when the request omits a model name.

Routing publication updates an immutable routing snapshot. Accepted requests keep their resolved target, and existing streams continue. A routing edit does not restart engines and does not clear an unrelated pending serving-settings restart. Targets resolve through the model catalog; this is direct target selection rather than an arbitrary recursive routing graph.

## Saving, publishing, and running

Studio tracks three separate states:

| State                     | Meaning                                                             |
| ------------------------- | ------------------------------------------------------------------- |
| Desired configuration     | Saved model settings in the configuration store.                    |
| Published launch revision | Immutable launch specification selected for a future process start. |
| Running revision          | Revision verified for the actual running engine generation.         |

Save updates desired settings. The runtime plan compares launch revisions and reports per-model actions and reasons. Routing-only alias and request-default changes publish through native routing/config observation; engine launch changes require the appropriate runtime action.

| Plan/UI action        | API mode        | Effect                                                                                         |
| --------------------- | --------------- | ---------------------------------------------------------------------------------------------- |
| Restart this model    | `restart_now`   | Publish the selected launch revision; restart the model if it is running and verify readiness. |
| Use on next start     | `next_start`    | Publish the revision for the next actual launch; keep an existing process running.             |
| No launch change      | No apply action | Published/running launch state already matches the relevant desired launch state.              |
| Invalid configuration | No apply action | Show compilation/validation reasons without starting the candidate.                            |

The runtime plan may name its stopped-model action `publish_next_start`; the apply API uses mode `next_start`. Revision-bound requests reject stale desired/published expectations. Idempotency keys identify a single apply intent. Reusing a key with different request content is a conflict.

Applying one model does not unload unrelated models. Native sequential batch apply processes a selected list in order and stops at the first failed outcome. A readiness failure triggers restoration of the selected model's verified revision when that restoration is available. Runtime journals and process receipts support startup reconciliation and truthful outcome reporting.

See [runtime architecture](launch-manifests-plan.md) and [runtime behavior cases](launch-manifests-use-cases.md) for the detailed state model.

## Connecting an application

A model's **Connect** dialog shows the public inference URL, model identifier, cURL/JSON examples, access-key controls, and a test action. The public URL is a client-facing preference; it does not rebind the inference listener. Listen address and proxy port determine the server binding.

With the default local ports:

```bash
curl http://localhost:2000/v1/models

curl http://localhost:2000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"assistant:no-thinking","messages":[{"role":"user","content":"Say hello."}]}'
```

Add `Authorization: Bearer YOUR_INFERENCE_KEY` when inference access requires a key. Select the endpoint and request shape supported by the active engine. Chat, completions, Responses, embeddings, reranking, audio endpoints, and engine-specific passthrough have different contracts; capability discovery and the engine's concrete responses determine availability.

## Proxy workspace and serving controls

### Overview, requests, and events

Overview shows gateway health, running engines, recent traffic, HTTP outcomes, latency/usage metrics, network binding, and a separate **Engine start to ready** p50/p95 series. Requests provides live/retained metadata with pagination and filters for model, key, state, HTTP status/outcome, and metadata search. Events shows lifecycle activity. Engine details expose process identity, running revision, port, in-flight work, counters, logs, and management links.

Request details can include queue wait, model load time, engine start-to-ready, first response byte, first recognizable content token, stream/generation duration, total duration, bytes, reported tokens, reservations, and failure reason. Missing measurements appear as unavailable. A buffered (non-streaming) response has no first-token measurement before its complete body, so the request list labels it `non-stream` instead of presenting total duration as TTFT; the detail view shows the client's `stream` intent and the actual response transport. A successful response-header status can coexist with a later stream failure; the detail view preserves both delivered status and final outcome.

Engine start-to-ready is measured from process spawn to the first verified readiness response, separately from request latency. When a request waited through that cold start, regular latency and TTFT p50/p95, effective request throughput, and generation throughput windows exclude the startup duration (raw total values remain in request history alongside startup-excluded fields). The dedicated startup series stays its own data point.

### Serving settings

| Setting                       | Default                                               | Meaning                                                                                              |
| ----------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `proxy_port`                  | `2000`                                                | Inference listener port.                                                                             |
| `idle_ttl_seconds`            | `null`                                                | Positive values enable idle model unloading.                                                         |
| `max_body_bytes`              | `null` in settings; effective 256 MiB runtime default | Buffered request-body bound.                                                                         |
| `max_loaded_models`           | `null`                                                | Optional loaded-model count bound.                                                                   |
| `vram_admission`              | `off`                                                 | GPU memory preflight: `off`, `warn`, or `enforce`.                                                   |
| `vram_safety_margin_mib`      | `1024`                                                | Free memory kept per selected GPU during admission.                                                  |
| `vram_estimates`              | `{}`                                                  | Per-model MiB overrides used when admission is warn/enforce.                                         |
| `global_concurrency`          | `null`                                                | Optional global request bound; pool capacity also constrains forwarding.                             |
| `per_model_concurrency`       | `null`                                                | Optional per-model request bound.                                                                    |
| `queue_timeout_seconds`       | `30`                                                  | Maximum slot/queue wait.                                                                             |
| `request_timeout_seconds`     | `null`                                                | Optional total deadline including load and stream time.                                              |
| `readiness_timeout_seconds`   | `2700`                                                | Engine readiness budget.                                                                             |
| `drain_timeout_seconds`       | `30`                                                  | Graceful drain/shutdown budget.                                                                      |
| `max_queue_size`              | `100`                                                 | Maximum waiting requests.                                                                            |
| `stream_idle_timeout_seconds` | `null`                                                | Optional inactivity budget between upstream chunks.                                                  |
| `pool_timeout_seconds`        | `10`                                                  | Upstream connection-pool wait.                                                                       |
| `max_connections`             | `200`                                                 | Maximum upstream connections.                                                                        |
| `max_keepalive_connections`   | `40`                                                  | Maximum idle reusable connections; cannot exceed total connections.                                  |
| `history_retention_days`      | `7`                                                   | Request metadata retention age.                                                                      |
| `history_max_rows`            | `100000`                                              | Request metadata retention count.                                                                    |
| `default_output_tokens`       | `4096`                                                | Output reservation/cap applied when required for budgeted text requests without an explicit maximum. |
| `allow_anonymous`             | `true`                                                | Anonymous inference when no inference keys exist.                                                    |
| `default_model`               | `null`                                                | Default target for requests without a model name.                                                    |
| `routing_aliases`             | `{}`                                                  | Live single-/multi-target routing aliases.                                                           |

Serving limits and listener changes take effect through **Restart & apply**. Restart drains running engines and rebuilds the proxy runtime. Start and Stop control the listener; stop closes engine processes owned by that runtime. Model-specific unload, preload, warm, reload, and log actions are also available through the management API.

GPU admission runs before a cold start when `vram_admission` is `warn` or `enforce`. It maps the launch's selected devices to the cached GPU inventory, subtracts the safety margin and any in-flight reservations, and compares free memory with the model estimate. Overrides are high confidence; a last uncontended ready-time observation is medium; a file-size weights-only bound is low and only warns because the engine may partially offload. Unknown estimates, CPU mode and probe failures admit with an explicit `unknown` decision rather than blocking. An enforceable shortfall returns HTTP 409 with code `INSUFFICIENT_VRAM` and a per-device detail payload; the Proxy page, running rows, activity events and `/api/proxy/vram` preserve the decision. This is a preflight, not a fitter: it does not choose context/layers, evict a loaded model, or account for memory used by other applications on the host. See [proxy operations](proxy-operations.md#gpu-admission) for the contract.

## Inference access keys and accounting

Management authorization and inference authorization are separate. An inference key grants the scopes and model access in its policy; it does not grant management access. The management session/token controls settings and key administration.

The Access keys tab creates, rotates, revokes, and edits keys. Creation/rotation returns the secret once; key listings expose metadata and usage. Policy updates retain the key identity. Revocation and rotation affect subsequent admissions; accepted requests retain their policy snapshot and key attribution.

Available policy fields include `models`, `scopes`, `expires_at`, `rate_limit_per_minute`, `input_tokens_per_minute`, `output_tokens_per_minute`, `daily_token_budget`, `monthly_token_budget`, `max_output_tokens`, `max_concurrent_requests`, and `token_accounting` (`auto` or `exact`). Scopes include `inference` and `models:read`.

Requests with budgets reserve allowances transactionally before generation. Reservations count against concurrent admissions. Daily and monthly budgets use UTC admission boundaries. For supported engine routes, input token counting adjusts the reservation using the actual request context. Automatic accounting permits a visible UTF-8 estimate for supported simple text requests when exact counting is unavailable; exact accounting requires the engine count. Multimodal/stateful requests require a suitable engine count.

Reported complete usage settles a reservation. Missing or incomplete stream usage retains the reserved charge. Over-cap requests receive a policy rejection and retry information; an explicitly excessive requested output limit is rejected. Embeddings reserve no generated output tokens. Engine support and output-limit enforcement remain requirements of the selected inference runtime.

The accounting database stores client usage, reservations, request metadata, and the statistics observation window. Request telemetry is batched; quota reservations commit before dispatch. Reset stats changes the observation window and samples while retaining request history and key budgets. See [proxy operations](proxy-operations.md) for accounting and timeout details.

## Audio models and workspace

Audio is the **Media → Audio** tab. The model and task controls below live there; completed
clips are saved to the unified **Media → Gallery** (see [Media workspace](#media-workspace)).

### Discovery and preparation

Audio integration uses a composed engine contract, model specs, loader JSON, and model-aware inspection. Engine activation requires the structured loader interface. Catalog identity, tasks, typed load/session/request options, voice metadata, and instructions policy derive from these sources. Drift warnings describe contradictory observations. Missing metadata stays unknown or presents a scan requirement.

Audio acquisition supports prepared package installation, direct snapshots where supported, composite/converter workflows through the engine's helper, and local prepared directory import. Spec-backed installs use the available spec-aware model manager; conversion workflows use their applicable helper environment. A package passes inspection before promotion into the installed model directory.

### Configuration scopes

| Scope                  | Purpose                                                                       |
| ---------------------- | ----------------------------------------------------------------------------- |
| Family/task/mode       | Choose the engine-advertised model behavior.                                  |
| Backend/device         | Select the supported execution target for the installed build.                |
| Load options           | Configure model loading and resource allocation.                              |
| Session options        | Configure model-session behavior.                                             |
| Request defaults       | Supply overridable defaults for an operation/request.                         |
| Assets/reference audio | Manage model-associated inputs and voice references.                          |
| Launch settings        | Set server options, environment, custom CLI arguments, and API names/presets. |

Request defaults are partial. Supplied known options validate against discovered types, enums, ranges, and finite-number rules. Request-specific values override soft defaults. Required inputs can be supplied for each inference request. Instruction fields appear according to explicit engine policy and metadata.

### Running tasks

The Audio tab offers Speech, Transcribe, and metadata-driven generic task panels. Supported tasks can include speech synthesis, transcription, VAD, diarization, separation, generation/music, voice conversion, speech-to-speech, alignment, speaker-related operations, and pipelines. The selected model's contract determines the available controls and request shape.

Speech supports text and available voice choices. Transcription accepts an audio upload and supported transcription options. Generic panels render discovered top-level inputs and nested `options`; optional nested workspace fields collapse under an **Advanced options** disclosure (with a count), while top-level and required fields stay in the form. Preset-owned request values (for example a packaged voice id) are forwarded even when the engine schema does not declare that field. Panels expose an inspection requirement when the engine provides no usable input schema. Results use the operation's JSON, text, audio, or other advertised response form. Completed audio clips are also uploaded to the persisted gallery automatically; if saving a clip fails, playback and download remain in the result panel and a warning is shown.

Packaged voices and model-associated reference clips provide voice inputs. Reference assets have their own upload/list/delete workflow and are separate from portable configuration export.

### Audio endpoints

| Interface                                                        | Purpose                                             |
| ---------------------------------------------------------------- | --------------------------------------------------- |
| Management origin `/v1/audio/speech`                             | Same-origin speech transport.                       |
| Management origin `/v1/audio/transcriptions`                     | Upload transport with WAV conversion when required. |
| Management origin `/v1/audio/voices` and discovered audio routes | Voice and supported engine audio operations.        |
| Management origin `/v1/tasks/run`                                | Same-origin generic task transport.                 |
| Inference origin `/v1/audio/…`                                   | Native audio routes with output/live codec conversion. |
| Inference origin `/audioapi/v1/tasks/run`                        | Generic task dispatch with upstream path rewriting. |
| Inference origin `/upstream/{model}/…`                           | Concrete engine-specific API passthrough.           |

Speech and native audio responses are converted incrementally when the engine
answers in a different codec (normally WAV) than the client requested. Opus,
MP3, AAC, FLAC, WebM, Vorbis, and raw PCM are produced from the live engine
stream; an engine that natively speaks the requested codec passes through
untouched. Upload and live request bodies are decoded to WAV/PCM only when the
engine does not declare the client's codec. `ffmpeg` supplies the conversions.

The layer is engine-agnostic: it activates from a codec-capability mismatch, not
from an engine id. See the [audio codec shim](audio-codec-shim.md) for the
codec matrix, activation rules, streaming design, and limits. Engine-specific
alignments and transcription-detail transports use a concrete model target and
retain explicit parameter-preset restrictions.

See [audio contract and discovery](audio-cpp-discovery.md) for the metadata and routing rules.

## Media generation

The **Media → Generate** tab runs one-shot MiniMax H3 generation through `onecat` on V100 GPUs:
`onecat video` (Ref2VA, 3–15 s, 24 fps MP4 with 32 kHz stereo audio) and `onecat image`
(PNG). Jobs are separate from the Audio tab and from the serving engine: each is durable, takes
exclusive GPU leases, runs one CLI subcommand to completion, verifies its artifact, and
releases the GPUs. They can be started from Generate (or `/api/media/jobs`), or
routed from OpenAI-style `/v1/images/generations` and `/v1/videos/generations` requests when
a model selects a one-shot media task handler; with no handler those endpoints simply
forward to the serving engine. Generic runner mechanics (executable, readiness probes, GPU profiles) come from the
`1catrt` definition's `one_shot_jobs` section; task kinds, presets, parameters, flag
bindings, progress stages and output rules come from data-only media model catalog profiles
merged into that manifest, so the workspace is engine-neutral. No Python or frontend code for Media (including the OpenAI task
path, gallery and task-handler selectors) names an engine, model, preset or flag; those
details come only from definitions, CLI help scans and API descriptors. See
[Media job runner](media-job-runner.md).

### Requirements and readiness

Media requires an active **1CatRT 2.1.0** install whose `onecat --version` matches 2.1.x and
whose `onecat doctor --json` reports C ABI **20400** (official `v2.1.0` release) or **20401**
(post-release `main` source builds) and `healthy: true`, plus **V100 (SM70)
GPUs**: 4× V100 TP4 (`v100_tp4`) or 2× V100 TP2 with `--compact` (`v100_tp2`). V100 32 GB
cards are the upstream-tested configuration. The 1CatRT manifest's declared default preset
paths resolve `{data_dir}/models/MiniMax-H3-Ref2VA`, `{data_dir}/models/MiniMax-H3-Image`
and `{data_dir}/models/MiniMax-H3-Image-NVFP4` under Studio's writable data root
(`/app/data/models/...` in the container); an absolute
override such as `/models/...` can be set in the catalog `preset_profile`, not in code; the
video preset's Turbo 8-step LoRA is auto-loaded from the model directory's `loras/`. Video muxing and verification also need `ffmpeg`/`ffprobe` (included in
the container image). Media weights are acquired from the **Media weights** entries in Model Search: pinned components are downloaded into the preset paths, SHA-256 verified, and registered as a task-generation model. The Media workspace itself does not download weights.

Before offering a preset, Studio probes the active executable, the declared version/ABI
checks, and `<kind> --help`. Probes run with `CUDA_VISIBLE_DEVICES` set to the union of the
manifest's GPU-profile devices so `doctor` evaluates the GPUs jobs can use (including on
mixed-GPU hosts); this is probe visibility, not a GPU reservation. Every manifest-bound flag,
including the GPU profile's `--compact`, must be advertised or the capability is not ready.
Failed checks and their details appear in the workspace and disable submission. Capability
results are cached; refresh them after changing the active install.

The 1CatRT manifest exposes all seven upstream video aspect ratios (`21:9`, `16:9`, `4:3`,
`1:1`, `3:4`, `9:16`, `9:21`), reference **images** only (up to 9) and one prompt per job;
the Turbo LoRA auto-loads from the model directory, so no `--lora` is passed. Adding another
upstream option is catalog/manifest data, not a code change. See the
[validation boundary](media-job-runner-validation.md).

### Composing, running, and outputs

- **Video:** preset **MiniMax H3 Ref2VA · Turbo 8**; parameters are aspect ratio, megapixels
  (0.2–1.5), duration (3–15 s, default 5), steps (1–50, default 8) and the Sol VAE decoder
  (default on). Up to 9 reference images can be attached and referenced as `<Picture N>`.
  The job writes `output.mp4` (24 fps, 32 kHz stereo audio) plus the engine's `output.wav`
  sidecar; `ffprobe` metadata supplies the gallery's duration, audio-rate, dimension and
  wall-time badges.
- **Image:** presets **MiniMax H3 Image** (INT8) and **MiniMax H3 Image · NVFP4**; parameters
  are size (one of five presets), seed, literal-prompt mode and the `nvfp4_dit`/`nvfp4_text`
  variant selectors (both false for INT8, both true for the NVFP4 preset). The engine writes
  numbered PNGs to its output directory; the first match becomes the promoted `output.png`,
  and its dimensions are read from the file header. There are no reference inputs for image.
  The NVFP4 recipe is software-verified only; see the
  [validation boundary](media-job-runner-validation.md).
- **Parameters:** values are typed and bounded by the manifest, defaulted per kind/preset,
  and resolved before enqueue. Advanced fields are rendered from the preset's `params`
  descriptor. Invalid values, an unknown preset/GPU profile, or an unresolvable reference
  image return `422`; creating a job returns `202`.
- **Serialization:** one job runs at a time. Later submissions wait in `queued`, oldest
  first. Generate can cancel a queued job immediately or an active job through the
  worker's SIGTERM → 5 s → SIGKILL process-group path. A job has a 3600 s engine timeout and
  always releases its GPUs when done.

The active run panel shows the manifest stage label, step progress when the engine output
reports it, elapsed time, cancel, and a merged **Run log** that is collapsed by default to a
one-line line-count summary; expand it for the full output. When the current run completes
with an artifact, a **Result** section directly below the log shows a native image, video or
audio preview and **Download result**; active and failed runs show no Result. Completed
outputs also appear in the unified newest-first **Media → Gallery** grid, where visual-card
actions are Download, Delete with confirmation (terminal jobs only; `409` while queued or
active) and **Reuse Params** (preset, GPU profile, prompt, parameter values and reference
asset ids, which switches to Generate prefilled). Deleting a job removes its row and folder,
not uploaded assets.

### GPU sharing with resident models

Media and resident models share one GPU lease coordinator. Before a run, Studio evicts
resident models on the overlapping GPUs, waits for their process groups to exit, and polls
available VRAM every 250 ms for up to 10 s; every target GPU must reach the profile's
1024 MiB safety floor. A missing probe or insufficient free VRAM fails the job instead of
launching. The composer's GPU-profile options show which models the choice would evict and
whether an overlapping lease is currently held.

While a Media job holds its lease, an inference request that would start an overlapping
resident model returns **HTTP 503** with a lease-aware **`Retry-After`** and no engine process is
spawned. Non-overlapping resident GPUs are unaffected. A graceful shutdown fails the active
job (`Studio shut down during execution`) and terminates its process group; after a crash,
startup marks active jobs failed (`Gateway restarted during execution`) and reaps recorded
process groups. Queued jobs survive a restart. See the
[API reference](api-reference.md#run-a-media-job) for status codes and SSE events.

### Storage

Media state is separate from configuration and portable backup: `<STUDIO_DATA_DIR>/media/`
holds `media_jobs.sqlite3`, content-addressed reference assets (PNG/JPEG/WebP, ≤ 20 MiB
each), one folder per job with `request.json`, `run.log` and artifacts, and the audio gallery
store (`audio_results.sqlite3` plus `audio/<id>.<ext>`). There is no automatic retention or
asset GC in this change. See
[media job runner](media-job-runner.md#storage-and-state) for the layout and state machine.

### OpenAI-style media generation

A model's configuration can name a **Media task handler** engine for image and video
generation, separately from its serving engine. Only engines that declare one-shot media
jobs are offered (currently 1CatRT), and the regular serving-engine choice is unchanged.
With **None** selected (or `media_task_handler` empty/absent),
`POST /v1/images/generations` and `POST /v1/videos/generations` are plain-forwarded
unchanged to the serving engine — native SGLang and other native image/video generation
endpoints keep their existing behavior and no media job is created. When a handler is
selected, those requests enqueue a normal media job for the model and wait for the artifact.

- Handler candidates in `GET /api/engines` expose `media_task_handler: true` and
  `media_task_kinds` (kind, endpoint, presets, GPU profiles). The model form shows a **Media
  task handler** selector and optional per-kind preset and GPU-profile selectors. Defaults
  are the first preset for the kind and its first allowed profile.
- Request mapping: `prompt`; image manifest parameters `size`, `seed`, `literal_prompt`;
  video `aspect_ratio`, `megapixels`, `duration`, `steps`, `sol_vae`. `seconds` aliases
  `duration` on video, and a video `size` of `WxH` maps to the matching aspect ratio when
  possible. Optional `ref_asset_ids` attach reference images; `n` must be 1;
  `response_format` is `url` (default) or `b64_json`.
- A successful call returns `{created, data, model, job_id, media_meta}` where `data` is
  `[{url}]` or `[{b64_json}]`. `url` is `/api/media/artifacts/<job_id>` relative to the
  Studio management origin; request `b64_json` for a self-contained response.
- Both the inference origin (`:2000`) and the management origin (`:8080` / `:8081`, passed
  through) expose the endpoints with normal model resolution and authorization.
- The call is synchronous (not SSE or polling). Progress and logs remain available in the
  Media workspace and `GET /api/media/jobs/{id}`, and the job can be cancelled there.
  Errors: `400` invalid request or `media_task_n_unsupported` for `n` ≠ 1; `422` manifest
  parameter/reference validation; `503` misconfigured or unavailable handler; `502` job
  failed/cancelled (`media_task_failed`, with `job_id` and error); `504` wait timeout
  (`media_task_timeout`). Errors use the proxy's `{error, code, detail?, job_id?}` envelope.
- **Asynchronous video jobs:** task-generation video models also expose the OpenAI-style
  `POST /v1/videos` (enqueue and return a `Video` object immediately), `GET /v1/videos`
  (list), `GET /v1/videos/{id}` (poll status/progress), `GET`/`HEAD
  /v1/videos/{id}/content` (the completed MP4 with Range support), `POST
  /v1/videos/{id}/cancel` (Studio extension) and `DELETE /v1/videos/{id}` (terminal job
  deletion). Status/progress/seconds/size follow the OpenAI Video shape; errors use the
  nested OpenAI error envelope. Jobs remain scoped to keys allowed to use the producing
  task-generation model. Use `ref_asset_ids` for reference images; multipart
  `input_reference` is not supported. Task-generation models are media-only: using one on a
  normal serving route fails with `400 task_generation_model_requires_media_endpoint`
  before any engine launch.

Example with `media_task_handler: "1catrt"` configured on the model:

```bash
curl http://localhost:2000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_ID","prompt":"A small red ceramic teapot on a wooden table.","size":"1344x768","seed":42}'
```

For video, send `duration` (or `seconds`), `aspect_ratio`, `megapixels`, `steps`, `sol_vae`
and optional `ref_asset_ids`. See the
[API reference](api-reference.md#openai-style-image-and-video-generation).

On the 2026-12-28 real-hardware run (4× V100 TP4, 1CatRT 2.1.0), both origins returned
completed image artifacts: management-origin image `url` in 34.75 s and native-origin image
`url` in 33.79 s; management-origin video `b64_json` (3 s) returned in 67.66 s. See the
[validation boundary](media-job-runner-validation.md#real-hardware-validation-2026-12-28).

## System workspace

### Hardware

**System → Hardware** (`/system#hardware`) displays CPU utilization, used/total memory, disk usage, and discovered GPU memory. Refresh reads service and GPU probes. Unknown information is labeled unknown; a refresh failure retains the last available readings with an error message.

The CUDA card displays detected versions/path and provides installation, version selection, refresh, and uninstall actions. Install/remove work reports through background activity. CUDA installations live in the persistent data directory, with the managed active path supplied to relevant builds/runtimes. An installed toolkit and a working host GPU driver/container runtime are separate requirements.

### Storage

**System → Storage** (`/system#storage`) reports filesystem use and a bounded inventory of the data root in seven disjoint categories: model payloads, Hugging Face cache, engine installs, CUDA toolkits, JIT/compile caches, history/logs/temp, and the accounting database. It identifies each category's cleanable units and blocked units (running model, retained launch reference, active download/build, symlink, or outside-root path) and links report-only categories to the workspace that owns their deletion.

Cleanup is preview-then-apply. A preview returns a plan id, reclaimable bytes, affected units and a confirmation phrase; apply requires the same plan and an explicit confirmation, recomputes the plan digest, and refuses a stale plan, an oversized scope, or a concurrent cleanup. Studio only deletes its own unreferenced payload directories, orphan Hugging Face repos, managed JIT/build caches, the CUDA installer cache, and history entries beyond the keep count. Catalog models, engine installs, CUDA toolkits and the accounting database remain report-only; their existing surfaces own the guards and retirement decisions. Scans and deletion run on the blocking pool with entry/node caps, so a truncated reading is labelled a lower bound rather than presented as exact. See [storage governance](storage-governance.md).

### Diagnostics

Diagnostics shows live-update connectivity, proxy health observation age, model-runtime observation, and persistence queue/failure state. The downloadable diagnostics bundle contains redacted service information for troubleshooting. It describes observation quality and persistence/operation health rather than treating missing observations as a stopped model.

### Metrics and audit

`GET /api/metrics` returns Prometheus text for external monitoring: application info and uptime, proxy request counters and gauges, loaded/starting/failed model counts, operation counts, persistence queue state, filesystem free space, and cached GPU free/total memory. Unknown observations are omitted rather than reported as zero; GPU values reflect the last cached inventory, and accounting/disk aggregates run on the blocking pool. Engine-native Prometheus endpoints remain engine-owned.

Management mutations are recorded in a bounded JSONL audit log under the data directory (5 MiB active file, five rotations, mode 0600). Each record contains the time, a generated request id, method, query-free path, status, duration and actor kind (local, token, session, anonymous); request bodies, headers, cookies, query values and secrets are never logged. Audit writes are best effort and expose drop/failure counters through `/api/metrics`. See [observability](observability.md).

### Portable backup and restore

**Backup & restore** exports schema-1 JSON containing the portable preferences `public_inference_url` and `proxy_port`, model settings, and configuration templates. It excludes credentials, model weights, reference assets, engine/build installations, executable paths, runtime processes, operation history, published launch generations, and the accounting ledger. The encoded backup has a 1 MiB size bound.

Restore matches portable model references to local catalog entries. A preview exposes keep/add/replace/skip/unresolved choices, mapping needs, current revisions, and a plan ID. It validates payload shape, references, portable values, and selected decisions before applying. Import changes configuration; it does not acquire model files or start engines.

Apply checks the preview revisions under the persistence protocol. A durable multi-document restore journal coordinates settings, templates, and models. Interrupted application reconciles through that journal. If the response is uncertain, the UI offers reconciliation/refresh instead of treating a retry as a new unreviewed mutation.

A portable export is a configuration artifact. A full operational backup also includes the required data volume, keys, reference assets, and accounting database using appropriate filesystem/SQLite backup handling.

### Configuration history

**Change history** shows private configuration snapshots and redacted diffs. Snapshots cover settings, model configurations, and templates; retention is bounded to 100 entries. The UI can restore one selected preference, model configuration, or template with a current-revision check. Restoration changes saved configuration and does not publish a launch or start a process.

Private snapshots live in `config/history/`. Redaction in the displayed diff does not make the private snapshot directory a public export. Treat the data directory as private application state.

## Local model benchmarks

The benchmark management API runs a bounded streaming benchmark against a running compatible text model. This feature is available through the benchmark endpoints; the workspace screens provide model control and connection workflows. Requests contain a prompt of 1–1,000 characters, an output limit of 1–512 tokens (default 64), an optional warmup count (0–3), and an optional repeat count (1–5). Results contain the model/proxy name, saved configuration revision/fingerprint, creation time, prompt, output preview, first-token time, duration, completion tokens when reported, throughput when available, and peak observed GPU memory. Repeats add per-run timings plus min/p50/p95/max aggregates; the original top-level fields continue to describe the first measured run, and legacy stored rows read back with defaults.

The API stores results in `benchmarks.yaml`; listing defaults to 20 entries and supports up to 100. GPU memory is a sampled observation and can include other GPU activity. Results describe their recorded model/configuration and machine; they are not normalized across hardware, quantization, context or engine flags, and a small p50/p95 sample is indicative rather than a calibrated benchmark.

## Persistence, activities, and recovery

Configuration documents use serialized mutations and atomic file replacement. Corrupt documents produce explicit errors rather than silent replacement. Persistence errors distinguish a rejected/uncommitted write, an acknowledged replacement with a later failure, and an uncertain result. The UI retains drafts and provides refresh/retry/reconciliation actions appropriate to that outcome.

Long-running operations use durable IDs and resource admission. Duplicate/busy work receives an actionable conflict. A confirmation can bind an operation and state token to a deliberate retry. Starting the application reconciles interrupted operations and runtime journals. Cancellation reaches the owning task/process where the operation supports it; a cancellation response is distinct from proof that every side effect is absent.

SSE supplies task updates, stages, logs, and notifications. Connection errors surface in status and freshness controls. A reconnect refreshes authoritative state; it does not infer a successful installation or model launch from a missing event.

## Deployment and validation boundaries

Local mode restricts management to trusted local/container-bridge peers. Remote mode requires the management token/session policy. `STUDIO_BIND_HOST` controls management binding, `STUDIO_PROXY_LISTEN` controls inference binding, and `proxy_port` controls the inference port. The client-facing public URL is a separate preference. TLS termination belongs at a configured reverse proxy.

Software checks cover frontend logic, runtime compilation, persistence, operation recovery, native process supervision, real CPU fixture HTTP/SSE behavior, and browser navigation/layout/accessibility assertions. A specific model/engine/device combination requires the matching installed runtime, model artifacts, driver/toolkit environment, and a successful readiness/inference check. Build and test success alone does not measure GPU throughput or establish every engine route's compatibility. For Media, a real-hardware smoke run on an isolated Unraid dev container (2026-12-28; 4× V100-SXM2-32GB TP4, 1CatRT 2.1.0, audio.cpp 0.9.9; production untouched) completed real image and video jobs through both Media UI and OpenAI-style endpoints, and a real PocketTTS audio task persisted to Gallery. Readiness required ABI 20401/sm70 on the validated source build (official 2.1.0 reports 20400, now also accepted) and `healthy: true`, with `CUDA_VISIBLE_DEVICES=0–3` because the host's RTX 3090 Ti is SM86. Recorded: UI image 34.156 s and video 67.974 s (864×480, 3.042 s, 24 fps, H.264 + AAC 32 kHz stereo); management-origin OpenAI image `url` 34.75 s and video `b64_json` 67.66 s; native-origin image `url` 33.79 s; audio 4.56 s / 24 kHz mono WAV. A later UI image run completed in 32.436 s, and the final Gallery held 8 outputs (1 audio + 7 visual) in the unified newest-first grid. The real video CLI emitted no intermediate denoise/encode lines, so UI progress jumped loading → muxing → completed; do not claim real per-step video progress. Not established: TP2, exhaustive parameter/reference coverage, real eviction/`503`/cancel/recovery/timeout, plain-forward hardware, VRAM/throughput benchmarks, Firefox/WebKit and a manual screen-reader session. The eight Media browser journeys (axe scans on five) and the model-config journey are Chromium-only with fixture API/EventSource data. A later production smoke on the official 2.1.0 release (ABI 20400) completed a 3 s TP4
video job in 74.015 s (960×544). See [media validation](media-job-runner-validation.md).

Use the [API reference](api-reference.md), [proxy operations guide](proxy-operations.md), and [engineering reference](current-engineering-status.md) for endpoint and implementation details.
