# 1CatRT engine (Rust successor to 1Cat-vLLM)

Status: shipped definition `1catrt` (2026-12-20). Upstream renamed
`1CatAI/1Cat-vLLM` to `1CatAI/1CatRT` and rewrote `main` as a Rust 2024 engine
with AOT CUDA SM70 kernels. The Python/PyTorch vLLM line is archived on branch
`release/v1.6` with last wheel release `v1.6.1`.

Studio keeps both engines as separate definitions because they are different
install kinds and runtimes:

| Engine id  | Upstream line               | Studio install                                     | Server                                                   |
| ---------- | --------------------------- | -------------------------------------------------- | -------------------------------------------------------- |
| `1catrt`   | 1CatRT v2.0.0+ (Rust)       | Prebuilt Linux x86_64 SM70 release archive         | `onecat serve`                                            |
| `1cat_vllm`| 1Cat-vLLM v1.6 (Python)    | Managed Python environment, release wheel or source | `python -m vllm.entrypoints.openai.api_server`           |

## Installation (`1catrt`)

- Update source: GitHub releases of `1CatAI/1CatRT`.
- Selected asset: `1catrt-<version>-linux-x86_64-sm70.tar.gz` — the default
  bundle that carries `lib1cat_sm70.so` plus the CUDA 12 runtime libraries
  (`libcudart`, `libcublas`, `libcublasLt`). The `-thin` archive is not chosen;
  it requires a host CUDA 12 runtime already installed.
- Integrity: the matching `1catrt-<version>-linux-x86_64-sm70.tar.gz.sha256`
  asset is parsed as the checksum manifest; the downloaded archive is verified
  before extraction.
- Layout: the archive is extracted into the version's `install_dir` unchanged,
  and `onecat` is located at `<install_dir>/1catrt-<version>-.../bin/onecat`.
  Keeping the tree intact lets the packaged RPATH (`$ORIGIN:$ORIGIN/../lib`)
  resolve `lib1cat_sm70.so` and the bundled CUDA libraries without Studio
  setting `LD_LIBRARY_PATH`.
- Requirements: Linux x86_64, an NVIDIA driver compatible with CUDA 12, and a
  Tesla V100 (SM70). The definition declares `gpu_archs: [sm70]` and
  `cpu_supported: false`.
- Release installs stay the default recommended path. A `source` recipe also
  exists for the upstream CMake + Cargo build; see below.

The release recipe uses the shared `release_archive` native host and generic
primitives (`prereqs.resolve_release_assets`, `archive.download_parts`,
`archive.extract_tar`, `artifact.locate`, `publish.install`); no engine-specific
Python installer exists. The row records `server_binary_path` and the resolved
release tag as its version.

## Source install (`install-source`)

Studio's native source recipe follows upstream's documented build:

1. clone the configured repository/branch into the version's
   `<install_dir>/source` checkout (a retry/sync updates an existing checkout);
2. ensure the shared Rust toolchain is available (upstream's
   `rust-toolchain.toml` pins Rust `1.95.0`);
3. configure `csrc/sm70` with CMake/Ninja for `CMAKE_CUDA_ARCHITECTURES=70`;
4. build the SM70 CUDA library, then build `onecat` with
   `cargo build --release --locked --bin onecat`;
5. install `lib1cat_sm70.so` beside the built `onecat` binary;
6. record the checkout commit and `server_binary_path` on the source version
   row (auto-activating it when the caller requests activation).

The shared native-build environment composes the active Studio CUDA toolkit
(`build_env: cuda`, 12.8 fallback), pins a CUDA 12-compatible host compiler
(`CUDAHOSTCXX`/`CC`/`CXX`/`NVCC_PREPEND_FLAGS`), applies the definition's
`build_env_vars` (`CARGO_BUILD_JOBS`, `MAX_JOBS`, `ONECAT_RELEASE_BUILD=1`),
anchors caches under the install dir, and exposes the shared Rust toolchain.
`ONECAT_RELEASE_BUILD=1` keeps `$ORIGIN:$ORIGIN/../lib` as the binary's RPATH
instead of embedding the build directory. The library is placed next to
`onecat`, so the source-built binary resolves it without a build-host path.

Both source and sync recipes layer Studio's shared ccache after checkout
(`env.compose_ccache`, with the checkout as the ccache base directory). The
native CMake configure step forwards the composed
`CMAKE_C_COMPILER_LAUNCHER` / `CMAKE_CXX_COMPILER_LAUNCHER` /
`CMAKE_CUDA_COMPILER_LAUNCHER` values to CMake explicitly, including when an
existing build tree has cached launcher settings; CUDA is launched through
ccache only when the installed ccache supports nvcc. The CMake build tree and
Cargo target directory are ignored files inside the checkout, so sync keeps
them for incremental builds as well. In a live main-branch refresh test, the
first ccache-enabled compile filled the cache with 171 misses; after deleting
the CMake build tree, the next refresh got 167 hits out of 175 compile calls
(the 8 misses were files changed by a concurrent upstream `main` commit), and
the CMake phase fell from about 3m31s to 32s. A Rust rebuild for a changed
upstream commit remains the dominant part of that refresh.

The runtime profile declares `env.cuda: '12.8'`: a source build links the
managed CUDA 12.8 runtime libraries (for example `libcudart.so.12`) rather than
bundling them, while the release archive's bundled libraries still resolve via
its own RPATH when no managed toolkit is installed.

`sync` runs the same checkout/build/install steps for an existing source
version and updates its row without re-dating it. Source installs are served
by the same `release_archive` native host; it now executes a declared `source`
recipe when present and keeps refusing source installs for release-only engines.
The native host gained reusable handlers for `env.compose`, `toolchain.ensure`,
`vcs.workspace_checkout` and logged command execution (including argv-mode
`exec.run_logged`), rather than engine-specific Python.

## Launch profile

The definition's `runtime_profiles.default` compiles:

```text
<install_dir>/<archive-root>/bin/onecat serve \
  --model <model local_path> --port <Studio port> --served-name <stable proxy id> \
  --host 127.0.0.1 [--devices 0,1,...]
```

- `--model` resolves the model record's explicit `local_path`, or — for a
  normal Studio Hugging Face download — the cached local artifact behind its
  file ledger: the snapshot directory for Safetensors and the cached file for a
  single GGUF. The binding source is `hf_local_path`. Upstream also accepts a
  pre-packed `.1cw` directory; `.1cw` is onecat's generated pack cache rather
  than a Studio model library format, so Studio resolves it only through an
  explicit local path. 1CatRT is declared compatible with both Safetensors
  snapshots and GGUF in model search and model configuration.
- `--served-name` is Studio's stable proxy model id, because the binding uses
  `local_path` and the proxy rewrites request `model` fields to that id.
  `/v1/models` and response `model` fields announce the same name.
- `--host 127.0.0.1` is a Studio-managed argument. The CLI's own default is
  `0.0.0.0`; Studio's proxy always dials loopback.
- With `gpu_mode: selected`, Studio narrows `CUDA_VISIBLE_DEVICES` to the
  selected GPUs and emits their in-process indices via `--devices`. A saved
  `devices` setting is dropped while the selection is active; with inherited
  visibility the saved value remains editable.
- `--api-key` is reserved: Studio's proxy does not send engine credentials, so
  enabling one would make every proxied request fail. Configure inference
  authorization in Studio's proxy instead.
- `--model`, `--served-name`, `--host`, `--port` and `--api-key` are reserved in
  the parameter catalog and rejected from custom arguments.

The engine exposes OpenAI Chat Completions, Completions, Embeddings, Responses,
Anthropic Messages, `/tokenize`, `/v1/models`, `/health`, `/ready` and
`/metrics`. `/health` returns success only once the model is loaded, matching
Studio's readiness probe. Streaming usage is requested with
`stream_options.include_usage`; the gateway returns `prompt_tokens`,
`completion_tokens`, `total_tokens` and `prompt_tokens_details.cached_tokens`.
Studio declares the vLLM-compatible token-count adapter, which matches the
gateway's `/tokenize` request/response (it returns `count`).

## Parameter discovery

`discovery.parser: onecat_help` is a parse-only clap-help adapter. It reads the
flat `Options:` list printed by `onecat serve --help`:

- option rows are `--flag <METAVAR>` lines; following indented text is their
  description;
- literal defaults come only from clap's `[default: ...]` suffix — prose such
  as `(default: auto-detected …)` or `(default: 7 with DFlash2, 4 otherwise)`
  is not turned into a fixed control value;
- known numeric metavars (`TP`, `MAX_CONCURRENCY`, `GPU_MEMORY_UTIL`, …) get
  numeric types; `--lora` is a repeatable list;
- `--model`, `--served-name`, `--host`, `--port`, `--api-key` and `--help` are
  marked reserved.

The probe is declared in YAML (`serve --help`), and discovery reuses the same
`server_binary_path` resolver as launch. The parser fixture is a captured
v2.0.0 `onecat serve --help` output.

## One-shot media jobs

The definition declares generic `one_shot_jobs` runner mechanics (binary, readiness probes,
V100 GPU profiles), while data-only media model catalog profiles define the MiniMax H3 tasks:
`onecat video` (Ref2VA, 3–15 s, 24 fps MP4 with 32 kHz stereo audio) and `onecat image`
(PNG). They run
through the **Media → Generate** tab and `/api/media/*` job runner, or can be selected as a
model's `media_task_handler` so `POST /v1/images/generations` and
`POST /v1/videos/generations` enqueue the matching preset (`minimax_h3_image`,
`minimax_h3_ref2va_turbo8`). The serving `onecat serve` process is not used for these jobs;
with no handler selected those endpoints plain-forward to the model's serving engine.
These 1CatRT values are catalog/manifest data; the generic Media runner, OpenAI task path,
gallery and workspace code contain no 1CatRT-specific branch, preset or flag.

The manifest requires 1CatRT 2.1.0 (`onecat --version` matches `2.1.x`) and
`onecat doctor --json` reporting C ABI `20400` (official `v2.1.0` release) or
`20401` (post-release `main` source builds) and `healthy: true`. The readiness probe accepts
both ABIs; a nonmatching ABI still fails closed. Probes run with
`CUDA_VISIBLE_DEVICES` set to the union of the declared GPU-profile devices (0–3), then scan
`video --help` and `image --help` for every bound flag. GPU profiles are `4× V100 TP4`
(devices 0–3) and `2× V100 TP2` with `--compact` (devices 0–1); both use a 1024 MiB
free-VRAM floor. The video preset (`minimax_h3_ref2va_turbo8`) reads
`{data_dir}/models/MiniMax-H3-Ref2VA`; its Turbo 8-step LoRA auto-loads from the model
directory's `loras/` (no `--lora` is passed). The image presets read
`{data_dir}/models/MiniMax-H3-Image` (INT8, `minimax_h3_image`) and
`{data_dir}/models/MiniMax-H3-Image-NVFP4` (NVFP4, `minimax_h3_image_nvfp4`; the preset
defaults `nvfp4_dit` and `nvfp4_text` to true, emitting `--nvfp4-dit --nvfp4-text`).
`{data_dir}` is resolved at runtime to Studio's
writable data root (`/app/data` in the container); the manifest keeps the token, and an
explicit absolute path such as `/models/...` remains valid. These defaults are editable in
the catalog `preset_profile`. The manifest exposes all seven upstream video
aspect ratios (`21:9`, `16:9`, `4:3`, `1:1`, `3:4`, `9:16`, `9:21`), reference images only and
one prompt per job. See
[Generic one-shot media job runner](media-job-runner.md) and its
[validation boundary](media-job-runner-validation.md).

**Reproduction pin.** The original hardware validation used a source build of upstream
`main` at `f026ae75` (`onecat 2.1.0`, ABI `20401`). The official `v2.1.0` release tag points
at a different tree and reports ABI `20400`; it includes the H3 image/Ref2VA features. The
readiness probe now accepts **either** official `v2.1.0` (`20400`) or post-release `main`
source builds (`20401`). Keep `onecat` and `lib1cat_sm70.so` from the same package/revision;
if `doctor` reports an ABI outside that set, fix the installed engine pin before using Media.

**Weights and task models.** Do not hand-stage H3 files. In Model Search, the `Media weights`
provider lists all curated recipes supported by our 1CatRT one-shot adapter:
**MiniMax H3 Ref2VA · Turbo 8** (video), **MiniMax H3 Image** (INT8) and **MiniMax H3
Image · NVFP4**. Download fetches only the pinned components for the recipe (sharing the
tokenizer, Qwen3-VL text encoder and image VAE where applicable), verifies SHA-256 and
installs them into the preset `model_path` directories above (by default
`/app/data/models/MiniMax-H3-*` in the container). The completion registers one
task-generation model per recipe in the Model Library. Configure
opens the normal Model Config page, where the Task generation section edits task kind/preset,
GPU profile, reference limit, OpenAI endpoint routing and default generation parameters; the
OpenAI image/video endpoints and **Open in Media** use those saved defaults.

Task profiles and recipes are data in the curated media model catalog, not entries in
`1catrt.yaml`: the definition only declares generic runner mechanics and that the engine
supports the `media_weights` catalog provider. Task kinds, CLI bindings, parameters,
stage/progress grammar, presets and weights are catalog data; engine install/scan reloads
the manifest registry and discovers engine-provided `media-models.json` manifests. Upstream
stores creative recipes in 1Cat Studio Python modules, so Studio's catalog is a reviewed,
pinned compatibility layer: the [catalog sync runbook](1cat-media-catalog-sync.md) records
provenance, the supported model matrix, excluded upstream variants (FL2VA/keyframes,
FastH3, Z-Image) and the exact steps to add a newly supported 1CatRT model. NVFP4 image was
added after the recorded hardware run and is software/recipe verified only.
See [Media model catalog and task-generation models](media-job-runner.md#media-model-catalog-and-task-generation-models).

**Real-hardware check (2026-12-28).** On an isolated Unraid dev container with a 1CatRT 2.1.0
source build, 4× V100-SXM2-32GB and an additional SM86 RTX 3090 Ti: `onecat --version` was
`onecat 2.1.0`, and doctor reported ABI 20401 with an sm70 backend. All five GPUs visible
made doctor unhealthy; `CUDA_VISIBLE_DEVICES=0,1,2,3` reported `healthy: true`, matching the
manifest probe's device union. Real jobs completed: image 1024×1024 through the Media UI
(34.156 s; a later run took 32.436 s) and management-origin OpenAI `url` (34.75 s), with native-origin image `url` in
33.79 s; video through the Media UI (67.974 s) and management-origin OpenAI `b64_json`
(67.66 s; 864×480, 3.042 s, 24 fps, H.264 + AAC 32 kHz stereo). The final unified Gallery
held 8 completed outputs (1 audio + 7 visual). The real video CLI emitted
only `load` and final JSON, so UI progress went loading → muxing → completed; do not claim
real per-step video progress. TP2 and an exhaustive parameter matrix were not run; see the
[validation record](media-job-runner-validation.md#real-hardware-validation-2026-12-28).

**Production release check (2026-12-28).** The official `v2.1.0` prebuilt reports ABI `20400`;
readiness now accepts `[20400, 20401]`. After forcing a capability refresh, a production
TP4 video job on that official release completed in 74.015 s (960×544, 3.042 s, 24 fps,
H.264 + AAC 32 kHz); see the [production smoke record](media-job-runner-validation.md#production-official-release-smoke-2026-12-28-after-abi-acceptance).

Running a media job evicts overlapping resident models and waits for VRAM to drain; while its
lease is held, a resident `onecat` server start on overlapping GPUs is refused with HTTP 503
and lease-aware `Retry-After`. Earlier 1CatRT installs (for example 2.0.x with ABI 20302) remain
usable for `serve` but fail the media readiness checks.

## Managed caches

The profile declares `XDG_CACHE_HOME`, `CUDA_CACHE_PATH` and
`ONECAT_CACHE_DIR`; Studio resolves them under
`<install_dir>/caches/<var-slug>` and creates the directories. 1CatRT reads
`ONECAT_CACHE_DIR` for its transparent `.1cw` pack cache (its fallback is
`$HOME/.cache/1cat/packs`). Allow disk space for the packed weights: upstream
advises the source weight size plus about 2 GiB during the first pack. A new
version starts with an empty cache; removing the version removes it.

## Legacy `1cat_vllm` compatibility

The legacy definition now points at the renamed repository but stays on the
Python line:

- source default: `https://github.com/1CatAI/1CatRT.git`, branch
  `release/v1.6`;
- release tag lookups filter to the `v1.` prefix, both for "latest" release
  installs and for `check-updates`, so the v2 Rust release is never offered to
  the Python installer;
- last Python wheel release: `v1.6.1`.

Existing `1cat_vllm` installs, version rows, and model configs are untouched.
To move a model to the Rust engine, install and activate `1catrt`, then select
it for that model; Studio does not silently rewrite persisted engine ids.
Saved build settings are also left untouched: if a legacy source install
previously persisted `source_branch: main` (or the old repository URL), update
the build settings to branch `release/v1.6` and
`https://github.com/1CatAI/1CatRT.git` before running a source sync/build.
Release installs and update checks do not depend on those saved values for the
tag filter.

## Validation boundary

Automated coverage (`backend/tests/test_onecatrt_integration.py`) pins the
definition, release archive selection (bundle not thin), checksum verification,
the end-to-end release recipe publishing the located `onecat` binary, the
source recipe's CMake/Cargo/build-env command sequence and published source row,
the launch argv/env/alias/host profile, GPU selection device handling, reserved
flags, the clap help parser, cached Hugging Face Safetensors/GGUF path
resolution and model-search/config compatibility for both formats, plus the
legacy `v1.` tag filter. Full captured-help scan regressions cover legacy
1Cat-vLLM (331 flags), ReVolta (356), NInfer-All (237) and 1CatRT (46): every
advertised flag is parsed, with no missing or extra catalog entries.

Hardware verification (2026-12-20): a fresh isolated dev container was built
from this branch with one Tesla V100-SXM2-32GB exposed.
`POST /api/engines/1catrt/install-source` for
upstream `v2.0.0` completed in ~5m51s (CMake SM70 build ~2m18s, Cargo built with
the checkout-pinned Rust 1.95.0), publishing `source-v2.0.0` at commit
`6a24bfa209991cf13807c97a7f7bb8a9a96c4158`. The resulting `onecat 2.0.0`
reported its SM70 library via `$ORIGIN` beside the binary; `onecat doctor`
returned healthy with ABI 20302 and 31.4 GiB free on the V100; the explicit
parameter scan returned all 46 parameters with no scan error. A
`Qwen2.5-1.5B-Instruct-GGUF` Q4_K_M record showed `1catrt` in its compatible
engines and launched through Studio's proxy in ~20s using the resolved HF-cache
GGUF path, the stable `--served-name`, and Studio-owned loopback host.
Studio's connect-test returned `Pong.` with usage including
`prompt_tokens_details.cached_tokens`, and a streaming
`/v1/chat/completions` request produced SSE chunks through the proxy.

Not covered by that hardware run: the release-archive install path (covered by
the mocked recipe test plus a live release metadata/checksum selection check),
GPU throughput/benchmark numbers, an explicit `.1cw` input directory, and the
legacy Python `1cat_vllm` engine (covered by its existing fixture/mock suites).
