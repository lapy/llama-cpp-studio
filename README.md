# Studio

**A local inference workspace for GGUF and safetensors models.**

[![CI](https://github.com/lapy/llama-cpp-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/lapy/llama-cpp-studio/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB)
![Node](https://img.shields.io/badge/node-24-339933)
![License](https://img.shields.io/badge/license-MIT-blue)

Studio brings model discovery, engine installation, per-model configuration, process
supervision, and an OpenAI-compatible inference proxy into one browser workspace. It is
self-hosted by design: configuration, model files, launch artifacts, logs, and request
accounting stay on your machine.

![Studio model library](docs/screenshots/models.png)

> Screenshots use fixture data to illustrate the current interface.

## Why Studio

- **One control plane for heterogeneous engines.** Manage llama.cpp-family builds, vLLM,
  SGLang, LMDeploy, and audio.cpp without learning a different workflow for each runtime.
- **Configuration you can review.** Edit discovered engine parameters, preview the exact
  command, review every value before saving, and publish immutable launch revisions.
- **A real inference gateway.** Serve models through the native proxy with routing aliases,
  request presets, streaming, cancellation, access keys, budgets, and usage accounting.
- **Operational visibility.** Inspect engine logs, request traces, runtime state, hardware
  readings, configuration history, and backups from the same UI.
- **Audio as a first-class workload.** Discover audio packages and run speech,
  transcription, and generic audio tasks with typed request contracts and voice presets.
- **One-shot media generation.** Run MiniMax H3 video (with 32 kHz stereo audio) and image
  jobs on V100 GPUs through manifest-defined presets, exclusive GPU leases, live progress,
  and a gallery.

## Screenshots

| Review before saving                                                          | Reuse configuration                                                    |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| ![Review model changes](docs/screenshots/config-change-review.png)            | ![Configuration templates](docs/screenshots/config-templates.png)      |
| **Structured request aliases**                                                | **Gateway operations**                                                 |
| ![Structured request parameter aliases](docs/screenshots/request-aliases.png) | ![Proxy gateway overview and engine fleet](docs/screenshots/proxy.png) |

## Quick start

### Docker (CPU)

```bash
docker compose -f docker-compose.cpu.yml up --build
```

### Docker (NVIDIA)

The host needs a suitable NVIDIA driver and NVIDIA Container Toolkit.

```bash
docker compose -f docker-compose.cuda.yml up --build -d
```

Both Compose files persist `./data`, publish the UI/API and inference ports on host
loopback, and serve the built frontend at <http://localhost:8080>. See
[setup](#setup) for manual builds, local development, and the Linux dev container.

### Local development

Requirements are Node.js 24+, Python 3.12, and the native build dependencies for the
engines you intend to use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.lock
npm run check:runtime
npm ci
npm run dev:all
```

The npm backend scripts invoke `python`, so activate the environment first. Use
`npm run dev:frontend` and `npm run dev:backend` to run the two processes separately.

## Workspaces

| Workspace   | What it owns                                                                                                                |
| ----------- | --------------------------------------------------------------------------------------------------------------------------- |
| **Models**  | Model library, cards/table views, runtime actions, Connect, warm-up, file inspection, configuration, and deletion.          |
| **Search**  | Hugging Face discovery, artifact/quantization selection, companion files, downloads, and audio package installation.        |
| **Audio**   | Speech, transcription, and discovered generic audio tasks with typed options, voices, reference audio, and outputs.         |
| **Media**   | One-shot `onecat video` / `onecat image` jobs: presets, reference images, live progress, and an output gallery.            |
| **Engines** | Runtime installs, source builds, versions, activation, build settings, updates, and CLI parameter scans.                    |
| **Proxy**   | Traffic, engine health, GPU admission, logs, request traces, access keys, budgets, routing aliases, serving limits, and gateway lifecycle. |
| **System**  | Hardware readings, storage cleanup, CUDA/toolkit controls, diagnostics, backup and restore, and configuration change history.                |

## Supported engines

| Engine            | ID              | Artifacts                                                | Installation                                             |
| ----------------- | --------------- | -------------------------------------------------------- | -------------------------------------------------------- |
| llama.cpp         | `llama_cpp`     | GGUF                                                     | Source/CMake build.                                      |
| ik_llama.cpp      | `ik_llama`      | GGUF                                                     | Source/CMake build.                                      |
| Unsloth llama.cpp | `unsloth_llama` | GGUF                                                     | Published prebuilt distribution.                         |
| LMDeploy          | `lmdeploy`      | safetensors snapshots                                    | Managed Python environment.                              |
| 1Cat-vLLM (legacy)| `1cat_vllm`     | safetensors snapshots                                    | Managed Python environment on upstream `release/v1.6`.   |
| 1CatRT            | `1catrt`        | safetensors snapshots and GGUF                           | Published Linux x86_64 SM70 archive or CMake+Cargo source build; Rust server. |
| vLLM              | `vllm`          | safetensors snapshots                                    | Managed Python environment.                              |
| SGLang            | `sglang`        | safetensors snapshots                                    | Managed Python environment.                              |
| SGLang V100       | `sglang_v100`   | safetensors snapshots                                    | Dedicated source/build workflow and managed Python/CUDA. |
| SGLang SXM2       | `sglang_sxm2`   | safetensors snapshots                                    | Dedicated source/build workflow and managed Python/CUDA. |
| ReVolta           | `revolta`       | safetensors snapshots                                    | Managed Python environment; V100/SM70 release wheel.     |
| audio.cpp         | `audio_cpp`     | Prepared audio packages and discovered audio GGUF models | Source/CMake build; validated through 0.9.8.             |
| NInfer-All        | `ninfer_all`    | `.ninfer` files and the pinned NInfer-All model catalog  | Published Linux prebuilt release archive.                |
| Project Maya      | `maya`          | Maya setup-generated JSON config (`maya`)                | Managed Python source setup and native build via Maya.   |

Available tasks and hardware support depend on the installed engine and selected model.
Studio derives controls from the engine registry, scanned executable help, and structured
model metadata rather than assuming one runtime's options apply to another.

Python engines launched against an active Studio-managed CUDA 12 toolkit pin their runtime
JIT host compiler to an installed GCC version that nvcc supports (for example `g++-14`
for CUDA 12.8/12.9). CUDA 13 keeps the distro compiler, and explicit engine profile pins
still take precedence.

audio.cpp is validated through `0.9.8`, the first OpenAPI-capable release. Newer
releases remain installable and run unblocked, but Studio reports them as
unsupported and does not claim their loader/inspect surface works; their Linux
prebuilts may require a newer glibc than the host provides. See
[audio.cpp engine compatibility](docs/audio-cpp-compatibility.md) for the matrix
and the source-build path.

## Media generation

The **Media** workspace (`/media`) runs one-shot MiniMax H3 generation through `onecat` on
V100 GPUs. Jobs share the engine definition, GPU coordinator, and data directory with
resident models, but they are not served over an OpenAI-style endpoint: each request is a
durable job that acquires exclusive GPU leases, runs one CLI subcommand to completion,
verifies its artifact, and releases the GPUs.

| Preset | Kind | CLI | Output |
| --- | --- | --- | --- |
| MiniMax H3 Ref2VA · Turbo 8 | Video | `onecat video` | MP4 at 24 fps with 32 kHz stereo audio (plus the engine's WAV sidecar); 3–15 s; up to 9 reference images |
| MiniMax H3 Image | Image | `onecat image` | PNG promoted from the engine's numbered output directory |

Requirements:

- An active **1CatRT 2.1.0** install whose `onecat --version` matches 2.1.x and whose
  `onecat doctor --json` reports C ABI **20400**. Media stays disabled with the failed checks
  for older installs or an ABI mismatch.
- Linux x86_64 with a CUDA 12-compatible NVIDIA driver and **V100 (SM70) GPUs**: `4× V100 TP4`
  (devices 0–3) or `2× V100 TP2` with `--compact` (devices 0–1). V100 32 GB cards are the
  upstream-tested configuration.
- Model weights at the server-side preset paths (`/models/MiniMax-H3-Ref2VA`,
  `/models/Minimax-h3-Turbo`, `/models/MiniMax-H3-Image`) and `ffmpeg`/`ffprobe` for video
  muxing and output verification. The container image includes ffmpeg; Media does not
  download weights.
- Studio's manifest exposes four video aspect ratios (`16:9`, `9:16`, `1:1`, `21:9`) and
  reference images only. Other upstream ratios and `--ref-video`/`--ref-audio` need a
  manifest change, not code.

Jobs are serialized: one runs at a time and later submissions wait as `queued`. Before a
run, Studio evicts resident models on the target GPUs and waits for VRAM to drain. While the
job holds its lease, an inference request that would start an overlapping resident model
returns **HTTP 503** with **`Retry-After: 30`** instead of launching a competing process. The
lease is released after the process group ends (success, failure, timeout, cancellation, or
shutdown). Startup fails interrupted jobs and reaps their recorded process group; queued
jobs resume.

Jobs, logs, artifacts, and uploaded reference images live under `<STUDIO_DATA_DIR>/media/`
(`/app/data/media` in the container) and are not part of portable configuration export. The
workspace offers preset/GPU-profile selection with eviction badges, prompt and advanced
parameters, reference images inserted as `<Picture N>`, live stage/step/log via SSE, cancel,
and a gallery with download, delete, and Reuse Params. See the
[Media job runner](docs/media-job-runner.md) for the `one_shot_jobs` manifest, lease, state,
and API contracts, and its [validation boundary](docs/media-job-runner-validation.md) for
what remains hardware-only.

## Configuration and serving model

Studio keeps three states distinct:

| State                     | Meaning                                                             |
| ------------------------- | ------------------------------------------------------------------- |
| Desired configuration     | Saved model settings in the configuration store.                    |
| Published launch revision | Immutable launch specification selected for a future process start. |
| Running revision          | Revision verified for the actual running engine generation.         |

**Save changes** persists desired settings. **Review changes** shows a grouped,
before-and-after view of exactly what will be saved. Applying a runtime plan publishes a
launch revision: **Restart this model** restarts that model now, while **Use on next
start** leaves an existing process running. Other models stay loaded.

Model configuration stores a separate section per engine. Forms use discovered flags,
defaults, enums, types, and model-specific metadata. Command import understands scalar,
multi-value, repeated, JSON, and delimited parameters. Command previews include ordered
arguments, environment details, launch revisions, and generated sidecars.

### Templates and aliases

Configuration templates capture engine settings, request presets, and optionally routing
aliases. Apply a template as settings, settings plus save, or **routing only** when only
the API alias, alias swaps, and request aliases should change.

Request aliases expose the same model under an additional `model:preset` name. The
structured editor covers request and chat-template overrides with text, number, on/off,
and JSON value types — for example `chat_template_kwargs.enable_thinking`. Live routing
aliases can target a single model or distribute requests round-robin across an ordered
target list.

Read [model identity and aliases](docs/features.md#model-identity-and-aliases) and
[saving, publishing, and running](docs/features.md#saving-publishing-and-running) for the
exact semantics.

## Architecture

```mermaid
flowchart LR
    Browser[Browser workspace] --> Management[FastAPI management service]
    Management --> Config[Configuration and operation state]
    Management --> Runtime[Native inference proxy]
    Client[Inference client] --> Runtime
    Runtime --> Engine[Supervised engine processes]
    Runtime --> Ledger[Usage and request accounting]
    Engine --> Models[Model files and launch artifacts]
```

The management service owns catalog and configuration APIs, task orchestration, and the
UI. The native proxy owns routing, engine process generations, readiness, streaming,
cancellation, access policy, usage observation, and lifecycle. Models load through an
explicit start/preload or on inference demand.

### Ports

| Interface                 | Container/production default         | Local development default            |
| ------------------------- | ------------------------------------ | ------------------------------------ |
| Browser UI                | `http://localhost:8080`              | `http://localhost:5173`              |
| Management API            | `http://localhost:8080/api`          | `http://localhost:8081/api`          |
| Native inference          | `http://localhost:2000`              | `http://localhost:2000`              |
| Interactive API reference | `http://localhost:8080/docs`         | `http://localhost:8081/docs`         |
| Running OpenAPI schema    | `http://localhost:8080/openapi.json` | `http://localhost:8081/openapi.json` |

Vite forwards `/api` and `/v1` to the management backend. Inference clients normally use
the native inference origin. The management origin also supplies audio and task transport
routes. The public inference URL shown in Connect is a client-facing setting, separate
from listener binding.

## Setup

### Frontend build configuration

The production frontend build requires `VITE_PRIMEUI_LICENSE`. Set it in
`frontend/.env.local`, provide it as a Docker build argument, or put it in the
repository-root `.env` for Compose build-argument interpolation:

```dotenv
VITE_PRIMEUI_LICENSE=YOUR_LICENSE_VALUE
```

### Manual container build

```bash
docker build \
  --build-arg VITE_PRIMEUI_LICENSE="$VITE_PRIMEUI_LICENSE" \
  -t llama-cpp-studio .

docker run -d \
  --name llama-cpp-studio \
  -p 127.0.0.1:8080:8080 \
  -p 127.0.0.1:2000:2000 \
  -v "$(pwd)/data:/app/data" \
  llama-cpp-studio
```

Add `--gpus all` for NVIDIA device access. The persistent data mount needs write
permission for the container's configured user.

### Production-style local run

```bash
source .venv/bin/activate
npm run build
python backend/main.py
```

The FastAPI service serves `frontend/dist`. The default persistent data root is `./data`
on the host and `/app/data` in the container. `STUDIO_DATA_DIR` selects an explicit data
root.

### Linux dev container

Run the repository inside the long-lived dev container built from the runtime stage of
the `Dockerfile`:

```bash
docker compose -f docker-compose.dev.yml up -d --build
docker compose -f docker-compose.dev.yml exec studio-dev bash
```

The repository is mounted at `/app`. Each container start installs
`requirements-dev.lock` into the image venv; `npm ci` runs once into a named volume so a
host `node_modules` is never used inside. Ports `5173`, `8080`, `8081`, and `2000` are
published to host loopback, and `.devcontainer/` attaches VS Code Dev Containers to the
same service.

Two caveats when testing in the dev container: run the backend suite as the image's
unprivileged user (`exec --user appuser studio-dev`), because a root shell bypasses the
permission bits that the rustup-home relocation tests exercise; and build the frontend
once (`npm run build`) before `test_performance_budgets.py`, which inspects the
production bundle.

### Remote development stack

For work against a GPU host without touching the live instance, use the separate
checkout/state/ports stack described in
[Remote development stack for agents](docs/agent-dev-stack.md):

```bash
sudo bash scripts/agent-dev/provision-host.sh --user studioagent --ssh-key-file agent.pub --repo-url <clone-url>
ssh studioagent@dev-host 'agent-dev stack build && agent-dev stack up'
ssh studioagent@dev-host 'agent-dev inspect-instance --json'
```

It mounts a separate checkout into a dev container with Uvicorn reload and Vite HMR,
exposes a JSON CLI and an MCP stdio transport over SSH, and provides guarded patch, test,
log, reload, diagnostics, and rollback operations. It is independent of the local
`docker-compose.dev.yml` container and is not included in production images.

For a host-free option, use the
[self-contained development image](docs/agent-dev-standalone.md): one container, named
volumes, SSH/MCP, and no Docker socket.

## First model workflow

1. Open **Engines**, install/build a runtime suitable for the model, and activate a version.
2. Open **System → Hardware** when toolkit installation or hardware inspection is needed.
3. Configure a Hugging Face token when the selected model requires provider access.
4. Open **Search**, select a model/artifact/package, and acquire it.
5. Open the model's configuration, select its engine, review parameters/assets, and save.
6. Use the runtime plan's **Restart this model** or **Use on next start** action when a launch revision needs publication.
7. Start the model, or let an inference request trigger loading. Wait for readiness.
8. Open **Connect** for the API URL, model ID, access key, request example, and test action.
9. Inspect **Proxy** for client policy, request outcomes, engine logs, and usage.

For audio models, the configuration exposes family/task, assets, request defaults, and
launch controls. **Open Audio** selects the model in the Audio workspace. The model's
contract supplies supported task panels and request options.

For one-shot media, install 1CatRT 2.1.0 and open **Media** (`/media`). The workspace
combines the preset, GPU profile, reference images, and parameters into an exclusive GPU job
and shows the completed video or image in its gallery.

## Inference examples

When no inference keys exist and anonymous inference is enabled:

```bash
curl http://localhost:2000/v1/models

curl http://localhost:2000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_ID_FROM_CATALOG","messages":[{"role":"user","content":"Say hello."}]}'
```

For an authenticated client, add `-H "Authorization: Bearer $STUDIO_INFERENCE_KEY"`.
Inference keys are distinct from the management token.

The management origin exposes supported audio transports:

```bash
curl http://localhost:8080/v1/audio/speech \
  -H "Authorization: Bearer $STUDIO_INFERENCE_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"AUDIO_MODEL_ID","input":"Hello from Studio","voice":"default","response_format":"opus"}' \
  --output speech.opus

curl http://localhost:8080/v1/audio/transcriptions \
  -H "Authorization: Bearer $STUDIO_INFERENCE_KEY" \
  -F model=ASR_MODEL_ID \
  -F file=@sample.ogg
```

Audio transport is engine-agnostic. WAV/PCM pass through an engine that speaks
them; Opus, MP3, AAC, FLAC, WebM, and Vorbis are converted on the fly when the
engine does not declare them, and compressed speech output is streamed as it is
generated. The same response and live-stream policy applies to the native
inference origin (`:2000/v1/audio/...`). See the
[audio codec shim](docs/audio-codec-shim.md),
[audio endpoints](docs/features.md#audio-endpoints), and the
[API reference](docs/api-reference.md).

## Persistent data

| Location under the data root                                                                                | Contents                                                                                    |
| ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `config/models.yaml`                                                                                        | Model catalog, file ledgers, review metadata, and per-engine configuration.                 |
| `config/engines.yaml`                                                                                       | Installed/active engine versions and build/install settings.                                |
| `config/settings.yaml`                                                                                      | Service preferences, provider configuration, and native proxy settings.                     |
| `config/engine_params_catalog.yaml`                                                                         | Discovered engine parameters and profile metadata.                                          |
| `config/model_config_templates.yaml`                                                                        | Reusable configuration templates.                                                           |
| `config/inference_keys.yaml`                                                                                | Inference-key policy and secret digests.                                                    |
| `config/operations.yaml`                                                                                    | Durable operation state.                                                                    |
| `config/config_restore.yaml`                                                                                | Portable-restore journal when a restore is in progress.                                     |
| `config/benchmarks.yaml`                                                                                    | Local model benchmark results.                                                              |
| `config/history/`                                                                                           | Private configuration snapshots.                                                            |
| `config/proxy-accounting.sqlite3` and associated WAL files                                                  | Client usage, reservations, request metadata, and statistics state.                         |
| `runtime/models/`                                                                                           | Immutable launch generations, published pointers, runtime receipts, journals, and sidecars. |
| `models/`, `hf-cache/`                                                                                      | Model artifacts and provider cache.                                                         |
| `llama-cpp/`, `unsloth-llama/`, `ninfer-all/`, `lmdeploy/`, `1cat-vllm/`, `1catrt/`, `vllm/`, `sglang/`, `sglang-v100/`, `audio-cpp/` | Engine sources, builds, environments, distributions, and their per-version `caches/` compile/JIT trees. |
| `model-catalog/`                                                                                            | Content-addressed files installed from definition-declared model catalogs (for example `.ninfer` artifacts). |
| `cuda/`                                                                                                     | Managed CUDA toolkit installations and active path.                                         |
| `media/`                                                                                                    | Media job database, per-job `request.json`/`run.log`/artifacts, and content-addressed reference images. Not in portable configuration export. |
| `logs/`, `temp/`                                                                                            | Background/install logs and temporary work.                                                 |

Portable configuration export contains selected preferences, model settings, and
templates. It does not contain the entire operational data volume. Keep the data
directory private and use an appropriate SQLite backup procedure for a running accounting
ledger. [Backup and history details](docs/features.md#portable-backup-and-restore)
describe exact inclusion, preview, and recovery behavior.

## Environment configuration

| Variable                           | Meaning                                                                                           |
| ---------------------------------- | ------------------------------------------------------------------------------------------------- |
| `STUDIO_DATA_DIR`                  | Explicit persistent data root.                                                                    |
| `HUGGINGFACE_API_KEY`              | Provider credential for authenticated/gated discovery and downloads.                              |
| `HF_HOME`, `HUGGINGFACE_HUB_CACHE` | Hugging Face cache locations.                                                                     |
| `HF_HUB_ENABLE_HF_TRANSFER`        | Transfer acceleration preference when supported by the installed provider stack.                  |
| `CUDA_VISIBLE_DEVICES`             | Process-visible NVIDIA indices/UUIDs in the intended order. Leave unset for inherited visibility. |
| `RELOAD`                           | Backend reload toggle.                                                                            |
| `STUDIO_ACCESS_MODE`               | `local` or `remote` management access mode.                                                       |
| `STUDIO_API_TOKEN`                 | Management bearer/session-login token. Remote mode can also use the private token file.           |
| `STUDIO_BIND_HOST`                 | Management listener address; host default is loopback and container default is all interfaces.    |
| `STUDIO_PROXY_LISTEN`              | Native inference listener address with the same host/container default pattern.                   |
| `BACKEND_CORS_ORIGINS`             | Management CORS origin configuration.                                                             |
| `BACKEND_CORS_ALLOW_CREDENTIALS`   | Management credentialed-CORS toggle.                                                              |
| `VITE_DEV_HOST`                    | Vite development listen address.                                                                  |
| `VITE_PRIMEUI_LICENSE`             | Required production frontend build value.                                                         |
| `CPU_ONLY_MODE`                    | CPU-only hardware-detection intent.                                                               |
| `AUDIO_CPP_ENABLED`                | Audio integration toggle; enabled by default.                                                     |
| `LMDEPLOY_BIN`                     | Optional LMDeploy executable override.                                                            |
| `CMAKE`, `CMAKE_EXECUTABLE`        | Source-build CMake executable selection.                                                          |
| `STUDIO_BUILD_THREADS`             | Override CMake/build parallelism; default is every CPU the process may use.                       |
| `STUDIO_BLOCKING_WORKERS`          | Size the shared pool that runs blocking probes/scans off the API event loop.                      |

`proxy_port` and the client-facing public inference URL are application settings. The port
takes effect at listener restart; the public URL supplies client examples and connection
details. TLS termination belongs at the deployment's reverse proxy.

Studio is a single-operator, single-host deployment. See the
[single-operator deployment guide](docs/single-operator-deployment.md) for the security
boundary, GPU/toolkit practice, storage and backup policy, operating routine and incident
checklist.

## Quality gates

```bash
source .venv/bin/activate
npm run test:frontend
python -m pytest backend/tests -q
npm run lint
npm run typecheck:api
npm run style:check
npm run format:check
npm run openapi:check
npm run build
npm run test:browser
```

The repository contains real CPU fixture tests for native HTTP/SSE transport and process
supervision, plus browser journeys for navigation, layout, accessibility, configuration,
and client workflows. Individual GPU/model combinations require the matching
hardware/runtime and inference checks.

`VERSION` supplies application version metadata. The checked-in OpenAPI schema reflects
the management API. CI runs code/schema/version checks, dependency audits, and
container/image workflows. See the
[engineering reference](docs/current-engineering-status.md) for commands, source
ownership, recovery boundaries, and environment-dependent checks.

## Documentation

| Guide                                                            | Contents                                                                                                         |
| ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| [Feature guide](docs/features.md)                                | Workspaces, acquisition, configuration, templates, aliases, runtime state, audio, proxy, System, and benchmarks. |
| [API reference](docs/api-reference.md)                           | Management endpoints, schemas, inference interfaces, authorization, and error semantics.                         |
| [Proxy operations](docs/proxy-operations.md)                     | Routing, request observation, keys, budgets, queues, timeouts, supervision, and accounting.                      |
| [Engine observability flags](docs/engine-observability-flags.md) | Which logging and metrics flags Studio applies or reserves for each engine, and why.                             |
| [Runtime architecture](docs/launch-manifests-plan.md)            | Desired/published/running revisions, command compilation, batch application, and reconciliation.                 |
| [Runtime behavior cases](docs/launch-manifests-use-cases.md)     | Concrete save/apply, routing, cancellation, and recovery behavior.                                               |
| [Audio contract and discovery](docs/audio-cpp-discovery.md)      | Engine/model metadata, task routing, typed options, voices, and audio transport.                                 |
| [Audio codec shim](docs/audio-codec-shim.md)                     | Engine-agnostic codec negotiation, live Opus/MP3/AAC/FLAC/WebM transcoding, streaming, and limits.               |
| [NInfer-All engine](docs/ninfer-all-engine.md)                   | `.ninfer` installation, pinned model catalog, companion artifacts, launch profile, parameter discovery, limits.  |
| [1CatRT engine](docs/1catrt-engine.md)                           | Rust `onecat` release archive, launch/tokenization contract, clap help scan, managed caches, legacy `1cat_vllm` handling. |
| [Media job runner](docs/media-job-runner.md)                     | Generic one-shot `onecat` video/image jobs: `one_shot_jobs` manifest, CLI probing, GPU leases, state/API, Media workspace, and [validation boundary](docs/media-job-runner-validation.md). |
| [Project Maya engine](docs/project-maya-engine.md)              | Source setup, required model/setup settings, JSON config import, HTTP launch profile, and validation scope.        |
| [Engineering reference](docs/current-engineering-status.md)      | Persistence, authorization boundaries, operations, source modules, and quality checks.                           |
| [Documentation index](docs/README.md)                            | Navigation across all reference documentation.                                                                   |

## Troubleshooting

| Symptom                                              | Checks and actions                                                                                                                                                              |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Engine does not install/build                        | Inspect the task/build log, selected source/ref/package, compiler/dependencies, available storage, and applicable device/toolkit prerequisites.                                 |
| Model cannot start                                   | Check active compatible engine, complete artifacts/companions, reviewed saved configuration, valid runtime plan, and proxy health. Inspect model logs and the operation result. |
| Saved launch settings are not in use                 | Read the model's runtime plan and published/running revisions; invoke the appropriate per-model action.                                                                         |
| Request alias does not change behavior               | Verify the exposed name, preset path, target engine's parameter support, and use of a JSON inference route.                                                                     |
| HTTP 429                                             | Inspect the policy/queue reason, reservations, limits, and Retry-After value in Proxy request details.                                                                          |
| Audio task is unavailable                            | Inspect the selected task/family contract and model profile; rescan the engine/model metadata when required.                                                                    |
| Media preset is unavailable                          | Check the active 1CatRT install is 2.1.0, `onecat --version` matches 2.1.x, `onecat doctor --json` reports ABI `20400`, and the installed CLI advertises the manifest flags; refresh or reinstall. |
| Inference returns 503 with `Retry-After: 30`         | A Media job holds the overlapping GPU lease. Wait for it to finish or cancel it, then retry; a competing resident model is not started while the lease is held.              |
| Media job fails or produces no artifact              | Inspect the job error and `data/media/jobs/<id>/run.log`; check preset model/LoRA paths, GPU memory and lease drain, `ffprobe` availability, and engine output.               |
| Hardware readings are unknown                        | Refresh System → Hardware and inspect diagnostic/probe errors. Missing readings do not measure zero usage.                                                                      |
| Save/restore response is uncertain                   | Retain the draft, refresh/reconcile authoritative state, and follow the returned outcome instead of replaying a mutation automatically.                                         |
| Data directory is not writable                       | Check mount ownership and access for Studio's runtime user.                                                                                                                     |
| Frontend build reports a license configuration error | Supply `VITE_PRIMEUI_LICENSE` to the frontend build environment.                                                                                                                |

## License

MIT. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
