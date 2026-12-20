# Project Maya engine

Project Maya (`maya`) is a multi-model native inference suite with its own
Python HTTP and OpenAI/Anthropic-compatible API layer. Unlike llama.cpp, its
native engines, model packs, tokenizer files and launch arguments are described
by a generated JSON config. Studio therefore installs Maya's own source setup
and launches the upstream HTTP server directly; it does not pretend a Maya
native engine is a `llama-server`.

The integration targets the source and CLI contract inspected at Project Maya
`v1.2.33` (<https://github.com/mw00/project-maya>). Studio installs from the
selected upstream branch rather than bundling upstream code or model weights.
See [Maya's licence files](https://github.com/mw00/project-maya/blob/main/LICENSES.md):
the root project is MIT, while some model paths and weights have additional
attribution or separate licences.

## Prerequisites

Maya's setup owns its prerequisite checks and reports exactly what its selected
backend needs. In general these are Python 3.10+, a C++20-capable compiler,
CMake, the platform SDK/toolchain, and a suitable NVIDIA CUDA, AMD HIP/ROCm,
Intel oneAPI SYCL or experimental Apple Metal backend. Maya checks the GPU,
toolkit and model fit before building. The upstream software supports Windows
and macOS in its own launcher; this Studio integration has only been exercised
through Linux-style fake-process/config fixtures.

The host/container must have enough disk for both the native build and model
files. A model's weights and required companions are not installable from a
single path: choose the family's setup flags described by `maya.py --help`.
For example:

- GLM GGUF inputs use `--gguf-dir`.
- DeepSeek, MiniMax, Hy4 and Qwen local inputs use `--model-dir`.
- `--model` selects Maya's setup/model family identifier; use the upstream
  `--model-dir` or `--gguf-dir` form for existing files.
- `--download-model` opts into upstream's model download. Do not add it unless
  the large download is intended.

## Install and configure

The definition is
[`backend/engines/definitions/maya.yaml`](../backend/engines/definitions/maya.yaml).
It uses the shared `python_venv` installer:

1. check out the selected Project Maya source branch;
2. seal that checkout into the version's `source/` directory;
3. create Studio's managed venv;
4. run the sealed checkout's `maya.py` with its own Python and
   `--setup --yes --plain --no-start`, followed by `maya_setup_args`;
5. require a generated `maya-*.json` config; and
6. publish and activate the version, recording the config path.

Set Maya's required noninteractive setup arguments in the engine build
settings before installing. The `maya_setup_args` field is passed to
`maya.py` after the four fixed flags above. For example:

```json
{
  "maya_setup_args": "--backend cuda --model deepseek-maya-xs --download-model"
}
```

The definition declares Studio's shared CUDA build environment
(`lifecycle.build_env: cuda`) and pins `g++-12` plus the CUDA 12 glibc C23
math shim for `nvcc`: on Ubuntu 26.04 the default g++-15 math headers otherwise
fail the CUDA compiler check. Upstream's own `--nvcc`, `--host-compiler` and
`--gpu` setup arguments remain available for a different toolkit or device;
for example, add `--nvcc <cuda-toolkit>/bin/nvcc --host-compiler g++-12` when
the container's toolkit is outside the default search path.

Use **Engines → Project Maya → build settings**, or
`PUT /api/engines/maya/build-settings`. An empty `maya_setup_args` makes the
install fail with an actionable error before Maya's setup subprocess is
spawned. Passing `--download-model` may download hundreds of gigabytes;
supplying existing model files avoids that download. Setup args may also write
Maya configuration into its checkout, build native engines and compile vision
components. The setup log is streamed into the normal engine install task.

Do not pass Maya's `--api-key` in `maya_setup_args`: Studio's proxy owns client
access authorization and does not add an upstream API key. A generated config
with a non-empty `api_key` is rejected at import.

Maya's default models folder is beside its checkout, inside the Studio version
directory. Pass Maya's `--models-dir /stable/path` setup option when the model
files should outlive an engine-version removal or sync.

The active version's install row records `config_path`. It normally points at
`<STUDIO_DATA_DIR>/project-maya/<version>/source/maya-*.json` (or the configured
Studio data root). Maya's standard `--config` is authoritative for model files,
tokenizer, companions, `exe`, `args`, backend, sampling and environment. Studio
does not rewrite that JSON.

An install may fail after the native build if Maya returns successfully without
producing a config (for example, the chosen model file was not available).
Studio detects the missing `maya-*.json` and keeps the version failed instead
of advertising an unusable launch.

## Import the generated model config

Studio uses the config file itself as the prepared model's local artifact. It
does not copy or rewrite it. After a successful setup, import it through the
shared catalog route:

```http
POST /api/model-catalog/import
Content-Type: application/json

{"engine_id": "maya", "source_path": "/absolute/path/to/maya-model.json"}
```

An optional `display_name` overrides the JSON `model_name` (otherwise the file
stem is used). The route is declared by the definition's `model_import` block,
not by an engine-ID branch. It records:

- format `maya` and `artifact.package_kind: prepared_bundle`;
- `local_path` and `artifact.path` pointing at the existing config;
- `compatible_engines: ["maya"]`; and
- engine `maya` in the model configuration.

The existing Model Search import dialog is for audio.cpp packages; Maya config
import uses the generic HTTP route above.

Importing the same path and engine again returns the existing record. A config
inside an engine version becomes unavailable if that version is removed; keep
the config (and files it references) somewhere stable or re-import a generated
config after reinstalling.

## Launch and parameter discovery

The default profile runs:

```text
<active-version>/venv/bin/python -u
  <active-version>/source/serve/server.py
  --engine maya --host 127.0.0.1 --config <imported-json> --port <Studio-port>
```

The profile binds the active installation and model config to the `venv_python`
executable. Studio owns the host, port and config flags; custom arguments
cannot repeat them. The config file's identity participates in the launch
revision, so replacing it at the same path invalidates a cached launch plan.
The process ownership remains Studio's proxy: it spawns the Python HTTP server
and stops that process group. Studio does not use `maya.py`'s
`--parent-pipe` launcher for serving.

Parameter scanning runs the same `serve/server.py --help` discovery through
the definition's `maya_help` adapter. It reads the argparse output with the
shared Python-help parser and applies Maya's contract details that the help
text does not print: `--idle-unload` is a float, `--script` is repeatable,
`--port` defaults to 8095 and `--engine` defaults to `mock`. The complete
v1.2.33 help capture (14 flags) is pinned with a catalog snapshot and asserts
zero missing, reserved-missing or extra flags. `--engine`, `--config`, `--host`,
`--port`, `--api-key`, `--open`, `--parent-pipe`, `--script`, `--tokenizer` and
`--help` are reserved because Studio composes those arguments, the JSON config
owns them, or they do not apply to the managed launch. The remaining server
flags (`--gpu`, `--idle-unload`, `--fit-max-tokens`, `--mcp-config`) are
model-process tuning overrides, not Maya's model-native argument surface.
Configure model, tokenizer, companions, native arguments and sampling in Maya's
JSON config rather than expecting Studio's generic parameter form to rewrite
it. Image support depends on the selected Maya model/config; the imported
record declares text input by default.

The lifecycle uses the shared source install, sync, removal and status verbs.
Sync fetches the selected branch, keeps the managed venv and re-runs Maya setup
with the current `maya_setup_args`; inspect the upstream setup log when it
changes the selected model or backend. `release` routes to the same source
flow because Maya publishes no Studio-compatible release wheel.

## Validation scope

The repository tests exercise the definition, plan materialization, generated
config lookup, dynamic setup argv, JSON config import, profile compilation and
the full real-help parameter scan with fake processes and temporary files. The
full backend suite passed with 3026 tests and 24 skips; one persistence timing
test flaked under the WSL-native run and passed in isolation.

Hardware validation (2026-12-20): a fresh isolated GPU dev container with a
Tesla V100-SXM2-32GB, CUDA 12.8 and g++-12 ran the real source install through
`POST /api/engines/maya/install-source` at v1.2.33 (commit
`dce6cdc8f0edbfd2caaf15b43bb9ac2ab5343f40`). With setup args
`--backend cuda --model qwen4-ud-iq1_s --no-vision --download-model` (plus
that container's `--nvcc`, `--host-compiler` and `--models-dir` values):
upstream compiled `maya-qwen4moe` for sm_70 (68 files, 4m26s), downloaded
Qwen4-35B-A3B UD-IQ1_S with its engram table and MTP companion (3 files,
23.3 GB), wrote the tokenizer and generated config. The first run took ~16m
including downloads and exposed two integration bugs that the fake-process
tests did not:

- without `lifecycle.build_env: cuda` plus the g++-12 / glibc C23 math shim
  build environment, CMake's CUDA compiler check failed on the Ubuntu 26.04
  headers even though upstream's own `--check` passed; and
- `install_dir` cannot be an `active_path_fields` entry: activation requires
  runtime **files**, so publishing failed `400 ... missing: install_dir` until
  the field list was reduced to `venv_path`.

After those fixes, a second full install-source run (model files cached,
engine rebuilt in 4m26s, ~5m20s total) completed automatically: status showed
`installed: true`, `operation: null`, `last_error: null`, the new source row
active with `config_path` and the upstream commit. A live
`POST /api/engines/maya/scan-params` returned `ok: true`, `param_count: 14`,
`scan_error: null`; importing the generated config through
`POST /api/model-catalog/import` returned the `maya` prepared-bundle model
`maya--qwen4-35b-a3b--851c2b033d`. Model start, load and inference on Maya
remain unverified; the install and config-import paths above are the hardware
evidence.
