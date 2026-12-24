# Adding an engine: the definition-only path

Status: current, enforced by
`backend/tests/test_engine_onboarding_is_data_only.py` (2026-11-15; updated
2026-12-20 with the 1CatRT onboarding findings — model compatibility,
parameter-scan accuracy and native source builds).

This page describes how a new engine is onboarded as **data**: one validated
YAML definition, no new per-engine Python module, route, installer class, or
frontend entry. It also states precisely where code is still required and which
generated assets must be refreshed.

Related: [engine host and presentation boundaries](engine-host-and-presentation-boundaries.md),
[engine surface contract matrix](engine-surface-contract-matrix.md),
[YAML onboarding campaign record](yaml-engine-onboarding-campaign.md),
[1CatRT engine](1catrt-engine.md) (worked example: source build, model
compatibility and full parameter-scan audit).

## 1. Add the definition

Create `backend/engines/definitions/<engine_id>.yaml`. The filename stem MUST
equal the declared `id`; the loader rejects mismatches and duplicate ids.

Required keys (schema v1, still required with `schema_version: 2`):
`schema_version`, `id`, `label`, `repository_source`, `install_kind`,
`runtime_kind`, `scanner_kind`, `active_path_fields`, `artifact_formats`,
`package_kinds`, `tasks`, `input_modalities`, `output_modalities`.
Optional: `supports_embeddings`, `experimental`, `maturity_surfaces`, `extends`
(named templates from `_templates.yaml`).

With `schema_version: 2`, these sections are also accepted and validated
(strict: unknown fields refuse startup):

| Section | What it drives |
| --- | --- |
| `lifecycle` | Generic lifecycle record: update source, binary/root/log/state names, URL prefix, status shape, install-settings fallbacks, override env, Python range |
| `settings_defaults` | Persisted install/build-settings defaults served by the generic settings verbs |
| `runtime_profiles` | Launch profiles (`executable`, `model_binding`, `port_binding`, `alias_binding`, `managed_args`, `argv_prefix`, `companion_args`, `env`) compiled by the shared launch path |
| `recipes` | Install/source/sync/remove plans over the shared `INSTALL_PRIMITIVES` vocabulary, executed by `GenericVenvInstaller` / native hosts |
| `discovery` | Declared help-probe argv/cwd/env and parser kind for parameter discovery |
| `launch_policy` | CPU support, GPU architectures, GPU-only env invariants, runtime-context key, optional input-modality config flags |
| `build_options` / `build_defaults` | Native build-option catalog and per-engine defaults |
| `protocol`, `extensions`, `request_defaults` | Engine protocol flags, declared extension endpoints, request-default vocabularies |
| `catalog`, `model_compat`, `model_sources` | Model-catalog providers, format defaults, accepted model sources |
| `upstream`, `data_dirs`, `source_build`, `release_assets`, `native_host` | Fork identity, managed data dirs, native build/release policy and host selection |
| `ui_kind` | Frontend presentation family (`audio`, `sglang`, `native`, `venv`, `ninfer`, `rust_native`; empty = generic card) |

A minimal definition (copy the structure of the closest shipped family in
practice):

```yaml
schema_version: 2
id: fixture_echo
label: Fixture Echo
repository_source: Fixture Echo
install_kind: python_venv
runtime_kind: lmdeploy
scanner_kind: lmdeploy_help
active_path_fields: [venv_path]
artifact_formats: [safetensors]
package_kinds: [hf_snapshot]
tasks: [text-generation]
input_modalities: [text]
output_modalities: [text]
ui_kind: venv
lifecycle:
  update_source: {kind: pypi, package: fixture-echo}
  binary_name: fixture-echo
  default_repo_url: https://github.com/example/fixture-echo.git
settings_defaults: {source_repo: https://github.com/example/fixture-echo.git, source_branch: main}
runtime_profiles:
  default:
    default: true
    executable: {kind: venv_console_script, name: fixture-echo}
    argv_prefix: [serve]
    model_binding: {mode: flag, flag: --model, source: huggingface_id}
    port_binding: {flag: --port}
recipes:
  release:
    - {id: venv, uses: venv.create, produces: [venv]}
    - {id: install, uses: pip.install_package, requires: [venv], with: {package: fixture-echo}}
```

## 2. What startup derives (no code)

`backend/main.py` runs two gates on every startup:

1. `verify_engine_definitions()` re-loads and validates every definition,
   refuses drift for engines already in the registry, and registers a **new id**
   as an `authoritative` definition (`register_engine_spec`) into the derived
   `ENGINE_REGISTRY` (backend/engines/registry.py also derives the id-sets,
   capability lookups and descriptor payload from it).
2. `register_definition_lifecycles()` materializes, from the YAML: the generic
   `EngineLifecycle` record (unless a compatibility router already registered a
   definition-derived one) and the persisted install-settings defaults.

The existing generic surfaces then serve the engine with no engine-specific
code:

- `GET /api/engines` — descriptor, with `generic_lifecycle: true` and the
  `generic_verbs` the record actually serves.
- `GET|PUT /api/engines/{engine_id}/build-settings`
- `GET /api/engines/{engine_id}/status`
- `POST /api/engines/{engine_id}/{install,install-source,remove,cancel}`
  (`install-source` only when the definition declares a `source` recipe;
  otherwise 405)
- `GET /api/engines/{engine_id}/check-updates` (when `lifecycle.update_source`
  is declared; otherwise 405)
- `GenericVenvInstaller` executes the declared recipes through shared
  primitives; `compile_profile_argv` / `compile_profile_env` and the launch
  interpreter read `runtime_profiles`; discovery runs the declared probes.
- The frontend needs no local entry: server-backed descriptors feed
  `serverBackedDescriptor` / `presentationForEngine` (label, verbs, generic
  card/dialog) using `generic_lifecycle`, `generic_verbs` and `ui_kind`.

### Native (install-dir) engines

An engine that installs a directory tree instead of a Python virtualenv declares
`native_host` (`cmake_source`, `audio_cpp`, `release_assets` or `release_archive`) and, when
it is
a YAML-only engine, a `lifecycle` block plus its `recipes`. Startup then builds
the same generic `EngineLifecycle` record, but the installer comes from
`get_native_installer(engine_id)` — the host named by the definition, not the
venv installer and never an engine-id branch. The record serves the same verbs
over `/api/engines/{engine_id}` with no legacy `/api/<segment>` prefix:

| Verb | Native plan |
| --- | --- |
| `install` | the declared `release` recipe through the host |
| `status` / `cancel` / `remove` | the host's install-dir lifecycle |
| `build-settings` | the declared `settings_defaults` surface |
| `check-updates` | only when `lifecycle.update_source` is declared |
| `install-source` | only when a `source` recipe is declared; otherwise 405 |

The installer is resolved lazily and cached on the record, so an in-flight
operation and its cancellation task are the same host instance for every
request. A `native_host` that cannot be resolved is a loud error, never a
silent fallback to the venv installer. `docs/strata-engine.md` records the
planned Strata integration as the worked example: it declares no engine today
because its Terminal-owned model preparation has no host yet.

## 3. What still requires code — declared mechanisms, not engine ids

- `install_kind`, `runtime_kind` and `scanner_kind` are **closed vocabularies**
  (backend/engines/definitions/schema.py). A new engine that joins an existing
  mechanism family is data-only. A genuinely new mechanism — a new inference
  protocol, native build host or help parser — needs one shared, kind-keyed
  implementation. Engine-id branches are never the correct extension point; see
  [engine host and presentation boundaries](engine-host-and-presentation-boundaries.md).
  Concretely, a new `native_host` value is one host factory in
  `backend/engines/adapters.py` (`_NATIVE_HOST_FACTORIES`) plus the shared host
  class; definitions then select it by name.
- `release_assets` with `asset_pattern` + `checksum_pattern` + `archive_format`
  selects the shared `release_archive` host (GitHub release archive selection,
  split-part download, checksum verification and zstd extraction). A
  definition can also declare `catalog.manifests` for a bundled pipe-delimited
  model catalog; the shared manifest provider resolves its pinned artifacts
  and companion files without engine-id dispatch. See
  [NInfer-All engine](ninfer-all-engine.md) for the worked example.
- The frontend `ENGINE_DESCRIPTORS` table is static for shipped engines (icons,
  copy, specialty panels) and doubles as the offline fallback. It is not
  required for a new engine; specialty UI for a new presentation family needs a
  `ui_kind`/descriptor, which is presentation work, not onboarding plumbing.
- A YAML-only engine serves only the generic `/api/engines/{id}` routes. Legacy
  `/api/<segment>` compatibility prefixes are mounted by converted engines'
  Python modules by decision; new engines do not get one.

## 4. The enforcing test

```powershell
python -m pytest backend/tests/test_engine_onboarding_is_data_only.py -q -p no:cacheprovider
```

The test copies the structure of the shipped `lmdeploy.yaml` into a temp
directory, renames it to a new id (`fixture_echo`) and proves:

1. `load_engine_definitions(<temp dir>)` validates it (and rejects a mutated
   copy with an unknown field, so the schema gate is live);
2. the real startup gates accept it (`verify_engine_definitions` count =
   shipped + 1, registry entry == validated definition, authoritative tier);
3. TestClient calls to `GET /api/engines`, `GET /api/engines/fixture_echo/status`
   and `.../build-settings` succeed with no process spawn and no new route;
4. `runtime_profiles`, `recipes` and `settings_defaults` resolve from declared
   data (compiled argv/env, materialized release plan, coerced settings);
5. an architecture guard finds the fixture id in **no** backend/frontend source
   file (tests/YAML/docs excluded).

Passing this test is necessary, not sufficient. It proves the definition is
data-only and loadable; it does not prove the engine accepts the model records
Studio creates, that model search/config list it for every compatible format,
or that its real `--help` catalogue has no dropped parameters. The 1CatRT
onboarding exposed all three gaps — complete §6.9 and §6.10 in the same PR.

Loader directory override: the supported hook is the loader's `directory`
argument (`load_engine_definitions`). The startup gates read the process-wide
singleton `load_default_engine_definitions()`, which has no directory override,
so the test patches exactly that one singleton (`loader._default_registry`) with
shipped + fixture definitions. It does not patch module constants, routes or
lifecycle registration. The fixture lives in `tmp_path`, so no shipped
definition, route, inventory or generated asset changes.

Recommendation (non-blocking): if an alternate definitions directory ever
becomes a supported deployment mode, expose it as an explicit setting inside
`load_default_engine_definitions()`; this test would then drop the singleton
patch. Onboarding into the shipped directory does not need it.

## 5. Refresh generated assets when the definition ships

Adding a definition to the shipped directory changes `GET /api/engines`
payloads and the derived registry snapshot. Refresh and commit:

| Artifact | Command | Needed when |
| --- | --- | --- |
| `docs/engine-parity-inventory.{json,md}` | `python scripts/parity-inventory.py` | Any shipped engine added/removed/renamed (it snapshots the registry) |
| `frontend/src/api/openapi.json` | `npm run openapi:export` | Only if routes or typed models changed — a plain definition adds none |
| `frontend/src/engines/build-defaults.generated.json` | `python scripts/export-build-defaults.py` | Only if the llama build-option catalog changed |
| `docs/legacy-route-inventory.md` | `python scripts/legacy-route-inventory.py` | Only if legacy compatibility route modules/prefixes changed |

Checks (also run in `npm run lint`): `python scripts/engine-literals-ratchet.py`,
`python scripts/module-size-ratchet.py`, `npm run engine-parity:check`,
`npm run openapi:check`, `npm run build-defaults:check`,
`npm run legacy-routes:check`.

## 6. Launch-contract checklist — complete this in the onboarding PR

A validating definition is not yet a running engine. The NInfer-All onboarding
needed follow-up PRs for contracts the first PR did not exercise: a recipe
output key, the engine's public model name, Studio-managed logging/request
metadata, and GPU-selection-derived device arguments. Do these in the same PR
that adds the definition, with the guarding tests beside them.

### 6.1 Model identity and the public name

- Choose `model_binding.source` deliberately. With `huggingface_id` the proxy
  rewrites a request's `model` to the repository id (vLLM, SGLang, LMDeploy).
  With `local_path` the proxy rewrites it to the **stable Studio proxy id**, so
  the engine must accept that id as its public model name.
- If the engine validates the request's `model` field (NInfer-All does), declare
  `alias_binding` so the launch passes the stable id (NInfer-All:
  `--model-id`), or use a `launch_family` that emits its own alias (the GGUF
  family's `--alias`). The command line overrides a launch file's own model
  name; NInfer-All's launch file sets `model-id = nemochonk-nano`, which is
  exactly the mismatch that made every request fail with `model_not_found`.
- Engine-native names remain **aliases** in model-level config (`model_alias`,
  `swap_aliases`). Never require clients to send an engine-native name:
  Connect snippets, `POST /api/models/{id}/connect-test` and
  `/v1/models/{stable-id}` all use the stable id.
- Tests: compiled argv contains the alias flag and the stable id;
  `_use_model_name(model, config, stable_id, engine) == stable_id`; schema
  accepts/validates `alias_binding`; a live `POST .../connect-test` returns 200.

### 6.2 Studio-owned launch surface

- Declare the port through `port_binding`; `--port` and `--host` are Studio's.
- Artifact-derived inputs (model path, launch config, n-gram table, adapters)
  belong in `model_binding` / `companion_args`, never in user-editable params.
- Inputs owned by a generated model config are reserved too, even when upstream
  exposes a CLI override for them: Maya's generated JSON owns the tokenizer
  path and server.py overwrites `--tokenizer` from that config, so the flag is
  reserved rather than offered as a misleading editable parameter.
- Every flag Studio composes must be **reserved** in the scanned parameter
  catalog so a saved setting or custom argument cannot collide with it. Shared
  help parsers use `RESERVED_FLAGS`; a dedicated parser (`ninfer_help`) marks
  its Studio-owned keys reserved (see `STUDIO_OWNED_KEYS`). Add a parser test
  that asserts the reserved set, and a compile test that `custom_args`
  repeating an owned flag raises `LaunchCompileError`.
- Saved settings that would repeat a Studio-managed flag are stripped before
  emission (see `strip_managed_config` / the profile's `managed_args` handling),
  so old configurations keep working after Studio takes ownership.

### 6.3 Logging

- The log viewer and diagnostics read the engine's stderr. Keep that stream
  readable: for NInfer-All the profile passes `--log-level info` via
  `managed_args`, and `OWNED_LOG_ARGS["ninfer_all"]` reserves `--log-level`
  so a saved `off` or a custom argument cannot silence the viewer.
- Apply the same rule to any flag that can silence or redirect the log
  (`--log-file`, `--log-disable`, `--log-level`, `--log-requests-target`, …).
  Presentation-only flags (colours, panels, verbosity details) stay user
  settings.
- Verify after start: `GET /api/proxy/models/{stable-id}/logs` shows the
  startup lines and request lifecycle.

### 6.4 Request metadata

- The proxy observer reads the successful response: OpenAI `usage` (including
  `prompt_tokens_details.cached_tokens` and
  `completion_tokens_details.reasoning_tokens`), top-level llama.cpp-compatible
  `timings` (`prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`,
  `predicted_ms`, `predicted_per_second`), native counters or `meta_info`.
  Confirm the engine actually returns that shape and add a test feeding a real
  response through `UsageObserver` that asserts input/output/cached/reasoning
  and `native_timing`. (NInfer-All returns both `usage` and `timings` by
  default.)
- If the engine has a structured request-metadata log, enable it through
  `managed_args`: for NInfer-All, `--request-log-jsonl` at
  `<data>/logs/ninfer_all-requests/<stable-id>.jsonl`, rotated with
  `--request-log-max-mib 64` and `--request-log-keep 2`. The compile step
  creates the directory. The proxy's request history still takes counts and
  rates from the response payload; the JSONL is the engine-side measurement
  log for diagnostics.
- Live: a successful completion's request record shows `usage` and engine
  timing, and the JSONL file exists.

### 6.5 GPU selection and device arguments

- `gpu_mode: selected` narrows `CUDA_VISIBLE_DEVICES` in the compiled launch
  (shared `_compile_env`); the process therefore sees the chosen devices as
  indices `0..N-1`.
- An engine that needs a numeric device list (NInfer-All `--devices`) declares
  it in `managed_args` with `value_from: selected_cuda_devices`. The profile
  then emits `--devices 0,1,...,N-1` for the selected 1–8 GPUs, owns the
  mutually exclusive `--device` spelling as well, and drops a saved
  `device`/`devices` value while the selection is active. With inherited
  visibility (`gpu_mode: inherit`) the saved settings remain the user's.
- Tests: multi-GPU selection emits `0,1,...`; one GPU emits `0`; stale
  `device`/`devices` values disappear under selection; inherit mode keeps
  `devices`; a custom `--device`/`--devices` is rejected while selection
  supplies the list. Live check: the engine log shows every selected GPU in
  use, not just device 0; change the selection and confirm the list follows.

### 6.6 Capability metadata and optional input modalities

The compiled capability block is what proxy discovery exposes:
`/api/proxy` shows it as `catalog[].capabilities`; Ollama-compatible
`/api/show` turns an `image` input into a `vision` capability (and `audio` into
`audio`); LM Studio-compatible `/api/v1/models` maps `image` input to
`type: vlm`. The top-level `tasks`, `input_modalities` and `output_modalities`
on an engine definition describe the engine family. They do not by themselves
mark every loaded model with those modalities: the per-model block is compiled
by `model_capabilities()` in `backend/proxy/commands.py` from the normalized
model record, projectors, the embedding setting, the declared runtime-context
key, and the declarations below.

- If an engine-native model-config flag enables an optional input modality,
  declare it in `launch_policy.input_modality_params` as a
  `modality: config_key` mapping. NInfer-All's `--vision` flag is the reference:

  ```yaml
  launch_policy:
    input_modality_params:
      image: vision
  ```

- Keys must be one of `text`, `image`, `audio` or `video`. The value is the
  model-config **parameter key** from the scanned catalog, not a CLI flag. The
  capability builder reads the effective flat config and uses the shared
  boolean coercion (`true`/`false`, `1`/`0`, `yes`/`no`, `on`/`off`, including
  their string forms). An enabled value adds the modality; absent or false
  leaves the model without it. Capabilities are static metadata from saved
  configuration: they do not start the engine or verify that it loads.
- Keep the declaration in YAML and read it generically from the engine spec.
  Do not add an engine-ID branch or allowlist to the proxy. Engine-level
  `input_modalities` alone is not enough: a flag-gated modality must be declared
  here so it is only advertised for models whose saved configuration enables
  it.
- The stored model record's `tasks` / `input_modalities` remain distinct from
  the compiled capability block. Studio's model configuration header task
  label and the `/api/models` payload come from that record;
  `model_capabilities()` adds declared flag-enabled modalities on top.
- Tests: add a definition round-trip and invalid-mapping test beside the other
  `launch_policy` tests in `backend/tests/test_engine_launch_policy.py`. Add a
  capability test for the shipped flag that asserts the emitted
  `capabilities.in`, Ollama `/api/show` capabilities and LM Studio `type` with
  the flag enabled (boolean and string) and absent/false. Capability metadata is
  not proof of inference: exercise an actual image request in the hardware
  smoke.

### 6.7 Recipes and runtime paths

- Every step's `produces` must be the **exact key the primitive emits**.
  `artifact.locate` emits `{with.label or "binary": path}` — set `label` to the
  declared output name (NInfer-All's missing `label: server` failed the install
  with `step did not produce declared outputs ['server']` after downloading and
  extracting). `backend/tests/test_engine_recipe_wiring.py` guards this class
  statically.
- Run the complete install recipe **end to end** in a test with mocked external
  services (GitHub release payload, checksum manifest, download, fake `zstd`
  over a real tar), an isolated store and patched activation. Assert the
  published row carries the real located binary. Planning/extraction tests
  alone do not catch a wiring mismatch.
- Keep blocking work off the event loop: `asyncio.to_thread` for toolchain
  discovery (`shutil.which`, `os.access`, `makedirs`), venv bootstrap, archive
  hashing/joining/extraction and downloads. Make env-composition helpers async
  when they probe the filesystem.
- A declared plan field must be enforced: `timeout_s` (executor) and
  `accepted_exit_codes` / `check_exit` (primitives) must have behaviour, not
  just schema validation.
- Every HTTP download uses a bounded `httpx.Timeout` (connect/read/write/pool);
  never `timeout=None`. Streaming a multi-GB body stays unbounded between
  chunks.
- Re-run the generated-artifact gates. Editing any file shifts the engine
  literal line numbers: regenerate `docs/engine-parity-inventory.{json,md}`
  (`python scripts/parity-inventory.py`) and run the literal/module-size
  ratchets before opening the PR.

### 6.8 Hardware smoke before merge

Unit tests, mocked toolchains and CI establish software behavior only. On the
target GPU host (otherwise record the exact caveat in the PR and report):

1. install the release through `/api/engines/{engine}/install` and activate it;
   when the definition declares a `source` recipe also run
   `/api/engines/{engine}/install-source` (see §6.12) and confirm its row is
   ready, has the expected `source_commit`, and is activated;
2. select the GPUs and start the model with a real model record (a normal
   Studio download — not a synthetic `local_path`), then inspect the engine
   process argv: it must contain the resolved local artifact path, the stable
   `--served-name`/alias and Studio's loopback host;
3. run `POST /api/engines/{engine}/scan-params` against the installed binary
   and assert `scan_error: null` and the expected `param_count` (also see
   §6.10 for the offline full-help regression);
4. `POST /api/models/{id}/connect-test` returns 200. Its request budget is
   short; cold-start the model through the start endpoint first (the project
   start endpoint has the long cold-start budget);
5. `POST /v1/chat/completions` succeeds with the stable proxy id and with an
   alias, streaming and non-streaming; a streaming response ends with `[DONE]`
   and includes the final usage chunk requested via
   `stream_options.include_usage`;
6. request history shows `usage` and engine timing (or the engine's declared
   equivalent); the structured request-log JSONL exists when declared;
7. the engine log shows the expected model name and all selected devices, with
   no unknown-flag errors;
8. restart after changing the GPU selection and confirm `--devices` follows it.
9. for a vision-capable model, send an image request with the modality flag on
   and confirm the engine accepts it; capability discovery alone is not proof;
10. stop the model afterward so verification does not leave the GPU occupied.

When validating on a remote Docker host, isolate the run in a new dev container
and data root; never point verification at the live Studio data. Connect to the
Docker host directly, not a forwarded container port. Read-only mounts of a
live CUDA toolkit / HF cache are fine for verification; write only inside the
new container's own data volume. Record the GPU model, source commit, timings
and exact commands in the engine document, without internal hostnames/
addresses, container names or local filesystem paths.

### 6.9 Model support: link every documented format in search and config

The first 1CatRT pass declared only the legacy engine's `safetensors` format.
Upstream's own documentation also accepts GGUF — and Studio's model library
already has GGUF records — so 1CatRT was invisible for those models in both
model search and model configuration. Treat upstream's input-format
documentation as the compatibility checklist:

- Read upstream's `--model`/artifact documentation and declare **every** format
  Studio can produce (`artifact_formats`) plus its package kinds
  (`package_kinds: [hf_snapshot, single_file, sharded_bundle]` for Safetensors
  snapshots + GGUF). Do not simply copy the predecessor engine's matrix. An
  engine may legitimately support multiple generic formats.
- `inferred_engines_for_artifact_format()` infers compatibility for engines
  whose `package_kinds` are generic (no `prepared_bundle`/`builtin`). A
  multi-format generic engine must appear for **each** of its formats; a
  historic `artifact_formats == {fmt}` test hid 1CatRT from both. Keep curated
  audio packages excluded with the package-kind rule, not by single-format
  equality.
- Studio's saved model rows carry `compatible_engines`; old rows are healed by
  `compatible_engines_for_record()` when new engines register. Add/extend tests
  asserting the new engine is present for **both** `safetensors` and `gguf`
  records, and that stale rows gain it.
- The Hugging Face search provider filters by engine. Its `_formats()` must
  return every searchable format for an engine in both derived sets
  (`gguf` + `safetensors` for 1CatRT); returning only the first makes the
  engine-filtered search silently miss half the compatible models. Add a test
  for the engine-filtered format list, not only per-format inference.
- Model configuration's engine choices come from `compatible_engines`; verify
  through `GET /api/models` / the config save path that the engine appears for
  both formats.

#### Local path binding: do not rely on a synthetic `local_path`

Standard Studio Hugging Face downloads (`save_safetensors_download`,
`record_gguf_download_post_fetch`) mostly store `huggingface_id` + a `files`
ledger, **not** a top-level `local_path`. `local_path` is set by curated
manifest/catalog installers and a few local installers. An engine whose CLI
needs a local path must use the shared `model_binding.source: hf_local_path`
resolver (in `backend/proxy/profile_launch.py`):

- it prefers an explicit `local_path` / `path` / `artifact.path`;
- otherwise it resolves the cached file through Studio's hub cache from the
  model record's weight/shard file ledger;
- a Safetensors hit resolves to the **snapshot directory** (`dirname` of the
  cached file, so `config.json`, index and all shard links are beside it); a
  GGUF hit resolves to the **file path** itself.

Keep `alias_binding` with this source: `hf_local_path` rewrites the request's
`model` to the stable Studio id, like `local_path` does. Tests must include a
record with only `huggingface_id` + `files` (no `local_path`) for both
Safetensors and GGUF, plus the live `connect-test`. A unit-test model dict with
`local_path` alone hides this whole class of failure (the 1CatRT first pass had
that bug). `.1cw` is onecat's generated pack cache, not a Studio model-library
format; accept it only when a model has an explicit local path.

### 6.10 Parameter scan accuracy: every advertised option, verified per field

`scan_error: null` and "a non-zero number of params" are not enough. A parser
can silently drop an option, merge its description into another option, or
mis-type a list. Build the catalogue from a **real capture of the exact installed
version's `--help`**, not a hand-written excerpt, and pin both a snapshot and
per-field assertions:

- Store the full captured help under
  `backend/tests/fixtures/param_scans/` and generate a snapshot of
  `snapshot_param_rows()` for each engine.
- Assert full flag coverage with `compute_flag_coverage()`:
  `missing == []`, `reserved_missing == []`, `interesting_missing == []`,
  `extra == []`, and `len(help_flags) == len(parsed_flags)`; also assert the
  expected section/param counts. Run the line-by-line classifier
  (`verify_*_help_line_by_line`) and `verify_all_help_params()` where the
  family has one (vLLM/llama parsers do).
- Verify per-parameter fields, not only presence: `key`, `primary_flag`,
  aliases/negative flag, `value_kind` (`flag`, `scalar`, `repeatable`,
  `space_list`, `enum`), `scalar_type`, options/defaults, `reserved`, and that
  the description includes all continuation lines. Examples that matter:
  NInfer-All's `--vision-cpu` and `--lora*`/`--control-vector*` list options;
  ReVolta's `--enable-lora`/`--max-loras`.
- A **fixed-width help layout is not argparse**: an option whose description
  begins with another `--flag` (e.g. `--vision-cpu   --vision with
  --vision-residency cpu`) makes the shared `_split_spec_and_description`
  heuristic treat the description as an alias and hide the real option. The
  NInfer parser splits at the first 2+ space column gap instead; keep a
  regression for that exact line. Rust/clap engines (1CatRT) need their own
  `onecat_help` adapter with tests for the flat `Options:` layout and
  metavar-derived types; do not reuse the vLLM parser.
- Help text sometimes contradicts itself. Skip only specific, commented
  default checks where the printed value is prose/empty-set/contradictory
  (e.g. ReVolta `--offload-params` `set()`, `--mm-encoder-backend` "torch"
  vs "(default: None)"; NInfer-All flag defaults "kept"/long prose). Do not
  weaken the whole test; keep the explicit skip list visible.
- Capture help with a deterministic UTF-8 locale
  (`LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8`) and copy fixtures with
  UTF-8-safe I/O. Windows PowerShell default decoding turned an em dash into
  mojibake and tripped `test_source_encoding.py`; use `.NET UTF8Encoding` or
  WSL tools.
- Scanning a **source-built** binary needs the same runtime libraries as
  launch. A source build links the managed CUDA runtime instead of bundling it;
  set `discovery.cuda_env: '12.8'` (or the profile's required version) so the
  probe gets `LD_LIBRARY_PATH`, otherwise the scan exits 127 with
  "program could not be run". Release self-contained bundles mask this bug;
  run the scan on the source-built install during hardware smoke.
- After changing discovery, restart the app and call
  `POST /api/engines/{id}/scan-params`; check the response
  (`scan_error: null`, exact `param_count`) and the catalog. A cached
  `GET /api/models/param-registry?engine=...` may still show the old scan
  error until the explicit rescan succeeds.
- A **venv-host source build that runs nvcc** needs the same declared CUDA
  build environment as a native build: `lifecycle.build_env: cuda` plus a
  host-compiler pin and the glibc C23 shim in `build_env_vars` (for example
  `CUDAHOSTCXX=g++-12` and `NVCC_PREPEND_FLAGS` carrying `-ccbin` and
  `-Xcompiler=-include,.../glibc_c23_math_compat.h`). Upstream's own
  `--check` can pass while the real CMake CUDA compiler check still fails;
  run the actual install on the dev instance.

Regression coverage in the tree uses real captures for legacy 1Cat-vLLM,
ReVolta, NInfer-All and 1CatRT (`test_param_scan_full_output_regression.py`,
with snapshots under `backend/tests/fixtures/param_scans/expected/`).

### 6.11 Upstream rename / major rewrite: keep the legacy engine alive

1Cat-vLLM was renamed to 1CatRT and its `main` rewritten in Rust; GitHub
redirects the old URL, so a green clone/API call does not mean the old install
recipe still works. When upstream changes generation:

- Check the renamed repository's default branch, tags and release assets
  against the declared recipe. A `github_releases` "latest" lookup can now
  return an asset family the old installer cannot use, and the old `source`
  branch (`main`) may no longer contain Python build files.
- Keep the legacy engine under its existing id (existing configs, rows and
  venv paths stay readable) and add a **new engine id** for the new
  runtime/install kind. Do not silently rewrite persisted engine ids; document
  how to move a model to the new engine.
- Point the legacy definition at the renamed repo and its archived branch
  (`release/v1.6` for 1CatRT) and filter its release lookup with `tag_prefix`
  (`v1.`), both for the install recipe (`prereqs.resolve_release_assets`) and
  `lifecycle.update_source`. Pin/verify the last legacy release (`v1.6.1`) and
  keep tests for real release metadata. Note that previously saved build
  settings may still pin the old default branch; document that the UI setting
  must be updated for source sync.
- Prefer an explicit `tag_prefix` filter over a hard-coded "latest" tag so
  maintenance releases on the legacy line keep working.

### 6.12 Source builds for a prebuilt-only native engine

`release_archive` originally installed releases only, and the native host did
not run source recipes. Adding a native source flow required shared plumbing,
not engine-id branches:

- add `source` (and optionally `sync`) recipes to the definition; a
  `release_archive` host runs them only when declared. Native recipes gained
  reusable `env.compose`, `toolchain.ensure` (Rust), `vcs.workspace_checkout`
  and argv-mode `exec.run_logged` handlers; the venv installer's build-env
  composition was extracted to `backend/engines/python/build_env.py` so both
  hosts get CUDA toolkit discovery + host-compiler pinning (`CUDAHOSTCXX`,
  `CC`, `CXX`, `NVCC_PREPEND_FLAGS`), profile-scoped caches and Rust env.
- Declare `lifecycle.build_env: cuda`, `build_rust: true`, `build_env_vars`
  (e.g. `CARGO_BUILD_JOBS`, `MAX_JOBS`, `ONECAT_RELEASE_BUILD=1`) and a
  `cuda_home_fallback`. Build steps are ordinary recipe primitives: CMake
  configure/build, cargo via `exec.run_logged` argv, `install` the built
  shared library beside the binary. Use a portable `$ORIGIN` RPATH/layout
  instead of embedding the build directory.
- A source build that links a system CUDA runtime needs the runtime profile to
  carry the same toolkit (`env.cuda: '12.8'` for 1CatRT); the release bundle
  keeps its bundled libs and still works without a managed toolkit. This is
  also what `discovery.cuda_env` needs for parameter scanning.
- Test the recipe with mocked commands for argv/env/cwd and an end-to-end
  isolated store/activation, including the published `install_type: source`,
  `source_branch`, `source_commit` and `server_binary_path`; then run the real
  source install in a fresh GPU dev container (§6.8/6.12). Record the build
  duration and upstream commit in the engine document.
- `active_path_fields` are **runtime files**, not configuration directories:
  list `venv_path` / `binary_path` / `server_binary_path`, never `install_dir`.
  A real Maya install built successfully but the publish failed with
  `400 ... missing: install_dir` until that entry was removed; the mocked
  publish path did not catch it. Exercise activation with a real ready row.

## 7. Verification boundary

The acceptance test proves the control-plane/data path: validation, registry
derivation, generic HTTP resolution, profile/recipe resolution and absence of
engine-specific source. It does not execute an install (offline recipe execution
is covered by `backend/tests/test_engine_definitions_generic.py`), run the
frontend (covered by `frontend/src/engines/tests/presentationOverlay.test.js`
and `frontend/src/stores/engines.server.test.js`), or verify real inference.
Native hosts remain covered by their own host tests. The section 6 checklist
is the bar for shipping a new engine: automated end-to-end coverage plus the
recorded hardware smoke. Full-help scan snapshots and real-hardware results
for a shipped engine belong in its engine document (see
[1CatRT engine](1catrt-engine.md) for the worked example).
