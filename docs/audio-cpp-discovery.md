# audio.cpp contract, discovery, and transport

Studio's audio integration composes engine and model metadata into an operation contract. The descriptor is always `audio-cpp.studio-contract/v1`: the operation table is derived from the version's OpenAPI 3.1 document (`operation_source: "upstream"`) and the descriptor always carries `execution: "generic"`. OpenAPI 3.1 with a usable `POST /v1/tasks/run` is mandatory. There is no legacy `audio-cpp.studio-contract/v0` table, no custom `{"operations": [...]}` document, no `--describe-server` probe, and no opt-in flag; a version without a usable document is unsupported and its scan/activation fails with an explicit, actionable error. The descriptor still drives package discovery, model configuration, request defaults, workspace task selection, and endpoint routing.

## Contract sources and ownership

| Source                           | Supplies                                                                                                                                                                                                                                                                               |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OpenAPI 3.1 document             | **Mandatory.** `app/server/server_contract.json` from the checkout/install (a prebuilt writes it), or `GET /openapi.json` for a supplied live base URL. It is the operation table, transport facts, request/response/SSE schemas, and the source of the required `POST /v1/tasks/run`. |
| `--list-loaders --json`          | Engine family/task/mode declarations, endpoints, capabilities, and policies.                                                                                                                                                                                                           |
| Model-aware `--inspect` and help | Preferred/per-task endpoints, model capabilities, inputs, option declarations, and execution constraints.                                                                                                                                                                              |
| `model_specs/<family>.json`      | Package identity, tasks, typed load/session/request options, defaults, ranges, dependencies, and voice metadata.                                                                                                                                                                       |
| Configured model-spec override   | Explicit metadata/execution spec source for the configured model.                                                                                                                                                                                                                      |
| Live `GET /v1/models` flags      | A running server's configured `session_options`, declared `params`/`session_params`, and resolved `spec` for its registered models (audio.cpp#1722). Studio reads these through `fetch_upstream_models`; offline scans read the installed `model_specs` tree because they run without a server process. |
| Live `GET /health`               | Build identity: `version`, `git`, `git_date`, backend, model count, and UI flags (audio.cpp#1486). Studio reads the subset through `fetch_upstream_health`.                                                                                                                               |

`backend/engines/audio_cpp/integration/upstream_adapter.py` discovers and normalizes the document. `composer.py` emits the v1 dynamic table, routes every task declared by upstream model metadata through `tasks_run`, and raises `AudioContractUnavailable` when the document is missing or does not document a usable generic route. `integration/constants.py` holds only the Studio proxy alias, native audio base, launch-owned flags, and the `/v1` predicate: there is no internal operation table either. Every operation's path, method, encodings, responses, request scope, and schemas come from the v1 OpenAPI descriptor; observed engine facts annotate the document-derived table and contradictions produce drift warnings and a descriptor fingerprint rather than silent reinterpretation.

audio.cpp#1486 ships OpenAPI 3.1 at `GET /openapi.json` (source `app/server/server_contract.json`, embedded in the binary). Studio finds it from the checkout/install roots (`app/server/server_contract.json`, or a prebuilt's `server_contract.json`), or over HTTP when a base URL is supplied. It normalizes paths and methods into operation-shaped entries and emits them directly: the document _is_ the operation table. Unknown upstream paths are emitted too (the native proxy routes the `/v1` prefix), so a new upstream route needs no Studio change.

audio.cpp closed the machine-readable-contract issue #852 with #1486 plus
[#1722](https://github.com/0xShug0/audio.cpp/pull/1722): the HTTP API stays
OpenAPI 3.1, while a running server composes it with per-model metadata on
`GET /v1/models`. Four independent query flags add fields to each configured
model entry:

- `include_session_options=true` echoes the model's configured `session_options`;
- `include_params=true` returns declared `options.request` rows (enum presets
  expanded to `values`);
- `include_session_params=true` returns declared `options.session` rows with the
  same metadata and preset expansion;
- `include_spec=true` returns the complete resolved model spec in `spec`
  (preset references preserved; the entry's `task`/`mode` still describe the
  configured session).

`GET /health` reports the running build's `version`, `git`, and `git_date`.
Studio's engine and model scans run without a server process, so they read the
installed `model_specs/<family>.json` (or the configured `model_spec_override`),
which is the same v1 spec a running server resolves. Integration code that does
have a live server URL uses `fetch_upstream_models` (all four flags) and
`fetch_upstream_health`; both return data or `None` on any failure and never
raise. A server that predates #1722 ignores the new query flags and returns its
basic model entries, so the discovery fields are additive.

A release archive contains the binaries but not the source tree, so a **prebuilt install fetches the contract for its exact release tag** before the recipe runs: `https://raw.githubusercontent.com/<owner>/<repo>/<ref>/app/server/server_contract.json` is written to `<install_dir>/server_contract.json`. The post-install scan then discovers it through the same candidates a source checkout uses, so a prebuilt and a source build of one tag compose the same contract. If the fetch fails (a tag that predates the document, a non-GitHub remote, an empty ref, a timeout, a non-200 response, malformed JSON, or an unusable document), no contract is written and the scan/activation fails with the actionable error below; there is no fallback. Source checkouts read their own `app/server/server_contract.json` and never fetch.

The composed descriptor also ingests a normalized copy as `upstream_openapi`: `schema` (the OpenAPI version), `info`, `path_count`, `operation_count`, `schema_hash`, `operations`, the referenced component `schemas`, `execution: "generic"`, and a `transport` block with `mode: "dynamic"` and the document's `operation_count` (no Studio-table matched/missing/unknown audit counts). Each normalized operation carries its document-derived `id` and `operation_id`, method, native/Studio paths, summary, tags, request `encodings`, response status codes, parameters, request-body and per-status response content, and `x-sse-events` schemas; `$ref` strings stay verbatim and every component they reach is collected transitively (bounded at 200, missing refs ignored). The emitted operation rows project only a compact subset of that detail (see [Dynamic operation schema metadata](#dynamic-operation-schema-metadata-schema-v1)); the full schemas stay in this block.

The operation table and routing rules are:

- **Only v1.** The emitted `operations` are projected from the normalized document: one row per documented path/method, with a stable derived id (see below), the upstream method/encodings/responses, Studio's body-shape/defaults defaults, and `provenance: "upstream"`. Every documented `/v1` operation is `served: true`/`upstream_only: false`: the native proxy forwards any safe `/v1/...` path by prefix, and `is_native_api_path` never consults a table, so a documented operation Studio has never seen still routes. `/health` remains the one emitted exception (`served: false`/`upstream_only: true`) because proxy health/readiness is separate and has no generic browser route; any non-`/v1` operation is likewise unserved. Each row also carries the compact schema metadata described below; the full request/response/SSE detail and referenced component schemas stay in `upstream_openapi`, so rows never inline the components map.
- **No usable `POST /v1/tasks/run` means unsupported.** A missing document, a non-3.1 document, a legacy custom document, or a document whose generic route is absent or not `POST` raises `AudioContractUnavailable`: `audio.cpp <version> does not publish a usable OpenAPI 3.1 POST /v1/tasks/run; this Studio build requires v0.9.8+ (OpenAPI-capable)`. The version scan records that message as `scan_error`, returns no contract/capability/execution claim, and activation refuses the version before switching it active.

The `upstream_openapi` block, including its document-derived transport block, is part of the descriptor fingerprint, so an upstream contract change moves it even when Studio routing does not.

### Dynamic operation IDs (schema v1)

Operation ids are derived generically, with no path table beyond the generic task route:

- `POST /v1/tasks/run` is always `tasks_run`.
- Otherwise, if the operation has an `operationId`, Studio strips a leading `get_`/`post_`/`put_`/`delete_`/`patch_`, then a following `v1_`, then a following `audio_`. `post_v1_audio_speech` becomes `speech`, `get_v1_health` becomes `health`, `get_v1_audio_voices` becomes `voices`, and `post_v1_tasks_unload_models` becomes `tasks_unload_models`.
- An operation without an `operationId` derives its id from the path: strip `/v1/`, drop path parameters, and replace `/` and `-` with `_` (`/v1/experimental/widgets` -> `experimental_widgets`, `/v1/models/{model_id}/probe` -> `models_probe`).
- Duplicate ids receive a deterministic `-2`, `-3`, ... suffix in document order; `tasks_run` is reserved for the generic route, so a colliding operation is the one that takes the suffix.

`studio_path` is the Studio proxy alias `/audioapi/v1/tasks/run` for the generic operation and the documented native path for everything else. `body_shape` is `tasks-run` for the generic operation; otherwise it is derived from the documented request content in this order: `application/json` -> `openai-json`, `multipart/form-data` -> `multipart-form`, `application/octet-stream` -> `raw-pcm`, and no request body -> `none`. Every dynamic row carries `errors: "openai-envelope"`, `serves_tasks: []`, `request_defaults_key: "task_defaults"`, `provenance: "upstream"`, and the five schema-metadata fields below. `defaults_keys` shrinks to `{"tasks_run": "task_defaults"}` in v1.

### Dynamic operation schema metadata (schema v1)

Each v1 operation row also carries five compact, schema-derived fields, so the frontend can build the generic request envelope and name streamed events without loading and resolving the whole document:

| Row field                 | Type          | Meaning                                                                                                                                                                                                                                                                |
| ------------------------- | ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `request_schema`          | object / null | The raw documented request schema: the `application/json` media type when present, otherwise the first documented media type. `$ref` strings are unchanged; `null` when the operation documents no request body or no schema for that media type.                      |
| `request_fields`          | string[]      | Sorted, unique top-level property names of the resolved request schema. `$ref` resolves through the normalized component map; `oneOf`/`anyOf` variants are unioned and `allOf` members merged. Missing refs, non-object/malformed schemas, and cycles degrade to `[]`. |
| `request_envelope_fields` | string[]      | Sorted top-level property names of the request-schema variant that declares a `request` property. For `tasks_run` that is `NestedRunRequest`, so the row exposes `["busy_timeout_ms", "model", "request"]`; a schema with no such variant exposes `[]`.                |
| `sse_events`              | string[]      | Compact event names from the operation's `x-sse-events`, in document order and deduplicated: a `$ref` contributes its last path segment (`TaskStreamEvent`), an inline schema its `title`, otherwise `inline`. An operation with no events exposes `[]`.               |
| `response_schema`         | object / null | The raw `200` (or first `2xx`) response schema, preferring `application/json` and otherwise the first media type. `$ref` strings are unchanged; `null` means the operation documents no successful response content schema.                                            |

Resolution is bounded and total: `$ref`/composition traversal stops after four levels and never revisits a ref already on the path, so a recursive or hostile schema cannot hang composition. The component schemas themselves are never copied onto operation rows — the normalized `upstream_openapi.schemas` map (referenced components only) remains the single full-schema source. These fields ride `operations`, which is part of the descriptor fingerprint, so a documented schema change moves the fingerprint even when routing does not.

### Dynamic mode and generic execution

The OpenAPI document must describe a usable `POST /v1/tasks/run` (native path `/v1/tasks/run`, method `POST`). The version descriptor is then always dynamic: schema `audio-cpp.studio-contract/v1`, `operation_source: "upstream"`, `execution: "generic"`, and the document-derived operation table above. `task_routing` is `{task: "tasks_run"}` for every task named by the engine's own model metadata — `family_tasks` from `--list-loaders --json` plus `family_contract_tasks` from `model_specs`. If the engine declares no tasks, `task_routing` is `{}`. Family routing keeps the observed tasks/endpoints and matches `operation_id`/`studio_path` to the dynamic table by native path (first endpoint wins); a family endpoint the document omits keeps its tasks/endpoints without operation fields and is reported as drift. The emitted rows carry no `serves_tasks` claims. The descriptor records `upstream_openapi.execution: "generic"` next to the normalized evidence.

Without a usable `POST /v1/tasks/run` there is no fallback: composition raises `AudioContractUnavailable` with the message shown above. The scan reports it as `scan_error` and the version cannot be activated. Old engines are therefore unsupported, not silently downgraded.

The OpenAPI document also declares `POST /v1/tasks/stream` with
`x-sse-events` (`TaskStreamEvent`, `TaskStreamDone`, `StreamError`). The
frontend's generic stream client posts `{model, request, stream_format:"sse"}`
to that operation, consumes `task.stream.event` increments and
`task.stream.done`, and treats an `error` frame as failure. Event audio remains
a WAV artifact, not a raw PCM delta, so task playback still uses the
non-streaming result. The separate `/v1/audio/speech` transport does stream
compressed output: Studio's engine-agnostic
[audio codec shim](audio-codec-shim.md) transcodes the engine's WAV response to
Opus/MP3/AAC/FLAC/WebM as it arrives, on both the management and inference
origins. Request/response/SSE metadata is exposed per operation
(`request_schema`, `request_fields`, `request_envelope_fields`, `sse_events`,
`response_schema`), with the full component schemas under
`upstream_openapi.schemas`.

The per-model contract follows the same rule. `compose_model_contract` (and
therefore `build_request_policy`) always returns the `tasks_run` operation for
every task: operation id `tasks_run`, native path `/v1/tasks/run`, Studio path
`/audioapi/v1/tasks/run`, body shape `tasks-run`, `task_defaults`, the
operation's upstream encodings/responses, and
`endpoint_provenance: "upstream-generic"`. Inspect, family, and model-spec
endpoint preferences never override it; the observed instructions
policy/vocabulary still rides along.

Proxy routing is dynamic: the native proxy forwards any safe `/v1/...` path by prefix, and `is_native_api_path` accepts the whole `/v1` prefix without consulting any Studio table. The v1 contract reflects that, marking every documented `/v1` operation `served: true`/`upstream_only: false`, so an upstream route needs no Studio row. `/health` remains `served: false`/`upstream_only: true`: readiness is a separate proxy surface, not a generic browser route, and Studio reaches it (like anything outside the `/v1` prefix) through `/upstream/{model}`.

Activation requires an OpenAPI 3.1 document with a usable `POST /v1/tasks/run` **and** a successful structured loader JSON probe. A build without either receives an actionable activation error before it becomes active. Engine and model scans use structured metadata and executable help; a model name or organization does not establish task, family, instruction support, or access permissions.

## Validated engine versions and compatibility

Studio reports a compatibility classification rather than silently assuming every new audio.cpp release works. The validated floor/ceiling is `0.9.8` (`MINIMUM_ENGINE_VERSION` / `VALIDATED_ENGINE_VERSION` in `backend/engines/audio_cpp/compatibility.py`): the first OpenAPI-capable release, whose source build, Linux prebuilt, loader/inspect surface, and real inference must be exercised against Studio. That classification is separate from the hard OpenAPI requirement: releases older than `v0.9.8` cannot scan or activate at all because they do not publish `POST /v1/tasks/run`, and newer OpenAPI-capable releases activate but are reported as not yet validated. A branch, commit, or local build remains `unknown` instead of being guessed newer or older. The 0.9.4/0.9.5 Linux prebuilts need glibc 2.43, which the Ubuntu 26.04 Studio image provides; on an older host they fall back to a source build.

The classification rides the existing read paths: `GET /api/engines/audio_cpp/status` and `GET /api/engines/audio_cpp/audio/contract` add `engine_version`, `validated_through`, `engine_supported` (`true`/`false`/`null`), and `engine_compat_note`; status additionally reports `upstream_contract_available` (true only when the active version has a persisted v1 contract), `contract_error` (the scan error or the actionable `v0.9.8+` message when it does not), and, once composed, a compact `upstream_openapi` summary (`schema`, `path_count`, `operation_count`, `schema_hash`). The full normalized operations/schemas stay in the contract descriptor, not in status. Audio.cpp rows in `GET /api/engine-versions` carry the same compatibility fields for the Engines view. The compatibility classification never re-enables a version the contract seam rejects. See [audio.cpp engine compatibility](audio-cpp-compatibility.md) for the durable matrix, the source-build path, and what "unknown" means.

`GET /api/engines/audio_cpp/audio/contract` returns the version descriptor with `schema: "audio-cpp.studio-contract/v1"`, `operation_source: "upstream"`, `execution: "generic"`, `operations` (document-derived rows with the five per-operation schema fields, full component schemas remaining in `upstream_openapi.schemas`), task/family routing, defaults keys, fingerprints, warnings, the compatibility fields above, and the normalized `upstream_openapi` block (`transport.mode: "dynamic"` plus the document's `operation_count`). Without a composed contract the endpoint answers `409` with the same actionable message instead of a legacy table. Model parameter registries also contain `request_policy`: operation identity, relevant paths, body shape, defaults key, instructions policy, and provenance. The frontend's `useAudioContract` reads that descriptor and accepts the v1 schema.

## Operation and transport model

The operation table is exactly the set of operations the upstream OpenAPI 3.1 document declares. Each operation row describes:

- Its native engine path and Studio-facing path.
- Allowed method and body encoding.
- Response kind, including JSON/text/audio/stream behavior where declared.
- Whether requests use OpenAI JSON, multipart form data, raw PCM, or generic task-run structure.
- Request-default bucket and instruction behavior/source.
- The documented request/response schema refs, top-level field/event names, and the resolved generic request envelope ([details](#dynamic-operation-schema-metadata-schema-v1)).

Every task routes through `tasks_run`; the per-model contract ignores specialized endpoint preferences while keeping the observed instructions policy/vocabulary. An advertised family endpoint that does not match the emitted operation table appears as drift and still executes through the generic transport.

Proxy routing follows the `/v1` prefix rather than any table. Every operation whose native path starts with `/v1/` is `served: true`/`upstream_only: false`, and `is_native_api_path` accepts any safe `/v1/...` path with no lookup, so upstream can add an operation and Studio routes it without a code change. `/health` stays `upstream_only: true`/`served: false`: it is readiness, and the generic `/v1` proxy does not serve it.

## Model/package discovery

Audio search uses exact package and loader/spec declarations. The normalized catalog records provider/source identity, package kind, artifact format, task/modality/capability information, acquisition method, and access evidence.

Access state is `public`, `gated`, or `unknown`. Missing access metadata stays unknown. Utility packages such as aligners, VAD models, and separators use exact advertised IDs. Built-in utility execution requires inspection to accept the engine-owned ID.

Compact catalog rows acquire their details from matching package declarations. Download defaults and explicit overrides provide repository, revision, access information, remote files, and strip-prefix rules. Remote file identity and required installed paths remain distinct. Exact file declarations determine acquisition without guessing additional companion files.

## Installation and preparation

The active checkout's model-manager interfaces provide package listing, spec-backed snapshot acquisition, and applicable assembly/conversion flows. Studio selects the available manager suited to the package method. Spec-backed acquisition can avoid a Torch environment; a conversion/assembly helper can require its own Python/Torch stack.

Studio owns the package installation task, staging/progress, cancellation integration, validation, and promotion into the installed model directory. A local prepared-directory import supplies an additional acquisition route. Inspection validates the prepared package before it becomes an installed model entry.

Engine installation is separate from package acquisition. A prepared audio model requires a compatible active audio.cpp runtime and any declared load/session assets or dependencies.

## Parameter discovery and precedence

Studio scans server flags from `audiocpp_server --help`, families from loader JSON, and model behavior from model-aware inspection/help and specs. Engine scans refresh the catalog. Model profiles are cached separately for each engine/model.

When help and a spec describe the same option, structured spec metadata owns its type, default, range, and explicit enum values. Named enum presets use help-expanded choices. Model-specific options absent from the spec remain available; unrelated global CLI flags do not populate request forms merely because they appear in global help.

A default is taken from the help text only when the text states one as a value (`default cuda`, `default: 4`, `; default false`). Prose that describes derived behavior is documentation, not a default: `--backend-impl`'s "default preserves existing dispatch" must not become the string default `preserves`. `backend/engines/scan/default_fragments.py` owns that rule, and the launch path uses it defensively: a process-flag value copied from such prose (for example `backend_impl: "preserves"` in a model config saved before the rule existed) is dropped with a warning instead of failing the engine start (`CUDA0: implementation 'preserves' is not supported`). Model config saves only persist parameter values the form holds explicitly, so an untouched field keeps falling back to the engine's own default instead of becoming an explicit launch flag.

`engine_params_catalog.yaml` holds megabytes of help text once engines are scanned, so its I/O never runs under the store-wide lock: writers merge into a private copy of the cached document and replace the file atomically under their own lock, readers rely on the atomic replace plus the mtime cache, and activation's catalog write runs in a worker thread. A cold re-parse on the event loop used to stall every API request (and the proxy) for seconds right after an install finished; startup now warms the cache in a thread so the first status/model request is a dict lookup.

A `model_spec_override` file or directory supplies model metadata and the matching engine-execution override. Profile cache identity includes spec contents, CLI binary identity, load options, and the override. A spec/binary/load-setting change can require inspection even when an engine version label stays the same.

Explicit engine rescan clears relevant model profiles. Activation uses fingerprints and capability differences to choose affected model rescans, with bounded probe concurrency. Request-default edits do not themselves require loading/inspecting a model again.

## Configuration scopes

| Scope                       | Stored/control purpose                                                      |
| --------------------------- | --------------------------------------------------------------------------- |
| Engine server flags         | Process/server behavior discovered from the active executable.              |
| Family/task/mode            | Engine-advertised model role and task selection.                            |
| Backend/device              | Execution target supported by the build/model.                              |
| Load options                | Weight/model loading and resource choices.                                  |
| Session options             | Session-scoped engine configuration.                                        |
| Request defaults            | Partial defaults applied when that request does not supply a value.         |
| Reference assets and voices | File/voice identifiers used by the supported request form.                  |
| Native launch configuration | Studio-managed executable, model paths, port, and generated server sidecar. |

The native compiler creates one model's server configuration and artifacts per real model. Studio declares managed CLI flags centrally as `STUDIO_OWNED_FLAGS`; user settings cannot replace model identity, host, port, and generated-config ownership. Other supported flags use the scan registry.

Thread count, device, and lazy-loading values can remain inherited from the engine when no explicit override exists. Explicit values compile through their supported controls. Build backend and device availability follow the installed runtime and observed metadata.

## Request validation and instructions

Saved request defaults are partial. Known supplied fields validate against discovered JSON types, explicit enums, numeric bounds, and finite-number constraints. Unrecognized option data remains available for compatible engine evolution. Required request inputs can be supplied per invocation.

An instructions field requires an explicit engine policy or an instruction/caption option declared in the model's own option metadata. A family name or broad voice-design capability alone does not establish an instructions contract. Session-voice defaults apply to speech tasks rather than automatically to conversion tasks using the same family.

Native request presets can force supported JSON fields, including nested `options` or request kwargs. They share the same real engine process. Concrete engine-specific audio passthrough retains its explicit parameter-preset restriction. Ordinary API aliases can select the same concrete model transport.

## Audio workspace forms

Speech and Transcribe provide dedicated controls for the applicable operations. Other tasks use a metadata-driven renderer and serializer. `workspace_request_fields` describes top-level inputs; request-option rows describe nested `options`. Spec constraints overlay the discovered fields.

Tasks can include music/generation, conversion, separation, analysis, design, diarization, alignment, speaker operations, or model-specific tasks. The form uses advertised names and body structure. An unavailable input schema disables generic inference with a scan/inspection hint instead of inventing required inputs.

Model selection and supported deep links use `/audio?model=<catalog-id>&tab=<task-panel>`. Models and Model configuration expose Audio navigation for compatible packages. The workspace reads the saved model's task/defaults/assets and keeps per-request input controls distinct from persisted launch configuration.

## Voices and reference assets

Voice choices can come from packaged model voice metadata, model reference assets, and community presets supported by the engine/model. Community preset discovery reads the active checkout's `webui/native/demo_voices` metadata, including names and prompt text.

Reference-audio list/upload/delete endpoints operate on the selected model's reference storage. Voice-reference resolution follows the model/defaults policy and its storage key. Portable configuration export excludes the reference audio file content; full operational backup includes the files when those voices are required.

## Management-origin and inference-origin transport

The management service exposes `/v1/audio/…` and `/v1/tasks/run` transport routes. The native inference origin forwards any safe `/v1/...` path by prefix (the predicate consults no table), alongside OpenAI-compatible audio paths, `/audioapi/v1/tasks/run`, and `/upstream/{model}/…` concrete engine passthrough.

Transcription upload transport converts input to WAV only when the engine does
not declare the client's codec. Speech transport converts the engine's WAV
response to the requested Opus/MP3/AAC/FLAC/WebM/PCM output as it is generated,
and leaves a response the engine already produced natively untouched. The same
engine-agnostic shim runs on the native inference origin, and it also decodes
compressed live request bodies when the engine only accepts PCM. Applicable
conversions use `ffmpeg`; see [the audio codec shim](audio-codec-shim.md).
Otherwise transport retains the engine's supported request/response form.

Alignments and transcription details use concrete engine-specific routing when required by the operation contract. The target uses the stable native model identity. Errors remain explicit for unsupported model selection, missing assets, invalid paths, absent schema, activation failure, or request-field validation.

## Build configuration contract

Studio builds audio.cpp from source with CMake. The build-option catalog is engine data (`build_options` in `backend/engines/definitions/audio_cpp.yaml`), exported into the generated definition and rendered as `-D` argv by `backend/engines/audio_cpp/build_options.py`. The catalog tracks upstream `0xShug0/audio.cpp` `v0.9.5` and the commits after it — source-tree alignment, not a validated runtime claim: the validated runtime floor is `0.9.8` (see [compatibility](audio-cpp-compatibility.md)).

Every option the catalog knows is passed explicitly on every configure, including the ones left at their default. A build therefore never inherits an upstream default it did not ask for, which matters because upstream defaults are host-dependent (`ENGINE_ENABLE_METAL` defaults ON on Apple hosts) and forks can change them. `backend/tests/test_audio_build_options.py` pins the catalog against the complete upstream variable list, so a new upstream knob fails the suite until the definition grows the matching entry.

| Group           | Options                                                                                                                                                                                                                                                            |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Backends        | `ENGINE_ENABLE_CUDA`, `HIP`, `VULKAN`, `WEBGPU`, `SYCL`, `METAL`; plus `ENGINE_ENABLE_RKNN` (Rockchip NPU path) and `ENGINE_ENABLE_NEON` (ARM)                                                                                                                     |
| Backend tuning  | `ENGINE_ENABLE_CUDA_GRAPHS`, `ENGINE_HIP_STRIX_HALO_OPTIMIZATIONS`                                                                                                                                                                                                 |
| CPU             | `ENGINE_ENABLE_NATIVE_CPU`, `ENGINE_ENABLE_OPENMP`, `ENGINE_ENABLE_LLAMAFILE`, `ENGINE_ENABLE_CPU_ALL_VARIANTS`                                                                                                                                                    |
| Artifacts       | `ENGINE_BUILD_TESTS`, `EXTENDED_TESTS`, `MODEL_TESTS`, `EXAMPLES`, `WARMBENCH`, `AUDIOCPP_DEPLOYMENT_BUILD`, `AUDIOCPP_BUILD_NATIVE_MODEL_MANAGER`, `AUDIOCPP_USE_SYSTEM_OPENSSL`, `AUDIOCPP_BUILD_C_API`, `AUDIOCPP_BUILD_C_API_STATIC`, `AUDIOCPP_STATIC_ESPEAK` |
| Server adapters | `AUDIOCPP_BUILD_SERVER_FRONTENDS`, `AUDIOCPP_SERVER_FRONTEND_MODULES`, `AUDIOCPP_SERVER_FRONTENDS_DIR`                                                                                                                                                             |
| Model set       | `AUDIOCPP_MODEL_SET` (`full`/`core`/`custom`), `AUDIOCPP_MODELS`, `AUDIOCPP_ZONOS3_TEXTNORM`, `AUDIOCPP_ZONOS3_TEXTNORM_DIR`                                                                                                                                       |

Test-only upstream cache variables (`AUDIOCPP_C_API_MODEL_ROOT`, `AUDIOCPP_RKNN_TEST_ENGINE`, `AUDIOCPP_GGML_SOURCE_DIR`) are deliberately not catalogued: they steer fixture paths, not a distributable build.

Studio's supported backend set is CPU and CUDA (`build_options.supported_backends()`, reported as `supported_build_backends` on the status payload and in the build-options catalog). Every other upstream knob stays catalogued with `supported: false` so settings round-trip, the documentation and the UI stay honest, and every build pins it off; the UI disables those entries with the reason and validation refuses enabling them. `GET /api/engines/audio_cpp/build-options` returns the catalog; `GET/PUT /api/engines/audio_cpp/build-settings` persist it.

Saving or building validates the combination and reports one message per problem (HTTP 422) instead of leaving the failure to a CMake configure log:

- no catalogued-but-unsupported knob may be enabled (`metal`, `vulkan`, `webgpu`, `sycl`, `hip`, `rknn`, `neon`); `backend` itself is derived from the enabled backends and is never user-set;
- CUDA and HIP are mutually exclusive, and the Strix Halo HIP tuning requires HIP (upstream `FATAL_ERROR`);
- system OpenSSL requires the native model manager (upstream `FATAL_ERROR`);
- server frontend modules require server frontends, which in turn require the frontend package directory (upstream `FATAL_ERROR`); the default directory is the `external/audio.cpp-server-frontends` submodule that the checkout already initializes;
- ZONOS3 text normalization requires a `zyphra-textnorm` checkout;
- a `custom` model set requires at least one model target.

The derived backend also drives the runtime environment: only a CUDA build gets the managed toolkit on `PATH`/library path. A non-CUDA build still launches with the per-device/backend selection from its scanned server flags.

### Build resource budget

A source build runs on the same host that serves the API and the proxy. An audio.cpp CUDA build is the heaviest compile Studio starts (two architecture variants per translation unit), so the build never passes a bare `cmake --build --parallel`: CMake would forward it to Ninja, which sizes itself from the CPUs it can see (cores + 2), including inside a container whose CPU quota is much smaller. That oversubscription turns the box into a swapping host where the API, the proxy and SSE streams stop answering until the build ends.

`backend/concurrency.py::build_job_budget` is the single policy:

- CPUs this process may actually use (affinity and cgroup quota), not `os.cpu_count()`;
- memory headroom minus a reserve for the control plane and any resident model (an eighth of the headroom, at least 4 GiB), measured from `MemAvailable` and capped by the cgroup limit, at 8 GiB per job for CUDA and 4 GiB elsewhere;
- `STUDIO_BUILD_JOBS` overrides the result for hosts that want a different tradeoff, and an explicit **Parallel jobs** setting in Build settings always wins.

The same policy sizes the llama-family source build (`get_optimal_build_threads`) and the venv fork builds (`fork_build.safe_jobs`), so no engine build can claim more of the host than the others leave it.

## Embedded engine UI policy

The engine's embedded server UI is served by `audiocpp_server --ui` and is built unconditionally upstream since `v0.9.4`; it is _not_ gated by a CMake option. Studio's current policy keeps it off unless the active installation records `build_server_frontends` enabled: the parameter registry marks `ui`/`ui_management` unsupported, the saved model configuration is forced off, and custom arguments cannot inject the flags.

That gate predates the cataloguing of `AUDIOCPP_BUILD_SERVER_FRONTENDS` as what upstream means by it (optional in-process transport adapters such as MP3 encoding and audio decoding). Two follow-ups are intentionally not part of the build-option work: the gate should follow the scanned `--ui` row instead of a build toggle, and process-scope server-config values (`ui`, `ui_management`, `max_loaded_models`, `busy_timeout_ms`, …) need to be written into the generated sidecar; today only `device`, `threads`, `lazy_load`, `voice_dir`, `model_spec_override` and the UI-off policy reach it.

Studio's Audio workspace uses its own browser/request components and operates independently of the embedded engine UI switch.

## Observability and validation

Contract responses carry fingerprints, provenance, and drift warnings. Activation returns operation/progress data and capability changes; model configuration surfaces relevant review/scan hints. Runtime failures expose task/request details and the real model's process logs.

Tests cover OpenAPI 3.1 discovery/normalization (checkout/install candidates, `GET /openapi.json`, non-3.1 and legacy custom documents rejected), v1 dynamic operation derivation (schema/`operation_source`/`execution`, id rules and collisions, path-derived ids, Studio path alias, body shapes, prefix-based served/upstream-only flags where every `/v1` operation is served and `/health` is not, family routing by native path, drift warnings), dynamic operation schema metadata (raw `$ref` preservation, `oneOf`/`anyOf`/`allOf` field resolution, request-envelope detection, compact SSE event names, 200/first-2xx response schema selection, missing/malformed/cyclic schema degradation), the server model-discovery surface (`fetch_upstream_models` requests all four `/v1/models` flags and returns live entries or `None`, older responses without the fields still parse, `/health` identity subset), the explicit unsupported-version error (no document, no usable `tasks_run`, pre-OpenAPI tag, scanner `scan_error`, activation refusal), table-free `is_native_api_path` acceptance of documented-but-unknown `/v1` paths with proxy routing for such a path, generic execution (upstream task routing, cleared Studio claims, model-contract/request-policy resolution), the structured activation gate, contract endpoint/status fields (`upstream_contract_available`, `contract_error`, the compact `upstream_openapi` summary), compatibility parsing/ceiling, model-spec overrides, typed enums/ranges, profile invalidation, request scope conflicts, instructions policy, package acquisition, file declarations, voice handling, server UI policy, and generic forms. Environment-driven discovery tests can use `AUDIO_CPP_CLI`, `AUDIO_CPP_MODEL`, and `AUDIO_CPP_SOURCE` for a suitable actual runtime/model. There is no environment flag for the contract seam: OpenAPI 3.1 is the only format Studio accepts.

Successful metadata composition does not itself measure audio quality, latency, device support, or every family's runtime correctness. Those outcomes require the applicable engine/model/assets and a successful request on the target machine.
