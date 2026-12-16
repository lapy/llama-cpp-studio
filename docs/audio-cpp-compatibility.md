# audio.cpp engine compatibility

Studio requires every audio.cpp version it installs, scans, or activates to
publish an **OpenAPI 3.1** document with a usable `POST /v1/tasks/run`. There is
no compatibility layer for older engines: a version without that document is
unsupported, its scan fails explicitly, and activation refuses it. This page
documents that hard requirement and the compatibility classification Studio
uses for the OpenAPI-capable release line.

The requirement lives in
[`backend/engines/audio_cpp/integration/composer.py`](../backend/engines/audio_cpp/integration/composer.py)
(`AudioContractUnavailable`, `MINIMUM_OPENAPI_ENGINE_VERSION = "0.9.8"`) and is
enforced by the scanner and the activation gate. The same release line is the
advertised compatibility floor and ceiling in
[`backend/engines/audio_cpp/compatibility.py`](../backend/engines/audio_cpp/compatibility.py):
`MINIMUM_ENGINE_VERSION = VALIDATED_ENGINE_VERSION = "0.9.8"`, the first
OpenAPI-capable release. Earlier releases cannot scan or activate at all; newer
releases must still publish the document but remain outside the validated set
until the ceiling is deliberately bumped (see
[Updating the ceiling](#updating-the-ceiling)).

## Version matrix

| audio.cpp version                    | Status      | Meaning                                                                                                                                                                                                                   |
| ------------------------------------ | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| pre-OpenAPI (below `0.9.8`)          | unsupported | No `app/server/server_contract.json` / `GET /openapi.json`, so there is no usable `POST /v1/tasks/run`. Scan returns `scan_error` and activation is refused; prebuilt installs of these tags fail with the message below. |
| `0.9.8`                              | supported   | The validated minimum/ceiling: publishes the OpenAPI 3.1 contract and `POST /v1/tasks/run`.                                                                                                                               |
| `0.9.9` and newer, OpenAPI 3.1       | unsupported | The document requirement still applies and the version can activate once it publishes one, but the surface is outside the exercised set until the ceiling is bumped.                                                      |
| branch, commit, or local build label | unknown     | Studio cannot map the label to a release. An OpenAPI-capable branch still installs/activates; the classification makes no version claim.                                                                                  |
| no active version                    | unknown     | Nothing is installed/active to classify.                                                                                                                                                                                  |

The scan/activation error is the same actionable message everywhere:

```text
audio.cpp <version> does not publish a usable OpenAPI 3.1 POST /v1/tasks/run; this Studio build requires v0.9.8+ (OpenAPI-capable)
```

"Unsupported" here **does** mean blocked: there is no internal operation-table
fallback, custom `{"operations": [...]}` document, `--describe-server` probe, or
`AUDIO_CPP_UPSTREAM_CONTRACT` opt-in to make an old version work. A prebuilt
tag without the document fails its install; a source checkout without one fails
its scan and cannot be activated. The compatibility classification fields
described below still appear in API responses for OpenAPI-capable releases, but
they never override the hard requirement.

## Linux prebuilt note

Linux prebuilts in the older 0.9.4/0.9.5 line link **glibc 2.43**. The Studio image
is Ubuntu 26.04 (glibc 2.43), where they can execute; on an older host (for example
`ubuntu:24.04`, glibc 2.39) the install preflight rejects the archive and points at a
source build. This is an artifact-toolchain limit, not an engine or Studio shim
regression. Either way, those tags predate the OpenAPI document and remain unsupported for
Studio's contract seam.

## Prebuilt contract acquisition

A release archive ships the binaries, not the source tree, so a prebuilt install fetches
the OpenAPI contract for its **exact release tag** from
`https://raw.githubusercontent.com/<owner>/<repo>/<ref>/app/server/server_contract.json`
and writes it to `<install_dir>/server_contract.json` before the recipe's scan runs. The
scan discovers that file like a checkout's `app/server/server_contract.json`, so a
prebuilt install composes the same v1 contract a source build of the tag provides.
Source checkouts read their own file and never fetch.

The acquisition is not a fallback: prebuilt tags that predate the OpenAPI document (or a
non-GitHub remote, a timeout, a non-200 response, malformed JSON, or an unusable
document) are unsupported. The install fails with the actionable `v0.9.8+` message
instead of activating a version with no contract. A checkout with no known contract file
behaves the same way.

## Upstream movement around the floor

The validated OpenAPI-capable release is `v0.9.8`. Changes that matter to Studio's
integration surface before it:

- **0.9.2** — normalized route aliases and option spellings.
- **0.9.3** — changed `instruct`/`instructions` handling.
- **0.9.4** — malformed request options now return `400` instead of being tolerated.
- **0.9.5** — inline `voice_ref`, `models-root`, and explicit model-variant routing;
  validated end-to-end, including a real CPU inference run.
- **0.9.6–0.9.7** — pre-OpenAPI releases; unsupported by this Studio build.
- **0.9.8** — publishes OpenAPI 3.1 (`app/server/server_contract.json`,
  `GET /openapi.json`) and the `POST /v1/tasks/run` route Studio requires.

Commits after `v0.9.8` on `main` (not yet in a validated release) add
`include_session_params` and `include_spec` to `GET /v1/models`. These are
additive response fields on the same OpenAPI 3.1 contract, so they do not move
Studio's minimum or validated release.

### Update channel

The release channel never advertises a tag that cannot be activated. If the
latest GitHub release has no OpenAPI contract (for example `v0.9.7`), the
check-updates payload reports `update_channel: "branch"`, a `latest_commit` for
`main`, `latest_release: null`, and a `release_skipped` note. Update then builds
the upstream branch instead of rebuilding the unsupported tag. The tracking ref
is persisted as `main`, so subsequent checks stay on the branch channel until an
OpenAPI-capable release is published.

Upstream PR
[0xShug0/audio.cpp#1486](https://github.com/0xShug0/audio.cpp/pull/1486) ships an
OpenAPI 3.1 document at `GET /openapi.json` (source `app/server/server_contract.json`) and
reports `version`/`git`/`git_date` at `/health`. That document is the **only** contract
format Studio accepts. Upstream PR
[0xShug0/audio.cpp#1722](https://github.com/0xShug0/audio.cpp/pull/1722) closes
the machine-readable-contract issue
[0xShug0/audio.cpp#852](https://github.com/0xShug0/audio.cpp/issues/852) by
combining it with per-model discovery on `GET /v1/models`:
`include_session_params=true` returns declared `options.session` rows with enum
presets expanded, and `include_spec=true` returns the complete resolved model
spec (preset references intact) alongside `include_params` and
`include_session_options`. Upstream did **not** implement a separate
`{"operations": [...]}` document; Studio consumes the OpenAPI document as the
server contract and the installed v1 `model_specs` (or `model_spec_override`) as
model metadata. A running server publishes that same metadata through the
`/v1/models` flags, which Studio's integration layer exposes through
`fetch_upstream_models`; `/health` is exposed through `fetch_upstream_health`.

The descriptor is always `audio-cpp.studio-contract/v1` with
`operation_source: "upstream"` and `execution: "generic"`. The emitted operation table is
derived from the normalized document itself: one row per documented path/method with a
stable id, the upstream method/encodings/responses, Studio body shape and `task_defaults`,
and provenance `upstream`. Ids are `tasks_run` for the generic route; otherwise the
`operationId` is stripped of a leading `get_`/`post_`/`put_`/`delete_`/`patch_`, then
`v1_`, then `audio_` (`post_v1_audio_speech` -> `speech`), or derived from the path when no
`operationId` exists (`/v1/experimental/widgets` -> `experimental_widgets`), with a
deterministic `-2`, `-3`, ... suffix on collisions (the generic route always keeps
`tasks_run`; a colliding operation takes the suffix). Body shapes are `tasks-run` for
operations whose documented request schema has a nested `request` field (`tasks_run`,
`tasks_stream`), otherwise derived from the documented request content
(`application/json` -> `openai-json`, `multipart/form-data` -> `multipart-form`,
`application/octet-stream` -> `raw-pcm`, no body -> `none`). There is no Studio
operation table to merge and no custom overlay; operations exist exactly as the
document declares them, and `defaults_keys` is `{"tasks_run": "task_defaults"}`.

A version without a usable `POST /v1/tasks/run` is not a mode switch: composition raises
`AudioContractUnavailable`, the scan stores that message as `scan_error`, and the
activation gate refuses the version. No v0 descriptor, no per-operation
`upstream_available` flags, and no audited `matched`/`missing`/`unknown` counts exist.

Streaming follows the same document. `POST /v1/tasks/stream` is emitted with its
`request_envelope_fields`, `sse_events` (`TaskStreamEvent`, `TaskStreamDone`,
`StreamError`) and `response_schema`; the frontend posts
`{model, request, stream_format:"sse"}` and consumes `task.stream.event`,
`task.stream.done` and `error` frames. Event audio is WAV, so task playback uses
the non-streaming result. Compressed speech output is handled separately by the
engine-agnostic [audio codec shim](audio-codec-shim.md), which streams
Opus/MP3/AAC/FLAC/WebM transcodes of the engine's WAV response on both origins.

Every documented `/v1` operation is `served: true` / `upstream_only: false`: the native
proxy forwards any safe `/v1/...` path by prefix, and `is_native_api_path` never consults
a table, so upstream can add an operation without a Studio row. `/health` remains
`upstream_only: true` / `served: false` because readiness is a separate proxy surface,
not a generic browser route; any non-`/v1` operation is likewise unserved.
`upstream_openapi.transport` reports the document's own `mode: "dynamic"` and
`operation_count`; there are no Studio-table audit counts.

The version executes **generically**: the descriptor carries `execution: "generic"`,
every task declared by the engine's model metadata (`family_tasks` from
`--list-loaders --json` plus `family_contract_tasks` from `model_specs`) routes through
`tasks_run`, and the emitted operation rows carry no `serves_tasks` claims. Family routing
still lists the observed tasks/endpoints and resolves `operation_id`/`studio_path` by
matching the advertised path to a dynamic operation's native path; a path the document
omits leaves those fields out and is reported as drift. The per-model request policy
always resolves `tasks_run` (`/v1/tasks/run`, Studio alias `/audioapi/v1/tasks/run`, body
shape `tasks-run`, `endpoint_provenance: "upstream-generic"`) regardless of
inspect/family/spec endpoint preferences. Observed endpoint preferences are metadata only.

### Per-operation schema metadata (v1)

Besides the transport fields, every v1 dynamic operation row carries five compact
schema-derived fields so the frontend can build the generic request envelope and parse
streamed events without loading the whole document:

| Row field                 | Type          | Meaning                                                                                                                                                                                                                               |
| ------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `request_schema`          | object / null | Raw documented request schema: the `application/json` media type when present, otherwise the first documented media type. `$ref` strings are unchanged; `null` when the operation documents no request body/schema.                   |
| `request_fields`          | string[]      | Sorted, unique top-level property names of the resolved request schema (`$ref` resolved through the normalized component map, `oneOf`/`anyOf` variants unioned, `allOf` members merged). Missing/malformed/cyclic schemas yield `[]`. |
| `request_envelope_fields` | string[]      | Sorted top-level property names of the request-schema variant that declares a `request` property (`tasks_run` -> `NestedRunRequest`, so `["busy_timeout_ms", "model", "request"]`); `[]` when no variant has one.                     |
| `sse_events`              | string[]      | Compact event names from `x-sse-events`, in document order and deduplicated: a `$ref` contributes its last path segment, an inline schema its `title`, otherwise `inline`; `[]` when the operation documents no events.               |
| `response_schema`         | object / null | Raw `200` (or first `2xx`) response schema, preferring `application/json` and otherwise the first media type; `$ref` strings are unchanged and `null` means no successful response content schema.                                    |

Extraction is bounded (four `$ref`/composition levels, cycles never revisited) and degrades
instead of raising. The full referenced component schemas are never inlined on rows: they stay
in the normalized `upstream_openapi.schemas` map, and the descriptor's `operations` (including
this metadata) plus the `upstream_openapi` block remain part of the fingerprint.

## API fields

These fields are additive on the existing responses; no endpoint or existing key changed.

| Field                         | Type          | Meaning                                                                                                                                                                                                                                                        |
| ----------------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `engine_version`              | string / null | Installed version label (`v0.9.8`, `source-main-…`, …).                                                                                                                                                                                                        |
| `validated_through`           | string        | Newest validated release, always `0.9.8` (OpenAPI floor/ceiling).                                                                                                                                                                                              |
| `engine_supported`            | bool / null   | Compatibility classification: `true` for the validated OpenAPI-capable release, `false` outside it, `null` when unknown. It never re-enables a version the OpenAPI seam rejects.                                                                               |
| `engine_compat_note`          | string        | Short human-readable explanation of the classification.                                                                                                                                                                                                        |
| `schema`                      | string        | Contract only. Always `audio-cpp.studio-contract/v1`.                                                                                                                                                                                                          |
| `operation_source`            | string        | Contract only. Always `"upstream"`.                                                                                                                                                                                                                            |
| `execution`                   | string        | Contract only. Always `"generic"`.                                                                                                                                                                                                                             |
| `upstream_contract_available` | bool          | Status only. Whether the active version has a persisted v1 composed contract.                                                                                                                                                                                  |
| `contract_error`              | string / null | Status only. The active version's scan error (including the actionable `v0.9.8+` message) when no v1 contract is available; `null` otherwise.                                                                                                                  |
| `upstream_openapi`            | object / null | Status only. Compact `{schema, path_count, operation_count, schema_hash}` of the normalized OpenAPI contract persisted with the active version's composed contract; `null` before a scan ingests one. Full operations/schemas stay in the contract descriptor. |

On v1 descriptors each element of `operations` carries `request_schema`,
`request_fields`, `request_envelope_fields`, `sse_events`, and `response_schema` (see
[Per-operation schema metadata](#per-operation-schema-metadata-v1)); the full component
schemas remain in `upstream_openapi.schemas`, never on the rows.

Surfaced on:

- `GET /api/engines/audio_cpp/status` — top-level fields, including `upstream_contract_available`, `contract_error`, and the compact `upstream_openapi` summary.
- `GET /api/engines/audio_cpp/audio/contract` — `engine_version` plus the compatibility fields, `schema`/`operation_source`/`execution`, and the full `upstream_openapi` block (operations, referenced component schemas, and `transport.mode: "dynamic"` with the document's `operation_count`). Without a composed contract the endpoint answers `409` with the actionable message; there is no legacy table to fall back to.
- `GET /api/llama-versions` — audio.cpp rows carry the compatibility fields so the
  Engines view can annotate a version before/while it is active.

An unknown version is reported as `engine_supported: null` and never as `false`: "we did
not look" and "we looked and it failed" are different answers.

Contract discovery reads OpenAPI only: it checks the checkout/install candidates
(`app/server/server_contract.json`, or a prebuilt install's `server_contract.json`) and
probes `GET /openapi.json` only when a live base URL is supplied. audio.cpp is the source
of truth for its own transport contract, so discovery has no disable switch, CLI probe,
custom-document path, or `AUDIO_CPP_UPSTREAM_CONTRACT` flag. A version with no usable
document never yields a descriptor: scanning stores the actionable `v0.9.8+` error,
status reports `upstream_contract_available: false` with `contract_error`, and activation
refuses it. A found document contributes the normalized `upstream_openapi` block
(operations with parameters, request/response content and SSE schemas, the referenced
component schemas, a `schema_hash`, and the document's own operation count). It is part
of the descriptor fingerprint and is persisted with the composed contract; status only
reports its compact summary. The emitted operation table is always the document's
`/health` + `/v1` operations with `execution: "generic"` and no `serves_tasks` claims;
there is no internal operation table either (only the OpenAPI descriptor supplies
operation semantics), no custom overlay, and no per-operation
`upstream_available` flag.

## Installing an OpenAPI-capable engine from source

When a release prebuilt does not run on the host (for example the glibc 2.43 artifacts on
`ubuntu:24.04`), build the release from source instead:

1. Open **Engines**, select audio.cpp, and set the tracking ref to an OpenAPI-capable
   release tag (`v0.9.8` or newer) or to the branch/commit under test in Build settings.
   Older releases used the legacy `release-X.Y[.Z]` tag form; Studio still recognizes the
   spelling, but such tags predate the OpenAPI document and cannot be activated. Current
   upstream tags are `vX.Y.Z`.
2. Build from source (the same release tag registers under its tag name whether it came
   from a prebuilt or a source build).
3. Activate the new version and run the parameter scan. The scan composes the v1 contract
   from the checkout's `app/server/server_contract.json`; a checkout without it fails with
   the actionable `v0.9.8+` message. The status payload reports the compatibility
   classification independently.

The API equivalents are `PUT /api/engines/audio_cpp/build-settings` followed by
`POST /api/engines/audio_cpp/install-source` with `source_ref` and `source_ref_type: "release"`.
Source builds still need the host toolchain/CMake setup described in
[audio.cpp contract, discovery, and transport](audio-cpp-discovery.md#build-configuration-contract);
Studio's supported runtime backends remain CPU and CUDA.

## What "unknown" means

A bare branch, commit SHA, or local build label has no release version Studio can compare
against the ceiling. Studio reports `engine_supported: null` and a note; it does not guess
that a branch tip is newer or older than 0.9.8, and it does not downgrade it to
unsupported. The OpenAPI requirement is independent: an OpenAPI-capable branch still
scans and activates, while a branch without the document fails its scan. If you want a
branch under test to count as validated, exercise it and record the release it
corresponds to.

## Updating the ceiling

1. Install and activate the candidate release on a host with the target libc/toolkit.
2. Exercise version scan (`--list-loaders --json` plus the OpenAPI 3.1 document), model
   inspect/help, one request per task family you intend to claim, the audio workspace
   forms, `/health` build identity, and live `/v1/models` discovery
   (`include_params`, `include_session_params`, `include_spec`) against a running
   server.
3. Update `VALIDATED_ENGINE_VERSION` in `backend/engines/audio_cpp/compatibility.py`.
4. Update this matrix, the pinned constant test in
   `backend/tests/test_audio_cpp_compatibility.py`, and any stale wording in
   [the discovery guide](audio-cpp-discovery.md).
5. Keep the status/contract fields and the non-blocking compatibility classification unchanged.

## Related

- [audio.cpp contract, discovery, and transport](audio-cpp-discovery.md)
- [0xShug0/audio.cpp#1486](https://github.com/0xShug0/audio.cpp/pull/1486)
- [0xShug0/audio.cpp#1722](https://github.com/0xShug0/audio.cpp/pull/1722)
- [0xShug0/audio.cpp#852](https://github.com/0xShug0/audio.cpp/issues/852)
