# Studio API reference

The management API runs on the Studio application origin: `http://localhost:8080` in the default production/container setup and `http://localhost:8081` during local development. The native inference origin uses port `2000` by default. These origins have separate request authorization roles.

The management route and schema tables below describe the checked-in [OpenAPI document](../frontend/src/api/openapi.json). Interactive documentation is served at `/docs`; `/openapi.json` exposes the running application's schema. The inference proxy is a separate ASGI application, so its forwarded engine routes are described separately here.

## Authorization and request conventions

- Local management mode checks trusted local/container-bridge access. Remote mode accepts the management bearer token or an authenticated browser session with its CSRF policy.
- Inference clients use an inference key and its model/scope/quota policy. `Authorization: Bearer …` is the usual client header. The proxy also accepts `X-API-Key` and Basic-password credentials. GET/HEAD UI navigation can use `key` or `api_key` query credentials and a scoped UI cookie; explicit header credentials take precedence.
- JSON requests use `Content-Type: application/json`. Upload routes use their declared multipart content type.
- Catalog IDs in path segments require URL encoding when they contain slashes or other reserved characters. Runtime/API IDs belong in inference request fields or the relevant proxy model path.
- An operation/task ID identifies work and its progress. An idempotency key identifies a deliberate runtime-apply intent. A revision token identifies reviewed state; these values have different purposes.
- Free-form object endpoints validate additional fields in their route/service implementation. The feature examples below document the principal object contracts that the OpenAPI schema represents as a generic object.

## Native inference interface

| Route                    | Behavior                                                            |
| ------------------------ | ------------------------------------------------------------------- |
| `GET /health`            | Listener health endpoint.                                           |
| `GET /v1/models`         | OpenAI-style model catalog with accessible exposed aliases.         |
| `GET /v1/models/{model}` | OpenAI-style single-model lookup by proxy id, catalog id or alias.  |
| `GET /models`            | Catalog endpoint.                                                   |
| `GET /version`           | vLLM-compatible version discovery; a running engine's answer wins.  |
| `GET /props`             | llama.cpp-compatible server properties; engine answer or fallback.  |
| `GET /v1/props`          | Versioned llama.cpp-compatible server properties.                   |
| `GET /api/tags`          | Ollama-compatible model list.                                       |
| `POST /api/show`         | Ollama-compatible model details (`name` or `model`).                |
| `GET /api/v1/models`     | LM Studio-compatible model list and loaded-instance metadata.       |
| `GET /running`           | Object containing the visible running-model list.                   |
| `/v1/chat/completions`   | Forward the compatible chat request to the resolved engine.         |
| `/v1/completions`        | Forward a compatible text-completion request.                       |
| `/v1/responses`          | Forward a compatible Responses request when the engine provides it. |
| `/v1/embeddings`         | Forward a compatible embedding request.                             |
| `/v1/audio/…`            | Forward the selected engine's supported audio routes.               |
| `/audioapi/v1/tasks/run` | Dispatch a compatible generic audio-task request.                   |
| `/v1/images/generations`  | OpenAI-style image generation: enqueue a media job when the model selects a media task handler, otherwise plain-forward to the serving engine. |
| `/v1/videos/generations`  | OpenAI-style video generation: enqueue a media job when the model selects a media task handler, otherwise plain-forward to the serving engine. |
| `POST /v1/videos`          | OpenAI-style asynchronous video job creation for a task-generation model: enqueue and return a `Video` object; otherwise plain-forward. |
| `GET /v1/videos`           | List recent video jobs accessible to the inference key.                         |
| `GET /v1/videos/{id}`      | Retrieve a video job's status and progress.                                     |
| `GET`/`HEAD /v1/videos/{id}/content` | Download the completed MP4 (`variant=video`; HTTP Range supported).      |
| `POST /v1/videos/{id}/cancel` | Studio extension: cancel an active video job.                                |
| `DELETE /v1/videos/{id}`   | Delete a terminal video job and its stored files.                               |
| `/upstream/{model}/…`    | Forward a concrete model-scoped engine API path.                    |
| `/ui/{model}/…`          | Model-scoped engine UI transport with its authorization policy.     |
| `/v/…`                   | Forward a versionless path after route-prefix rewriting.            |

Forwarded engine paths retain their engine-specific method, body, and response contracts. An entry here describes routing capability, not universal endpoint support across all engines. Streaming forwards upstream chunks with cancellation and backpressure. JSON/SSE usage observation is separate from the forwarded response bytes.

The server-wide discovery routes (`/version`, `/props`, `/v1/props`, `/api/tags`, `/api/show`, `/api/v1/models`, `/v1/models/{model}`) do not identify a model in their path. Studio renders them from the accessible catalog so discovery probes never cold-start an engine. For `/version`, `/props` and `/v1/props`, an already-running engine's answer is preferred; a 404/405 or non-JSON reply falls back to the synthesized compatibility shape. `/api/tags`, `/api/show`, `/api/v1/models` and `/v1/models/{model}` are always Studio-owned catalog views. Listing routes require the `models:read` scope and remain subject to a key's model restrictions.

The Studio management API supplies proxy administration: lifecycle, per-model unload/preload/reload, logs, request history, and key policy. Inference keys do not grant these management actions. Model listing and running-model visibility respect the requesting key's restrictions.

### OpenAI-style image and video generation

`POST /v1/images/generations` and `POST /v1/videos/generations` are available on both the
native inference origin (`:2000`) and the Studio management origin (`:8080` / `:8081`). The
management origin forwards these paths to the native proxy, so model routing and task logic
live once; inbound `/v1` authorization follows the existing management-origin rules. The
request must resolve its `model` as usual; inference-key scope/model restrictions are
checked before deciding whether to handle or forward the request.

A model's configuration can select a separate one-shot **media task handler** engine: an
engine that declares `one_shot_jobs` (currently `1catrt`). These model-level fields sit
beside the unchanged serving `engine`/`engines` selection:

| Field | Meaning |
| --- | --- |
| `media_task_handler` | Handler engine id, or `""`/absent to plain-forward both endpoints untouched to the serving engine (the default). |
| `media_task_presets` | Optional `{kind: preset_id}` override, for example `{"video": "minimax_h3_ref2va_turbo8", "image": "minimax_h3_image"}`. Defaults to the first declared preset for that kind on the selected handler. |
| `media_task_gpu_profiles` | Optional `{kind: gpu_profile_id}` override, for example `{"video": "v100_tp4"}`. Defaults to the first allowed profile of the resolved preset. |
| `media_task_defaults` | Optional parameter-name/value map of default generation parameters for the resolved preset (for example `{"duration": 8, "steps": 6}`, or for image `{"nvfp4_dit": true, "nvfp4_text": true}`). Validated against the selected preset at save time. |
| `media_task_reference_limit` | Optional non-negative integer, no greater than the resolved preset's maximum; caps `ref_asset_ids` for this model. |

`GET /api/engines` marks handler candidates with `media_task_handler: true` and lists
`media_task_kinds: [{id, label, endpoint, presets: [{id, label}], gpu_profiles: [{id, label}]}]`.
The current 1CatRT handler has one video preset (`minimax_h3_ref2va_turbo8`) and two image
presets: `minimax_h3_image` (INT8, the first/default image preset) and
`minimax_h3_image_nvfp4` (NVFP4 diffusion + AWQ text encoder; preset defaults
`nvfp4_dit: true`, `nvfp4_text: true`).
The model configuration's **Overview → Media tasks** area uses this metadata for the **Media
task handler** selector (None = forward) and the per-kind preset and GPU-profile selectors.
Selecting the same engine for serving and as handler is allowed (for example 1CatRT for
both); selecting another engine as the handler leaves the serving engine and its launch
unchanged.

**With a handler selected**, the request is translated into a normal media job and the call
waits for that job to reach a terminal state:

| Request field | Mapping |
| --- | --- |
| `model` | Resolves the model as usual; its `media_task_handler` selects the handler. |
| `prompt` | Required non-empty string, capped by the preset prompt `max_length`; no NUL bytes. |
| manifest parameters | Image: `size`, `seed`, `literal_prompt`. Video: `aspect_ratio`, `megapixels`, `duration`, `steps`, `sol_vae`. Explicit values win; omitted values use `media_task_defaults`, then preset defaults. |
| aliases | Video `seconds` → `duration` when `duration` is absent; video `size: WxH` → the matching declared `aspect_ratio` when `aspect_ratio` is absent (exact or near-exact ratio; an unmatched size is ignored). |
| `ref_asset_ids` | Optional uploaded reference asset ids where the preset accepts them (video for the current 1CatRT manifest); capped by `media_task_reference_limit` when configured. |
| `n` | Must be 1; a larger integer is rejected with `400` `media_task_n_unsupported`, and a non-positive/non-integer value with `400` `media_task_invalid_request`. |
| `response_format` | `url` (default) or `b64_json`. |

Only declared manifest parameters and the aliases above reach the job; other body fields are
ignored. Reference images must first be uploaded through `POST /api/media/assets`; the
generation request accepts only their content-addressed `ref_asset_ids`, never paths or
URLs.

The `200` response is OpenAI-shaped plus job identity and verified media metadata:

```json
{
  "created": 1767000000,
  "data": [{"url": "/api/media/artifacts/<job_id>"}],
  "model": "REQUESTED_MODEL",
  "job_id": "<job_id>",
  "media_meta": {"width": 1344, "height": 768, "duration": 5.0, "audio_sample_rate": 32000}
}
```

`created` is Unix seconds, `model` echoes the requested model name, and `data` has one
entry. With `response_format: "b64_json"`, `data[0]` is `{"b64_json": "<base64>"}` (the
artifact bytes) instead of a `url`. A `url` is relative to the Studio management origin:
prefix it with that origin (for example `http://localhost:8080`); callers that need a
self-contained response can request `b64_json`.

The call is synchronous — it is not an SSE or polling API. It enqueues the job, waits for a
terminal state, and returns; the wait is the handler's manifest timeout plus 60 s of
headroom (3660 s for 1CatRT). Progress and logs remain visible in the Media workspace and
through `GET /api/media/jobs/{job_id}`; the job is a normal row in the durable queue and may
be cancelled there.

Handler-path errors:

| Status | Code | Meaning |
| --- | --- | --- |
| `400` | `media_task_invalid_request` | Invalid JSON/body, prompt, `response_format`, or non-positive/non-integer `n`. |
| `400` | `media_task_n_unsupported` | Integer `n` is greater than 1. |
| `422` | `media_task_invalid_request` | Manifest parameter or reference validation failed during job creation (for example an out-of-enum `size`, a bounds violation, an unknown reference asset, or references a preset does not accept). |
| `502` | `media_task_failed` | The job failed or was cancelled, the artifact could not be read, or job creation failed; includes `job_id` whenever a job exists and the error text. |
| `503` | `media_task_misconfigured` | The handler, kind, preset or GPU profile is stale/invalid for the model; `detail` carries `model_id`, `handler`, `kind` and `reason`. |
| `503` | `media_task_unavailable` | The handler engine capability is not ready (for example 1CatRT 2.1.0 / unsupported ABI / healthy-doctor checks failed); `detail` carries the capability report. |
| `504` | `media_task_timeout` | The job did not finish within the manifest timeout + 60 s; includes `job_id` and `detail: {status, timeout_seconds}`. |

Handler errors keep the proxy's existing envelope, not OpenAI's nested `error` object:

```json
{
  "error": "Media task handler is misconfigured for model 'MODEL_ID': ...",
  "code": "media_task_misconfigured",
  "detail": {"model_id": "MODEL_ID", "handler": "1catrt", "kind": "video", "reason": "..."}
}
```

`detail` is omitted for simple validation messages and `job_id` is added whenever a job
exists.

**With no handler selected** (`media_task_handler` empty or absent), both paths take the
native proxy's existing plain-forward path unchanged: the request is forwarded to the
serving engine so native image/video generation endpoints (for example SGLang's) keep
working, and no media job is created. The management-origin routes use the same handler.

**Real-hardware check (2026-12-28, 4× V100 TP4, 1CatRT 2.1.0).** Management-origin image
(`size: "1024x1024"`, `n: 1`, `response_format: "url"`) returned `200` in 34.75 s (PNG
1,607,724 B); native-origin image (`url`) returned `200` in 33.79 s (2,023,547 B).
Management-origin video (`seconds: 3`, `size: "864x480"`, `megapixels: 0.4`, `steps: 8`,
`response_format: "b64_json"`) returned `200` in 67.66 s (valid MP4 1,999,490 B; 864×480,
3.042 s, 24 fps, H.264 + AAC 32 kHz stereo). These are smoke results, not an exhaustive
matrix; see the [validation boundary](media-job-runner-validation.md#real-hardware-validation-2026-12-28).

### OpenAI-style asynchronous video jobs

When a model selects a media task handler for the video kind, Studio also exposes the
OpenAI-style asynchronous Videos API on both origins. It is separate from the synchronous
`POST /v1/videos/generations` endpoint above: `POST /v1/videos` returns a job object
immediately, the job runs in the normal Media queue, and clients poll until it completes.

| Method & path | Contract |
| --- | --- |
| `POST /v1/videos` | Body: `model`, `prompt`, optional `seconds`, `size`, `ref_asset_ids` and declared video manifest parameters. Creates the media job immediately and returns `200` with a `Video` object. No waiting. Plain-forward when the model has no handler. |
| `GET /v1/videos` | Lists video jobs visible to the key, newest first by default. Query: `limit` (0–100, default 20), `order` (`asc`/`desc`), `after` (cursor id). Returns `{object: "list", data: [Video], first_id, last_id, has_more}`. |
| `GET /v1/videos/{id}` | Returns the current `Video` object. Unknown, non-video or inaccessible ids return `404`. |
| `GET`/`HEAD /v1/videos/{id}/content` | Streams the completed MP4 with `Content-Type: video/mp4` and HTTP Range support. Only `variant=video` is available; content before completion returns `409 video_not_ready`. |
| `POST /v1/videos/{id}/cancel` | Cancels a queued/active job and returns the updated `Video` object. This is a Studio extension, not part of OpenAI's API. |
| `DELETE /v1/videos/{id}` | Deletes a **terminal** job and its stored files; returns `{id, object: "video.deleted", deleted: true}`. An active job returns `409 video_not_terminal` (cancel first). |

`POST /v1/videos` uses the same request mapping as the synchronous endpoints: `prompt` is
required; `seconds` maps to the declared `duration`; a video `size: WxH` maps to the matching
declared `aspect_ratio` (exact or near-exact; unmatched sizes are ignored); declared manifest
parameters may also be supplied directly; `ref_asset_ids` attaches uploaded reference images.
`input_reference` (multipart base64 data URL/file id) is not supported by this task-generation
model; upload reference images through `POST /api/media/assets` and pass their ids in
`ref_asset_ids`. `n` must be 1. Other body fields are ignored.

A `Video` object follows the OpenAI shape with additive Studio fields:

```json
{
  "id": "<job_id>",
  "object": "video",
  "model": "TASK_GENERATION_MODEL_ID",
  "status": "queued",
  "progress": 0,
  "created_at": 1767000000,
  "completed_at": null,
  "seconds": "5",
  "size": "",
  "prompt": "A teal kite rises over a misty lake",
  "error": null,
  "job_id": "<job_id>",
  "media_meta": null,
  "artifact_url": null
}
```

Status mapping: Media `queued` → `queued`; `evicting_gpus`/`running`/`postprocessing` →
`in_progress`; `completed` → `completed`; `failed` and `cancelled` → `failed` (a cancelled job
has `error.code: "cancelled"`). `progress` is approximate: 0 while queued, 5 while loading,
95 during muxing/postprocessing, 100 when complete, or the real `step / total_steps` ratio when
the engine reports one (the current H3 video pipeline reports no per-step progress).
`seconds` is the resolved duration; `size` is the actual `WIDTHxHEIGHT` once `media_meta` is
available and is an empty string before completion. `model` is the canonical
task-generation model id. `error`, when set, is `{code, message, type}`.

**Access and isolation.** The job is linked to the task-generation model whose handler and
video preset produced it. `GET`/content/cancel/delete require an inference key allowed to use
that model; a scoped key that cannot use the model receives `404` (or `403` when creating),
and `GET /v1/videos` only lists jobs for models the key may use. Internal service credentials
are treated as unrestricted as elsewhere in the proxy.

**Errors.** Async video routes use the OpenAI nested envelope
`{"error": {"message", "type", "code", "param"}}` (plus `job_id` where relevant), unlike the
flat `{error, code, detail?, job_id?}` envelope of the synchronous media-task endpoints.
Creation errors include `400 media_task_invalid_request`, `400 unsupported_input_reference`,
`422 media_task_invalid_request` (manifest validation), `503 media_task_misconfigured` /
`media_task_unavailable`, and `502 media_task_failed`. Read/cancel/delete errors include
`404 video_not_found`, `409 video_not_ready`, `409 video_not_terminal`, `409
video_not_cancelled` and `404 unsupported_video_operation` (edits/extensions/remix/characters
are not offered). The `/v1/videos` routes are listed in OpenAPI on the management origin; the
same paths exist on the native inference origin `:2000`.

**Media-only task models.** A model with task-generation metadata is for media routing only
and is never started as a serving engine. Calling a normal serving route such as
`/v1/chat/completions` with such a model returns `400` with code
`task_generation_model_requires_media_endpoint` before any launch is attempted. Use Media, the
OpenAI image routes, `/v1/videos/generations`, or `/v1/videos`.

## Common management workflows

### Save model configuration

`PUT /api/models/{model_id}/config` accepts the selected engine and engine sections. This example is a configuration object for a GGUF engine; parameter support follows the scanned catalog:

```json
{
  "engine": "llama_cpp",
  "model_alias": "assistant",
  "swap_aliases": ["chat"],
  "set_params_by_id": [
    {
      "sub_id": "no-thinking",
      "params": {
        "chat_template_kwargs.enable_thinking": false,
        "thinking_effort": "low"
      }
    }
  ],
  "engines": {
    "llama_cpp": {
      "ctx_size": 8192,
      "runtime_env": { "CUDA_VISIBLE_DEVICES": "0,1" },
      "runtime_env_unset": []
    }
  }
}
```

`model_alias`, `swap_aliases`, and `set_params_by_id` are model-level fields
beside `engine` and `engines`; they apply regardless of the selected engine.
Older rows that stored these fields inside engine sections are read from the
active engine section and saved in the model-level shape on the next write.
Legacy names inside submitted engine sections are accepted and hoisted.

Three optional model-level fields configure one-shot media routing without changing the
serving engine: `media_task_handler` (handler engine id; `""` or absent keeps plain
forwarding of `/v1/images/generations` and `/v1/videos/generations` to the serving engine),
and the optional `media_task_presets` / `media_task_gpu_profiles` maps keyed by kind. For
example:

```json
{
  "engine": "sglang",
  "media_task_handler": "1catrt",
  "media_task_presets": {
    "image": "minimax_h3_image",
    "video": "minimax_h3_ref2va_turbo8"
  },
  "media_task_gpu_profiles": {
    "image": "v100_tp2",
    "video": "v100_tp4"
  }
}
```

Task-generation models installed from Model Search's **Media weights** entries are ordinary
library records with `task_generation: {managed: true, engine_id, catalog_id, preset_id,
kind, task, model_path, components, files}` and a pre-populated config of the fields above.
The curated catalog currently exposes three recipes: H3 Ref2VA Turbo 8 video, H3 Image
INT8 and H3 Image NVFP4. `model_path`, pinned files and profile defaults are catalog data;
see [1Cat media catalog sync](1cat-media-catalog-sync.md) for provenance and the upstream
sync procedure.
Their Model Config page exposes a **Task generation** section instead of serving Runtime/
Launch tabs. Example additions for a downloaded video task model:

```json
{
  "media_task_handler": "1catrt",
  "media_task_presets": {"video": "minimax_h3_ref2va_turbo8"},
  "media_task_gpu_profiles": {"video": "v100_tp4"},
  "media_task_defaults": {"duration": 8, "aspect_ratio": "9:16"},
  "media_task_reference_limit": 4
}
```

Only engines declaring `one_shot_jobs` can be selected as the handler (currently `1catrt`).
The serving `engine`/`engines` selection stays independent, so a model can serve text on one
engine and use 1CatRT for media; the handler runs the preset's server-side model path and
does not require handler/serving-engine compatibility. See
[OpenAI-style image and video generation](#openai-style-image-and-video-generation).

Setting `media_task_handler` to `""` (or clearing it) returns the model to plain forwarding
and removes the override maps. Changing to a different handler without supplying new maps
drops the previous handler's maps; an explicit empty map clears one. Invalid handler, preset
or GPU-profile selections are rejected when the configuration is saved.

Save records desired model configuration. Engine launch changes use the runtime plan/apply flow. API aliases and request presets participate in live native routing. See [model identity and aliases](features.md#model-identity-and-aliases).

### Review and apply a launch revision

1. Read `GET /api/runtime/pending`.
2. Find the model's `catalog_id`, desired/published revision values, action, and reasons.
3. Submit `POST /api/models/{model_id}/runtime/apply` with mode and a unique intent key.
4. Follow the returned result/operation and its model-scoped operation endpoint when applicable.

```json
{
  "mode": "restart_now",
  "idempotency_key": "example-unique-apply-intent",
  "expected_desired_revision": "DESIRED_REVISION_FROM_PLAN",
  "expected_published_revision": "PUBLISHED_REVISION_FROM_PLAN"
}
```

`mode` accepts `restart_now` or `next_start`. An expected published revision can be `null` to assert that no published pointer exists. An omitted expectation does not make that assertion. The plan action `publish_next_start` corresponds to API mode `next_start`.

Batch publication uses `POST /api/runtime/apply-launch`:

```json
{
  "mode": "next_start",
  "models": [
    {
      "catalog_id": "MODEL_CATALOG_ID",
      "idempotency_key": "example-unique-model-intent",
      "expected_desired_revision": "DESIRED_REVISION_FROM_PLAN",
      "expected_published_revision": null
    }
  ]
}
```

Batch entries run sequentially; the result includes `results` and `stopped_early`. A failed entry stops subsequent work. A matching idempotency intent returns its recorded result; conflicting intent content receives a conflict response.

### Configure live routing and serving limits

`GET /api/proxy` returns settings, observed runtime/process state, traffic summary, and network information. `PUT /api/proxy/settings` accepts the `ProxySettingsBody` schema. Supply the desired complete settings object: omitted fields receive that schema's defaults.

```json
{
  "proxy_port": 2000,
  "allow_anonymous": true,
  "default_model": "balanced",
  "routing_aliases": {
    "balanced": ["assistant:thinking", "assistant:no-thinking"]
  },
  "queue_timeout_seconds": 30,
  "max_queue_size": 100,
  "max_connections": 200,
  "max_keepalive_connections": 40
}
```

The response identifies `applied_live_fields`, `routing_revision`, and `restart_required`. Default model, routing aliases, and access-policy publication apply live. Serving/listener changes require the lifecycle action `restart` or `apply`. Available lifecycle actions are `start`, `stop`, `restart`, and `apply`.

### Create or edit an inference key

`POST /api/inference/keys` accepts:

```json
{
  "name": "Desktop client",
  "models": ["MODEL_RUNTIME_ID"],
  "scopes": ["inference", "models:read"],
  "token_accounting": "auto",
  "rate_limit_per_minute": 60,
  "input_tokens_per_minute": 20000,
  "output_tokens_per_minute": 10000,
  "daily_token_budget": 200000,
  "monthly_token_budget": 3000000,
  "max_output_tokens": 2048,
  "max_concurrent_requests": 2
}
```

`name` is required and has a 120-character bound. `expires_at` is an optional expiry value. Omitted/empty model restrictions mean unrestricted model selection within the key's scopes. Default scopes contain `inference`. `token_accounting` is `auto` or `exact`. Optional policy limits use their validated positive bounds; omit a limit when it is not required.

| Policy input                           | Accepted form                                                                              |
| -------------------------------------- | ------------------------------------------------------------------------------------------ |
| `name`                                 | Non-empty string, at most 120 characters.                                                  |
| `models`                               | Array of exposed/model IDs; empty or omitted means no model-list restriction.              |
| `scopes`                               | Non-empty array using `inference` and/or `models:read`; creation defaults to `inference`.  |
| `expires_at`                           | Optional parseable expiry timestamp.                                                       |
| `rate_limit_per_minute`                | Optional positive integer; creation uses a 1–1,000,000 bound.                              |
| Token/budget/output/concurrency limits | Positive integer or `null`; shared policy validation caps supplied integer limits at 10Â¹Â². |
| `token_accounting`                     | `auto` or `exact`.                                                                         |

Creation returns metadata and `key`, the secret. Listing returns key metadata and usage. `PATCH /api/inference/keys/{key_id}` updates the permitted policy fields. Rotate returns a usable secret for that key identity; revoke removes the key. See [client policies](proxy-operations.md#client-policies-and-accounting) for admission and settlement semantics.

### Preview and apply a portable restore

`GET /api/config-backup` returns the schema-1 portable configuration document. Restore requests contain `backup`, `decisions`, and `mapping`. Preview returns a plan ID and relevant document revisions. Apply also includes that `plan_id`.

```json
{
  "backup": {
    "schema_version": 1,
    "kind": "llama-cpp-studio-config-backup",
    "application_version": "VERSION",
    "preferences": {},
    "models": [],
    "templates": []
  },
  "decisions": {},
  "mapping": {}
}
```

Use the actual exported document as `backup`; its `limits` and item structure define the portable payload. Decisions use the preview's identifiers and its keep/add/replace/skip choices. Unresolved references require a mapping or skip choice. A response with an uncertain apply outcome uses reconciliation/refresh before another mutation.

### Restore one history item

`POST /api/config-history/{entry_id}/restore` accepts a supported `kind` of `preference`, `model`, or `template`, the target `item_id`, and the `expected_revision` from the diff response. The operation restores saved configuration only.

### Run a local benchmark

```json
{
  "model_id": "MODEL_CATALOG_ID",
  "prompt": "Reply with a short description of the sky.",
  "max_tokens": 64
}
```

Submit to `POST /api/benchmarks/run` for a running compatible model. Read results with `GET /api/benchmarks/{model_id}`. The result records configuration identity, output preview, latency, throughput when available, and observed GPU memory.

### Run a media job

Media jobs are one-shot CLI runs on exclusively leased GPUs. They are created through this
management API or the Media workspace, or by the OpenAI-style generation endpoints described
above; for the current `1catrt` manifest they are `onecat video` and `onecat image`. A job
is durable: `queued → evicting_gpus → running → postprocessing → completed | failed | cancelled`.
One job runs at a time; later submissions wait in `queued` and are claimed
oldest-first.

1. `GET /api/media/presets[?refresh=true]` returns engine capability checks, presets,
   parameter descriptors and GPU profiles. `?refresh=true` re-probes after installing or
   activating a build; otherwise the per-process probe cache is used.
2. `POST /api/media/assets` uploads an optional reference image as multipart field `file`
   (PNG/JPEG/WebP by magic bytes, ≤ 20 MiB). The response `asset_id` is the first 32 hex
   digits of the SHA-256; identical uploads are deduplicated. Uploads are never accepted as
   filesystem paths by a job request.
3. `POST /api/media/jobs` validates the preset, GPU profile, prompt, reference ids and
   manifest bounds, then returns `202` with the newly `queued` job. Video example:

```json
{
  "preset_id": "minimax_h3_ref2va_turbo8",
  "gpu_profile": "v100_tp4",
  "prompt": "<Picture 1> walking down a rainy neon street at night",
  "ref_asset_ids": ["0123456789abcdef0123456789abcdef"],
  "params": {
    "aspect_ratio": "16:9",
    "megapixels": 0.5,
    "duration": 5,
    "steps": 8,
    "sol_vae": true
  }
}
```

For the image preset use `preset_id: "minimax_h3_image"` and its `size`, `seed` and
`literal_prompt` parameters. Manifest parameter keys may instead be supplied as top-level
fields beside `params`; explicit `params` wins on a conflict. Unknown parameter keys are
rejected, not ignored.

4. Observe with `GET /api/media/jobs/{id}` and `GET /api/media/jobs/{id}/events` (SSE,
   below). Cancel a queued job immediately with `POST /api/media/jobs/{id}/cancel`; an active
   job is cancelled through the worker's SIGTERM → 5 s → SIGKILL process-group path.
5. Fetch with `GET` or `HEAD /api/media/artifacts/{id}` once `status == "completed"` and
   `artifact_url` is populated. The route returns a `FileResponse`, so standard `Range`
   requests get `206 Partial Content` for video scrubbing.

**Presets payload.** `GET /api/media/presets` returns `200`:

| Object | Fields |
| --- | --- |
| top level | `ready` (true when any engine capability is ready), `capabilities[]`, `presets[]`, `gpu_profiles[]`, `generated_at` |
| capability | `engine_id`, `engine_label`, `ready`, `probed_at`, `checks[{id, label, status, detail}]`, `binary_path`, `timeout`, `error` |
| preset | `id`, `label`, `description`, `kind`, `kind_label`, `engine_id`, `engine_label`, `subcommand`, `defaults`, `params[]`, `allowed_gpu_profiles`, `max_reference_images`, `prompt{label, required, max_length, placeholder}`, `output{mode, artifact, mime_type, media_kind, pattern}`, `stages[{id, label}]` |
| parameter | `key`, `label`, `type` (`enum`, `integer`, `number`, `boolean`, `string`), `default`, `choices`, `min`, `max`, `step`, `description`, `placeholder`, `unit` |
| GPU profile | `id`, `label`, `engine_id`, `devices`, `flags`, `safety_floor_mib`, `evicts` (resident model ids this profile would stop), `leased` (an overlapping lease is active) |

Capability check ids are `active_install` or `binary` when the install is unusable, the
manifest probe ids (`version`, `doctor` for 1CatRT), and `help:<kind>` for each kind's CLI
scan. Check `status` is `ok` or `failed`; failed checks carry the reason in `detail`.
`leased` does not reject the profile: jobs still queue and wait for the lease.

**Job payload.** The `202` create response, `GET /api/media/jobs/{id}` and the `done` event
share one job shape:

| Field | Meaning |
| --- | --- |
| `id` | 32-char lowercase UUID hex; used in job, event and artifact paths. |
| `kind`, `preset_id`, `engine_id`, `gpu_profile`, `gpu_profile_label` | Resolved manifest identity. |
| `status` | `queued`, `evicting_gpus`, `running`, `postprocessing`, `completed`, `failed` or `cancelled`. |
| `params`, `params_json` | Parsed and raw resolved payload: `prompt`, `ref_asset_ids` and every manifest parameter value. |
| `progress`, `progress_json` | Latest progress (`stage`, `step`, `total_steps`, `elapsed_s`, `message`; the parser may add `updated_at`) and its raw column. |
| `pid`, `pgid` | CLI process and process-group ids once spawned; `null` before. |
| `artifact_path` | Path relative to the media root, for example `jobs/<id>/output.mp4`; `null` until completion. |
| `artifact_url` | `/api/media/artifacts/<id>` when an artifact is recorded; otherwise `null`. |
| `media_meta`, `media_meta_json` | Verified artifact metadata (below) and its raw column; `null` until completion. |
| `error` | Failure/cancel text; `null` on success. Interrupted rows use `Gateway restarted during execution`; graceful shutdown uses `Studio shut down during execution`. |
| `created_at`, `started_at`, `finished_at` | UTC ISO timestamps; `started_at` is set when the worker claims the job. |
| `events_url` | `/api/media/jobs/<id>/events`. |

`media_meta` for video contains `width`, `height`, `fps`, `duration`, `audio_sample_rate`,
`has_audio`, `video_codec`, `audio_codec`, `container` and `size_bytes` from `ffprobe`. For
image it contains `width`, `height`, `format`, `mime_type` and `size_bytes` (plus null/empty
audio fields). `progress.stage` is a manifest stage id (`loading`, `encoding`, `denoise`,
`sol_vae_decode`, `muxing`, `saving`), a lifecycle stage (`evicting_gpus`, `postprocessing`,
`completed`, `failed`, `cancelled`), or empty before the worker starts.

**SSE stream.** `GET /api/media/jobs/{id}/events` returns `200`
`text/event-stream` with `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`
and newline-delimited named events. `404` is returned before the stream starts when the job
does not exist.

| Event | Data | Notes |
| --- | --- | --- |
| `snapshot` | `{job, progress, logs, done}` | First event on every connection. `done` is a boolean; `logs` is an array of `{seq, line, ts}` entries (up to the last 500). |
| `log` | `{seq, line, ts}` | One merged stdout/stderr line; the sequence number is also sent as the SSE `id`. |
| `progress` | `{stage, step, total_steps, elapsed_s, message, ...}` | Latest progress snapshot whenever a rule or lifecycle stage advances. |
| `status` | `{status, ...}` | Status payload defined by the event hub; the current runner reports lifecycle through `progress` and the job row. |
| `done` | Full job document | Terminal event; the stream closes afterwards. |

A terminal job replays its stored log tail in `snapshot` (`done: true`), then sends `done`
and closes. A live stream sends `: keepalive` comment lines after 15 s of inactivity. A
reconnect opens a fresh snapshot; the stream does not resume from `Last-Event-ID`.

**Asset payloads.** `POST /api/media/assets` returns `200`
`{asset_id, url, sha256, mime_type, size, filename}`: `sha256` is the full digest, `url` is
`/api/media/assets/<asset_id>`, and `filename` is the stored content-addressed basename
(the client filename is not persisted). `GET /api/media/assets/{asset_id}` returns an inline
`FileResponse` with private immutable cache headers; a malformed id is `400` and an unknown
id is `404`.

**Media statuses.** In addition to the shared error contract below:

| Status | Media case |
| --- | --- |
| `200` | Presets, asset upload/lookup, job get/list, cancel result, artifact GET/HEAD. |
| `202` | `POST /api/media/jobs` accepted and queued. |
| `204` | Terminal job deleted. |
| `206` | Range request against a completed artifact. |
| `400` | Malformed asset id, or an empty/unsupported image upload. |
| `404` | Unknown or malformed job id, unknown asset, or an artifact that is not ready/available. |
| `409` | Cancel a `completed`/`failed` job, or delete a `queued`/active job. |
| `413` | Asset upload exceeds 20 MiB. |
| `422` | Invalid create body, unknown preset, disallowed GPU profile, prompt/parameter/reference validation failure, or invalid list filter/limit/offset. |
| `503` | `POST /api/media/jobs` when the engine capability is not ready (`code: "MEDIA_ENGINE_UNAVAILABLE"`), or a resident-model inference start overlapping a held media lease (`code: "GPU_LEASE_BUSY"` with a lease-aware `Retry-After`, below). |

Cancelling an already-cancelled job returns it with `200`; creating a job while another is
running still returns `202` and queues it. Parameter validation errors are `422` with
`detail` as a list of `{loc, msg, type}` objects. The capability `503` has
`detail: {message, code: "MEDIA_ENGINE_UNAVAILABLE", capability: {...}}`.

**Resident-model 503 during a lease.** On the inference proxy, a resident start that
overlaps an active media GPU lease is refused before any process is spawned. The response is
HTTP `503` with a lease-aware `Retry-After` and:

```json
{
  "error": "GPU lease held by 'media:<job id>' on devices [0, 1]; refusing to start resident model 'MODEL_ID'.",
  "code": "GPU_LEASE_BUSY",
  "detail": {
    "message": "GPU lease held by 'media:<job id>' on devices [0, 1]; refusing to start resident model 'MODEL_ID'.",
    "model": "MODEL_ID",
    "lease_id": "<lease id>",
    "owner": "media:<job id>",
    "devices": [0, 1],
    "selection": ["0", "1"],
    "retry_after": 30
  }
}
```

This is separate from the media job API's own `503`: the job was already accepted and keeps
running while the inference request is refused. Ordinary registry failures stay `502`, and
VRAM admission stays `409` (`INSUFFICIENT_VRAM`).

### Persist and browse audio results

The **Media → Audio** tab saves completed audio outputs through the generic
`/api/media/audio-results` endpoints; the **Media → Gallery** tab lists them in the same
newest-first unified grid as completed visual jobs. Any audio-producing surface can use the
same API: metadata is opaque
caller-supplied text and the file format is detected from its bytes, so no engine is named
here.

1. Upload with `POST /api/media/audio-results` as multipart `file` plus optional metadata:

```bash
curl -X POST http://localhost:8080/api/media/audio-results \
  -F file=@speech.wav \
  -F label='Speech take 1' \
  -F model_id=AUDIO_MODEL_ID -F model_label='Audio model' \
  -F task=tts -F task_label='Text to speech' \
  -F prompt='Hello from Studio' \
  -F input_json='{"voice":"default"}' \
  -F sample_rate=32000 -F channels=1
```

`201` returns the stored result; `url` is `/api/media/audio-results/<id>/audio`.

2. `GET /api/media/audio-results?limit=50&offset=0` lists results newest first as
   `{items, total, limit, offset}` (`limit` 1–100, default 50; `offset` ≥ 0).
3. `GET /api/media/audio-results/{audio_id}` returns metadata. `GET` or
   `HEAD /api/media/audio-results/{audio_id}/audio` returns inline audio with its canonical
   MIME type and `Content-Disposition` filename; it is a `FileResponse`, so Range requests
   receive `206 Partial Content` for playback and scrubbing.
4. `DELETE /api/media/audio-results/{audio_id}` removes the row and audio file and returns
   `204`.

Result fields (metadata, list items and upload response):

| Field | Meaning |
| --- | --- |
| `id` | 32-char lowercase UUID hex. |
| `kind` | Always `"audio"`. |
| `label` | Display label; default `Audio`. |
| `filename` | Sanitized display/download basename with the canonical audio extension. |
| `mime_type` | Canonical detected MIME (`audio/wav`, `audio/mpeg`, `audio/ogg`, `audio/flac`, `audio/mp4`, `audio/aac`, `audio/webm`, `audio/x-matroska`). |
| `size` | File size in bytes. |
| `duration_s` | Seconds parsed from a WAV header; `null` when unavailable. |
| `model_id`, `model_label`, `task`, `task_label` | Opaque caller metadata (empty strings when omitted). |
| `prompt` | Prompt text carried with the result (empty string when omitted). |
| `input` | Parsed `input_json` object, or `null`. |
| `sample_rate`, `channels` | From a WAV header when present, otherwise from the supplied form values or `null`. |
| `created_at` | UTC ISO timestamp. |
| `url` | `/api/media/audio-results/<id>/audio` (playback/download). |

Upload form fields:

| Field | Required | Notes |
| --- | --- | --- |
| `file` | yes | Audio bytes, ≤ 256 MiB inclusive. WAV, MP3, Ogg/Opus, FLAC, M4A/AAC and WebM/Matroska are recognized; magic bytes decide first, with a trusted `audio/*` content type plus safe audio extension used only as a fallback. |
| `label` | no | Display label; default `Audio`; max 200 characters. |
| `filename` | no | Display/download basename override; max 200 characters; sanitized and given the canonical detected extension. |
| `model_id`, `model_label`, `task`, `task_label` | no | Opaque metadata strings; max 256 characters each. |
| `prompt` | no | Max 200,000 characters. |
| `input_json` | no | JSON object string; max 1 MiB serialized; invalid JSON or a non-object is `400`. |
| `sample_rate`, `channels` | no | Positive integers; used as a fallback when the WAV header does not supply them. |

Empty or unsupported audio is `400`; an upload over 256 MiB is `413`; overlong metadata,
invalid numeric form fields or invalid `input_json` is `400`; a missing multipart `file` or
invalid `limit`/`offset` is `422`. Unknown or malformed audio ids are `404` for metadata,
audio and delete. Results are immutable (upload/list/get/audio/delete; no update endpoint).
They are stored in `<media>/audio_results.sqlite3` (`media_audio_results` table) with files at
`<media>/audio/<id>.<ext>`, separate from the media job database.

Real-hardware check: a Media → Audio task on audio.cpp 0.9.9 PocketTTS produced a 4.56 s
24 kHz mono WAV (218,924 B) that was saved automatically through this API and appeared in
Gallery after a page reload.

## HTTP errors and operation outcomes

| Status        | Typical meaning                                                                                                              |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `201`         | Created: a persisted audio result was uploaded.                                                                              |
| `202`         | Accepted: a media job was created and queued.                                                                                |
| `400`         | Invalid option, mode, key policy, or operation input.                                                                        |
| `401` / `403` | Authentication, scope, model-access, or administrative permission failure.                                                   |
| `404`         | Unknown model, task, installation, key, history entry, or other resource.                                                    |
| `409`         | Busy resource, stale revision/plan, idempotency conflict, action requiring state-bound confirmation, or a media job state conflict. |
| `413`         | Request/backup/upload size limit (including a media asset over 20 MiB).                                                      |
| `422`         | Schema validation or model/runtime/manifest-parameter validation failure.                                                     |
| `429`         | Queue, rate, concurrency, or quota rejection.                                                                                |
| `502`         | Upstream/engine failure, or a media task job failed or was cancelled (`media_task_failed`).                                  |
| `503`         | Media engine capability unavailable, or a resident-model inference start overlapping a held media GPU lease (lease-aware `Retry-After`). |
| `504`         | Request or media task wait timeout (`media_task_timeout`).                                                                    |
| `5xx`         | Persistence, proxy/upstream, installation/runtime, or service failure requiring the returned detail/outcome to be inspected. |

Error shapes vary by endpoint: FastAPI validation errors use `detail`; service errors can also carry `code`, `error`, revision/state tokens, operation IDs, or persistence commitment information. A task cancellation acknowledgement and an uncertain persistence response require their corresponding state checks.

A proxy cold start refused by GPU admission returns `409` with `code: "INSUFFICIENT_VRAM"` and a detail object containing the model, decision, estimate source/confidence, per-device free/required/deficit values and remediation. Storage cleanup uses `400` for an unknown category, missing unit, report-only category or missing confirmation, and `409` for a stale plan, an oversized scope or a concurrent cleanup (`STORAGE_PLAN_STALE`, `STORAGE_SCOPE_TOO_LARGE`, `ACTION_IN_FLIGHT`).

Media jobs use `202` for an accepted job, `409` when cancelling a `completed`/`failed` job or deleting a `queued`/active job, and `422` for manifest-derived prompt, parameter, preset, GPU-profile or reference validation. `POST /api/media/jobs` returns `503` with `detail.code: "MEDIA_ENGINE_UNAVAILABLE"` when the engine capability checks are not ready. While a media job holds a GPU lease, a resident-model start that would overlap it returns `503` with `code: "GPU_LEASE_BUSY"`, a structured detail body and lease-aware `Retry-After`; no engine is spawned. Artifact GET/HEAD uses `FileResponse` and supports Range/`206`; `404` means the job is unknown, not completed, or the artifact file is missing. See [Run a media job](#run-a-media-job).

With a media task handler, `/v1/images/generations` and `/v1/videos/generations` return `400` (`media_task_invalid_request`; `media_task_n_unsupported` for integer `n` other than 1), `422` (`media_task_invalid_request` for manifest parameter/reference validation), `502` (`media_task_failed`, including `job_id` and the job error), `503` (`media_task_misconfigured` or `media_task_unavailable`) and `504` (`media_task_timeout`). With no handler selected, the endpoints keep the native proxy's ordinary forwarding status and error semantics. See [OpenAI-style image and video generation](#openai-style-image-and-video-generation).

## Management endpoint catalog

The catalog includes every documented OpenAPI operation. The response column lists schema-declared success responses; additional service outcomes follow the endpoint's implementation. A body described as `object` accepts a route-specific JSON contract. Path/query parameters and request schemas follow the tables.

### application

| Method | Path                 | Operation             | Parameters | Request body                    | Success  |
| ------ | -------------------- | --------------------- | ---------- | ------------------------------- | -------- |
| GET    | `/api/access`        | Get Access Policy     | —          | —                               | 200: any |
| GET    | `/api/events`        | Sse Events            | —          | —                               | 200: any |
| POST   | `/api/session`       | Create Session        | —          | SessionLogin (application/json) | 200: any |
| POST   | `/api/tasks/dismiss` | Dismiss Activity Task | —          | —                               | 200: any |

### audio-batches-proxy

| Method | Path                         | Operation                  | Parameters | Request body | Success  |
| ------ | ---------------------------- | -------------------------- | ---------- | ------------ | -------- |
| POST   | `/v1/batches/transcriptions` | Proxy Batch Transcriptions | —          | —            | 200: any |

### audio-openai-proxy

| Method  | Path                               | Operation                       | Parameters           | Request body | Success  |
| ------- | ---------------------------------- | ------------------------------- | -------------------- | ------------ | -------- |
| POST    | `/v1/audio/alignments`             | Proxy Alignments                | —                    | —            | 200: any |
| POST    | `/v1/audio/speech`                 | Proxy Speech                    | —                    | —            | 200: any |
| POST    | `/v1/audio/transcriptions`         | Proxy Transcriptions            | —                    | —            | 200: any |
| POST    | `/v1/audio/transcriptions/details` | Proxy Transcription Details     | —                    | —            | 200: any |
| DELETE  | `/v1/audio/{rest}`                 | Proxy Audio Passthrough Delete  | `rest` path required | —            | 200: any |
| GET     | `/v1/audio/{rest}`                 | Proxy Audio Passthrough Get     | `rest` path required | —            | 200: any |
| HEAD    | `/v1/audio/{rest}`                 | Proxy Audio Passthrough Head    | `rest` path required | —            | 200: any |
| OPTIONS | `/v1/audio/{rest}`                 | Proxy Audio Passthrough Options | `rest` path required | —            | 200: any |
| PATCH   | `/v1/audio/{rest}`                 | Proxy Audio Passthrough Patch   | `rest` path required | —            | 200: any |
| POST    | `/v1/audio/{rest}`                 | Proxy Audio Passthrough Post    | `rest` path required | —            | 200: any |
| PUT     | `/v1/audio/{rest}`                 | Proxy Audio Passthrough Put     | `rest` path required | —            | 200: any |

### audio-tasks-proxy

| Method | Path            | Operation       | Parameters | Request body | Success  |
| ------ | --------------- | --------------- | ---------- | ------------ | -------- |
| POST   | `/v1/tasks/run` | Proxy Tasks Run | —          | —            | 200: any |

### benchmarks

| Method | Path                         | Operation         | Parameters                                       | Request body                        | Success                                               |
| ------ | ---------------------------- | ----------------- | ------------------------------------------------ | ----------------------------------- | ----------------------------------------------------- |
| POST   | `/api/benchmarks/run`        | Run Benchmark     | —                                                | BenchmarkRunBody (application/json) | 200: [BenchmarkResponse](#benchmarkresponse)          |
| GET    | `/api/benchmarks/{model_id}` | Benchmark History | `model_id` path required; `limit` query optional | —                                   | 200: array of [BenchmarkResponse](#benchmarkresponse) |

### config-backup

| Method | Path                           | Operation               | Parameters | Request body | Success                                                  |
| ------ | ------------------------------ | ----------------------- | ---------- | ------------ | -------------------------------------------------------- |
| GET    | `/api/config-backup`           | Download Config Backup  | —          | —            | 200: any                                                 |
| POST   | `/api/config-backup/apply`     | Apply Config Backup     | —          | —            | 200: [BackupApplyResponse](#backupapplyresponse)         |
| POST   | `/api/config-backup/preview`   | Preview Config Backup   | —          | —            | 200: [BackupPreviewResponse](#backuppreviewresponse)     |
| POST   | `/api/config-backup/reconcile` | Reconcile Config Backup | —          | —            | 200: [BackupReconcileResponse](#backupreconcileresponse) |

### config-history

| Method | Path                                     | Operation            | Parameters               | Request body                          | Success                                                     |
| ------ | ---------------------------------------- | -------------------- | ------------------------ | ------------------------------------- | ----------------------------------------------------------- |
| GET    | `/api/config-history`                    | History Entries      | `limit` query optional   | —                                     | 200: array of [HistoryEntryResponse](#historyentryresponse) |
| GET    | `/api/config-history/{entry_id}`         | History Diff         | `entry_id` path required | —                                     | 200: [HistoryDiffResponse](#historydiffresponse)            |
| POST   | `/api/config-history/{entry_id}/restore` | Restore History Item | `entry_id` path required | HistoryRestoreBody (application/json) | 200: [HistoryRestoreResponse](#historyrestoreresponse)      |

### engines

The generic engine surface. Every engine is described by `GET /api/engines`
and managed through `/api/engines/{engine_id}`. No legacy engine prefixes
remain: the python-venv engines, ReVolta, Unsloth llama.cpp and the native
llama.cpp / ik_llama engines are all generic-only. Descriptors also declare
`generic_verbs`, `prefer_source_install`, `version_actions`, `build_options`,
`logs` and, when declared, `update_kind`, so the UI can render exactly the
actions a lifecycle serves. `settings/schema` is the server-authoritative form
contract (`install_settings` fields with type/order/group, `build_options`, or
`none`); `logs` tails the installer log for installer-backed engines. The shared version list lives at `/api/engine-versions`, and
host CUDA management at `/api/cuda`; `/api/llama-versions` is retired. audio.cpp
additionally has a flag-gated generic lifecycle for install/manage; its audio
contract extension route lives under the engine path below (`404` for non-audio
engines).

| Method | Path                                                          | Operation                          | Notes                                                                |
| ------ | ------------------------------------------------------------- | ---------------------------------- | -------------------------------------------------------------------- |
| GET    | `/api/engines`                                                | List Engine Descriptors            | Descriptor + `generic_lifecycle`/`generic_verbs` per engine          |
| GET    | `/api/engines/{engine_id}/status`                             | Generic Engine Status              | Installer status (legacy response shape)                             |
| GET    | `/api/engines/{engine_id}/settings/schema`                    | Generic Engine Settings Schema     | `kind` + ordered `fields` (`key`, `type`, `default`, `group`)        |
| GET    | `/api/engines/{engine_id}/logs`                               | Generic Engine Install Logs        | `max_bytes` (256…262144, default 16384); 405 without an installer     |
| GET    | `/api/engines/{engine_id}/check-updates`                      | Generic Engine Check Updates       | Declared update source; payload shape follows the source kind        |
| GET    | `/api/engines/{engine_id}/build-settings`                     | Generic Engine Get Build Settings  | Persisted install/build defaults                                     |
| PUT    | `/api/engines/{engine_id}/build-settings`                     | Generic Engine Save Build Settings | Partial settings object; only declared keys are coerced              |
| POST   | `/api/engines/{engine_id}/install`                            | Generic Engine Install             | Release install, or the source flow when `prefer_source_install`     |
| POST   | `/api/engines/{engine_id}/install-source`                     | Generic Engine Install Source      | 405 when the definition declares no `source` recipe                  |
| POST   | `/api/engines/{engine_id}/remove`                             | Generic Engine Remove              | `retire_launch_references` confirmation supported                    |
| POST   | `/api/engines/{engine_id}/cancel`                             | Generic Engine Cancel              | `task_id` required                                                   |
| GET    | `/api/engines/{engine_id}/build-options`                      | Generic Engine Build Options       | Catalog for the settings surface                                     |
| POST   | `/api/engines/{engine_id}/scan-params`                        | Generic Engine Scan Params         | CLI `--help` scan; path engine wins over a body field                |
| GET    | `/api/engines/{engine_id}/build-capabilities`                 | Generic Engine Build Capabilities  | Host CMake/CUDA build capability report                              |
| GET    | `/api/engines/{engine_id}/versions`                           | Generic Engine List Versions       | Rows for this engine only, same shape as `/api/engine-versions`      |
| POST   | `/api/engines/{engine_id}/versions/{version_id}/activate`     | Generic Engine Activate Version    | `engine:version` or a bare version owned by the engine               |
| DELETE | `/api/engines/{engine_id}/versions/{version_id}`              | Generic Engine Delete Version      | `confirm_operation_id`, `confirm_state`, `retire_launch_references`  |
| POST   | `/api/engines/{engine_id}/versions/{version_id}/sync`         | Generic Engine Sync Version        | Source installs tracking a branch                                    |
| POST   | `/api/engines/{engine_id}/versions/{version_id}/retry`        | Generic Engine Retry Version       | Failed/cancelled/broken builds                                       |
| GET    | `/api/engines/{engine_id}/versions/{version_id}/verify`       | Generic Engine Verify Version      | Binary availability probe                                            |
| PUT    | `/api/engines/{engine_id}/versions/{version_id}/build-config` | Generic Engine Save Version Build Config | Body `{"build_config": {...}}`                                 |
| GET    | `/api/engines/{engine_id}/audio/contract`                     | Audio Integration Contract          | audio.cpp only; composed contract for the active version             |

Descriptors for engines that declare `one_shot_jobs` also carry `media_task_handler: true`
and `media_task_kinds` entries (`id`, `label`, `endpoint`, `presets` as `[{id, label}]`,
`gpu_profiles` as `[{id, label}]`). The model-configuration UI uses these lists for its
**Media task handler** selector and the per-kind preset and GPU-profile selectors; an engine
without the section is not offered as a handler. See
[OpenAI-style image and video generation](#openai-style-image-and-video-generation).

### engine-versions

Canonical cross-engine version list. Engine-scoped reads and mutations live
under `/api/engines/{engine_id}/versions...`; this route is the one
cross-engine read the Engines page needs before partitioning rows client-side,
and it preserves the legacy llama-named list row bytes while both surfaces
exist.

| Method | Path                  | Operation            | Notes                                              |
| ------ | --------------------- | -------------------- | -------------------------------------------------- |
| GET    | `/api/engine-versions` | Engine Versions List | Every installed engine version, shared row shape   |

### cuda

Host-level NVIDIA CUDA toolkit management (not an engine lifecycle). The
llama-named legacy paths delegate to the same implementations and disappear
with that module.

| Method | Path                 | Operation    | Notes                               |
| ------ | -------------------- | ------------ | ----------------------------------- |
| GET    | `/api/cuda/status`   | CUDA Status  | Toolkit installation/activation state |
| POST   | `/api/cuda/install`  | CUDA Install | Start a toolkit install             |
| GET    | `/api/cuda/logs`     | CUDA Logs    | Installer log tail                  |
| POST   | `/api/cuda/activate` | CUDA Activate | Bind the active toolkit            |
| POST   | `/api/cuda/uninstall` | CUDA Uninstall | Remove a toolkit                  |
| POST   | `/api/cuda/cleanup`  | CUDA Cleanup | Remove stale installers             |
| POST   | `/api/cuda/cancel`   | CUDA Cancel  | Cancel the running CUDA operation   |

### gpu

| Method | Path            | Operation    | Parameters | Request body | Success  |
| ------ | --------------- | ------------ | ---------- | ------------ | -------- |
| GET    | `/api/gpu-info` | Get Gpu Info | —          | —            | 200: any |
| GET    | `/api/gpu-list` | Get Gpu List | —          | —            | 200: any |

### inference-access

| Method | Path                                  | Operation            | Parameters             | Request body              | Success  |
| ------ | ------------------------------------- | -------------------- | ---------------------- | ------------------------- | -------- |
| GET    | `/api/inference/keys`                 | Get Inference Keys   | —                      | —                         | 200: any |
| POST   | `/api/inference/keys`                 | Post Inference Key   | —                      | object (application/json) | 201: any |
| DELETE | `/api/inference/keys/{key_id}`        | Remove Inference Key | `key_id` path required | —                         | 204      |
| PATCH  | `/api/inference/keys/{key_id}`        | Patch Inference Key  | `key_id` path required | object (application/json) | 200: any |
| POST   | `/api/inference/keys/{key_id}/rotate` | Rotate Inference Key | `key_id` path required | —                         | 200: any |

### media

| Method | Path                               | Operation               | Parameters                                                          | Request body                                               | Success            |
| ------ | ---------------------------------- | ----------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------- | ------------------ |
| GET    | `/api/media/presets`               | List Media Presets      | `refresh` query optional                                            | —                                                          | 200: MediaPresetsResponse |
| POST   | `/api/media/assets`                | Upload Media Asset      | —                                                                   | Body_upload_media_asset_api_media_assets_post (multipart/form-data) | 200: MediaAssetResponse |
| GET    | `/api/media/assets/{asset_id}`     | Get Media Asset         | `asset_id` path required                                            | —                                                          | 200: any           |
| POST   | `/api/media/jobs`                  | Create Media Job        | —                                                                   | MediaJobCreate (application/json)                          | 202: MediaJobResponse |
| GET    | `/api/media/jobs`                  | List Media Jobs         | `kind` query optional; `status` query optional; `limit` query optional; `offset` query optional | —                                        | 200: MediaJobListResponse |
| GET    | `/api/media/jobs/{job_id}`         | Get Media Job           | `job_id` path required                                              | —                                                          | 200: MediaJobResponse |
| GET    | `/api/media/jobs/{job_id}/events`  | Stream Media Job Events | `job_id` path required                                              | —                                                          | 200: any           |
| POST   | `/api/media/jobs/{job_id}/cancel`  | Cancel Media Job        | `job_id` path required                                              | —                                                          | 200: MediaJobResponse |
| DELETE | `/api/media/jobs/{job_id}`         | Delete Media Job        | `job_id` path required                                              | —                                                          | 204                |
| GET    | `/api/media/artifacts/{job_id}`    | Get Media Artifact      | `job_id` path required                                              | —                                                          | 200: any           |
| HEAD   | `/api/media/artifacts/{job_id}`    | Head Media Artifact     | `job_id` path required                                              | —                                                          | 200: any           |
| POST   | `/api/media/audio-results`         | Create Audio Result     | —                                                                   | Body_create_audio_result_api_media_audio_results_post (multipart/form-data) | 201: AudioResultResponse |
| GET    | `/api/media/audio-results`         | List Audio Results      | `limit` query optional; `offset` query optional                     | —                                                          | 200: AudioResultListResponse |
| GET    | `/api/media/audio-results/{audio_id}` | Get Audio Result     | `audio_id` path required                                            | —                                                          | 200: AudioResultResponse |
| GET    | `/api/media/audio-results/{audio_id}/audio` | Get Audio Result Audio | `audio_id` path required                                       | —                                                          | 200: any           |
| HEAD   | `/api/media/audio-results/{audio_id}/audio` | Head Audio Result Audio | `audio_id` path required                                      | —                                                          | 200: any           |
| DELETE | `/api/media/audio-results/{audio_id}` | Delete Audio Result | `audio_id` path required                                            | —                                                          | 204                |

Media routes are management-authorized under `/api/media`. `POST /api/media/jobs` returns
`202`; `DELETE` requires a terminal job (`409` while queued/active); `POST .../cancel` returns
`409` for `completed`/`failed` jobs. Artifact GET/HEAD uses `FileResponse` Range/`206`
serving. The SSE stream emits `snapshot`, `log`, `progress`, `status` (hub-defined) and
`done`. See [Run a media job](#run-a-media-job) for payloads, the media-specific status table
and the resident-model `503` + lease-aware `Retry-After` lease refusal.

Persisted audio results use their own generic endpoints under `/api/media/audio-results`;
`POST` returns `201`, listing is newest-first with `limit`/`offset`, playback/download is an
inline `FileResponse` with Range/`206` and HEAD, and `DELETE` returns `204`. See
[Persist and browse audio results](#persist-and-browse-audio-results).

### media-openai-proxy

| Method | Path                       | Operation                | Parameters | Request body | Success  |
| ------ | -------------------------- | ------------------------ | ---------- | ------------ | -------- |
| POST   | `/v1/images/generations`   | Proxy Image Generations  | —          | —            | 200: any |
| POST   | `/v1/videos/generations`   | Proxy Video Generations  | —          | —            | 200: any |
| POST   | `/v1/videos`               | Proxy Video Create       | —          | —            | 200: any |
| GET    | `/v1/videos`               | Proxy Video List         | `limit`, `order`, `after` | — | 200: any |
| GET    | `/v1/videos/{video_id}`    | Proxy Video Retrieve     | —          | —            | 200: any |
| GET    | `/v1/videos/{video_id}/content` | Proxy Video Content | `variant` | —        | 200: any |
| HEAD   | `/v1/videos/{video_id}/content` | Proxy Video Content Head | `variant` | —     | 200: any |
| POST   | `/v1/videos/{video_id}/cancel` | Proxy Video Cancel   | —          | —            | 200: any |
| DELETE | `/v1/videos/{video_id}`    | Proxy Video Delete       | —          | —            | 200: any |

These management-origin routes pass through to the native inference proxy, which resolves the
model and either enqueues a media task job or keeps the existing plain-forward path. Request
and response fields, the model-level task-handler selection and the `400`/`422`/`502`/`503`/
`504` errors are described in
[OpenAI-style image and video generation](#openai-style-image-and-video-generation); the
asynchronous video job routes are in
[OpenAI-style asynchronous video jobs](#openai-style-asynchronous-video-jobs). The same paths
are also native inference routes at `:2000`.

### metrics

| Method | Path           | Operation  | Parameters | Request body | Success     |
| ------ | -------------- | ---------- | ---------- | ------------ | ----------- |
| GET    | `/api/metrics` | Get Metrics | —          | —            | 200: string |

`GET /api/metrics` returns Prometheus text. It is management-authorized and is
intended for a trusted scrape; it is not part of the inference origin.

### model catalog

| Method | Path                                        | Operation            | Parameters              | Request body              | Success  |
| ------ | ------------------------------------------- | -------------------- | ----------------------- | ------------------------- | -------- |
| POST   | `/api/model-catalog/import`                 | Import Local Model   | —                       | object (application/json) | 200: any |
| POST   | `/api/model-catalog/install`                | Install Catalog Item | —                       | object (application/json) | 200: any |
| POST   | `/api/model-catalog/search`                 | Search Catalog       | —                       | object (application/json) | 200: any |
| POST   | `/api/model-catalog/tasks/{task_id}/cancel` | Cancel Audio Install | `task_id` path required | —                         | 200: any |

`POST /api/model-catalog/search` accepts `query`, `page`, `page_size`, `sort`,
`force_refresh` and the normalized filters (`engine`, `task`, `input_modality`,
`output_modality`, `feature`, `provider`, `install_method`, `format`). Provider
`media_weights` returns pinned media task-model recipes (for 1CatRT:
`text-to-video` and `text-to-image`, install method `media_bundle`); their
`metadata` includes `preset_id`, `kind`, `model_id`, component ids and installed
file counts. `POST /api/model-catalog/install` with `provider: "media_weights"`,
`provider_item_id` (the result id suffix, e.g. `1catrt--minimax_h3_ref2va_turbo8`)
and optional `variant_id` (recipe id) starts a `media_weights_install` task and
returns `{success, task_id, model_id, message}`. Cancellation uses the same task
cancel route. Re-downloading reuses verified content; completed installs register
the task-generation model. See [Media job runner](media-job-runner.md#media-model-catalog-and-task-generation-models).

`POST /api/model-catalog/import` keeps its original audio.cpp body
(`source_path`, optional `package_id` and `family`). Engines whose definition
declares a local `model_import` surface also accept `engine_id` (and optional
`display_name`), for example:

```json
{"engine_id": "maya", "source_path": "/path/to/maya-deepseek.json"}
```

That branch returns the imported model record synchronously (`success`,
`model_id`, `model`). It records the existing JSON config path as `local_path`
with format `maya` and `artifact.package_kind: prepared_bundle`; it does not
copy, rewrite or delete the config. Other engines reject the request unless
their definition declares the same generic import kind.

### model-config-templates

| Method | Path                                        | Operation       | Parameters                  | Request body                          | Success              |
| ------ | ------------------------------------------- | --------------- | --------------------------- | ------------------------------------- | -------------------- |
| GET    | `/api/model-config-templates`               | List Templates  | —                           | —                                     | 200: array of object |
| POST   | `/api/model-config-templates`               | Create Template | —                           | TemplateCreateBody (application/json) | 200: object          |
| DELETE | `/api/model-config-templates/{template_id}` | Delete Template | `template_id` path required | —                                     | 200: object          |
| PUT    | `/api/model-config-templates/{template_id}` | Update Template | `template_id` path required | TemplateUpdateBody (application/json) | 200: object          |

List responses include `has_routing` and `has_request_aliases` in addition to the stored
snapshot metadata, so clients can enable a routing-only action without downloading every
template body. Template application accepts these `apply_engines` values:

| Value        | Merge behavior                                                                                                    |
| ------------ | ----------------------------------------------------------------------------------------------------------------- |
| `active`     | Merge the template's active section into the target's active engine.                                               |
| `all`        | Merge every engine section present in the template.                                                               |
| `set_engine` | Merge the template's active section and select that engine on the target.                                          |
| `routing`    | Copy only `model_alias`, `swap_aliases`, and `set_params_by_id` into the target's active engine. Requires routing data. |

`routing` leaves engine parameters and the selected engine unchanged. The response reports
`persisted`, `template_id`, `template_name`, and the resulting `config`. A `persist` write
still performs the normal model validation and routing-name collision checks.

### models

| Method | Path                                                         | Operation                      | Parameters                                                                                                                  | Request body                                                                                       | Success  |
| ------ | ------------------------------------------------------------ | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | -------- |
| GET    | `/api/models`                                                | List Models                    | —                                                                                                                           | —                                                                                                  | 200: any |
| POST   | `/api/models/delete-group`                                   | Delete Model Group             | —                                                                                                                           | DeleteGroupRequest (application/json)                                                              | 200: any |
| POST   | `/api/models/download`                                       | Download Huggingface Model     | —                                                                                                                           | object (application/json)                                                                          | 200: any |
| POST   | `/api/models/downloads/cancel`                               | Cancel Download                | —                                                                                                                           | object (application/json)                                                                          | 200: any |
| POST   | `/api/models/gguf/download-bundle`                           | Download Gguf Bundle           | —                                                                                                                           | object (application/json)                                                                          | 200: any |
| GET    | `/api/models/huggingface-token`                              | Get Huggingface Token Status   | —                                                                                                                           | —                                                                                                  | 200: any |
| POST   | `/api/models/huggingface-token`                              | Set Huggingface Token Endpoint | —                                                                                                                           | object (application/json)                                                                          | 200: any |
| GET    | `/api/models/param-registry`                                 | Get Param Registry Endpoint    | `engine` query optional; `model_id` query optional; `rescan` query optional; `family` query optional; `task` query optional | —                                                                                                  | 200: any |
| POST   | `/api/models/quantization-sizes`                             | Get Quantization Sizes         | —                                                                                                                           | object (application/json)                                                                          | 200: any |
| DELETE | `/api/models/safetensors`                                    | Delete Safetensors Model       | —                                                                                                                           | object (application/json)                                                                          | 200: any |
| GET    | `/api/models/safetensors`                                    | List Safetensors Models        | —                                                                                                                           | —                                                                                                  | 200: any |
| POST   | `/api/models/safetensors/download-bundle`                    | Download Safetensors Bundle    | —                                                                                                                           | SafetensorsBundleRequest (application/json)                                                        | 200: any |
| POST   | `/api/models/search`                                         | Search Huggingface Models      | —                                                                                                                           | object (application/json)                                                                          | 200: any |
| GET    | `/api/models/search/{model_id}/file-sizes`                   | Get Search File Sizes          | `model_id` path required; `filenames` query required                                                                        | —                                                                                                  | 200: any |
| DELETE | `/api/models/{model_id}`                                     | Delete Model                   | `model_id` path required; `retire_launch_references` query optional                                                         | —                                                                                                  | 200: any |
| GET    | `/api/models/{model_id}/companions`                          | Get Model Companions           | `model_id` path required                                                                                                    | —                                                                                                  | 200: any |
| GET    | `/api/models/{model_id}/config`                              | Get Model Config               | `model_id` path required                                                                                                    | —                                                                                                  | 200: any |
| PUT    | `/api/models/{model_id}/config`                              | Update Model Config            | `model_id` path required                                                                                                    | object (application/json)                                                                          | 200: any |
| POST   | `/api/models/{model_id}/config/apply-template`               | Apply Model Config Template    | `model_id` path required                                                                                                    | ApplyConfigTemplateBody (application/json)                                                         | 200: any |
| POST   | `/api/models/{model_id}/config/save-template`                | Save Model Config As Template  | `model_id` path required                                                                                                    | SaveConfigTemplateBody (application/json)                                                          | 200: any |
| POST   | `/api/models/{model_id}/connect-test`                        | Connect Test Model             | `model_id` path required                                                                                                    | —                                                                                                  | 200: any |
| POST   | `/api/models/{model_id}/dflash`                              | Update Model Dflash            | `model_id` path required                                                                                                    | object (application/json)                                                                          | 200: any |
| POST   | `/api/models/{model_id}/mtp`                                 | Update Model Mtp               | `model_id` path required                                                                                                    | object (application/json)                                                                          | 200: any |
| POST   | `/api/models/{model_id}/preview-command`                     | Preview Command                | `model_id` path required                                                                                                    | object (application/json)                                                                          | 200: any |
| POST   | `/api/models/{model_id}/projector`                           | Update Model Projector         | `model_id` path required                                                                                                    | object (application/json)                                                                          | 200: any |
| GET    | `/api/models/{model_id}/reference-audio`                     | List Model Reference Audio     | `model_id` path required                                                                                                    | —                                                                                                  | 200: any |
| POST   | `/api/models/{model_id}/reference-audio`                     | Upload Model Reference Audio   | `model_id` path required                                                                                                    | Body_upload_model_reference_audio_api_models__model_id__reference_audio_post (multipart/form-data) | 200: any |
| DELETE | `/api/models/{model_id}/reference-audio/{filename}`          | Delete Model Reference Audio   | `model_id` path required; `filename` path required                                                                          | —                                                                                                  | 200: any |
| POST   | `/api/models/{model_id}/refresh`                             | Refresh Model                  | `model_id` path required                                                                                                    | —                                                                                                  | 200: any |
| POST   | `/api/models/{model_id}/runtime/apply`                       | Apply Model Runtime            | `model_id` path required                                                                                                    | RuntimeApplyBody (application/json)                                                                | 200: any |
| GET    | `/api/models/{model_id}/runtime/apply/{operation_id}`        | Get Model Runtime Apply        | `model_id` path required; `operation_id` path required                                                                      | —                                                                                                  | 200: any |
| POST   | `/api/models/{model_id}/runtime/apply/{operation_id}/cancel` | Cancel Model Runtime Apply     | `model_id` path required; `operation_id` path required                                                                      | —                                                                                                  | 200: any |
| GET    | `/api/models/{model_id}/saved-command`                       | Get Saved Command              | `model_id` path required                                                                                                    | —                                                                                                  | 200: any |
| POST   | `/api/models/{model_id}/start`                               | Start Model                    | `model_id` path required                                                                                                    | ActionConfirmBody or null (application/json)                                                       | 200: any |
| POST   | `/api/models/{model_id}/stop`                                | Stop Model                     | `model_id` path required                                                                                                    | ActionConfirmBody or null (application/json)                                                       | 200: any |

### proxy

| Method | Path                                   | Operation              | Parameters                                                                                                                                                                                           | Request body                         | Success  |
| ------ | -------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------ | -------- |
| GET    | `/api/proxy`                           | Get Proxy Admin        | —                                                                                                                                                                                                    | —                                    | 200: any |
| GET    | `/api/proxy/vram`                      | Get Proxy Vram         | —                                                                                                                                                                                                    | —                                    | 200: any |
| POST   | `/api/proxy/lifecycle/{action}`        | Proxy Lifecycle        | `action` path required                                                                                                                                                                               | —                                    | 200: any |
| DELETE | `/api/proxy/models/{model_id}/logs`    | Clear Proxy Model Logs | `model_id` path required                                                                                                                                                                             | —                                    | 204      |
| GET    | `/api/proxy/models/{model_id}/logs`    | Get Proxy Model Logs   | `model_id` path required; `search` query optional; `level` query optional; `download` query optional; `limit` query optional                                                                         | —                                    | 200: any |
| POST   | `/api/proxy/models/{model_id}/preload` | Preload Proxy Model    | `model_id` path required; `warm` query optional                                                                                                                                                      | —                                    | 200: any |
| POST   | `/api/proxy/models/{model_id}/reload`  | Reload Proxy Model     | `model_id` path required                                                                                                                                                                             | —                                    | 200: any |
| POST   | `/api/proxy/models/{model_id}/unload`  | Unload Proxy Model     | `model_id` path required                                                                                                                                                                             | —                                    | 200: any |
| GET    | `/api/proxy/requests`                  | Get Proxy Requests     | `limit` query optional; `offset` query optional; `model` query optional; `key_id` query optional; `state` query optional; `status` query optional; `outcome` query optional; `search` query optional | —                                    | 200: any |
| PUT    | `/api/proxy/settings`                  | Put Proxy Settings     | —                                                                                                                                                                                                    | ProxySettingsBody (application/json) | 200: any |
| POST   | `/api/proxy/stats/reset`               | Reset Proxy Stats      | —                                                                                                                                                                                                    | —                                    | 200: any |

### runtime

| Method | Path                        | Operation            | Parameters | Request body                       | Success  |
| ------ | --------------------------- | -------------------- | ---------- | ---------------------------------- | -------- |
| POST   | `/api/runtime/apply-launch` | Apply Launch Changes | —          | LaunchApplyBody (application/json) | 200: any |
| GET    | `/api/runtime/pending`      | Runtime Pending      | —          | —                                  | 200: any |
| GET    | `/api/runtime/stale`        | Runtime Stale        | —          | —                                  | 200: any |

### status

| Method | Path                        | Operation              | Parameters | Request body              | Success  |
| ------ | --------------------------- | ---------------------- | ---------- | ------------------------- | -------- |
| GET    | `/api/diagnostics/bundle`   | Diagnostics Bundle     | —          | —                         | 200: any |
| GET    | `/api/live`                 | Live                   | —          | —                         | 200: any |
| POST   | `/api/operations/reconcile` | Reconcile Operations   | —          | —                         | 200: any |
| GET    | `/api/operations/recovery`  | Operation Recovery     | —          | —                         | 200: any |
| GET    | `/api/ready`                | Ready                  | —          | —                         | 200: any |
| GET    | `/api/settings/inference`   | Get Inference Settings | —          | —                         | 200: any |
| PUT    | `/api/settings/inference`   | Put Inference Settings | —          | object (application/json) | 200: any |
| GET    | `/api/status`               | Get System Status      | —          | —                         | 200: any |

### storage

| Method | Path                          | Operation              | Parameters               | Request body                        | Success  |
| ------ | ----------------------------- | ---------------------- | ------------------------ | ----------------------------------- | -------- |
| GET    | `/api/storage/inventory`      | Storage Inventory      | `refresh` query optional | —                                   | 200: any |
| POST   | `/api/storage/cleanup/preview` | Storage Cleanup Preview | —                        | StorageCleanupPreviewBody (JSON)    | 200: any |
| POST   | `/api/storage/cleanup/apply`   | Storage Cleanup Apply   | —                        | StorageCleanupApplyBody (JSON)      | 200: any |

`StorageCleanupPreviewBody` carries `category`, `unit_ids` (opaque ids, up to
200; empty means all cleanable units) and `keep_history` (1–100).
`StorageCleanupApplyBody` carries the preview `plan_id` and `confirm: true`.
Apply refuses a stale plan, a category that is report-only, an oversized scope,
or a concurrent cleanup. Response bodies are documented in
[storage governance](storage-governance.md); the generated OpenAPI document is
authoritative for field-level schemas.

## Operation parameter details

Path, query, header, and cookie fields below use the current OpenAPI definitions. A default is explicit only when the schema declares it. JSON body fields appear in the named schema tables or their route-specific workflow description.

| Operation                                                         | Parameter                  | Location | Type            | Required | Default     | Constraints                     |
| ----------------------------------------------------------------- | -------------------------- | -------- | --------------- | -------- | ----------- | ------------------------------- |
| `GET /api/benchmarks/{model_id}`                                  | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/benchmarks/{model_id}`                                  | `limit`                    | query    | integer         | no       | 20          | minimum: 1; maximum: 100        |
| `GET /api/config-history`                                         | `limit`                    | query    | integer         | no       | 30          | minimum: 1; maximum: 100        |
| `GET /api/config-history/{entry_id}`                              | `entry_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/config-history/{entry_id}/restore`                     | `entry_id`                 | path     | string          | yes      | —           | —                               |
| `DELETE /api/inference/keys/{key_id}`                             | `key_id`                   | path     | string          | yes      | —           | —                               |
| `PATCH /api/inference/keys/{key_id}`                              | `key_id`                   | path     | string          | yes      | —           | —                               |
| `POST /api/inference/keys/{key_id}/rotate`                        | `key_id`                   | path     | string          | yes      | —           | —                               |
| `DELETE /api/media/jobs/{job_id}`                                 | `job_id`                   | path     | string          | yes      | —           | —                               |
| `GET /api/media/assets/{asset_id}`                                | `asset_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/media/artifacts/{job_id}`                               | `job_id`                   | path     | string          | yes      | —           | —                               |
| `GET /api/media/jobs`                                             | `kind`                     | query    | string or null  | no       | —           | maxLength: 64                   |
| `GET /api/media/jobs`                                             | `status`                   | query    | string or null  | no       | —           | maxLength: 32                   |
| `GET /api/media/jobs`                                             | `limit`                    | query    | integer         | no       | 50          | minimum: 1; maximum: 100        |
| `GET /api/media/jobs`                                             | `offset`                   | query    | integer         | no       | 0           | minimum: 0                      |
| `GET /api/media/jobs/{job_id}`                                    | `job_id`                   | path     | string          | yes      | —           | —                               |
| `GET /api/media/jobs/{job_id}/events`                             | `job_id`                   | path     | string          | yes      | —           | —                               |
| `GET /api/media/presets`                                          | `refresh`                  | query    | boolean         | no       | false       | —                               |
| `HEAD /api/media/artifacts/{job_id}`                              | `job_id`                   | path     | string          | yes      | —           | —                               |
| `POST /api/media/jobs/{job_id}/cancel`                            | `job_id`                   | path     | string          | yes      | —           | —                               |
| `DELETE /api/media/audio-results/{audio_id}`                      | `audio_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/media/audio-results`                                    | `limit`                    | query    | integer         | no       | 50          | minimum: 1; maximum: 100        |
| `GET /api/media/audio-results`                                    | `offset`                   | query    | integer         | no       | 0           | minimum: 0                      |
| `GET /api/media/audio-results/{audio_id}`                         | `audio_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/media/audio-results/{audio_id}/audio`                   | `audio_id`                 | path     | string          | yes      | —           | —                               |
| `HEAD /api/media/audio-results/{audio_id}/audio`                  | `audio_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/model-catalog/tasks/{task_id}/cancel`                  | `task_id`                  | path     | string          | yes      | —           | —                               |
| `DELETE /api/model-config-templates/{template_id}`                | `template_id`              | path     | string          | yes      | —           | —                               |
| `PUT /api/model-config-templates/{template_id}`                   | `template_id`              | path     | string          | yes      | —           | —                               |
| `GET /api/models/param-registry`                                  | `engine`                   | query    | string          | no       | "llama_cpp" | —                               |
| `GET /api/models/param-registry`                                  | `model_id`                 | query    | string or null  | no       | —           | —                               |
| `GET /api/models/param-registry`                                  | `rescan`                   | query    | boolean         | no       | false       | —                               |
| `GET /api/models/param-registry`                                  | `family`                   | query    | string or null  | no       | —           | —                               |
| `GET /api/models/param-registry`                                  | `task`                     | query    | string or null  | no       | —           | —                               |
| `GET /api/models/search/{model_id}/file-sizes`                    | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/models/search/{model_id}/file-sizes`                    | `filenames`                | query    | string          | yes      | —           | —                               |
| `DELETE /api/models/{model_id}`                                   | `model_id`                 | path     | string          | yes      | —           | —                               |
| `DELETE /api/models/{model_id}`                                   | `retire_launch_references` | query    | boolean         | no       | false       | —                               |
| `GET /api/models/{model_id}/companions`                           | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/models/{model_id}/config`                               | `model_id`                 | path     | string          | yes      | —           | —                               |
| `PUT /api/models/{model_id}/config`                               | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/config/apply-template`               | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/config/save-template`                | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/connect-test`                        | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/dflash`                              | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/mtp`                                 | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/preview-command`                     | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/projector`                           | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/models/{model_id}/reference-audio`                      | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/reference-audio`                     | `model_id`                 | path     | string          | yes      | —           | —                               |
| `DELETE /api/models/{model_id}/reference-audio/{filename}`        | `model_id`                 | path     | string          | yes      | —           | —                               |
| `DELETE /api/models/{model_id}/reference-audio/{filename}`        | `filename`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/refresh`                             | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/runtime/apply`                       | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/models/{model_id}/runtime/apply/{operation_id}`         | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/models/{model_id}/runtime/apply/{operation_id}`         | `operation_id`             | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/runtime/apply/{operation_id}/cancel` | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/runtime/apply/{operation_id}/cancel` | `operation_id`             | path     | string          | yes      | —           | —                               |
| `GET /api/models/{model_id}/saved-command`                        | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/start`                               | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/models/{model_id}/stop`                                | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/proxy/lifecycle/{action}`                              | `action`                   | path     | string          | yes      | —           | —                               |
| `DELETE /api/proxy/models/{model_id}/logs`                        | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/proxy/models/{model_id}/logs`                           | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/proxy/models/{model_id}/logs`                           | `search`                   | query    | string          | no       | ""          | —                               |
| `GET /api/proxy/models/{model_id}/logs`                           | `level`                    | query    | string          | no       | ""          | —                               |
| `GET /api/proxy/models/{model_id}/logs`                           | `download`                 | query    | boolean         | no       | false       | —                               |
| `GET /api/proxy/models/{model_id}/logs`                           | `limit`                    | query    | integer         | no       | 5000        | —                               |
| `POST /api/proxy/models/{model_id}/preload`                       | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/proxy/models/{model_id}/preload`                       | `warm`                     | query    | boolean         | no       | false       | —                               |
| `POST /api/proxy/models/{model_id}/reload`                        | `model_id`                 | path     | string          | yes      | —           | —                               |
| `POST /api/proxy/models/{model_id}/unload`                        | `model_id`                 | path     | string          | yes      | —           | —                               |
| `GET /api/proxy/requests`                                         | `limit`                    | query    | integer         | no       | 100         | minimum: 1; maximum: 100        |
| `GET /api/proxy/requests`                                         | `offset`                   | query    | integer         | no       | 0           | minimum: 0                      |
| `GET /api/proxy/requests`                                         | `model`                    | query    | string          | no       | ""          | —                               |
| `GET /api/proxy/requests`                                         | `key_id`                   | query    | string          | no       | ""          | —                               |
| `GET /api/proxy/requests`                                         | `state`                    | query    | string          | no       | ""          | —                               |
| `GET /api/proxy/requests`                                         | `status`                   | query    | integer or null | no       | —           | —                               |
| `GET /api/proxy/requests`                                         | `outcome`                  | query    | string          | no       | ""          | pattern: ^(\|4xx\|5xx\|errors)$ |
| `GET /api/proxy/requests`                                         | `search`                   | query    | string          | no       | ""          | —                               |
| `DELETE /v1/audio/{rest}`                                         | `rest`                     | path     | string          | yes      | —           | —                               |
| `GET /v1/audio/{rest}`                                            | `rest`                     | path     | string          | yes      | —           | —                               |
| `HEAD /v1/audio/{rest}`                                           | `rest`                     | path     | string          | yes      | —           | —                               |
| `OPTIONS /v1/audio/{rest}`                                        | `rest`                     | path     | string          | yes      | —           | —                               |
| `PATCH /v1/audio/{rest}`                                          | `rest`                     | path     | string          | yes      | —           | —                               |
| `POST /v1/audio/{rest}`                                           | `rest`                     | path     | string          | yes      | —           | —                               |
| `PUT /v1/audio/{rest}`                                            | `rest`                     | path     | string          | yes      | —           | —                               |

## Named request and response schemas

Fields use OpenAPI types/constraints plus service-supported values for runtime mode and history item kind. “Required” describes presence; `null` in a type describes a nullable value. A dash in Default means the schema declares no explicit default. Runtime settings and free-form service validation can add constraints described in the feature guide.

### ActionConfirmBody

| Field                  | Type           | Required | Default | Constraints |
| ---------------------- | -------------- | -------- | ------- | ----------- |
| `confirm_operation_id` | string or null | no       | —       | —           |
| `confirm_state`        | string or null | no       | —       | —           |

### ApplyConfigTemplateBody

| Field             | Type            | Required | Default  | Constraints                                      |
| ----------------- | --------------- | -------- | -------- | ------------------------------------------------ |
| `apply_engines`   | string          | no       | "active" | `active`, `all`, `set_engine`, or `routing`      |
| `include_routing` | boolean or null | no       | —        | —                                                |
| `persist`         | boolean         | no       | false    | —                                                |
| `template_id`     | string          | yes      | —        | —                                                |

### AudioResultListResponse

| Field    | Type                         | Required | Default | Constraints |
| -------- | ---------------------------- | -------- | ------- | ----------- |
| `items`  | array of AudioResultResponse | no       | —       | —           |
| `limit`  | integer                      | no       | 50      | —           |
| `offset` | integer                      | no       | 0       | —           |
| `total`  | integer                      | no       | 0       | —           |

### AudioResultResponse

| Field         | Type           | Required | Default | Constraints |
| ------------- | -------------- | -------- | ------- | ----------- |
| `channels`    | integer or null| no       | —       | —           |
| `created_at`  | string         | yes      | —       | —           |
| `duration_s`  | number or null | no       | —       | —           |
| `filename`    | string         | yes      | —       | —           |
| `id`          | string         | yes      | —       | —           |
| `input`       | object or null | no       | —       | —           |
| `kind`        | `audio`        | no       | "audio" | —           |
| `label`       | string         | yes      | —       | —           |
| `mime_type`   | string         | yes      | —       | —           |
| `model_id`    | string         | no       | ""      | —           |
| `model_label` | string         | no       | ""      | —           |
| `prompt`      | string         | no       | ""      | —           |
| `sample_rate` | integer or null| no       | —       | —           |
| `size`        | integer        | yes      | —       | —           |
| `task`        | string         | no       | ""      | —           |
| `task_label`  | string         | no       | ""      | —           |
| `url`         | string         | yes      | —       | —           |

### BackupApplyResponse

| Field     | Type   | Required | Default | Constraints |
| --------- | ------ | -------- | ------- | ----------- |
| `notice`  | string | yes      | —       | —           |
| `outcome` | string | yes      | —       | —           |
| `plan_id` | string | yes      | —       | —           |

### BackupItemResponse

| Field      | Type           | Required | Default | Constraints |
| ---------- | -------------- | -------- | ------- | ----------- |
| `action`   | string         | yes      | —       | —           |
| `id`       | string         | yes      | —       | —           |
| `kind`     | string         | yes      | —       | —           |
| `local_id` | string or null | no       | —       | —           |
| `reason`   | string or null | no       | —       | —           |

### BackupPreviewResponse

| Field            | Type                        | Required | Default | Constraints |
| ---------------- | --------------------------- | -------- | ------- | ----------- |
| `applicable`     | boolean                     | yes      | —       | —           |
| `items`          | array of BackupItemResponse | yes      | —       | —           |
| `limits`         | map of array of string      | yes      | —       | —           |
| `notice`         | string                      | yes      | —       | —           |
| `plan_id`        | string or null              | yes      | —       | —           |
| `revisions`      | map of string               | yes      | —       | —           |
| `schema_version` | integer                     | yes      | —       | —           |

### BackupReconcileResponse

| Field      | Type            | Required | Default | Constraints |
| ---------- | --------------- | -------- | ------- | ----------- |
| `outcome`  | string          | yes      | —       | —           |
| `replayed` | integer or null | no       | —       | —           |

### BenchmarkResponse

| Field                            | Type            | Required | Default | Constraints |
| -------------------------------- | --------------- | -------- | ------- | ----------- |
| `completion_tokens`              | integer or null | yes      | —       | —           |
| `config_fingerprint`             | string          | yes      | —       | —           |
| `config_revision`                | string          | yes      | —       | —           |
| `created_at`                     | number          | yes      | —       | —           |
| `id`                             | string          | yes      | —       | —           |
| `max_tokens`                     | integer         | yes      | —       | —           |
| `model_id`                       | string          | yes      | —       | —           |
| `output_preview`                 | string          | yes      | —       | —           |
| `peak_observed_gpu_memory_bytes` | integer or null | yes      | —       | —           |
| `prompt`                         | string          | yes      | —       | —           |
| `proxy_name`                     | string          | yes      | —       | —           |
| `repeats`                        | integer         | no       | 1       | —           |
| `runs`                           | array           | no       | —       | —           |
| `aggregate`                      | object or null  | no       | —       | —           |
| `time_to_first_token_ms`         | number          | yes      | —       | —           |
| `tokens_per_second`              | number or null  | yes      | —       | —           |
| `total_seconds`                  | number          | yes      | —       | —           |
| `warmup`                         | integer         | no       | 0       | —           |

### BenchmarkRunBody

| Field        | Type    | Required | Default                                      | Constraints                   |
| ------------ | ------- | -------- | -------------------------------------------- | ----------------------------- |
| `max_tokens` | integer | no       | 64                                           | minimum: 1.0; maximum: 512.0  |
| `model_id`   | string  | yes      | —                                            | minLength: 1; maxLength: 300  |
| `prompt`     | string  | no       | "Reply with a short description of the sky." | minLength: 1; maxLength: 1000 |
| `repeats`    | integer | no       | 1                                            | minimum: 1.0; maximum: 5.0    |
| `warmup`     | integer | no       | 0                                            | minimum: 0.0; maximum: 3.0    |

### Body_create_audio_result_api_media_audio_results_post

| Field         | Type           | Required | Default | Constraints |
| ------------- | -------------- | -------- | ------- | ----------- |
| `channels`    | string or null | no       | —       | —           |
| `file`        | string         | yes      | —       | —           |
| `filename`    | string or null | no       | —       | —           |
| `input_json`  | string or null | no       | —       | —           |
| `label`       | string or null | no       | —       | —           |
| `model_id`    | string or null | no       | —       | —           |
| `model_label` | string or null | no       | —       | —           |
| `prompt`      | string or null | no       | —       | —           |
| `sample_rate` | string or null | no       | —       | —           |
| `task`        | string or null | no       | —       | —           |
| `task_label`  | string or null | no       | —       | —           |

### Body_upload_media_asset_api_media_assets_post

| Field  | Type   | Required | Default | Constraints |
| ------ | ------ | -------- | ------- | ----------- |
| `file` | string | yes      | —       | —           |

### Body_upload_model_reference_audio_api_models__model_id__reference_audio_post

| Field  | Type   | Required | Default | Constraints |
| ------ | ------ | -------- | ------- | ----------- |
| `file` | string | yes      | —       | —           |

### CommitSummary

| Field         | Type           | Required | Default | Constraints |
| ------------- | -------------- | -------- | ------- | ----------- |
| `commit_date` | string or null | no       | —       | —           |
| `message`     | string or null | no       | —       | —           |
| `sha`         | string or null | no       | —       | —           |

### DeleteGroupRequest

| Field                      | Type    | Required | Default | Constraints |
| -------------------------- | ------- | -------- | ------- | ----------- |
| `huggingface_id`           | string  | yes      | —       | —           |
| `retire_launch_references` | boolean | no       | false   | —           |

### HTTPValidationError

| Field    | Type                     | Required | Default | Constraints |
| -------- | ------------------------ | -------- | ------- | ----------- |
| `detail` | array of ValidationError | no       | —       | —           |

### HistoryChangeResponse

| Field    | Type   | Required | Default | Constraints |
| -------- | ------ | -------- | ------- | ----------- |
| `after`  | any    | yes      | —       | —           |
| `before` | any    | yes      | —       | —           |
| `path`   | string | yes      | —       | —           |

### HistoryDiffResponse

| Field              | Type                           | Required | Default | Constraints |
| ------------------ | ------------------------------ | -------- | ------- | ----------- |
| `changes`          | array of HistoryChangeResponse | yes      | —       | —           |
| `created_at`       | string                         | yes      | —       | —           |
| `current_revision` | string                         | yes      | —       | —           |
| `document`         | string                         | yes      | —       | —           |
| `id`               | string                         | yes      | —       | —           |
| `reason`           | string                         | yes      | —       | —           |

### HistoryEntryResponse

| Field        | Type   | Required | Default | Constraints |
| ------------ | ------ | -------- | ------- | ----------- |
| `created_at` | string | yes      | —       | —           |
| `document`   | string | yes      | —       | —           |
| `id`         | string | yes      | —       | —           |
| `reason`     | string | yes      | —       | —           |

### HistoryRestoreBody

| Field               | Type                                | Required | Default | Constraints                  |
| ------------------- | ----------------------------------- | -------- | ------- | ---------------------------- |
| `expected_revision` | string                              | yes      | —       | minLength: 1; maxLength: 200 |
| `item_id`           | string                              | yes      | —       | minLength: 1; maxLength: 240 |
| `kind`              | `preference` / `model` / `template` | yes      | —       | —                            |

### HistoryRestoreResponse

| Field      | Type   | Required | Default | Constraints |
| ---------- | ------ | -------- | ------- | ----------- |
| `document` | string | yes      | —       | —           |
| `item_id`  | string | yes      | —       | —           |
| `kind`     | string | yes      | —       | —           |
| `notice`   | string | yes      | —       | —           |
| `outcome`  | string | yes      | —       | —           |
| `revision` | string | yes      | —       | —           |

### LaunchApplyBody

| Field    | Type                         | Required | Default | Constraints |
| -------- | ---------------------------- | -------- | ------- | ----------- |
| `mode`   | `restart_now` / `next_start` | yes      | —       | —           |
| `models` | array of LaunchApplyEntry    | yes      | —       | —           |

### LaunchApplyEntry

| Field                         | Type           | Required | Default | Constraints |
| ----------------------------- | -------------- | -------- | ------- | ----------- |
| `catalog_id`                  | string         | yes      | —       | —           |
| `expected_desired_revision`   | string or null | no       | —       | —           |
| `expected_published_revision` | string or null | no       | —       | —           |
| `idempotency_key`             | string         | yes      | —       | —           |

### MediaAssetResponse

| Field       | Type   | Required | Default | Constraints |
| ----------- | ------ | -------- | ------- | ----------- |
| `asset_id`  | string | yes      | —       | —           |
| `filename`  | string | yes      | —       | —           |
| `mime_type` | string | yes      | —       | —           |
| `sha256`    | string | yes      | —       | —           |
| `size`      | integer | yes     | —       | —           |
| `url`       | string | yes      | —       | —           |

### MediaCapabilities

| Field         | Type                           | Required | Default | Constraints |
| ------------- | ------------------------------ | -------- | ------- | ----------- |
| `binary_path` | string or null                 | no       | —       | —           |
| `checks`      | array of MediaCapabilityCheck  | no       | —       | —           |
| `engine_id`   | string                         | yes      | —       | —           |
| `engine_label`| string                         | yes      | —       | —           |
| `probed_at`   | string or number or null       | no       | —       | —           |
| `ready`       | boolean                        | no       | false   | —           |
| `timeout`     | number or null                 | no       | —       | —           |

### MediaCapabilityCheck

| Field    | Type                     | Required | Default | Constraints |
| -------- | ------------------------ | -------- | ------- | ----------- |
| `detail` | string                   | no       | ""      | —           |
| `id`     | string                   | yes      | —       | —           |
| `label`  | string                   | yes      | —       | —           |
| `status` | `ok` / `failed` / `skipped` | yes   | —       | —           |

### MediaGpuProfile

| Field              | Type          | Required | Default | Constraints |
| ------------------ | ------------- | -------- | ------- | ----------- |
| `devices`          | array of integer | no    | —       | —           |
| `engine_id`        | string        | yes      | —       | —           |
| `evicts`           | array of string | no     | —       | —           |
| `flags`            | array of string | no     | —       | —           |
| `id`               | string        | yes      | —       | —           |
| `label`            | string        | yes      | —       | —           |
| `leased`           | boolean       | no       | false   | —           |
| `safety_floor_mib` | integer       | no       | 0       | —           |

### MediaJobCreate

| Field            | Type            | Required | Default | Constraints                              |
| ---------------- | --------------- | -------- | ------- | ---------------------------------------- |
| `gpu_profile`    | string          | yes      | —       | minLength: 1; maxLength: 128             |
| `params`         | object          | no       | {}      | Resolved parameters; unknown keys rejected |
| `preset_id`      | string          | yes      | —       | minLength: 1; maxLength: 128             |
| `prompt`         | string          | yes      | —       | minLength: 1; maxLength: 4000            |
| `ref_asset_ids`  | array of string | no       | []      | maxItems: 9                              |

Manifest parameter keys may be supplied as top-level extras beside `params`; explicit
`params` values win. `ref_asset_ids` must resolve to uploaded assets and stay within the
preset's `max_reference_images`.

### MediaJobListResponse

| Field    | Type                      | Required | Default | Constraints |
| -------- | ------------------------- | -------- | ------- | ----------- |
| `items`  | array of MediaJobResponse | no       | —       | —           |
| `limit`  | integer                   | no       | 50      | —           |
| `offset` | integer                   | no       | 0       | —           |
| `total`  | integer                   | no       | 0       | —           |

### MediaJobResponse

| Field               | Type                 | Required | Default | Constraints |
| ------------------- | -------------------- | -------- | ------- | ----------- |
| `artifact_path`     | string or null       | no       | —       | —           |
| `artifact_url`      | string or null       | no       | —       | —           |
| `created_at`        | string               | yes      | —       | —           |
| `engine_id`         | string               | yes      | —       | —           |
| `error`             | string or null       | no       | —       | —           |
| `events_url`        | string               | yes      | —       | —           |
| `finished_at`       | string or null       | no       | —       | —           |
| `gpu_profile`       | string               | yes      | —       | —           |
| `gpu_profile_label` | string or null       | no       | —       | —           |
| `id`                | string               | yes      | —       | —           |
| `kind`              | string               | yes      | —       | —           |
| `media_meta`        | object or null       | no       | —       | —           |
| `media_meta_json`   | string or null       | no       | —       | —           |
| `params`            | object               | no       | {}      | —           |
| `params_json`       | string               | yes      | —       | —           |
| `pgid`              | integer or null      | no       | —       | —           |
| `pid`               | integer or null      | no       | —       | —           |
| `preset_id`         | string               | yes      | —       | —           |
| `progress`          | MediaProgress        | no       | stage "" | —          |
| `progress_json`     | string or null       | no       | —       | —           |
| `started_at`        | string or null       | no       | —       | —           |
| `status`            | `queued` / `evicting_gpus` / `running` / `postprocessing` / `completed` / `failed` / `cancelled` | yes | — | — |

The model allows extra fields; `gpu_profile_label` is added by the service. Raw database
columns are preserved beside parsed `params`, `progress` and `media_meta`.

### MediaOutputSpec

| Field        | Type                    | Required | Default | Constraints |
| ------------ | ----------------------- | -------- | ------- | ----------- |
| `artifact`   | string                  | yes      | —       | —           |
| `media_kind` | `video` / `image`       | yes      | —       | —           |
| `mime_type`  | string                  | yes      | —       | —           |
| `mode`       | `file` / `directory`    | yes      | —       | —           |
| `pattern`    | string or null          | no       | —       | —           |

### MediaParamSpec

| Field         | Type                                              | Required | Default | Constraints |
| ------------- | ------------------------------------------------- | -------- | ------- | ----------- |
| `choices`     | array                                             | no       | —       | —           |
| `default`     | any                                               | no       | —       | —           |
| `description` | string                                            | no       | ""      | —           |
| `key`         | string                                            | yes      | —       | —           |
| `label`       | string                                            | no       | ""      | —           |
| `max`         | number or null                                    | no       | —       | —           |
| `min`         | number or null                                    | no       | —       | —           |
| `placeholder` | string                                            | no       | ""      | —           |
| `step`        | number or null                                    | no       | —       | —           |
| `type`        | `enum` / `integer` / `number` / `boolean` / `string` | yes   | —       | —           |
| `unit`        | string or null                                    | no       | —       | —           |

### MediaPreset

| Field                  | Type                 | Required | Default | Constraints |
| ---------------------- | -------------------- | -------- | ------- | ----------- |
| `allowed_gpu_profiles` | array of string      | no       | —       | —           |
| `defaults`             | object               | no       | —       | —           |
| `description`          | string               | no       | ""      | —           |
| `engine_id`            | string               | yes      | —       | —           |
| `engine_label`         | string               | no       | ""      | —           |
| `id`                   | string               | yes      | —       | —           |
| `kind`                 | string               | yes      | —       | —           |
| `kind_label`           | string               | no       | ""      | —           |
| `label`                | string               | yes      | —       | —           |
| `max_reference_images` | integer              | no       | 0       | —           |
| `output`               | MediaOutputSpec      | yes      | —       | —           |
| `params`               | array of MediaParamSpec | no    | —       | —           |
| `prompt`               | MediaPromptSpec      | no       | —       | —           |
| `stages`               | array of MediaStage  | no       | —       | —           |
| `subcommand`           | array of string      | no       | —       | —           |

### MediaPresetsResponse

| Field          | Type                     | Required | Default | Constraints |
| -------------- | ------------------------ | -------- | ------- | ----------- |
| `capabilities` | array of MediaCapabilities | no     | —       | —           |
| `gpu_profiles` | array of MediaGpuProfile | no       | —       | —           |
| `presets`      | array of MediaPreset     | no       | —       | —           |
| `ready`        | boolean                  | yes      | —       | —           |

The response also carries `generated_at` (UTC ISO timestamp).

### MediaProgress

| Field         | Type           | Required | Default | Constraints |
| ------------- | -------------- | -------- | ------- | ----------- |
| `elapsed_s`   | number         | no       | 0       | —           |
| `message`     | string or null | no       | —       | —           |
| `stage`       | string         | yes      | —       | —           |
| `step`        | integer or null| no       | —       | —           |
| `total_steps` | integer or null| no       | —       | —           |

The progress parser may add `updated_at`; extra fields are preserved.

### MediaPromptSpec

| Field         | Type    | Required | Default   | Constraints |
| ------------- | ------- | -------- | --------- | ----------- |
| `label`       | string  | no       | "Prompt"  | —           |
| `max_length`  | integer | no       | 4000      | minimum: 1  |
| `placeholder` | string  | no       | ""        | —           |
| `required`    | boolean | no       | true      | —           |

### MediaStage

| Field   | Type   | Required | Default | Constraints |
| ------- | ------ | -------- | ------- | ----------- |
| `id`    | string | yes      | —       | —           |
| `label` | string | yes      | —       | —           |

### ProxySettingsBody

| Field                         | Type                             | Required | Default | Constraints                             |
| ----------------------------- | -------------------------------- | -------- | ------- | --------------------------------------- |
| `allow_anonymous`             | boolean                          | no       | true    | —                                       |
| `default_model`               | string or null                   | no       | —       | —                                       |
| `default_output_tokens`       | integer                          | no       | 4096    | minimum: 1.0; maximum: 1000000.0        |
| `drain_timeout_seconds`       | number                           | no       | 30      | maximum: 3600.0; exclusiveMinimum: 0.0  |
| `global_concurrency`          | integer or null                  | no       | —       | —                                       |
| `history_max_rows`            | integer                          | no       | 100000  | minimum: 100.0; maximum: 1000000.0      |
| `history_retention_days`      | integer                          | no       | 7       | minimum: 1.0; maximum: 365.0            |
| `idle_ttl_seconds`            | number or null                   | no       | —       | —                                       |
| `max_body_bytes`              | integer or null                  | no       | —       | —                                       |
| `max_connections`             | integer                          | no       | 200     | minimum: 1.0; maximum: 100000.0         |
| `max_keepalive_connections`   | integer                          | no       | 40      | minimum: 1.0; maximum: 100000.0         |
| `max_loaded_models`           | integer or null                  | no       | —       | —                                       |
| `max_queue_size`              | integer                          | no       | 100     | minimum: 1.0; maximum: 100000.0         |
| `per_model_concurrency`       | integer or null                  | no       | —       | —                                       |
| `pool_timeout_seconds`        | number                           | no       | 10      | maximum: 3600.0; exclusiveMinimum: 0.0  |
| `proxy_port`                  | integer                          | no       | 2000    | minimum: 1.0; maximum: 65535.0          |
| `queue_timeout_seconds`       | number                           | no       | 30      | maximum: 3600.0; exclusiveMinimum: 0.0  |
| `readiness_timeout_seconds`   | number                           | no       | 2700    | maximum: 86400.0; exclusiveMinimum: 0.0 |
| `request_timeout_seconds`     | number or null                   | no       | —       | —                                       |
| `routing_aliases`             | map of string or array of string | no       | —       | —                                       |
| `stream_idle_timeout_seconds` | number or null                   | no       | —       | —                                       |
| `vram_admission`              | `off` / `warn` / `enforce`       | no       | off     | —                                       |
| `vram_estimates`              | map of string to integer         | no       | —       | —                                       |
| `vram_safety_margin_mib`      | integer                          | no       | 1024    | minimum: 0.0; maximum: 1048576.0        |

### ReleaseSummary

| Field          | Type           | Required | Default | Constraints |
| -------------- | -------------- | -------- | ------- | ----------- |
| `html_url`     | string or null | no       | —       | —           |
| `published_at` | string or null | no       | —       | —           |
| `tag_name`     | string         | yes      | —       | —           |

### RuntimeApplyBody

| Field                         | Type                         | Required | Default | Constraints |
| ----------------------------- | ---------------------------- | -------- | ------- | ----------- |
| `confirm_operation_id`        | string or null               | no       | —       | —           |
| `confirm_state`               | string or null               | no       | —       | —           |
| `expected_desired_revision`   | string or null               | no       | —       | —           |
| `expected_published_revision` | string or null               | no       | —       | —           |
| `idempotency_key`             | string                       | yes      | —       | —           |
| `mode`                        | `restart_now` / `next_start` | yes      | —       | —           |

### SafetensorsBundleRequest

| Field            | Type            | Required | Default | Constraints |
| ---------------- | --------------- | -------- | ------- | ----------- |
| `files`          | array of object | yes      | —       | —           |
| `huggingface_id` | string          | yes      | —       | —           |
| `model_id`       | integer or null | no       | —       | —           |

### SaveConfigTemplateBody

| Field             | Type           | Required | Default | Constraints |
| ----------------- | -------------- | -------- | ------- | ----------- |
| `config`          | object or null | no       | —       | —           |
| `description`     | string         | no       | ""      | —           |
| `engines_scope`   | string         | no       | "all"   | —           |
| `include_routing` | boolean        | no       | false   | —           |
| `name`            | string         | yes      | —       | —           |
| `use_saved`       | boolean        | no       | false   | —           |

### SessionLogin

| Field   | Type   | Required | Default | Constraints |
| ------- | ------ | -------- | ------- | ----------- |
| `token` | string | yes      | —       | —           |

### TemplateCreateBody

| Field             | Type           | Required | Default | Constraints              |
| ----------------- | -------------- | -------- | ------- | ------------------------ |
| `config`          | object or null | no       | —       | —                        |
| `description`     | string         | no       | ""      | —                        |
| `engines_scope`   | string         | no       | "all"   | pattern: ^(all\|active)$ |
| `include_routing` | boolean        | no       | false   | —                        |
| `name`            | string         | yes      | —       | —                        |
| `source_model_id` | string or null | no       | —       | —                        |

### TemplateUpdateBody

| Field         | Type           | Required | Default | Constraints |
| ------------- | -------------- | -------- | ------- | ----------- |
| `description` | string or null | no       | —       | —           |
| `name`        | string or null | no       | —       | —           |

### UpdateCheckResponse

| Field            | Type                   | Required | Default | Constraints |
| ---------------- | ---------------------- | -------- | ------- | ----------- |
| `latest_commit`  | CommitSummary or null  | no       | —       | —           |
| `latest_release` | ReleaseSummary or null | no       | —       | —           |

### ValidationError

| Field   | Type                       | Required | Default | Constraints |
| ------- | -------------------------- | -------- | ------- | ----------- |
| `ctx`   | object                     | no       | —       | —           |
| `input` | any                        | no       | —       | —           |
| `loc`   | array of string or integer | yes      | —       | —           |
| `msg`   | string                     | yes      | —       | —           |
| `type`  | string                     | yes      | —       | —           |

## Source references

- [FastAPI application and router registration](../backend/main.py)
- [Native inference dataplane](../backend/proxy/studio/dataplane.py)
- [Native runtime manager and routing snapshots](../backend/proxy/studio/manager.py)
- [Model management routes](../backend/routes/models.py)
- [Proxy management routes](../backend/routes/proxy_admin.py)
- [Runtime plan and batch apply routes](../backend/routes/runtime.py)
- [Inference-key routes](../backend/routes/inference_keys.py)
- [Portable backup routes](../backend/routes/config_backup.py)
- [Configuration-history routes](../backend/routes/config_history.py)
- [Benchmark routes](../backend/routes/benchmarks.py)
- [Media job routes](../backend/media/routes.py), [service](../backend/media/service.py), [runner](../backend/media/runner.py)
- [Media manifest projection](../backend/media/manifest.py), [capability probes](../backend/media/capabilities.py), [command builder](../backend/media/command.py)
- [Media store](../backend/media/store.py), [assets](../backend/media/assets.py), [events](../backend/media/events.py), [artifact verification](../backend/media/ffprobe.py)
- [Audio result store](../backend/media/audio_results.py), [audio result routes](../backend/media/audio_routes.py)
- [OpenAI-style media task mapping and errors](../backend/media/openai_tasks.py), [management-origin passthrough](../backend/media/openai_proxy.py)
- [Model-level media task fields](../backend/models/config.py), [engine task-handler metadata](../backend/routes/engines.py)
- [Shared GPU lease coordinator](../backend/proxy/studio/leases.py), [1CatRT one-shot declaration](../backend/engines/definitions/1catrt.yaml)
