# Native proxy operations

The Proxy page owns gateway configuration, keys, request history and diagnostics.
Models owns starting/stopping models and warming a running text/embedding model.
The native proxy owns the routing, policy, accounting, and process behavior described here.

## Model identity and live routing

Catalog IDs select managed records; stable runtime IDs identify processes and launch generations. A primary API alias and additional ordinary aliases expose names for the same real model. Request presets in `set_params_by_id` expose a suffix such as `assistant:no-thinking` and apply selected JSON overrides to that same process.

A preset can force `thinking_effort` or a nested path such as `chat_template_kwargs.enable_thinking`. A dotted path targets a nested field, a backslash escapes a literal dot, and a trailing `?` marks a default applied only when absent. Boolean false and other JSON types retain their values. The preset editor validates object shape and suffix uniqueness; the `model` parameter remains managed by Studio.

Proxy `routing_aliases` map names to a single target or an ordered target list. A multi-target alias selects targets round-robin. A target can be a real-model alias or request preset. `default_model` selects the target when the request omits a model name, including a routing alias or request preset.

Live publication swaps an immutable routing snapshot. Accepted work retains its target and existing streams continue. Routing changes do not reload unrelated engines. Ordinary alias/request-preset configuration is saved on the model; gateway routing groups are saved under Proxy → Settings & routing.

## Lifecycle and application

Start, Stop, Restart, and Restart & apply control the native listener/runtime. Restart rebuilds runtime resources and drains the proxy's owned engines. Serving limits and port changes require that lifecycle action. Default targets, routing aliases, and applicable access-policy publication apply live.

Per-model start/stop, preload/warm, reload, logs, and runtime-apply APIs provide narrower actions. Launch settings have desired, published, and running revisions. `restart_now` applies to the selected running model; `next_start` publishes for future process creation. Sequential batch apply uses `/api/runtime/apply-launch`, runs entries in order, and stops after failure. See [runtime architecture](launch-manifests-plan.md) for intent/revision and recovery details.

## Request observation

The Requests tab shows live requests and retained metadata, 100 per page. Filter
by key, resolved model, state, exact HTTP status, HTTP outcome group (4xx/5xx), or metadata search. Details include
request ID, client key ID/name, requested alias, resolved model, queue position,
queue wait, model acquisition, proxy TTFT, time to first visible text, first/last
output events, output interval, terminal event, total duration, bytes, normalized
usage fields, reservations, and a failure reason. No prompts,
completion bodies, authorization values, or query-string credentials are stored.
Unknown usage is shown as unknown, not zero. Proxy TTFT is unavailable when an
engine does not send recognizable generated-output events. Records distinguish
the client's explicit `stream` intent from the actual response transport
(`sse`, `buffered`, `html`, `opaque`). A buffered chat/completions response has
no first-output event before its complete body, so TTFT is recorded as unknown
and labelled `non-stream`; the request remains in `forwarding` (not
`streaming`) for its whole generation. A request that asked for streaming but
received a buffered body is flagged `stream_requested_but_buffered`.

For `/version`, `/props` and `/v1/props`, Studio first asks an already-running
model's engine; a 404/405 or non-JSON answer falls back to a synthesized
llama.cpp/vLLM-compatible payload. `/api/tags`, `/api/show`, `/api/v1/models`
and `/v1/models/{model}` are rendered from the accessible catalog. These
discovery routes never load a model and do not appear in request history.
Their capability metadata comes from the compiled model launch: recorded model
modalities, a configured projector, and any input modality enabled by an
engine-declared `launch_policy.input_modality_params` switch (for example
NInfer-All's `vision` setting). The Ollama-compatible `vision` capability and
the LM Studio-compatible `vlm` model type follow that `image` input entry.

Observation uses a versioned, protocol-aware record
(`backend/proxy/studio/observation.py`). Schema version 1 records the engine,
installed build revision, protocol adapter, field provenance, quality flags and
observation failure reasons. The same finalized record feeds request history,
registry statistics, benchmarks and settlement; the registry never consumes raw
pre-normalization counts. Usage authority is separate from transport completion:

- Nonstream usage is authoritative only after the bounded scanner proves one
  complete JSON root with valid container, primitive and escape grammar and no
  trailing data. The scanner never buffers the response body.
- SSE `[DONE]` is stream termination, not proof that a preceding usage snapshot
  is final. A terminal error after usage keeps the observed counts but never
  promotes them to authoritative or replaces the conservative reservation.
- `response.completed`, `response.incomplete` and `response.failed` are terminal
  envelopes; a final usage envelope on a failed generation may still be
  authoritative chargeable usage.
- Chat `delta.content`, completion `choices[].text`, Responses text, tool-call
  and reasoning deltas, and native llama/SGLang content all count as generated
  output for TTFT and decode-rate boundaries. Reasoning and tool output are
  recognized as output but are not counted as visible text.
- Audio event detection stays separate; audio durations/RTF are never mapped to
  text output-token charges.

### Statistics contract

The UI can explain why two rates differ because each metric has one definition:

| Metric | Definition |
| --- | --- |
| Proxy TTFT | Raw request start to first recognized generated-output event. Includes queue/model acquisition/startup and Studio overhead; event-observed approximation. |
| Time to first visible text | Request start to first non-empty user-visible text delta. Can follow reasoning/tool output. |
| Proxy output interval | First to last generated-output event. Excludes TTFT and terminal cleanup. |
| Proxy decode rate | `(output tokens - 1) / output interval` for a verified single sequence. Approximate when events bundle or omit tokens. |
| Engine start to ready | Process spawn to the first verified readiness response for the cold-started engine generation. Separate metric; never folded into request latency, TTFT or token rates. |
| Effective request throughput | Output tokens / request duration excluding cold-start engine startup; still includes prefill and decode. |
| Engine decode rate | Engine-reported/adapter-derived value with its original numerator and timing semantics. |
| Lifetime wall-clock throughput | Output tokens / wall time since the generation became ready. Idle time after readiness counts; startup time does not. |
| Rolling 10 s / 60 s throughput | Completion-attributed output tokens over the explicit trailing window, measured only after the generation became ready. |
| Input cache hit ratio | `sum(cached input) / sum(total input)` over the cache-known cohort, with coverage shown. |

A delayed terminal event or EOF does not change the decode measurement. Missing
or incompatible coverage suppresses a rate instead of manufacturing one from a
tiny denominator. Ratios never treat unknown cache reporting as zero. Engine and
proxy rates remain side by side; their difference is not automatically proxy
overhead.

The summary's **Latency p50 / p95** and **TTFT p50 / p95** use `latency_excluding_startup_ms`
and `ttft_excluding_startup_ms`: when a request waited through an engine cold start, the
measured start-to-ready duration is removed (floored at zero). Request history keeps the raw
`latency_ms`/`ttft_ms` and adds `engine_start_to_ready_ms` plus both derived fields; the
inspector shows them separately. **Engine start to ready** is its own p50/p95 series
(`p50_engine_start_to_ready_ms`, `p95_engine_start_to_ready_ms`,
`engine_start_to_ready_samples`), with per-engine history on the engine fleet cards.

Studio also owns the engine flags that make metrics trustworthy. When the
active build's scanned parameter catalog proves support, Studio adds
`--metrics` and `--perf` for llama.cpp-family engines,
`--enable-prompt-tokens-details`, `--enable-force-include-usage` and
`--kv-cache-metrics` for 1Cat-vLLM/vLLM, and `--enable-cache-report`,
`--enable-metrics` and `--stream-response-default-include-usage` for
SGLang/SGLang-V100. audio.cpp gets `--log` for its framework progress stream.
NInfer-All gets `--log-level info` and a rotated structured request-metadata
log (`--request-log-jsonl` under the data logs directory); its `--devices`
list follows Studio's explicit GPU selection. These flags are reserved: a
model's `custom_args` cannot duplicate or override them.
Studio also reserves log destination/suppression flags such as
llama.cpp's `--log-file`/`--log-disable`, vLLM's `--log-config-file` and
`--disable-log-stats`, SGLang's `--log-requests-target`, LMDeploy's
`--log-level`, and audio.cpp's `--log-file`, so a saved setting cannot hide the
stream from the viewer. The catalog gate means older builds without a flag are
started without it rather than failing on an unknown argument. Engine
Prometheus endpoints stay engine-owned; Studio does not map their values onto
proxy rates. The full audit is in
[`engine-observability-flags.md`](engine-observability-flags.md).

Input token fields are independent: logical total, cached subset, derived
uncached input, engine processed prompt work, preflight count and admission
reservation. A missing cache subset leaves the exact total usable and marks the
cache count unknown. If `cached > total`, the total is retained, derived cache
values are suppressed, and a metadata-only discrepancy reason is recorded.

Header, query-key and UI-cookie credentials resolve to the same client identity
before model/scope checks. Explicit header credentials take precedence; invalid
credentials do not fall through to cookies. UI cookies are HttpOnly, namespace
scoped, and grant GET/HEAD navigation only. Browser navigation remains subject
to model restrictions and request/concurrency policies. Token-budgeted UI keys
may fetch static UI assets and known metadata endpoints, not arbitrary GET
inference routes.

Client disconnects cancel queued, loading and upstream streaming work, even when
request tracking is disabled. A failure
after response headers cannot change the delivered HTTP status: details retain
both the delivered status and the final outcome (for example 200 and 504).

Request metadata is batched to SQLite approximately once per second and flushed
at shutdown or before history reads. Defaults are seven days and 100,000 rows;
both bounds are configurable. An abrupt process kill can lose the last batch of
telemetry. The in-memory history buffer is capped at 1,000 records; diagnostics
report metadata dropped during a prolonged storage outage. Quota reservations
are committed separately before dispatch and survive that kill. Incomplete reservations from dead processes retain their
estimated charge, release concurrency and become interrupted request records.
Live reservations owned by other local workers are not released.

Repeated history summaries and per-key daily/monthly usage readings reuse
cached results until the accounting database changes, so an open Proxy page
does not rescan the retained history on every refresh. Idle retention sweeps
run at most once a minute; a flush carrying new history still enforces both
retention bounds immediately. Cleanup timestamps, reservation start times and
usage windows are indexed for those sweeps.

Reset stats changes the persistent observation window and clears model metric
samples. It preserves request history, key usage and token budgets. Percentiles
cover retained requests within that window, including failures.

## Client policies and accounting

Keys support model restrictions, inference/model-listing scopes, expiry, requests
per rolling minute, separate input/output tokens per rolling minute, UTC daily
and monthly combined token budgets, concurrent requests, and output tokens per
request. Policies can be edited without rotating the secret. Revoking or rotating
a key takes effect on subsequent requests; accepted work keeps its policy
snapshot and remains charged to its original key ID.

Quota admission uses an atomic SQLite transaction. Outstanding reservations
count against every allowance, preventing concurrent requests from independently
spending the same remaining budget. Concurrent admissions can share one FULL-sync
commit; none can forward before that commit succeeds. Daily/monthly totals are
maintained transactionally rather than rescanning a month of requests. Token
minute windows continue to include active reservations during long model loads.
Keys without admission limits record usage in the batched history transaction,
without a synchronous zero-value reservation. Policy edits flush completed usage
before installing new limits; accepted work retains its admission-time policy snapshot.

For supported engines, the proxy reserves the output allowance, loads/acquires
the model, asks its input-token counter to count the actual request, and adjusts
the prompt reservation atomically before generation. If the adjustment exceeds
the budget, no generation is sent and the provisional token charge is released.
`token_accounting: auto` permits a visible UTF-8 byte estimate for simple text
when a counter is unavailable. `token_accounting: exact` refuses that fallback.
Counters adapt llama.cpp/ik_llama/unsloth native chat/Responses counting and
completion/embedding tokenization, plus vLLM/1cat_vllm tokenization, and
SGLang/SGLang-V100 `/v1/tokenize` chat/prompt counting. LMDeploy has no verified
exact input-count contract yet, so exact mode fails closed with a specific
capability reason. An adapter does not imply every engine version supports every
route. Optional routes are probed once per engine build revision; a 404/405/501
disables that route for the revision instead of retrying it on every request.
The actual endpoint and counting time are visible in request details. See the
[capability declarations](../backend/engines/capabilities.py) and
[token-counting adapters](../backend/proxy/studio/tokenization.py). Output
reservation is the requested maximum across all choices and batch prompts. If
omitted, a key's output cap or the gateway default (4096)
is applied to the upstream request. Requests explicitly exceeding the key output
cap are rejected rather than silently changed. Engines must honor output limits.
Reported engine usage replaces the estimate; an unexpectedly larger report is
charged in full and can exhaust the budget for subsequent admissions.

Settlement reconciles input and output independently. When an adapter proves one
field authoritative, that field replaces its reservation while the other field
retains the conservative allowance (for example, exact input on a truncated
output stream). The first authoritative value for a field wins; a stale or
duplicate retry cannot replace it. A field still unknown can be upgraded by a
deferred retry. A request that never dispatched releases both fields. Retained
charges keep their evidence (`reservation`, `preflight`, `partial` or
`proxy_process_interrupted`) and are visible in the key ledger.

Each key reports an enforcement total plus three independently reconstructed
components for today and this month: **confirmed actual usage**, **active
reservations** and **retained uncertain charges**. The enforcement invariant is
confirmed + active reserved + retained = the charge counted against admission.
Remaining allowance can therefore be reconstructed from visible components.


For budgeted chat streams the proxy requests `stream_options.include_usage`.
Usage parsing is incremental and bounded, including final usage after large
responses. It observes an independently decoded copy of gzip/deflate responses
without changing forwarded bytes; binary/audio payloads are not scanned as JSON.
A bounded decompression budget prevents usage observation from expanding
unbounded data. Cumulative usage snapshots replace earlier values; they are never
summed. Partial/nonterminal SSE usage never replaces a full reservation, and a
terminal error after usage does not promote that snapshot to authoritative.
Missing or incomplete usage retains the full reservation after a
partial stream, disconnect, timeout or successful response. Embeddings generate
zero output tokens. Requests rejected before upstream dispatch release their
token reservation; their accepted request-rate slot still counts. Budgets are
attributed to request admission time, including requests spanning UTC boundaries.

Multimodal and stateful conversation requests require a successful engine count
of their actual context. They never fall back to byte estimates. Unsupported
engine versions or rejected count requests fail closed. CPU fixtures verify the
contracts; compatibility with individual GPU engine builds still needs their
hardware smoke tests.
Unrestricted keys retain normal passthrough behavior. Internal Studio traffic and
anonymous traffic have separate identities and do not spend client-key budgets.
Daily/monthly reset times, usage, remaining allowances, active concurrency and
estimated request counts appear beside each key. Last-used tracking lives in the
accounting database, avoiding YAML writes on the inference path.

The database is `config/proxy-accounting.sqlite3` under the Studio data directory.
Keep its WAL alongside it when backing up a running instance; use SQLite's backup
API or stop Studio before copying. Deleting telemetry must not delete this
ledger, because doing so would reset budgets. It is local operational state,
separate from portable configuration exports. Use one local data volume; this
SQLite implementation is not a distributed quota service.

## GPU admission

A cold start can be refused before a process is spawned when the selected GPUs
cannot hold the model. The check is a preflight sanity check, not a memory
fitter: llama.cpp auto-fit still owns the context and layer-count decision (see
[runtime auto-fit](runtime-auto-fit.md)). Admission never changes a launch
argument and never adds a model-configuration field; its settings live on the
proxy.

Three live-applied proxy settings control it (no proxy restart, no engine
reload; they take effect on the next start):

| Setting | Values | Default | Meaning |
| --- | --- | --- | --- |
| `vram_admission` | `off`, `warn`, `enforce` | `off` | Preflight mode. `off` keeps the previous behavior: no probe, no decision, no activity. |
| `vram_safety_margin_mib` | 0..1048576 MiB | `1024` | Headroom reserved on every selected GPU. |
| `vram_estimates` | proxy model id -> 1..4194304 MiB, max 500 | `{}` | Operator estimates. They are gateway settings, not model configuration. |

Estimates are resolved in one order and always keep their evidence:

1. `settings` - an operator override (high confidence).
2. `observed` - the last uncontended ready-time used-memory delta for that model
   (medium confidence). It is measured in this Studio process and survives a
   proxy restart; a full Studio restart starts with no observations.
3. `file_size` - the model payload size, a weights-only lower bound (low
   confidence; real residency adds KV cache, compute buffers and overhead).
4. `unknown` - nothing comparable, including a model whose size Studio cannot
   see.

Enforcement is deliberately asymmetric:

- `enforce` refuses **only a known deficit** from an override or an observation,
  after subtracting the safety margin and in-flight reservations on the selected
  devices.
- A deficit computed from the weights-only bound warns and admits, because a
  lower bound cannot prove that a start fails.
- An unknown estimate or a failed GPU probe admits with an `unknown` decision.
  Admission never invents a rejection from missing data.
- `warn` records the same decision and admits.
- CPU mode and non-NVIDIA vendors are skipped: this release covers NVIDIA only.

The device set comes from the compiled LaunchSpec (`CUDA_VISIBLE_DEVICES`), never
from engine-id dispatch. Numeric ids map to probe device indexes, UUIDs map
through the cached GPU inventory, and an identity that cannot be mapped makes the
check `unknown` instead of guessing. A multi-device start is preflighted per
device; in-flight reservations are split evenly across their device set so the
aggregate headroom stays exact. A reservation is released when the model is
ready (the probe then already reflects its residency) and on teardown.

A refused start maps to HTTP `409` with a stable code and the full decision:

```json
{
  "error": "Estimate 16384 MiB (settings) exceeds 7168 MiB available after the 1024 MiB safety margin; refusing to start demo.",
  "code": "INSUFFICIENT_VRAM",
  "detail": {
    "decision": "rejected",
    "model": "demo",
    "message": "Estimate 16384 MiB (settings) exceeds 7168 MiB available after the 1024 MiB safety margin; refusing to start demo.",
    "estimate_mib": 16384,
    "estimate_source": "settings",
    "available_mib": 7168,
    "deficit_mib": 9216,
    "devices": [
      { "index": 0, "free_mib": 8192, "reserved_mib": 0, "margin_mib": 1024, "available_mib": 7168 }
    ]
  }
}
```

`detail.message` repeats the truthful sentence so generic API error renderers
(Studio's model-start action included) display the reason instead of a generic
HTTP failure.

Existing `429` (queue/max loaded) and `502` (engine failure) bodies are unchanged.
`GET /api/proxy/vram` reports the current mode, the last cached probe,
configured and observed estimates, in-flight reservations, and the last
admission decision. `GET /api/proxy` carries the same snapshot under `vram`, and
catalog rows gain `vram_estimate` (`{mib, source}` or `null`). Running rows gain
`vram`, the ready-time observation for that generation (`estimate_mib`,
`estimate_source`, `observed_mib`, `quality`, per-device deltas). Activity types
`vram_warning`, `vram_rejected` and `vram_unverified` appear in the proxy
activity ring.

The GPU probe runs on the shared blocking pool, never on the event loop; page
reads report the last cached probe. Probe failure is an `unknown` decision, not
a crash and not a refusal.

## Overload and timeouts

The queue limit bounds requests waiting for global/model slots. The effective
global concurrency is also bounded by the connection pool size. A second bound
on received requests prevents unlimited concurrent body buffering. Saturation
and queue expiration return 429 with Retry-After. Key quota denials return a
specific policy code and Retry-After. Responses include a generated X-Request-ID;
key requests include remaining-request/day/month headers where configured.

Queue wait, total request deadline (including loading and streaming), stream
inactivity, and connection-pool wait have separate settings. The total deadline
and stream inactivity timeout can be disabled. Connection-pool wait defaults to
10 seconds. Connection reuse defaults to 200 total and 40 idle connections.
Serving limits apply after Restart & apply; key policy edits apply immediately.
Default-model and alias changes publish a versioned immutable routing snapshot
without restarting engines or interrupting admitted streams. A route edit does
not clear a pending restart for unrelated serving settings.

## Supervision

The startup/stop coordination uses process-owned
EnsureReady/run-loop model. Concurrent callers share one startup task. One
cancelled waiter cannot terminate a startup still needed by another; when the
last waiter leaves, Studio cleans up an otherwise unused cold start. Acquires
during a stop wait until draining/teardown finishes. Engine stdout/stderr use
bounded asynchronous pipe reads, never blocking the default thread pool.
Unexpected exits are monitored promptly, shown as failures rather than ready
engines, and retain logs for inspection. A subsequent start launches a fresh
process. Shutdown signals the process group, escalates after the grace period,
and bounds waiting on inherited log pipes. The native registry owns the full process lifecycle.

Upstream forwarding uses aiohttp through the HTTPX transport interface, with
bounded active connections, raw streaming, backpressure, idle read timeouts and
cancellation. Redirects, automatic decompression and shared cookie storage are
disabled. A small connector release hook enforces the separate idle connection
cap; real socket tests cover that hook against the pinned aiohttp dependency.
The request supervisor owns the total deadline so healthy streams do not expire
merely because an idle timeout duration has elapsed.

## Benchmarking

Run a real HTTP synthetic fixture with durable budgets enabled:

```sh
python -m scripts.proxy_benchmark --fixture --accounting quota --requests 256 --concurrency 32
python -m scripts.proxy_benchmark --fixture --accounting tracking --requests 256 --concurrency 32
python -m scripts.proxy_benchmark --fixture --accounting off --requests 256 --concurrency 32
```

Compare a real engine and proxy using the same model/request:

```sh
STUDIO_BENCHMARK_KEY=... python -m scripts.proxy_benchmark \
  --direct http://127.0.0.1:3001 --proxy http://127.0.0.1:2000 \
  --model example --requests 100 --concurrency 8 --output benchmark.json
```

Results include p50/p95 latency, proxy first-output latency, recorded decode-rate
estimate with its quality flag, effective request throughput, engine metrics
(kept separate), requests/second, byte and reported-token throughput, errors and
benchmark-process peak RSS. `tokens_per_second` is the proxy-observed
`(N-1)/interval` estimate; `engine_tokens_per_second` preserves the engine's own
value and is not silently preferred. The
load generator uses a warmed aiohttp connection pool; a throwaway warmup client
would not warm the measured connections. The fixture runs engine, proxy and load
generator in one process, so its RSS is combined and its timings
are not production model-performance measurements. Run several concurrency
levels on target hardware; compare errors as well as successful throughput.

## Native conformance checks

```sh
python -m scripts.proxy_conformance --report conformance.json
```

CI starts real CPU-only fixture engines and compares direct upstream responses
with native proxy responses for JSON, fragmented UTF-8/tool-call SSE, errors,
compressed bytes, binary slow consumers, hop-by-hop headers, and repeated
multipart fields. It also checks upstream cancellation after a client disconnect.
Reports are fixture
contract checks; GPU engine performance still needs validation on target hardware.

## Workspace diagnostics and backup

System owns service diagnostics, portable backup/restore, and configuration
change history. The footer remains a compact live-status strip. Backup and restore use `/system#config-backup`; history uses `/system#history` and hardware uses `/system#hardware`. Proxy HTTP 4xx and 5xx
counters are separate; they cover all HTTP traffic, including missing routes,
authentication rejections and cancellations. They are not engine crash counters.
Use a model's outcome link to inspect the underlying request records.

## Serving-setting reference

The [feature guide's serving settings table](features.md#serving-settings) lists persisted defaults and effective runtime values. `PUT /api/proxy/settings` uses the complete settings schema; omitted values receive schema defaults. Read current settings before constructing a full replacement request. The [API reference](api-reference.md#configure-live-routing-and-serving-limits) supplies a request example and schema.

## Source and diagnostic interfaces

- [Native proxy management endpoints](../backend/routes/proxy_admin.py) expose listener/model lifecycle, logs, statistics reset, request queries, and saved settings.
- [Inference-key endpoints](../backend/routes/inference_keys.py) expose key creation, rotation, revocation, policy changes, and usage.
- [Accounting implementation](../backend/proxy/studio/accounting.py) defines policy validation, durable admission, per-field settlement, ledger components, retention, and usage queries.
- [Observation contract](../backend/proxy/studio/observation.py) defines the versioned normalized record, metric formulas and protocol adapters.
- [Engine capabilities](../backend/engines/capabilities.py) declares protocol/counting adapters, cache-reporting expectations and revision-scoped probe caching.
- [Usage framing](../backend/proxy/studio/usage.py) owns bounded SSE/JSON observation and terminal/authority detection.
- [Token counting](../backend/proxy/studio/tokenization.py) adapts llama.cpp, vLLM and SGLang exact input counts.
- [Native dataplane](../backend/proxy/studio/dataplane.py) owns transport supervision, authorization, UI transport, filters, and response observations.
- [Runtime manager](../backend/proxy/studio/manager.py) owns compiled catalog resolution and live route snapshots.

Use Proxy request details for a client's HTTP/policy outcome, model logs for engine diagnostics, System diagnostics for observation/persistence health, and operation progress for installation/application work. These signals describe different failure domains.
