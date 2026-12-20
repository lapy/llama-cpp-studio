# NInfer-All engine

NInfer-All (`ninfer_all`) is a native NVIDIA inference engine with its own
`.ninfer` model format, parameter set and curated model catalog. Studio
defines the engine entirely in
[`backend/engines/definitions/ninfer_all.yaml`](../backend/engines/definitions/ninfer_all.yaml);
the shared release-archive host, recipe primitives and manifest catalog
provider carry the reusable mechanisms.

Upstream: <https://github.com/iamwavecut/ninfer-all>. This integration targets
the engine as of upstream commit `30d5c900cb3663d665ff5e10b824300837c0aaa6`
(release `2026-12-19.10`).

## Installation

Studio installs the published **Linux x64, dual CUDA 12.9 + 13.4** package:

- asset pattern `ninfer-linux-x64-cuda12.9-13.4-*.tar.zst.001`
- matching `SHA256SUMS-<stem>.txt` manifest
- every numbered `.tar.zst.NNN` part from the same GitHub release

The `release_archive` host resolves the release and split archive parts from
the declarative `release_assets` policy. The YAML `release` recipe downloads
and verifies each part's size and SHA-256, joins the parts, extracts the
`tar.zst` archive, locates `ninfer-serve`, and publishes the version. The
package bundles its CUDA runtime libraries; no CUDA Toolkit installation is
needed, but a compatible NVIDIA driver is required. Pascal/Volta cards need
CUDA 12-era drivers, and Blackwell cards need CUDA 13-era drivers; the bundled
launcher selects a backend per `--devices` set.

Only the Linux package is integrated. The upstream Windows `.7z` package and
a source-build recipe are not part of this definition. The studio Docker image
installs the `zstd` package used to extract the split archive (see the
`Dockerfile`); a bare host must provide a `zstd` executable on `PATH`.

The engine uses the generic `/api/engines/ninfer_all` lifecycle: `install`
(with an optional `version`/saved release version, otherwise the latest GitHub
release), `check-updates`, `status`, `build-settings`, `cancel`, `remove`, and
`logs`. Installed versions use the standard activate/delete actions.

## Models and the dedicated catalog

A model artifact is one `.ninfer` file. The engine's `artifact_formats` is
`["ninfer"]`, so model records with that format can only infer NInfer-All
compatibility and `default_engine_for_format("ninfer")` resolves to
`ninfer_all`.

NInfer-All's catalog is snapshotted from upstream `scripts/model-catalog.txt`
and `configs/*.ini` into
[`backend/engines/definitions/assets/ninfer_all/`](../backend/engines/definitions/assets/ninfer_all/).
The definition declares a manifest catalog provider (`catalog.manifests`), and
the manifest provider parses the snapshot without engine-id dispatch. The
snapshot contains 76 rows: 67 installable models/adapters and 9 supporting
tables/drafters. Supporting rows are not standalone models; their files are
bundled automatically when a model needs them.

Each model/adapter row becomes one catalog item with an install variant that
pins repository, revision, filename, byte size and SHA-256 for:

- the served `.ninfer` file;
- any required n-gram table or Engram table (`ngram_table`);
- a base model for a loop adapter (`model` role);
- the loop adapter overlay (`loop_adapter`);
- the recommended launch config (`config`), when the catalog names one.

Catalog installs re-resolve the trusted manifest entry on the server; they do
not accept client-supplied URLs. Files are downloaded into content-addressed
blobs below `<data>/model-catalog/ninfer_all/`, verified before use, and
recorded as a normal model with its engine configuration set to `ninfer_all`.
Shared tables/base models are reused across catalog entries. Removing a model
removes only blobs no other stored model references.

The catalog is a pinned snapshot, not a live mirror of the upstream
repository. Installed manifest models report that upstream updates are not
tracked automatically; re-install from the catalog after a refresh to adopt
newer revisions. Refresh the snapshot deliberately when upstream changes the
catalog or configs: copy the new `model-catalog.txt` and `configs/` into
`backend/engines/definitions/assets/ninfer_all/`, update the snapshot
`source_revision` in the definition, and follow
[`SNAPSHOT.md`](../backend/engines/definitions/assets/ninfer_all/SNAPSHOT.md).
Model entries carry upstream digests, so a republished file fails verification
instead of being silently accepted.

## Launch and parameters

The default runtime profile compiles:

```text
<ninfer-serve> <model.ninfer> [--config FILE] [--ngram-table PATH]
  [--loop-adapter PATH] [--draft-model PATH] --port <port>
  --model-id <studio-proxy-id> --log-level info
  --request-log-jsonl <data>/logs/ninfer_all-requests/<model>.jsonl
  --request-log-max-mib 64 --request-log-keep 2 [--devices 0,...,N-1]
```

Model companions come from the model record's `artifact.companions` map; the
YAML profile's `companion_args` declares which record fields become flags.
`ninfer-serve` binds `127.0.0.1` by default, and Studio owns `--port`.
Model-native config arguments are passed before the port flag. Because
NInfer-All's launch files resolve relative paths from the process working
directory and command-line options override file options, the catalog stores
absolute companion paths and passes the model path positionally.

`ninfer-serve` also validates the request body's `model` field against its
public model name (the launch file's `model-id`, or the artifact's metadata
name). Studio addresses a model by its stable proxy id and aliases, and
rewrites the request body's `model` to that stable id. The profile's
`alias_binding` therefore passes the stable id as `--model-id`; the command
line overrides a launch file's own `model-id` (see the upstream launch-file
layering rules), so the engine announces exactly the name the proxy sends.
`--model-id` is reserved in the parameter catalog: Studio owns it, and it does
not appear as a user-editable setting.

Studio manages the logging, request-metadata and device keys through the
profile's `managed_args`:

- `--log-level info` is always passed, and `--log-level` is reserved
  (`OWNED_LOG_ARGS`): a saved value or custom argument cannot silence the
  engine stream the log viewer reads. `--log-colours`,
  `--log-stats-interval-ms` and `--log-stats-panel` stay ordinary user
  settings.
- `--request-log-jsonl` points at
  `<data>/logs/ninfer_all-requests/<stable-id>.jsonl`, a per-model structured
  request-metadata log (timings, token/cache counts, draft counters) rotated
  with `--request-log-max-mib 64` and `--request-log-keep 2`. Studio's proxy
  request records still take counts and rates from the response's `usage`
  (including cached-token details) and top-level llama.cpp-compatible
  `timings`; the JSONL file is the engine-side measurement log.
- With an explicit GPU selection (`gpu_mode: selected`), Studio sets
  `CUDA_VISIBLE_DEVICES` to the chosen devices and passes
  `--devices 0,1,...,N-1` for the selected 1–8 GPUs. While the selection
  supplies the list, `--devices` and the mutually exclusive `--device` are
  Studio-owned, so a saved device value or stale `devices` list is dropped.
  With inherited GPU visibility (`gpu_mode: inherit`, the default) the saved
  `device` / `devices` settings remain user-controlled.

`--model-id`, `--config`, `--ngram-table`, `--loop-adapter`, `--draft-model`,
`--host`, `--port`, `--log-level`, `--request-log-jsonl`,
`--request-log-max-mib` and `--request-log-keep` are reserved in the scanned
parameter catalog and hidden from the editable settings. `--device` and
`--devices` stay editable for inherited-visibility configurations.

`--vision` loads NInfer-All's image encoder and is declared as the engine's
`launch_policy.input_modality_params` switch for the `image` input modality.
When a model's saved `vision` setting is true, the compiled proxy capability
block includes `image` alongside `text`, so Ollama-compatible `/api/show` lists
`vision` and LM Studio-compatible `/api/v1/models` classifies the model as a
`vlm`. With the flag absent or false the model stays text-only; the engine
definition does not assume every NInfer-All model accepts images.

Parameter discovery runs `ninfer-serve --help` through the declared
`ninfer_help` parser. That parser understands the engine's fixed-width help
layout and records sections, defaults, types and reserved flags in the same
parameter catalog used by other engines.

The profile declares `XDG_CACHE_HOME` and `CUDA_CACHE_PATH` as managed caches
below the active installation, so NInfer-All's device profiles and any driver
JIT cache persist across starts of that version.

## Validation scope

Automated tests cover definition loading and schema validation, catalog
dependency bundling, catalog-service filtering, `.ninfer` model
normalization, profile argv compilation with companions and managed caches,
the `--model-id` alias, logging / request-metadata / GPU-selection managed
arguments, split-archive plan/checksum validation, verified part joining,
manifest install bookkeeping and help parsing. The release-archive host is also
selected through the shared native-host adapter. The full `release` recipe runs
end-to-end against a mocked GitHub release and a fake `zstd`, proving that the
located `ninfer-serve` reaches the published row and activation.

No GPU hardware was available for this change: no release archive was
downloaded, no `ninfer-serve` GPU inference was run, and no throughput,
driver, or model-quality claim is made. Validate the installed package and a
small catalog model on the target GPU before relying on it in production.
