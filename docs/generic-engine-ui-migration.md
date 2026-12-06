# Generic engine UI/API migration

Status: **audit + executable plan** (2026-12-06). Slices 0–13 have landed:
**every engine uses the generic card/dialog, every legacy engine prefix and
route library is gone, the generic surface includes settings schema + installer
logs, the audio panel is axed in both themes, and Studio audits audio.cpp's new
OpenAPI contract.** Remaining: final manual screen-reader pass. Successor to
the tranche log in
[`engine-surface-contract-matrix.md`](engine-surface-contract-matrix.md) §8 and
the "known remaining work" list in [`delivery-map.md`](delivery-map.md).

Target: **every engine** (11 definitions: python-venv family incl. ReVolta, native
llama/ik/unsloth, audio.cpp) is managed by **one** generic card/dialog and **one**
generic API surface `/api/engines/{engine_id}`; each engine's legacy router/prefix
is deleted as that engine migrates. External behavior is otherwise preserved.
ModelConfig runtime panels and the audio workspace become server-described and
generic in the end state.

## 0. Baseline and concurrent work

Audit baseline is `HEAD ac3af2b` **plus** an uncommitted slice present at audit
time: engine-scoped version routes (`backend/routes/engine_lifecycle.py`,
`backend/tests/test_generic_engine_versions.py`), generic panel v2
(`GenericEnginePanel.vue` + test), settings-field metadata
(`frontend/src/engines/settingsFields.js`), an EnginesView `genericPanel` flag, and
the first flip (`genericPanel: true` on LMDeploy, `frontend/src/engines/registry.js`).
Execute against the tree you find: `git status --short` first and re-read every
function cited here (line numbers cite the working tree at audit time and will
drift, matrix §9). **(in flight)** items already exist — reconcile, don't redo.

## 1. Goal, decisions, non-goals, compatibility policy

**Goal.** One descriptor-driven surface and one presentation surface per engine,
with no engine-ID branch in the generic router, panel or store: `GET /api/engines`
describes every engine (verbs, settings, version actions, extensions);
`/api/engines/{engine_id}/…` is the only management API once legacy prefixes are
deleted; `GenericEnginePanel.vue` renders the card and whole manage dialog for every
engine while `EnginesView.vue` keeps only the presentation overlay (icon, card copy,
specialty panel by `ui_kind`); each legacy module (`routes/<engine>_versions.py`,
eventually `routes/llama_versions.py` / `routes/audio_cpp_versions.py`) is deleted
in the same change that flips the engine's UI.

**Decisions.**

1. **One generic router, engine-agnostic** — resolves `LIFECYCLE` records, contains
   no engine id (`tests/test_generic_engine_router.py:166-172`).
2. **Descriptor is authoritative for capability** — verbs, version actions,
   settings-schema reference, build-options kind and extensions come from
   `GET /api/engines`, derived from validated YAML; the frontend overlay owns
   icons/copy/specialty panels only
   ([boundaries](engine-host-and-presentation-boundaries.md), Decision 2 `:36-60`).
3. **Version actions are engine subresources** — `engine:version` stays the stored
   identity; the path carries engine + bare version and wins over a conflicting
   legacy body field (400), mirroring native install
   (`routes/llama_versions.py:2075-2092`).
4. **Byte preservation while both surfaces live** — generic routes delegate to the
   legacy callables (`routes/engine_versions.py:475-529`; pins in
   `test_generic_engine_router.py`, `test_native_engine_lifecycle.py`); never
   "unify" a documented divergence without an owner decision.
5. **Hosts by declaration, behavior by kind** — installers follow `native_host` /
   "declares a lifecycle block" (`engines/adapters.py:19-46,76-101`); data lives in
   YAML (`definitions/schema.py:1965-2005`). No new engine-ID allowlist; a legacy
   prefix survives one release as a deprecated alias only where a client is known,
   then module + `main.py` include + OpenAPI paths are deleted together.

**Non-goals.** Unifying the five `check-updates` payloads (matrix §2 `:49-79`) or
the audio drift status; launch/discovery/recipe migration; audio signal
processing; merging ModelConfig into the Engines page; renaming engine IDs,
version rows or install directories.

**Compatibility policy.** Generic == legacy byte-for-byte while both exist,
including 409 detail being a dict in some paths and a string in others (matrix §6
`:171-197`). After deletion, document it in `docs/api-reference.md`, matrix §8 and
`docs/delivery-map.md`; redirects only by explicit owner decision. Version rows
stay readable forever; deletion never rewrites rows or paths; new engines get no
legacy prefix (`docs/engine-onboarding.md:152-154`).

## 2. Current per-engine surface inventory

Totals: **11 engines**, **86 legacy method+path operations**. `revolta` has zero
legacy endpoints — the existence proof of the target state.

### 2.1 Python-venv family — six thin definition-compat prefixes, 8 method+paths each (48)

> **Executed 2026-12-06.** All six prefixes and their modules in this table are
> deleted; the table records the pre-migration baseline used for the audit.

Each mounts `definition_compat_router` (`routes/engine_versions.py:532-547`):
`check-updates`, `status`, `build-settings` (GET+PUT), `install`, `install-source`,
`remove`, `cancel`, over the **same** LIFECYCLE record as the generic router.
Inventory: `docs/legacy-route-inventory.md:18-26` (7 mounts / 5 modules).

| Engine | Legacy prefix | UI caller | Store / dialog | Generic today |
|---|---|---|---|---|
| `lmdeploy` | `/api/lmdeploy` (`routes/lmdeploy_versions.py:1-14`) | `EnginesView.vue` dialogs (`:503-518,680-733`), `EngineInstallSettingsDialog` | `stores/engines.js:497-519`; `VENV_DIALOG_CONFIG.lmdeploy` (`EnginesView.vue:3720-3743`) | `genericApi: true`; store already hits `/api/engines/lmdeploy/*` (`registry.js:140-150,446-451`) |
| `1cat_vllm` | `/api/1cat-vllm` (`routes/onecat_vllm_versions.py:1-11`) | `EnginesView.vue:734-792` | `stores/engines.js:523-545`; config `:3744-3767` | same (manager key `onecat_vllm`) |
| `sglang` / `sglang_v100` / `sglang_sxm2` | `/api/sglang`, `/api/sglang-v100`, `/api/sglang-sxm2` (`routes/sglang_versions.py:1-15`) | `SglangEnginePanel.vue` via `EnginesView.vue:410-415` | `stores/engines.js:549-571`; panel body | same; V100/SXM2 `prefer_source_install: true` |
| `vllm` | `/api/vllm` (`routes/vllm_versions.py:1-11`) | same panel | same | same |
| `revolta` | **none** (definition-only) | `GenericEnginePanel.vue` | server-backed maps | already generic-only |

### 2.2 Native llama family — shared `/api/llama-versions` (23) + unsloth (3)

> **Executed 2026-12-06.** The three Unsloth endpoints below are deleted; the
> verbs now come from the declared `release_assets` host through
> `/api/engines/unsloth_llama/...`. The native llama/ik UI is generic; their
> shared version/build implementation still backs `/api/llama-versions` until
> the API extraction, with `/api/engine-versions` and `/api/cuda` already
> exposed as the canonical host surfaces.

`routes/llama_versions.py` serves `llama_cpp`, `ik_llama`, `unsloth_llama`, and is
also the **only** version list/action surface for the venv family and audio
(`_list_llama_versions_payload`, `:216-310`). 23 ops: list/discovery
(`GET ""` `:204`, `/scan-engine-params` `:136`); install/build (`/update` `:603`,
`/build-source` `:685`, `/build-cancel` `:744`, `/versions/sync` `:762`,
`/versions/retry` `:1509`, `PUT /versions/build-config` `:842`);
settings/updates/capabilities (`GET|PUT /build-settings` `:557,572`,
`/build-options` `:528`, `/check-updates` `:644`, `/build-capabilities` `:663`);
version lifecycle (`/versions/activate` `:1588`, `DELETE /{version_id}` `:1724`,
`/verify/{version}` `:1135`); CUDA host toolkit 7 ops (`/cuda-status` `:1927`,
`/cuda-install` `:1941`, `/cuda-logs` `:1974`, `/cuda-activate` `:1985`,
`/cuda-uninstall` `:2002`, `/cuda-cleanup` `:2028`, `/cuda/cancel` `:753`).

| Engine | Legacy API | UI caller | Store / dialog | Generic today |
|---|---|---|---|---|
| `llama_cpp` | shared 23; `engine` body/query or version-id prefix | native dialog (`EnginesView.vue:281-344`), build/verify/CUDA dialogs (`:583-679`) | `stores/engines.js:66-71,123-137,203-293,373-400`; `NATIVE_DIALOG_CONFIG.llama_cpp` (`:3541-3582`) | LIFECYCLE verb overrides (`llama_versions.py:2104-2135`); reads flipped, version actions legacy |
| `ik_llama` | same shared 23 | same | same; config `:3583-3625` | same |
| `unsloth_llama` | `/api/unsloth-llama/{check-updates,install,cancel}` (`routes/unsloth_llama_versions.py:18-66`) + shared list | native dialog `:3626-3661` | `stores/engines.js:134-149` | `LIFECYCLE` with 3 verb overrides (`:75-83`); no status/remove by design |

Rows carry a second identity system: `repository_source` display names
(`registry.js:39-41`; partition `stores/engines.js:101-121`); llama.cpp keeps
untagged rows (`registry.js:73`).

### 2.3 audio.cpp — one flag-gated, drift-aware router, 12 method+paths

Mounted per definition declaring `runtime_kind: audio_cpp` (`main.py:479-484`;
identity `engines/audio_cpp/identity.py:12-19`), gated at the router
(`routes/audio_cpp_versions.py:93-101`, `feature_flags.py:15-17`) and per request
(`main.py:341-346`).

| Endpoint(s) | Route | UI caller | Store / component |
|---|---|---|---|
| `GET /status` | `audio_cpp_versions.py:1008` | audio dialog (`EnginesView.vue:417-500`), AudioWorkspace | `stores/engines.js:164-169` |
| `GET /contract` | `:1069` | AudioWorkspace, ModelConfig audio panel | `composables/useAudioContract.js:12,77` |
| `GET /build-options`, `GET|PUT /build-settings` | `:1105,1111,1119` | audio build dialog (`EnginesView.vue:2564-2907`) | `stores/engines.js:171-191` |
| `POST /build-source`, `POST /update` | `:1152,1159` | audio install/update | `stores/engines.js:193-201` |
| `GET /check-updates` | `:1282` | audio banner | `stores/engines.js:159-162` |
| `POST /cancel` | `:1331` | task cancel map | `registry.js:312` (`cancelPath`) |
| `GET|POST|DELETE /community-voices[/install]` | `:1339-1394` | ModelConfig audio panel | `stores/models.js:366-377` |

Audio also owns the data path `/v1/audio*`, `/v1/tasks|batches` (out of scope) and
voices via `/v1/audio/voices` (`composables/useAudioInferenceClient.js:484-491`).

## 3. Generic surface today and the gap list

### 3.1 What exists

- `GET /api/engines` — derived descriptors (`routes/engines.py:18-46`,
  `engines/registry.py:148-152`, `engines/spec.py:92-127`) plus `active_version`,
  `runnable`, `installed_versions`, `enabled`, and `generic_lifecycle`/
  `generic_verbs` for every engine with a `LIFECYCLE` record (`engines.py:36-39`).
- `LIFECYCLE` fields `engine_id, url_prefix, get_installer, update_source,
  prefer_source_install, status_fallback, version_setting_key,
  supports_source_install, verbs` (`routes/engine_versions.py:71-118`), created by
  six venv compat mounts, three native registrations and
  `register_definition_lifecycles` (`:690-726`).
- Generic verbs `check-updates`, `status`, `build-settings` GET/PUT, `install`,
  `install-source`, `remove`, `cancel` (`routes/engine_lifecycle.py`, HEAD `:63-123`), typed
  via `responses=` only (`engine_contracts.py:160-183`; never `response_model=`).
  Native overrides delegate to legacy functions (`llama_versions.py:2104-2135`;
  unsloth `:75-83`); unimplemented verbs 405.
- Frontend: `serverBackedDescriptor`/`serverBackedApiPath` (`registry.js:673-722`),
  keyed maps (`stores/engines.js:20-33`), generic helpers (`:416-493`),
  `GenericEnginePanel.vue`; **(in flight)** version routes, build-options,
  scan-params, settings metadata, panel v2.

### 3.2 Gaps

**G1 — settings untyped and under-served.** `GET /build-settings` returns coerced
defaults (`routes/engine_versions.py:206-227`); coercion infers type from the
default value only (`venv_install_settings.py:38-65`). The HEAD panel hard-codes
three fields (`GenericEnginePanel.vue:100-142`), so flipping LMDeploy would drop
`compat_sm70`/`compat_torch_index_url`/`compat_torch_spec`
(`definitions/lmdeploy.yaml:280-293`). No descriptor carries types/labels/groups.

**G2 — version actions absent from the contract.** On HEAD they live only on
`/api/llama-versions/versions/*` and `DELETE /{version_id}`, while the store calls
them for every engine (`stores/engines.js:263-369`). No `version_actions` field, so
a server-described dialog cannot know if retry/sync/verify exist (HEAD panel offers
only "Use"). **(in flight)** aliases exist; descriptor + 405 matrix do not.

**G3 — shared version list misnamed and hardcoded.** `GET /api/llama-versions` is
built from hardcoded engine tuples (`llama_versions.py:223-253`), a hardcoded
`handled_engines` set (`:257-268`), then a definition fallback (`:269-291`); it is
the only bulk list for 11 engines and there is no `GET /api/engines/versions`
(`stores/engines.js:101-121` still calls it).

**G4 — audio not on the generic surface.** No `lifecycle` block in
`definitions/audio_cpp.yaml`, no `LIFECYCLE` record, so `/api/engines/audio_cpp/*`
404s; `contract`, `community-voices`, `update` and drift-aware `status` have no
generic equivalent, and a replacement must reproduce the `AUDIO_CPP_ENABLED` 404.

**G5 — auxiliary surfaces missing.** No engine-scoped `build-options` (only
`/api/llama-versions/build-options?engine=`, `:528`, and `/api/audio-cpp/build-options`),
`scan` (`/api/llama-versions/scan-engine-params`, with an `engine == "audio_cpp"`
branch at `:171`), `logs` (`read_log_tail` exists in `engines/protocol.py:47`; only
task logs are exposed, `routes/status.py:100`), or host CUDA (7 ops); `build-options`
is absent from `generic_verbs` (`routes/engine_versions.py:634-661`).

**G6 — descriptor semantics drifted.** The backend sets `generic_lifecycle` (and
`generic_verbs`) for **every** `LIFECYCLE` engine — 10 of 11 (`engines.py:36-39`) —
while the campaign and store fixture say "YAML-onboarded only"
(`yaml-engine-onboarding-campaign.md:148-157`,
`stores/engines.server.test.js:32-33,86-88`); `fetchAll` re-fetches six venv
statuses (`stores/engines.js:675-695,450-459`). `engines.py:33,40-46` also branches
on `audio_cpp` for `enabled`, `available_runtime_backends`, `active_source_commit`.

**G7 — presentation and behavior mixed.** `EnginesView.vue` keeps
`NATIVE_DIALOG_CONFIG` (`:3540-3662`), `VENV_DIALOG_CONFIG` (`:3711-3788`), the
inline audio body (`:417-500`) and the `SglangEnginePanel` mount; the registry keeps
`versionsKey`, `repoSource`, `cancelPath`, `buildOptionsPath`, `configTabs`,
`knownConfigKeys`, `runtimeProfiles`, `featureBadge`
(`registry.js:65,142,198,303,312,322,333,349`); end state keeps only icon/card/
subtitle/specialty-panel data there.

**G8 — counts, filters, order, cardinalities.** HEAD renders generic cards without
filter predicate, card order or inclusion in `installedEngineCount`
(`EnginesView.vue:66-88,1271-1299`); `engineActive` is a ten-entry map
(`:1170-1181`), `ENGINE_UPDATE_SOURCES` six entries (`:1207-1214`), ten `active*`
computeds (`:1105-1148`). The working tree fixes the page mechanics
(`:78-87,1199-1203,1275-1299`); keep it and retire the local maps.

**G9 — typing and generated surfaces drift.** Only three verbs carry `responses=`
and the `check-updates` tagged union is deliberately deferred
(`engine_contracts.py:33-95`; matrix §9 `:576-588`); `docs/api-reference.md:318-322`
lists only `GET /api/engines`; `scripts/parity-inventory.py:43-56` lacks
`revolta`/`sglang_sxm2` tokens and `:178-190` branches on
`llama_cpp`/`ik_llama`/`audio_cpp` for defaults; `docs/delivery-map.md:15,180-181`
still says "nine engines" and cites journey tests that no longer exist. Adding
`response_model=` here re-serializes and injects nulls.

**G10 — ModelConfig/audio workspace branch on identity.**
`inferredEnginesForModel` returns `['audio_cpp']` for curated packages
(`ModelConfig.vue:1158-1169`), `VENV_ENGINE_IDS.includes(engine)` coerces
non-safetensors configs to `llama_cpp` (`:2632-2636`), the SGLang runtime panel is
driven by `runtimeKey`/`SGLANG_RUNTIME_OPTIONS` (`:1210-1219`, `registry.js:408-415`),
and `AUDIO_CONTRACT_PATH` (`useAudioContract.js:12`) /
`DEFAULT_AUDIO_ENGINE_ID` (`AudioWorkspace.vue:519`) are constants. Drive these from
`model_compat`/`runtime_profiles`/the descriptor extension list.

## 4. Target contract

### 4.1 Descriptor additions (`GET /api/engines`)

Keep every existing field byte-preserved; add capability metadata and link large
schemas instead of inlining them.

```json
{"schema_version": 2, "engines": [{
  "id": "lmdeploy", "label": "LMDeploy", "repository_source": "LMDeploy",
  "install_kind": "python_venv", "runtime_kind": "lmdeploy", "ui_kind": "venv",
  "artifact_formats": ["safetensors"], "tasks": ["text-generation"],
  "cpu_supported": false, "gpu_archs": ["sm70", "sm80"], "enabled": true,
  "installed_versions": 2, "active_version": "0.9.2", "runnable": true,
  "generic_lifecycle": true,
  "generic_verbs": ["build-settings", "cancel", "check-updates", "install",
                    "install-source", "remove", "status"],
  "version_actions": ["activate", "build-config", "delete", "retry", "sync"],
  "settings": {"version_key": "pip_version", "schema": "/api/engines/{id}/settings/schema"},
  "build_options": {"kind": "none"}, "extensions": []
}]}
```
`version_actions` is derived capability: activate/delete always; retry when the
installer implements `retry_existing_install`; sync when a `source` recipe exists;
build-config when `build_options` is declared; verify when the host verifies.
Derive beside `generic_verb_names` (`routes/engine_versions.py:634-661`), never in
the view. `build_options.kind` is `cmake` | `audio` | `none`; the route is fixed at
`GET /api/engines/{id}/build-options`, so the frontend drops `buildOptionsPath`
(`registry.js:303`). `enabled` becomes a declared feature flag; `generic_lifecycle`
means "manageable by the generic panel" for **every** engine (fix G6).

### 4.2 Settings schema (`GET /api/engines/{id}/settings/schema`)

One shape for venv defaults and native/CMake build options, so one dialog renders
both:

```json
{"engine_id": "lmdeploy", "version_key": "pip_version", "groups": [
  {"name": "Source", "order": 10, "fields": [
    {"key": "source_repo", "type": "text", "order": 10, "label": "Source repo URL",
     "default": "https://github.com/InternLM/lmdeploy.git"},
    {"key": "source_branch", "type": "text", "order": 20, "default": "main"}]},
  {"name": "Compatibility", "order": 30, "fields": [
    {"key": "compat_sm70", "type": "boolean", "order": 10,
     "visible_when": {"gpu_arch": "sm70"}}]}]}
```
Source of truth: `settings_defaults` for keys/defaults (validated,
`definitions/schema.py:1035-1052`) plus an optional v2 `settings_schema` field list
(`key/type/group/order/label/help/visible_when/options`). Missing entries derive
type from the default (`bool`→`boolean`, else `text`), group `Other`, order 1000.
YAML may omit labels/hints; the frontend resolves copy from a table keyed by
setting key (in-flight `settingsFields.js` is the right seam — never engine id).
`coerce_install_settings` (`venv_install_settings.py:38-65`) coerces by the
declared type while still accepting string booleans. Native/CMake engines build the
same shape from `build_options` (`definitions/schema_build_options.py`) +
`build_defaults`; the renderer switches on `type` (`text|boolean|enum`) only. Save
stays `PUT /api/engines/{id}/build-settings` and returns the coerced document.

### 4.3 Version actions

`GET /api/engines/{id}/versions`, `POST …/versions/{version}/{activate|retry|sync}`,
`GET …/versions/{version}/verify`, `PUT …/versions/{version}/build-config`,
`DELETE …/versions/{version}`.

`{version}` is the row's `version` value (`source-main`, `0.9.2`), URL-encoded;
names are not guaranteed path-safe, so reject `/` at create time or use one encoded
segment and document it. Path engine wins; a legacy body `version_id` is accepted
only when it resolves to the same engine/version, else 400 (`Version identity
conflict`) — **(in flight)** implements this, reuse it. Row shape stays
byte-identical to the shared list row (additive `engine` field is fine);
`version_actions` + row flags (`is_active`, `retryable`, `cmake_editable`) drive the
buttons. Audio supports activate (`engines/activation.py:182-280`), sync
(`schedule_audio_cpp_sync`), retry (`llama_versions.py:1566-1570`): advertise from
the same derivation, not a venv assumption.

### 4.4 Shared cross-engine version list

- New `GET /api/engines/versions` returns the **same flat array** as today's
  `GET /api/llama-versions` (`llama_versions.py:216-310`) with one additive
  `engine` field per row, keeping the store's single bulk call
  (`stores/engines.js:101-121`) and avoiding an envelope migration.
  `GET /api/llama-versions` becomes an alias for one release, then is deleted with
  `llama_versions.py`.
- Replace the hardcoded tuples/`handled_engines` in `_list_llama_versions_payload`
  with a registry-driven loop over `ENGINE_REGISTRY`, keeping the three serializers
  and exact row bytes; test that definition-only and explicit paths produce
  identical rows per engine.

### 4.5 Extension surfaces without engine-ID branches

`extensions` stays declared in YAML (`definitions/schema.py:511-552`,
`extensions.py:37-50`) and gains a generic dispatcher; each entry declares
`{"id","methods","handler","subpaths"}` (e.g. `{"id":"contract","methods":["GET"],
"handler":"audio_contract"}`, `{"id":"community_voices","methods":["GET","POST",
"DELETE"],"handler":"audio_community_voices","subpaths":["/install"]}`).

Routes: `GET|POST|DELETE /api/engines/{id}/extensions/{ext_id}` plus
`/{ext_id}{subpath}`; a startup registry maps declared `handler` → callable (never
engine id) and `assert_extensions_served` runs against the mounted generic table.
Audio `status` is **not** an extension — `/api/engines/audio_cpp/status` returns
`AudioEngineStatus`; the flag gate moves into the audio lifecycle adapter. Audio
`update` maps onto generic `install` through a declared install mode; if
prebuilt/source/ref selection cannot be data, keep it as a verb override owned by
the audio host (declared, advertised), not route-local code.

**CUDA is host state, not engine state.** Move the 7 ops
(`llama_versions.py:753,1927-2045`) to `/api/cuda/{status,install,activate,logs,
uninstall,cleanup,cancel}`, keeping `/api/llama-versions/cuda-*` aliases only until
`stores/engines.js:373-400` and `useTaskCancelEndpoint.js:10-32` flip. Engines
needing a managed toolkit declare it (`launch_policy`/`build_options`).

### 4.6 Declared host vs data, and what stays local

| Becomes data (YAML) | Stays a declared host (code, kind-keyed) |
|---|---|
| identity, labels, `ui_kind`, install/runtime/scanner kinds | `GenericVenvInstaller` (python_venv) |
| recipes, settings defaults + schema, build options/defaults | `CmakeSourceInstaller` (`cmake_source`) |
| runtime profiles, discovery, launch policy | `GenericNativeInstaller` / `release_assets` |
| extensions (id/path/methods/handler), feature flags | `AudioCppInstaller` (audio_cpp domain host) |
| version-action capability (from recipes/host) | settings coercion + version/activation services |
| update source | host CUDA toolkit + task managers |

A branch may select a host by `native_host`/`install_kind` only
(`engines/adapters.py:76-101`) and behavior by declared `handler`/`kind`; neither
may branch on `engine_id`. The frontend keeps only presentation (icon, card
mark/subtitle/badge, `ui_kind` specialty panel, dialog copy,
`SGLANG_RUNTIME_OPTIONS`); behavior comes from the descriptor (verbs, version
actions, settings-schema URL, build-options kind, extensions, `enabled`, toast
labels via `engineLabel`, `registry.js:577-583`). `ENGINE_DESCRIPTORS` becomes an
offline fallback only; engines with a server descriptor need no entry (already true
for `revolta`).

## 5. Migration order and exit criteria

Each slice is independently shippable, keeps both surfaces byte-equal until the
legacy module is deleted, and deletes that module in the same change as the UI flip
(unless a rollback alias is explicitly kept).

| # | Slice | Engines | Exit criteria |
|---|---|---|---|
| 0 | Generic panel v2 + settings schema + version routes | — | **Landed.** Panel renders any described engine; `settingsFields` keyed by setting key; engine-scoped version aliases delegate byte-identically; descriptor gap (version_actions) still open. |
| 1 | **LMDeploy pilot** | lmdeploy | **Landed 2026-12-06.** Card+dialog through `GenericEnginePanel`; settings include `compat_*`; `routes/lmdeploy_versions.py` + its `main.py` include deleted; generic-only tests; legacy/parity/OpenAPI regenerated. |
| 2 | venv remainder | 1cat_vllm, sglang, sglang_v100, sglang_sxm2, vllm | **Landed 2026-12-06.** Card+dialog through `GenericEnginePanel`; `SglangEnginePanel` + `VENV_DIALOG_CONFIG` + shared venv dialog deleted; `onecat_vllm_versions.py`, `vllm_versions.py`, `sglang_versions.py` + includes deleted; generic-only tests; legacy/parity/OpenAPI regenerated. |
| 3 | Unsloth | unsloth_llama | **Landed 2026-12-06.** Generic dialog handles release-only engines (no settings/status/remove); `release_assets_lifecycle_verbs` provides check-updates/install/cancel; `routes/unsloth_llama_versions.py` + include deleted; zero legacy mounts remain. |
| 4 | Native llama/ik | llama_cpp, ik_llama | **Landed 2026-12-06.** Generic panel renders build options, frozen per-version config, verify, scan and native copy; `/api/llama-versions` is unmounted; versions/build/CUDA/scan implementations moved to `engines/llama_cpp/build_service.py` and the route library is deleted. |
| 5 | audio.cpp (last) | audio_cpp | **API + UI + extensions landed 2026-12-06.** A flag-gated generic lifecycle record delegates status/check-updates/build-settings/build-options/install/install-source/cancel to the existing audio implementation; contract/voices are generic engine extensions; the card/dialog manages audio. Remaining: migrate the Audio workspace/ModelConfig panel and extract the implementation library. |

Per-engine definition of done (same change): (1) UI generic — no bespoke dialog
body, `EnginesView.vue` references only presentation data, counts/filters/order
work; (2) store generic — no per-engine named action required by the view, keyed
maps only (legacy wrappers may remain as deprecated exports one release, unused);
(3) legacy module deleted — module + include removed, inventory and OpenAPI
regenerated, no replacement route elsewhere; (4) behavior preserved — legacy bytes
RED-first, generic pins green, then legacy-only tests removed (never delete the
equality proof before it passes); (5) docs — matrix §8 entry, `api-reference`, this
doc, `delivery-map` corrected.

**Slice 13 audio panel + upstream OpenAPI (2026-12-06).** ModelConfig now picks
default engines for a model's artifact format through descriptor helpers
instead of `llama_cpp` literals, and the audio model-config page is included in
the automated WCAG scans in both themes (and is the canonical audio-panel
evidence; it is not part of the 320 px touch sweep, which stays on the engine
catalog). audio.cpp's OpenAPI 3.1 document is mandatory and drives the v1
contract (`GET /openapi.json`, source `app/server/server_contract.json`): there
is no v0 table, custom #852 overlay, or CLI probe; pre-OpenAPI versions fail
with an explicit unsupported error. Paths/methods are normalized and
audited
against the Studio operation registry, producing drift warnings and
`upstream_openapi` metadata; routing still comes from the registry. `/health`
build identity (`version`/`git`/`git_date`) can be read via
`fetch_upstream_health`, and model request options remain available through
`/v1/models?include_params=true`. Backend: 2,896 passed; frontend 1,303;
browser 17.

**Slice 12 implementation extraction (2026-12-06).** Deleted
`backend/routes/llama_versions.py` and `backend/routes/audio_cpp_versions.py`
(no aliases) after moving them verbatim to
`backend/engines/llama_cpp/build_service.py` and
`backend/engines/audio_cpp/service.py`. All app/test imports and monkeypatch
targets point at the domain services; native LIFECYCLE registration, audio
context/extension routes and the canonical version/CUDA surfaces are
unchanged. `backend/routes/` now has **8** engine-ID literal sites (was 77).
Backend: 2,876 passed; frontend 1,303; browser 17.

**Slice 11 UI polish + dialog a11y (2026-12-06).** Removed the duplicate
header build-options/settings shortcuts: the dialog header owns reload, and all
install/manage actions live once in the install section (build options,
settings, log, scan). Every dialog now returns focus to its own opener,
including nested engine → settings/log/build-options flows; the modal restore
waits for PrimeVue's overlay transition. Added automated WCAG scans for the
engine dialog, install-settings dialog, install-log dialog and native build
options in both themes (axe, reduced motion). ModelConfig infers curated audio
packages from the descriptor registry instead of a literal. Backend: 2,876
passed; frontend 128 files/1,303 tests; browser **17 passed**.

**Slice 10 settings schema + logs (2026-12-06).** `GET /settings/schema` is the
server-authoritative install-settings contract (ordered fields with type,
default and group; `build_options`/`none` kinds). The generic panel uses it for
order, groups and control types while keeping presentation copy local, and
falls back silently if unavailable. `GET /logs` tails the installer log
(256 B…256 KiB, default 16 KiB) and the panel adds a keyboard-accessible
"View install log" dialog with loading, empty, error/retry and focus return;
the descriptor advertises `logs` only for installer-backed engines. Backend:
2,876 passed; frontend 128 files/1,303 tests; browser 15 passed.

**Slice 9 audio extensions + prefix retirement (2026-12-06).** Contract and
community voices moved to `GET/POST/DELETE /api/engines/{engine_id}/audio/...`
with the same flag gate, engine context and payloads; the audio router is
unmounted and all 10 old paths answer 404/are absent from OpenAPI. The drift
guard now validates the combined generic lifecycle + extension route set. The
frontend contract/voices clients read declared engine-scoped paths; dead audio
store helpers were removed. Backend: 2,849 passed; frontend 128 files/1,291
tests; browser 15 passed.

**Slice 8 audio UI (2026-12-06).** audio.cpp is rendered by the generic card
and management dialog: build latest/source, build options, scan, versions
(activate/delete/sync/retry/build-config; no binary Verify), Binary/Backend
status rows, and update-from-release when check-updates reports a release.
`EnginesView.vue` dropped from 1,618 to 299 lines as the last pinned
dialog/state was deleted; `EngineInstallSourceDialog` had no remaining
consumer. AudioWorkspace/ModelConfig are untouched and keep the extension API
for now. Browser: 4 generic journeys + standards/a11y = 15 passed; frontend
128 files/1,287 tests.

**Slice 7 audio API (2026-12-06).** A flag-gated audio lifecycle record
delegates status/check-updates/build-settings/build-options/install/
install-source/cancel to the existing audio implementation with the same
context and feature gate, so generic and legacy URLs return identical bytes.
`/api/engines` advertises exactly those verbs plus `build_options`; no
engine-wide remove. The audio panel/workspace and contract/voices extension
remain on the legacy surface for the next slice. Backend: 2,826 passed.

**Slice 6 cutover (2026-12-06).** `backend/main.py` no longer mounts the
llama-named router: every `/api/llama-versions` path answers 404 and is absent
from OpenAPI. The backend suite was migrated to the canonical/generic surfaces
(one negative pin lists the retired paths); the implementation module remains
imported as a library by the canonical list, CUDA and native lifecycle
overrides, so extracting it is the next mechanical step.

**Slice 5 frontend cutover (2026-12-06).** The shared store now reads
`/api/engine-versions` and sends every version action (verify/activate/delete/
sync/retry/build-config), scan-params, generic build options and CUDA calls to
the canonical engine-scoped or host routes. The engine is derived from the
`engine:version` id (with legacy plain-id and row-source fallbacks) in the new
`versionIdentity` module; CUDA actions live in `cudaActions`. Audio.cpp version
actions and scan-params work through the relaxed registered-engine gate before
its lifecycle migration. Backend still serves the legacy module as the
implementation; extraction/deletion is next.

**Slice 4 UI evidence (2026-12-06).** `GenericEnginePanel` selects the native
CMake surface from the capability bit (`build_options` / `cmakeCapable`) and
renders Build options, frozen per-version CMake config, verify, scan-params and
"Build latest"/"Build from source" copy. `nativeBuildOptions` holds the catalog
logic; `EnginesView.vue` dropped to 1,618 lines with audio.cpp the only pinned
card. `versionRowBelongsTo` keeps untagged llama.cpp rows in the generic map.
Browser: three generic journeys (venv, native, release-only) pass in Chromium.
Backend: 2,804 passed; frontend: 129 files / 1,284 tests.

**Slice 3 evidence (2026-12-06).** Unsloth's route module and prefix are gone.
`release_assets_lifecycle_verbs` derives the releases URL from the definition and
returns exactly check-updates/install/cancel; status/build-settings/
install-source/remove answer 405. The panel guards every status probe on
`serves('status')` (including task completion) and shows release-only install
copy. `EnginesView.vue` dropped to 2,780 lines; the compatibility-route inventory
is empty and guarded. Backend: 2,801 passed; frontend: 128 files / 1,266 tests.

**Slice 2 evidence (2026-12-06).** The five remaining venv prefixes
(`/api/1cat-vllm`, `/api/vllm`, `/api/sglang`, `/api/sglang-v100`,
`/api/sglang-sxm2`) and their modules are deleted. Their lifecycle records now
come from the same import-time definition registration as LMDeploy; the generic
router and descriptor pins were rewritten to generic-only behavior (no legacy
equality surface remains for venv engines). `EnginesView.vue` dropped from 3,592
to 2,935 lines; `SglangEnginePanel` and the shared venv dialog are gone. Frontend
suite: 129 files / 1,266 tests; backend: 2,799 passed. The e2e fixture still
names one migrated engine for the generic journey; extend it as the remaining
engines migrate.

**Slice 1 evidence (2026-12-06).** `GET /api/lmdeploy/*` is gone; the module and
its `main.py` include are deleted, and import-time definition registration keeps
`TestClient` (which does not run lifespan) equal to production. Generic
version/build-option/scan routes are pinned by
`backend/tests/test_generic_engine_versions.py`; the migrated UI is exercised by
`frontend/e2e/generic-engine.spec.mjs` (card opens one dialog, status is visible,
Escape returns focus) and the standards/accessibility suites (Chromium). The
generic panel is ~1,130 lines: extracting the settings/install dialogs remains a
follow-up before the next large migration, as does a descriptor `version_actions`
field so the panel stops offering actions a lifecycle does not serve.

## 6. Generated artifacts and checks per slice

Run from repo root (backend in the Linux dev container per AGENTS.md).

| Gate | Command | When |
|---|---|---|
| OpenAPI | `npm run openapi:export` then `npm run openapi:check` | Any route/model change (every slice) |
| Parity inventory | `python scripts/parity-inventory.py` then `npm run engine-parity:check` | Any surface change; also fix `ENGINE_TOKENS`/defaults branches (G9) |
| Legacy routes | `python scripts/legacy-route-inventory.py` then `npm run legacy-routes:check` | Every legacy mount change; must be current at deletion |
| Module budgets | `python scripts/module-size-ratchet.py` (then `--update` after extraction) | Every slice; budgets are exact, so both growth and a stale (too-high) budget fail. The in-flight EnginesView extraction is mid-edit: verify the measured lines and budget together before landing |
| Engine literals | `python scripts/engine-literals-ratchet.py` | Every slice (caps shrink only; `backend/routes` 90, `frontend/src/views` 237) |
| Build defaults | `npm run build-defaults:check` | When `build_options`/`build_defaults`/catalog change |
| Backend targeted | `python -m pytest backend/tests/test_generic_engine_router.py backend/tests/test_generic_engine_versions.py backend/tests/test_native_engine_lifecycle.py backend/tests/test_legacy_route_inventory_current.py -q`; `npm run test:backend:engine` for definition/lifecycle changes | Every slice; add the engine's integration tests |
| Frontend unit | `npm run test:frontend` (touched files first) | Every slice |
| Browser/a11y | `npm run test:browser`, `npm run test:a11y` | UI slices; `/engines` is only checked for layout/reflow (`standards.spec.mjs:39-58`, `accessibility.spec.mjs:243-252`, `ui-refactor.spec.mjs:318-367`) — add a dialog journey before claiming UI done |
| Docs/lint | `docs/api-reference.md`, this doc, matrix §8, `delivery-map.md`; `npm run lint:frontend`, `npm run format:check`, `npm run lint:python` | Every slice/deletion |

UI screenshots (`docs/ui-review/*.png`) are generated by
`frontend/e2e/ui-refactor.spec.mjs`; commit only intentional engine-page visual
changes (no committed engine screenshot exists today — no incidental churn).
`api-reference.md` has no generator/test and is already stale (G9): update it
explicitly in each deletion slice.

## 7. Risks and mitigations

1. **Response-shape divergences** — five `check-updates` shapes, two status
   families, three accept envelopes. Keep per-producer typed models and
   `responses=`; never `response_model=` on delegated verbs; advertise
   `version_actions` instead of normalizing payloads. The deferred `oneOf` union
   changes the generated contract, so type version verbs individually.
2. **Update-source kinds** — `pypi`/`github_commit`/`github_releases` differ in
   keys and error status (500 vs 502) and `github_releases` omits
   `current_version`/`update_available` (`engine_versions.py:402-472`); audio is a
   fourth. Declared kind + declared override, never one forced schema.
3. **`prefer_source_install`** — V100/SXM2 ignore `version`/`force_reinstall` and
   schedule a source build (`test_generic_engine_router.py:142-145`); derive
   release-vs-source from install mode.
4. **Null-safe status** — SGLang assigns `data || {}`, lmdeploy/1Cat raw
   (`registry.js:33-36,193`). Keep `nullSafeStatus` as data until producers are
   typed; tests must quote real response bytes, not invented fixtures (S6.1
   lesson, `yaml-engine-onboarding-campaign.md:194-210`).
5. **`managerKey` vs engine id** — `1cat_vllm`'s manager is `onecat_vllm`
   (`registry.js:171`), CUDA tasks carry `manager: cuda`
   (`useTaskCancelEndpoint.js:10-32`); generic cancel resolves manager→engine.
6. **Version partitioning** — `engine:version` prefix vs `repository_source`
   coexist; llama keeps untagged rows (`registry.js:73`,
   `stores/engines.js:101-121`). `_engine_owns_version_row` prefers the prefix then
   the declared display name; rows with neither belong to nobody. Test an untagged
   llama row and an audio row whose id ≠ display name.
7. **Audio feature flag** — every audio management path 404s when
   `AUDIO_CPP_ENABLED` is off; gate at the lifecycle adapter and keep the e2e
   `enabled` fixture (`frontend/e2e/fixtures/payloads.mjs:121-136`).
8. **CUDA host endpoints** — deleting `llama_versions.py` would delete them. Move to
   the host router first, flip `stores/engines.js:373-400` +
   `useTaskCancelEndpoint.js:11`, then delete aliases; `cuda/cancel` is
   manager-keyed.
9. **ModelConfig couplings** — audio package inference, venv coercion and the SGLang
   runtime panel are engine-id behavior; drive them from declarative data, keeping
   `ui_kind` specialty panels separate from lifecycle behavior.
10. **Module budgets** — budgets are exact with no slack, so an extraction that
    lands without `--update` fails just like growth; a stale too-high budget also
    fails. `GenericEnginePanel.vue` is ~1,083 lines and unbudgeted: extract, then
    `--update` deliberately.
11. **Playwright/fixture churn** — the e2e `/api/engines` fixture now serves a
    migrated LMDeploy descriptor when the audio fixture is enabled
    (`workspace.mjs:66-70`, `payloads.mjs:engineDescriptors`), and
    `frontend/e2e/generic-engine.spec.mjs` opens the generic card/dialog. Other
    journeys still do not exercise every engine; extend the fixture as engines
    migrate, not at the end.
12. **Stale bookkeeping** — regenerate legacy routes/parity/OpenAPI/budgets per
    slice, not at the end; `api-reference.md` is hand-kept.
