import markCat from '@/assets/engine-logos/cat-mark.png'
import markCatrt from '@/assets/engine-logos/catrt-mark.png'
import markIk from '@/assets/engine-logos/ik-mark.svg'
import markLlama from '@/assets/engine-logos/llama-mark.svg'
import markLmd from '@/assets/engine-logos/lmd-mark.svg'
import markMx from '@/assets/engine-logos/mx-mark.png'
import markNif from '@/assets/engine-logos/nif-mark.svg'
import markSg from '@/assets/engine-logos/sg-mark.svg'
import markSloth from '@/assets/engine-logos/sloth-mark.png'
import markVe from '@/assets/engine-logos/ve-mark.png'

/**
 * Engine registry — single source of truth for engine identity on the frontend.
 *
 * Part of the config-driven engine refactor
 * (docs/config-driven-engine-refactoring-plan.md). Mirrors the backend
 * ``LIFECYCLE`` registry (backend/routes/engine_versions.py) and
 * docs/engine-surface-contract-matrix.md.
 *
 * v3 (identity convergence): the nine engine descriptors also absorb what
 * used to be six parallel engine-id-keyed records scattered across views:
 * display labels + icons (fallbackEngineOptions, ENGINE_LABELS), build-hint
 * copy (EngineBuildSettingsHint), the cmake-build family (VersionTable's
 * CMAKE_ENGINES), the sglang-runtime-UI family (ModelConfig's
 * SGLANG_ENGINES — deliberately WITHOUT vllm), the installer panel family
 * (WITH vllm), and the client fallback artifact-format map
 * (inferredEnginesByFormat). Consumers derive from here; add an engine by
 * adding ONE descriptor.
 *
 * API routing: descriptors with ``genericApi: true`` (the deliberate
 * migration allow-list — backend equivalence pinned by
 * backend/tests/test_generic_engine_router.py) resolve through the generic
 * ``/api/engines/{engine_id}/{verb}`` router; others keep the legacy
 * ``/api/{apiSegment}/{verb}`` prefix. ``legacyVenvApiPath`` keeps the
 * legacy segments as the pinned rollback path. The native llama-family
 * engines are not venv descriptors: their generic verbs route through
 * ``NATIVE_GENERIC_VERBS``/``nativeGenericApiPath`` (a client-side mirror
 * of the backend verb maps — unlisted verbs 405 server-side, so no URL is
 * ever built for them; equivalence pinned by
 * backend/tests/test_native_engine_lifecycle.py).
 *
 * Descriptors carry the REAL per-engine divergences the matrix records
 * (§6) as data so callers cannot accidentally "unify" them:
 * - ``nullSafeStatus``: the SGLang-family producers assign ``data || {}``
 *   to the keyed status map (and return it); lmdeploy/1Cat assign the raw
 *   payload. R81 replaced the per-engine ``statusRef`` names with one
 *   engine-id-keyed store map, so this flag is the only status divergence.
 * - ``managerKey``: the ``task.metadata.manager`` id used by the task-cancel
 *   map (differs from the engine id for 1Cat-vLLM).
 * - ``repoSource``: the ``repository_source`` display name the version rows
 *   carry (the SECOND identity system — owned here, matched nowhere else).
 */

/**
 * Fields every SGLang installer-panel engine shares (mainline, the SM70 forks
 * and the OpenAI-compatible server engine). Declaring them once keeps the
 * per-engine blocks to identity and runtime metadata, and keeps the engine-id
 * literal sites the ratchet counts in one place instead of five-per-descriptor.
 */
const SGLANG_PANEL_BASE = Object.freeze({
  ui_kind: 'sglang',
  openStrategy: 'sglang',
  statusRefresh: 'sglang',
  panelFamily: 'sglang',
})

export const ENGINE_DESCRIPTORS = Object.freeze({
  llama_cpp: Object.freeze({
    label: 'llama.cpp',
    ui_kind: 'native',
    card: Object.freeze({
      mark: Object.freeze({
        image: markLlama,
        className: 'engine-mark--llama',
      }),
      subtitle: 'GGUF on CPU or GPU.',
      update: Object.freeze({ key: 'llamaCpp', formatter: 'plain' }),
    }),
    repoSource: 'llama.cpp',
    versionsKey: 'llamaVersions',
    openStrategy: 'llama',
    statusRefresh: 'llama',
    // R95: the build-options catalog endpoint is declared here; the panel
    // dispatches through `buildOptionsPath()` instead of engine-id branches.
    buildOptionsPath: '/api/engines/llama_cpp/build-options',
    // Legacy rows predate repository_source tagging and belong to llama.cpp.
    untaggedSourceOwner: true,
    icon: 'pi-microchip',
    cmakeCapable: true,
    fallbackFormats: Object.freeze(['gguf']),
    // Migrated to the server-driven generic panel (one install/manage surface).
    // The native CMake build options render through the panel's extracted
    // nativeBuildOptions composable; copy below stays presentation data.
    genericPanel: true,
    buildHint:
      'Choose CUDA or CPU, server binary artifacts, and other CMake options before you install or build. Reopen Build settings from the dialog header anytime.',
    buildUi: Object.freeze({
      refPlaceholder: 'master',
      refHint:
        'Stable tags are vX.Y.Z. Nightly tags are still bNNNN (the master commit count, not a commit SHA). A branch or commit also works.',
      defaultRef: 'master',
      installSubtitle:
        'Add a build of the latest stable release (vX.Y.Z) or any git ref. Each build is a version you can activate.',
      sourceRepoPlaceholder: 'https://github.com/ggerganov/llama.cpp.git',
      sourceRefPlaceholder: 'vX.Y.Z, bNNNN, or master',
      sourceRefHint:
        'Stable releases are vX.Y.Z. Nightly tags are still bNNNN (master commit count, not a SHA). A branch or commit SHA works too.',
    }),
  }),
  ik_llama: Object.freeze({
    label: 'ik_llama.cpp',
    ui_kind: 'native',
    card: Object.freeze({
      mark: Object.freeze({ image: markIk, className: 'engine-mark--ik' }),
      subtitle: 'GGUF, including IQK quants.',
      update: Object.freeze({ key: 'ikLlama', formatter: 'plain' }),
    }),
    repoSource: 'ik_llama.cpp',
    versionsKey: 'ikLlamaVersions',
    openStrategy: 'ik',
    statusRefresh: 'ik',
    buildOptionsPath: '/api/engines/ik_llama/build-options',
    icon: 'pi-microchip',
    cmakeCapable: true,
    fallbackFormats: Object.freeze(['gguf']),
    // Migrated to the server-driven generic panel (one install/manage surface).
    genericPanel: true,
    buildHint:
      'Choose CUDA or CPU, IQK options, and other CMake flags before you build. ik_llama.cpp tracks the tip of main (no release tags). Reopen Build settings from the dialog header anytime.',
    buildUi: Object.freeze({
      refPlaceholder: 'main or commit SHA',
      refHint:
        'Use a branch or commit. This engine does not ship releases or tags here; check for updates and "build latest" track the tip of main.',
      backendNote:
        'This engine uses IQK kernels and GGML_CUDA_USE_GRAPHS naming. Examples must stay on (server lives there).',
      artifactsNote: 'For this engine, Examples is required (server binary lives in examples).',
      disableBuildExamples: true,
      defaultRef: 'main',
      installSubtitle:
        'This engine does not ship release tags here. Build the tip of main, or any git repo/ref. Each build is a version you can activate.',
      sourceRefLabel: 'Branch / commit',
      sourceRefHint:
        'Checked out before CMake build. Uses your saved build settings (gear in the dialog header). Release tags are not used for this engine.',
    }),
  }),
  unsloth_llama: Object.freeze({
    label: 'Unsloth llama.cpp',
    ui_kind: 'native',
    card: Object.freeze({
      mark: Object.freeze({
        image: markSloth,
        className: 'engine-mark--unsloth',
      }),
      subtitle: 'GGUF with Unsloth llama-server.',
      update: Object.freeze({ key: 'unslothLlama', formatter: 'plain' }),
    }),
    repoSource: 'Unsloth llama.cpp',
    versionsKey: 'unslothLlamaVersions',
    openStrategy: 'unsloth',
    statusRefresh: 'unsloth',
    icon: 'pi-microchip',
    fallbackFormats: Object.freeze(['gguf']),
    // No build-hint copy: unsloth ships release installs only.
    // Migrated to the server-driven generic panel (one install/manage surface).
    // The three generic verbs (check-updates/install/cancel) come from the
    // server descriptor; status/build-settings/remove/install-source are
    // intentionally unserved, and the panel guards each one.
    genericPanel: true,
  }),
  lmdeploy: Object.freeze({
    label: 'LMDeploy',
    ui_kind: 'venv',
    card: Object.freeze({
      mark: Object.freeze({ image: markLmd }),
      subtitle: 'Safetensors via a Python environment.',
      update: Object.freeze({ key: 'lmdeploy', formatter: 'v' }),
    }),
    repoSource: 'LMDeploy',
    icon: 'pi-server',
    fallbackFormats: Object.freeze(['safetensors']),
    venv: true,
    apiSegment: 'lmdeploy',
    versionsKey: 'lmdeployVersions',
    openStrategy: 'lmdeploy',
    statusRefresh: 'lmdeploy',
    dialogIcon: 'pi-server',
    genericApi: true,
    // One behavior surface: this engine's install/manage journey is rendered by
    // the server-driven generic panel. The descriptor above stays the
    // presentation/copy overlay until the local table is retired.
    genericPanel: true,
    managerKey: 'lmdeploy',
    buildHint:
      'Set default PyPI version and source repo/branch before installing. Reopen Build settings from the dialog header anytime.',
  }),
  '1cat_vllm': Object.freeze({
    label: '1Cat-vLLM',
    ui_kind: 'venv',
    card: Object.freeze({
      mark: Object.freeze({ image: markCat }),
      subtitle: 'Safetensors on SM70 GPUs.',
      update: Object.freeze({ key: 'onecatVllm', formatter: 'v' }),
    }),
    repoSource: '1Cat-vLLM',
    icon: 'pi-server',
    fallbackFormats: Object.freeze(['safetensors']),
    venv: true,
    apiSegment: '1cat-vllm',
    versionsKey: 'onecatVllmVersions',
    openStrategy: 'onecat',
    statusRefresh: 'onecat',
    // Dialog-header icon differs from the picker icon (pi-server) — real
    // per-surface divergence, kept as data.
    dialogIcon: 'pi-bolt',
    genericApi: true,
    // Migrated to the server-driven generic panel (one install/manage surface).
    genericPanel: true,
    managerKey: 'onecat_vllm',
    buildHint:
      'Set default release version and source repo/branch before installing or building. Reopen Build settings from the dialog header anytime.',
  }),
  sglang: Object.freeze({
    label: 'SGLang',
    ...SGLANG_PANEL_BASE,
    panel: Object.freeze({
      variant: 'sglang',
      defaultRepo: 'https://github.com/sgl-project/sglang.git',
      projectUrl: 'https://pypi.org/project/sglang/',
    }),
    card: Object.freeze({
      mark: Object.freeze({ image: markSg }),
      subtitle: 'Safetensors, OpenAI-compatible API.',
    }),
    repoSource: 'SGLang',
    versionsKey: 'sglangVersions',
    icon: 'pi-sparkles',
    fallbackFormats: Object.freeze(['safetensors']),
    venv: true,
    apiSegment: 'sglang',
    nullSafeStatus: true,
    dialogIcon: 'pi-sparkles',
    genericApi: true,
    // Migrated to the server-driven generic panel (one install/manage surface).
    genericPanel: true,
    managerKey: 'sglang',
    sglangRuntimeUi: true,
    runtimeProfiles: Object.freeze({ llm: 'default', diffusion: 'diffusion' }),
    runtimeKey: 'sglang_runtime',
    buildHint:
      'Set the default PyPI version and source repo/branch before installing. Upstream SGLang currently requires a CUDA 13-capable environment.',
  }),
  sglang_v100: Object.freeze({
    label: 'SGLang V100',
    ...SGLANG_PANEL_BASE,
    panel: Object.freeze({
      variant: 'v100',
      defaultRepo: 'https://github.com/haohervchb/sglang-V100.git',
      projectUrl: 'https://github.com/haohervchb/sglang-V100',
    }),
    card: Object.freeze({
      mark: Object.freeze({ image: markSg }),
      badge: Object.freeze({ value: 'SM70', severity: 'warn' }),
      subtitle: 'V100 / SM70 source build.',
    }),
    repoSource: 'SGLang-V100',
    versionsKey: 'sglangV100Versions',
    icon: 'pi-sparkles',
    fallbackFormats: Object.freeze(['safetensors']),
    venv: true,
    apiSegment: 'sglang-v100',
    nullSafeStatus: true,
    dialogIcon: 'pi-bolt',
    genericApi: true,
    // Migrated to the server-driven generic panel (one install/manage surface).
    genericPanel: true,
    managerKey: 'sglang_v100',
    sglangRuntimeUi: true,
    runtimeProfiles: Object.freeze({ llm: 'default', diffusion: 'diffusion' }),
    runtimeKey: 'sglang_runtime',
    buildHint:
      'Set the V100 fork repo and branch. Install Studio-managed CUDA 12.8 first; the fork then builds only its SM70-specific dependencies.',
  }),
  sglang_sxm2: Object.freeze({
    label: 'SGLang SXM2',
    ...SGLANG_PANEL_BASE,
    panel: Object.freeze({
      variant: 'v100',
      defaultRepo: 'https://github.com/dg1kjd/sglang-sxm2.git',
      projectUrl: 'https://github.com/dg1kjd/sglang-sxm2',
    }),
    card: Object.freeze({
      mark: Object.freeze({ image: markSg }),
      badge: Object.freeze({ value: 'SM70', severity: 'warn' }),
      subtitle: 'SXM2 / SM70 source build.',
    }),
    repoSource: 'SGLang-SXM2',
    versionsKey: 'sglangSxm2Versions',
    icon: 'pi-sparkles',
    fallbackFormats: Object.freeze(['safetensors']),
    venv: true,
    apiSegment: 'sglang-sxm2',
    nullSafeStatus: true,
    dialogIcon: 'pi-bolt',
    genericApi: true,
    // Migrated to the server-driven generic panel (one install/manage surface).
    genericPanel: true,
    managerKey: 'sglang_sxm2',
    sglangRuntimeUi: true,
    runtimeProfiles: Object.freeze({ llm: 'default', diffusion: 'diffusion' }),
    runtimeKey: 'sglang_runtime',
    buildHint:
      'Set the SXM2 fork repo and branch. Install Studio-managed CUDA 12.8 first; the fork then builds its own validated dependency set.',
  }),
  vllm: Object.freeze({
    label: 'vLLM',
    ...SGLANG_PANEL_BASE,
    panel: Object.freeze({
      variant: 'vllm',
      defaultRepo: 'https://github.com/vllm-project/vllm.git',
      projectUrl: 'https://pypi.org/project/vllm/',
    }),
    card: Object.freeze({
      mark: Object.freeze({ image: markVe }),
      subtitle: 'Safetensors, OpenAI-compatible API.',
    }),
    repoSource: 'vLLM',
    versionsKey: 'vllmVersions',
    icon: 'pi-server',
    fallbackFormats: Object.freeze(['safetensors']),
    venv: true,
    apiSegment: 'vllm',
    nullSafeStatus: true,
    // Header icon is pi-sparkles, unlike the picker's pi-server — and the
    // V100 sibling reuses pi-bolt. Kept as data, not "unified".
    dialogIcon: 'pi-sparkles',
    genericApi: true,
    // Migrated to the server-driven generic panel (one install/manage surface).
    genericPanel: true,
    managerKey: 'vllm',
    panelFamily: 'sglang', // one installer panel family — WITHOUT the sglang-runtime UI
    buildHint:
      'Set the default PyPI version and source repo/branch. Source builds use the active Studio-managed CUDA toolkit.',
  }),
  audio_cpp: Object.freeze({
    label: 'audio.cpp',
    ui_kind: 'audio',
    card: Object.freeze({
      mark: Object.freeze({ text: 'A', className: 'engine-mark--audio' }),
      badge: Object.freeze({ kind: 'maturity' }),
      subtitle: 'Speech, music, and other audio tasks.',
      update: Object.freeze({ key: 'audioCpp', formatter: 'version' }),
      featureFlag: 'audio_cpp',
    }),
    repoSource: 'audio.cpp',
    versionsKey: 'audioCppVersions',
    openStrategy: 'audio',
    statusRefresh: 'audio',
    // Migrated to the server-driven generic panel (one install/manage surface).
    // The audio extension API still backs the Audio workspace/contract/voices
    // surfaces; those routes are declared below (`audioExtensions`) and
    // resolved through `audioExtensionPath()` so no caller hardcodes the
    // engine-id prefix. The Engines page renders this engine from its server
    // descriptor. With this flag the pinned-card set is empty.
    genericPanel: true,
    buildOptionsPath: '/api/engines/audio_cpp/build-options',
    // Extension routes that are NOT lifecycle verbs: the composed contract
    // lives under the engine's `/audio` prefix.
    audioExtensions: Object.freeze({
      contract: '/api/engines/audio_cpp/audio/contract',
    }),
    // R101: ModelConfig renders the audio panel for this family (declared here
    // instead of comparing engine ids at every site).
    configPanel: 'audio',
    icon: 'pi-volume-up',
    cmakeCapable: true,
    // R79: audio.cpp's cancel API is its own endpoint (declared here instead of
    // a literal map in useTaskCancelEndpoint); the engine-scoped generic route
    // is pinned by backend/tests/test_audio_protocol_contract.py (declared
    // extension).
    cancelPath: '/api/engines/audio_cpp/cancel',
    // No fallbackFormats: curated audio packages are gated by package_kind,
    // not by artifact format (see inferredEnginesForModel).
    configTabs: Object.freeze([
      Object.freeze({ id: 'server', label: 'Runtime', icon: 'pi pi-server' }),
      Object.freeze({
        id: 'assets',
        label: 'Voice assets',
        icon: 'pi pi-folder-open',
        // `#assets` remains a working deep link for existing bookmarks.
        aliases: Object.freeze(['assets']),
      }),
      Object.freeze({
        id: 'api',
        label: 'Request defaults',
        icon: 'pi pi-sliders-h',
        // `#defaults` was the visible label before this rename.
        aliases: Object.freeze(['defaults']),
      }),
      Object.freeze({ id: 'launch', label: 'Launch', icon: 'pi pi-play' }),
    ]),
    configCapabilities: Object.freeze({
      commandImport: false,
      modelUpdates: false,
      preserveUnknownKeys: true,
    }),
    knownConfigKeys: Object.freeze([
      'lazy_load',
      'model_spec_override',
      'voice_presets',
      'default_voice_preset',
      'speech_defaults',
      'transcription_defaults',
      'task_defaults',
      'last_reviewed_fingerprint',
    ]),
    paramRegistry: Object.freeze({
      family: true,
      task: true,
      pruneRequestDefaults: true,
      refreshOnChange: true,
    }),
    featureBadge: Object.freeze({
      disabledLabel: 'Disabled',
      disabledTooltip: 'Disabled by AUDIO_CPP_ENABLED',
      tagRules: Object.freeze([
        Object.freeze({ surface: 'speech_asr', equals: 'stable', label: 'Speech/ASR ready' }),
        Object.freeze({ surface: 'generic_tasks', equals: 'limited', label: 'Limited' }),
      ]),
      fallbackLabel: 'Audio',
      tooltipFields: Object.freeze([
        Object.freeze({ surface: 'speech_asr', label: 'Speech/ASR' }),
        Object.freeze({ surface: 'generic_tasks', label: 'Generic tasks' }),
        Object.freeze({ surface: 'heuristic_discovery', label: 'Heuristic discovery' }),
      ]),
      fallbackTooltip: 'Native audio engine for prepared bundles',
    }),
  }),
})

const byField = (field, value) =>
  Object.freeze(
    Object.keys(ENGINE_DESCRIPTORS).filter(
      (id) => ENGINE_DESCRIPTORS[id][field] === (value === undefined ? true : value),
    ),
  )

/** Engine ids served by the shared venv lifecycle (five python engines). */
export const VENV_ENGINE_IDS = byField('venv')

export const VENV_DESCRIPTORS = Object.freeze(
  Object.fromEntries(VENV_ENGINE_IDS.map((id) => [id, ENGINE_DESCRIPTORS[id]])),
)

/** Display metadata for the engine picker when server descriptors are absent. */
export const ENGINE_LABELS = Object.freeze(
  Object.fromEntries(Object.entries(ENGINE_DESCRIPTORS).map(([id, d]) => [id, d.label])),
)

export const FALLBACK_ENGINE_OPTIONS = Object.freeze(
  Object.entries(ENGINE_DESCRIPTORS).map(([value, d]) =>
    Object.freeze({ value, label: d.label, icon: d.icon }),
  ),
)

/** Client fallback for format→engine inference (server descriptors win). */
const withFormat = (fmt) =>
  Object.freeze(
    Object.keys(ENGINE_DESCRIPTORS).filter((id) =>
      ENGINE_DESCRIPTORS[id].fallbackFormats?.includes(fmt),
    ),
  )

export const ENGINE_IDS_BY_FALLBACK_FORMAT = Object.freeze({
  gguf: withFormat('gguf'),
  safetensors: withFormat('safetensors'),
})

/** Engines editable via the cmake build-config dialog (VersionTable). */
export const CMAKE_ENGINE_IDS = byField('cmakeCapable')

/** SGLang-runtime-UI family (ModelConfig) — deliberately excludes vllm. */
export const SGLANG_RUNTIME_UI_IDS = byField('sglangRuntimeUi')

/** Labels for the SGLang runtime selector; UI copy lives with the descriptors. */
export const SGLANG_RUNTIME_OPTIONS = Object.freeze([
  Object.freeze({ label: 'Language model', value: 'llm' }),
  Object.freeze({ label: 'Image / video (diffusion)', value: 'diffusion' }),
])

/** Audio config-panel family; no view compares an engine id by hand. */
export const AUDIO_ENGINE_IDS = byField('configPanel', 'audio')

/** Canonical engine whose single Audio workspace Studio renders today. */
export const DEFAULT_AUDIO_ENGINE_ID = AUDIO_ENGINE_IDS[0]

/** Retained installer-panel family data (the panel component itself is retired). */
export const SG_PANEL_ENGINE_IDS = byField('panelFamily', 'sglang')

function engineDescriptor(engineId) {
  return Object.hasOwn(ENGINE_DESCRIPTORS, engineId) ? ENGINE_DESCRIPTORS[engineId] : null
}

export function engineBuildHint(engineId) {
  return engineDescriptor(engineId)?.buildHint || ''
}

export function venvDescriptor(engineId) {
  const descriptor = Object.hasOwn(VENV_DESCRIPTORS, engineId) ? VENV_DESCRIPTORS[engineId] : null
  if (!descriptor) {
    throw new Error(`Unknown venv engine: ${engineId}`)
  }
  return descriptor
}

export function legacyVenvApiPath(engineId, verb) {
  return `/api/${venvDescriptor(engineId).apiSegment}/${verb}`
}

export function venvApiPath(engineId, verb) {
  const descriptor = venvDescriptor(engineId)
  return descriptor.genericApi
    ? `/api/engines/${engineId}/${verb}`
    : legacyVenvApiPath(engineId, verb)
}

/**
 * R95: the build-options catalog endpoint an engine declares, or null when it
 * has no catalog (callers fall back to their legacy dispatch).
 */
export function buildOptionsPath(engineId) {
  const descriptor = ENGINE_DESCRIPTORS[engineId]
  return descriptor?.buildOptionsPath || null
}

/**
 * Declared server path of an audio.cpp EXTENSION route (`contract`). The audio
 * engine's lifecycle verbs ride the generic engine-scoped router; its extension
 * routes are declared on the descriptor so no caller hardcodes the engine-id
 * prefix.
 */
export function audioExtensionPath(kind) {
  const descriptor = ENGINE_DESCRIPTORS[DEFAULT_AUDIO_ENGINE_ID]
  return descriptor?.audioExtensions?.[kind] || null
}

/**
 * R101: the audio CONFIG PANEL family (an audio model gets the audio panel).
 * Declared per descriptor (`configPanel: 'audio'`) instead of an engine-id
 * comparison at every ModelConfig site.
 */
export function isAudioEngineId(engineId) {
  return ENGINE_DESCRIPTORS[engineId]?.configPanel === 'audio'
}

const GENERIC_PRESENTATION = Object.freeze({
  label: '',
  icon: 'pi-server',
  fallbackFormats: Object.freeze([]),
  generic: true,
})

const PRESENTATION_BY_KIND = Object.freeze({
  audio: Object.freeze({
    icon: 'pi-volume-up',
    card: Object.freeze({
      mark: Object.freeze({ icon: 'pi pi-volume-up' }),
      subtitle: 'Audio models and tasks.',
    }),
  }),
  sglang: Object.freeze({
    icon: 'pi-sparkles',
    card: Object.freeze({
      mark: Object.freeze({ icon: 'pi pi-sparkles' }),
      subtitle: 'Safetensors, OpenAI-compatible API.',
    }),
  }),
  native: Object.freeze({
    icon: 'pi-microchip',
    card: Object.freeze({
      mark: Object.freeze({ icon: 'pi pi-microchip' }),
      subtitle: 'Native GGUF server.',
    }),
  }),
  ninfer: Object.freeze({
    icon: 'pi-bolt',
    card: Object.freeze({
      mark: Object.freeze({ icon: 'pi pi-bolt', image: markNif }),
      subtitle: 'Native .ninfer models on NVIDIA GPUs.',
    }),
  }),
  rust_native: Object.freeze({
    icon: 'pi-bolt',
    card: Object.freeze({
      mark: Object.freeze({ icon: 'pi pi-bolt', image: markCatrt }),
      subtitle: 'Rust + AOT CUDA SM70 on Tesla V100.',
    }),
  }),
  venv: Object.freeze({
    icon: 'pi-server',
    card: Object.freeze({
      mark: Object.freeze({ icon: 'pi pi-server' }),
      subtitle: 'Safetensors via a Python environment.',
    }),
  }),
  maya: Object.freeze({
    icon: 'pi-sparkles',
    card: Object.freeze({
      mark: Object.freeze({ icon: 'pi pi-sparkles', image: markMx }),
      subtitle: 'Multi-model native suite via its Python HTTP API.',
    }),
  }),
})

const BRAND_MARK_BY_ENGINE_ID = Object.freeze({
  revolta: Object.freeze({ image: markCat }),
})

/**
 * Presentation for a server-described engine. Local descriptors win; an
 * engine with no local entry gets the declared ui_kind overlay + generic card.
 *
 * `cmakeCapable` is the ONE capability bit the generic panel uses to select the
 * native CMake build surface (build options, per-version frozen config, verify,
 * "Build latest" copy). Local native descriptors declare it; a server-described
 * cmake engine gets it from the descriptor's `build_options` flag, so a
 * YAML-onboarded CMake engine renders the native surface with no local entry.
 */
export function presentationForEngine(engineId, serverDescriptors = []) {
  const local = ENGINE_DESCRIPTORS[engineId]
  if (local) return local
  const server = (serverDescriptors || []).find((entry) => entry.id === engineId) || {}
  const kind = String(server.ui_kind || '')
  const presentation = PRESENTATION_BY_KIND[kind] || GENERIC_PRESENTATION
  const brandMark = BRAND_MARK_BY_ENGINE_ID[engineId]
  return {
    ...presentation,
    ...(brandMark ? { card: { ...presentation.card, mark: brandMark } } : {}),
    label: String(server.label || engineId),
    ui_kind: kind,
    generic: true,
    cmakeCapable: server.build_options === true,
    server,
  }
}

/** Reverse map for task-completion code that only knows manager ids.
 * Internal: consumers use engineIdForManager/engineLabel (hasOwn-hardened). */
const ENGINE_ID_BY_MANAGER = Object.freeze(
  Object.fromEntries(
    Object.entries(ENGINE_DESCRIPTORS)
      .filter(([, d]) => d.managerKey)
      .map(([id, d]) => [d.managerKey, id]),
  ),
)

export function engineIdForManager(manager) {
  return Object.hasOwn(ENGINE_ID_BY_MANAGER, manager) ? ENGINE_ID_BY_MANAGER[manager] : null
}

/* ---------------------------------------------------------------------
 * YAML campaign S5 — server-backed overlay (module-level derived view).
 *
 * fetchEngineDescriptors() feeds applyServerDescriptors() the raw
 * GET /api/engines payload; label/cancel lookups then see YAML-onboarded
 * engines with zero local table entries. Pure lookups stay pure — the
 * nine generated engines resolve IDENTICALLY through either source
 * (backend registry-equivalence pins server label == ENGINE_LABELS), so
 * cached values never change rendered bytes. Offline (no fetch yet) the
 * maps are empty and every lookup falls back to the table below.
 * ------------------------------------------------------------------- */
const serverLabelById = new Map()
const serverCancelEngines = new Set()

export function applyServerDescriptors(descriptors) {
  serverLabelById.clear()
  serverCancelEngines.clear()
  for (const descriptor of Array.isArray(descriptors) ? descriptors : []) {
    if (!descriptor || !descriptor.id) continue
    if (descriptor.label) serverLabelById.set(descriptor.id, descriptor.label)
    if (
      descriptor.generic_lifecycle === true &&
      (descriptor.generic_verbs || []).includes('cancel')
    )
      serverCancelEngines.add(descriptor.id)
  }
}

export function serverEngineLabel(engineId) {
  return serverLabelById.get(engineId) || null
}

export function serverCancelEndpoint(engineId) {
  return serverCancelEngines.has(engineId) ? `/api/engines/${engineId}/cancel` : null
}

export function engineLabel(managerOrEngineId) {
  const engineId = engineIdForManager(managerOrEngineId) || managerOrEngineId
  const serverLabel = serverLabelById.get(engineId)
  if (serverLabel) return serverLabel
  const label = Object.hasOwn(ENGINE_LABELS, engineId) ? ENGINE_LABELS[engineId] : null
  return label || engineId || 'another engine'
}

/**
 * Whether one shared version-list row belongs to an engine descriptor.
 *
 * The two identity facts are the row's `repository_source` display name and,
 * for the engine that declares `untaggedSourceOwner` (llama.cpp), legacy rows
 * that predate repository_source tagging.
 */
export function versionRowBelongsTo(row, descriptor, source) {
  return (
    Boolean(descriptor?.untaggedSourceOwner && !row?.repository_source) ||
    row?.repository_source === source
  )
}

/** Task-cancel URLs keyed by ``task.metadata.manager`` (useTaskCancelEndpoint). */
export const VENV_CANCEL_ENDPOINTS_BY_MANAGER = Object.freeze(
  Object.fromEntries(
    VENV_ENGINE_IDS.filter((id) => ENGINE_DESCRIPTORS[id].genericApi).map((engineId) => [
      ENGINE_DESCRIPTORS[engineId].managerKey,
      `/api/engines/${engineId}/cancel`,
    ]),
  ),
)

/**
 * Verbs each native llama-family engine genuinely serves on the generic
 * ``/api/engines/{id}`` router (mirrors the backend ``verbs`` override maps;
 * unlisted verbs 405 server-side — see matrix §8 "Backend native
 * adapters"). The store routes every verb these engines implement through
 * nativeGenericApiPath.
 */
export const NATIVE_GENERIC_VERBS = Object.freeze({
  llama_cpp: Object.freeze([
    'check-updates',
    'build-settings',
    'install',
    'install-source',
    'cancel',
  ]),
  ik_llama: Object.freeze([
    'check-updates',
    'build-settings',
    'install',
    'install-source',
    'cancel',
  ]),
  unsloth_llama: Object.freeze(['check-updates', 'install', 'cancel']),
})

export function nativeGenericApiPath(engineId, verb) {
  if (
    !Object.hasOwn(NATIVE_GENERIC_VERBS, engineId) ||
    !NATIVE_GENERIC_VERBS[engineId].includes(verb)
  ) {
    throw new Error(`Generic API not available for engine: ${engineId}/${verb}`)
  }
  return `/api/engines/${engineId}/${verb}`
}

/**
 * Task-cancel URLs for native engines, keyed by both metadata surfaces a
 * task can carry: ``metadata.engine`` (llama.cpp / ik_llama cmake builds)
 * and ``metadata.manager`` (unsloth manager id == engine id). llama and
 * ik share one BuildTaskManager, so their per-engine URLs are routing —
 * both overrides delegate to the same cancel implementation.
 */
export const NATIVE_CANCEL_ENDPOINTS_BY_ENGINE = Object.freeze(
  Object.fromEntries(
    Object.keys(NATIVE_GENERIC_VERBS)
      .filter((engineId) => NATIVE_GENERIC_VERBS[engineId].includes('cancel'))
      .map((engineId) => [engineId, `/api/engines/${engineId}/cancel`]),
  ),
)

/**
 * Task-cancel URLs for engines whose cancel API is NOT the generic router
 * (R79): declared on the descriptor as ``cancelPath``. No per-engine literal
 * map in the composable — adding such an engine is one descriptor field.
 */
export const DECLARED_CANCEL_ENDPOINTS_BY_ENGINE = Object.freeze(
  Object.fromEntries(
    Object.entries(ENGINE_DESCRIPTORS)
      .filter(([, descriptor]) => descriptor.cancelPath)
      .map(([engineId, descriptor]) => [engineId, descriptor.cancelPath]),
  ),
)

/* ---------------------------------------------------------------------
 * YAML campaign S5 — server-backed descriptors (additive overlay).
 *
 * Engines onboarded purely through YAML are registered server-side
 * (backend startup); GET /api/engines marks them with
 * ``generic_lifecycle: true`` + ``generic_verbs``. These PURE helpers
 * turn such a descriptor into the shape the store's generic venv helpers
 * consume — NO local table entry, so a new YAML engine needs zero
 * frontend edits. The nine generated engines NEVER route through here:
 * their hardcoded descriptors above keep byte-identical behavior
 * (registry unit pins + engines.v3 parity guard). The local table is
 * demoted to offline fallback only for engines the server does not
 * describe; it is consulted nowhere for server-backed ids.
 * ------------------------------------------------------------------- */

export function serverBackedEngines(descriptors) {
  if (!Array.isArray(descriptors)) return []
  return descriptors.filter((d) => d && d.generic_lifecycle === true)
}

/**
 * Default engine for an artifact format, from descriptor ``fallbackFormats``.
 * Keeps catalog/library defaults out of engine-id lists.
 */
export function defaultEngineForFormat(format, descriptors = ENGINE_DESCRIPTORS) {
  const wanted = String(format || '').toLowerCase()
  if (!wanted) return ''
  for (const [engineId, descriptor] of Object.entries(descriptors || {})) {
    if ((descriptor?.fallbackFormats || []).includes(wanted)) return engineId
  }
  return ''
}

/** Default engine for a format, falling back to the GGUF family. */
export function defaultEngineForModelFormat(format) {
  return defaultEngineForFormat(format) || defaultEngineForFormat('gguf')
}

/** Descriptor label lookup with the engine id as a stable fallback. */

/**
 * Synthesize the store-side descriptor for a server-backed engine, or null
 * when the id is not server-backed. ``versionsKey`` is a DYNAMIC marker — the
 * store keeps server-backed rows and statuses in id-keyed maps instead of named
 * refs. ``managerKey`` equals the engine id (the generic installer's
 * MANAGER_NAME convention).
 */
export function serverBackedDescriptor(engineId, descriptors) {
  const found = Array.isArray(descriptors)
    ? descriptors.find((d) => d && d.id === engineId && d.generic_lifecycle === true)
    : null
  if (!found) return null
  return Object.freeze({
    label: found.label || engineId,
    repoSource: found.repository_source || '',
    icon: found.install_kind === 'python_venv' ? 'pi-server' : 'pi-box',
    venv: found.install_kind === 'python_venv',
    genericApi: true,
    nullSafeStatus: true,
    versionsKey: engineId,
    managerKey: engineId,
    genericVerbs: Object.freeze([...(found.generic_verbs || [])]),
    serverBacked: true,
  })
}

/** URL for a server-backed engine: the generic router ONLY. */
export function serverBackedApiPath(engineId, verb) {
  return `/api/engines/${encodeURIComponent(engineId)}/${verb}`
}
