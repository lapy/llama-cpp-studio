/**
 * Native (CMake) build options for a generic-panel engine.
 *
 * This is the engine-agnostic extraction of the native llama-family
 * build-options logic that used to live in EnginesView.vue. One instance per
 * rendered engine: the engine id arrives as a string/ref/getter and every
 * engine-specific detail (label, repo source, build-hint copy, forced options)
 * comes from the registry presentation overlay — there is no engine-id branch
 * here. A server-described CMake engine works with no local registry entry
 * because `presentationForEngine` derives `cmakeCapable` from `build_options`.
 *
 * The store keeps the exact request/response shapes it always had:
 * `fetchBuildOptionsForEngine`, `fetchBuildSettings`, `saveBuildSettings`,
 * `saveVersionBuildConfig`, `verifyLlamaVersion` and `scanEngineParams`.
 *
 * `dialogProps` is the ready-to-bind prop object for the shared presentational
 * `EngineBuildOptionsDialog` (the dialog never references an engine id).
 */
import { computed, ref, toValue, watch } from 'vue'
import { useToast } from 'primevue/usetoast'
import { FALLBACK_BUILD_DEFAULTS, FALLBACK_BUILD_TYPES } from '@/engines/buildDefaults'
import { presentationForEngine } from '@/engines/registry'
import { cudaToolkitOptions } from '@/utils/cudaToolkits'
import {
  classifyPersistenceError,
  noteDocumentSaveFailure,
  saveHeldForRefresh,
} from '@/composables/persistenceOutcome'
import { useEnginesStore } from '@/stores/engines'

/** Keys that are engine build SETTINGS metadata, never CMake option values. */
const SETTINGS_META_KEYS = Object.freeze(['tracking_ref', 'repository_url', 'repository_source'])

/** Ref shape shared with the backend `_infer_source_ref_type` (stable tags). */
function inferSourceRefType(ref) {
  const value = String(ref || '').trim()
  if (/^[0-9a-f]{40}$/i.test(value)) return 'commit'
  if (
    /^(?:release-\d+(?:\.\d+)*(?:[-+][0-9A-Za-z._-]*)?|v?\d+(?:\.\d+){1,}(?:[-+][0-9A-Za-z._-]+)?|b\d+)$/i.test(
      value,
    )
  ) {
    return 'release'
  }
  return 'branch'
}

/** Retry vs sync decision for a frozen version row (shared version semantics). */
function rebuildActionFor(version) {
  if (!version || String(version.build_status || '').toLowerCase() === 'building') return ''
  if (
    version.retryable === true ||
    ['failed', 'cancelled', 'broken'].includes(
      String(version.build_status || '')
        .trim()
        .toLowerCase(),
    )
  ) {
    return 'retry'
  }
  const installType = String(version.install_type || version.type || '').toLowerCase()
  if (['source', 'fork', 'patched', 'local'].includes(installType) && sourceBranchFor(version)) {
    return 'sync'
  }
  return ''
}

function looksLikeCommitRef(value) {
  return /^[0-9a-f]{7,40}$/i.test(String(value || '').trim())
}

function looksLikeReleaseTag(value) {
  return /^(?:v?\d+(?:\.\d+){1,}(?:[-+][0-9A-Za-z._-]+)?|b\d+)$/i.test(String(value || '').trim())
}

function sourceBranchFor(version) {
  if (
    ['building', 'failed', 'cancelled', 'broken'].includes(
      String(version?.build_status || '')
        .trim()
        .toLowerCase(),
    )
  ) {
    return ''
  }
  const branch = String(version?.source_branch || '').trim()
  if (branch) return branch
  const ref = String(version?.source_ref || '').trim()
  const refType = String(version?.source_ref_type || '')
    .trim()
    .toLowerCase()
  if (refType === 'branch' && ref) return ref
  if (refType === 'commit' || refType === 'release') return ''
  if (ref && !looksLikeCommitRef(ref) && !looksLikeReleaseTag(ref)) return ref
  return ''
}

function detailText(error, fallback = '') {
  const detail = error?.response?.data?.detail
  if (detail && typeof detail === 'object' && !Array.isArray(detail)) {
    return detail.message || detail.code || fallback || 'Request failed'
  }
  return detail || error?.message || fallback || String(error)
}

export function useNativeBuildOptions(engineId) {
  const store = useEnginesStore()
  const toast = useToast()

  const engineKey = computed(() => String(toValue(engineId) || ''))
  const presentation = computed(() =>
    presentationForEngine(engineKey.value, store.engineDescriptors),
  )
  const label = computed(() => String(presentation.value.label || engineKey.value || 'Engine'))
  const buildUi = computed(() => presentation.value.buildUi || {})
  const repositorySource = computed(
    () =>
      String(
        presentation.value.repoSource ||
          presentation.value.server?.repository_source ||
          engineKey.value,
      ).trim() || engineKey.value,
  )

  // ── State ────────────────────────────────────────────────────────────────
  const catalog = ref({
    categories: [],
    defaults: { ...FALLBACK_BUILD_DEFAULTS },
    build_types: [...FALLBACK_BUILD_TYPES],
  })
  const form = ref({
    commitSha: '',
    versionSuffix: '',
    buildConfig: { ...FALLBACK_BUILD_DEFAULTS },
  })
  const loading = ref(false)
  const saving = ref(false)
  const notice = ref(null)
  const frozenVersion = ref(null)
  const visible = ref(false)
  const building = ref(false)
  const rebuilding = ref(false)
  const buildCapabilities = ref(null)
  const buildCapabilitiesError = ref('')
  const verifyVisible = ref(false)
  const verifyLoading = ref(false)
  const verifyError = ref('')
  const verifyResult = ref(null)

  // ── Catalog / config helpers ─────────────────────────────────────────────
  function defaultBuildConfig() {
    return {
      ...FALLBACK_BUILD_DEFAULTS,
      ...(catalog.value?.defaults || {}),
    }
  }

  /** Options the engine does not allow disabling stay on after every merge. */
  function applyEngineConstraints(config) {
    if (buildUi.value.disableBuildExamples) config.build_examples = true
    return config
  }

  /** Map a stored version build_config (legacy `enable_*` keys included). */
  function storedConfigToUi(raw) {
    const mapped = defaultBuildConfig()
    if (!raw || typeof raw !== 'object') return applyEngineConstraints(mapped)
    for (const [key, value] of Object.entries(raw)) {
      if (key === 'repository_source' || SETTINGS_META_KEYS.includes(key)) continue
      if (key in mapped) {
        mapped[key] = value
        continue
      }
      if (String(key).startsWith('enable_')) {
        const uiKey = String(key).slice('enable_'.length)
        if (uiKey in mapped) mapped[uiKey] = value
      }
    }
    return applyEngineConstraints(mapped)
  }

  async function ensureCatalog() {
    if ((catalog.value?.categories || []).length) return
    loading.value = true
    try {
      const data = await store.fetchBuildOptionsForEngine(engineKey.value)
      if (data?.categories?.length) catalog.value = data
    } catch {
      // keep the generated fallback catalog
    } finally {
      loading.value = false
    }
  }

  async function loadSavedSettings() {
    const saved = await store.fetchBuildSettings(engineKey.value)
    return saved && typeof saved === 'object' ? { ...saved } : {}
  }

  /** Split saved settings into the tracking ref and the CMake option map. */
  function splitSavedSettings(saved) {
    const raw = { ...(saved || {}) }
    const trackingRef = String(raw.tracking_ref || '').trim()
    for (const meta of SETTINGS_META_KEYS) delete raw[meta]
    const config = defaultBuildConfig()
    Object.assign(config, raw)
    return { trackingRef, config: applyEngineConstraints(config) }
  }

  /** Build-settings payload: branch/tag refs are tracked, bare commits are not. */
  function settingsPayload(config) {
    const ref = String(form.value.commitSha || '').trim()
    const refType = ref ? inferSourceRefType(ref) : ''
    return {
      ...config,
      tracking_ref: ref && refType !== 'commit' ? ref : '',
    }
  }

  function capabilityLine(name, cap) {
    if (!cap || typeof cap !== 'object') return `${name}: unknown`
    const state = cap.available
      ? cap.recommended
        ? 'available, recommended'
        : 'available'
      : 'not available'
    const reason = String(cap.reason || '').trim()
    return reason ? `${name}: ${state} (${reason})` : `${name}: ${state}`
  }

  function capabilityForBackend(key) {
    if (key === 'enable_cuda') return buildCapabilities.value?.cuda
    if (key === 'enable_blas') return buildCapabilities.value?.openblas
    return null
  }

  function backendToggleDisabled(key) {
    const cap = capabilityForBackend(key)
    return Boolean(cap && cap.available === false)
  }

  function backendBlockReason(key) {
    const cap = capabilityForBackend(key)
    if (!cap || cap.available !== false) return ''
    const reason = String(cap.reason || '').trim()
    return reason || 'Not available on this machine.'
  }

  function lockUnavailableBackends() {
    const config = form.value?.buildConfig
    const caps = buildCapabilities.value
    if (!config || !caps) return
    if (caps.cuda?.available === false) config.enable_cuda = false
    if (caps.openblas?.available === false) config.enable_blas = false
  }

  async function loadCapabilities() {
    buildCapabilitiesError.value = ''
    const load = store.fetchBuildCapabilities
    if (typeof load !== 'function') return
    try {
      buildCapabilities.value = await load(engineKey.value)
      lockUnavailableBackends()
    } catch {
      buildCapabilities.value = null
      buildCapabilitiesError.value = 'Could not check CUDA and OpenBLAS on this machine.'
    }
  }

  function notifySuccess(summary, detail, life = 0) {
    toast.add({
      severity: 'success',
      summary,
      detail,
      ...(life ? { life } : {}),
    })
  }

  function notifyError(summary, detail) {
    toast.add({ severity: 'error', summary, detail, life: 4000 })
  }

  /** Persistence-aware save failure: returns true when a notice was raised. */
  function onDocumentSaveError(error) {
    const outcome = noteDocumentSaveFailure(toast, error)
    if (outcome) notice.value = outcome
    return Boolean(outcome)
  }

  // ── Open / close ─────────────────────────────────────────────────────────
  async function loadGlobalForm() {
    frozenVersion.value = null
    await ensureCatalog()
    const { trackingRef, config } = splitSavedSettings(await loadSavedSettings())
    form.value.commitSha = trackingRef || String(buildUi.value.defaultRef || '')
    form.value.versionSuffix = ''
    form.value.buildConfig = config
    void loadCapabilities()
  }

  async function openGlobal() {
    try {
      await loadGlobalForm()
      visible.value = true
    } catch {
      notifyError(
        'Could not load build settings',
        'No settings were changed. Retry when the Studio API is reachable.',
      )
    }
  }

  async function openVersion(version) {
    if (!version) return
    await ensureCatalog()
    frozenVersion.value = version
    form.value.commitSha = ''
    form.value.versionSuffix = ''
    form.value.buildConfig = storedConfigToUi(version.build_config)
    void loadCapabilities()
    visible.value = true
  }

  function reset() {
    visible.value = false
    frozenVersion.value = null
    notice.value = null
    verifyVisible.value = false
    verifyResult.value = null
    verifyError.value = ''
  }

  watch(visible, (isVisible) => {
    if (!isVisible) frozenVersion.value = null
  })

  // ── Computed dialog data ─────────────────────────────────────────────────
  const fields = computed(() => [
    {
      key: 'commitSha',
      label: 'Ref (tag / branch / commit)',
      placeholder: buildUi.value.refPlaceholder || 'main',
      hint: buildUi.value.refHint || '',
    },
    {
      key: 'versionSuffix',
      label: 'Build Name Suffix',
      optional: true,
      placeholder: 'e.g. my-build',
      hint: 'Appended to version name. Defaults to timestamp if empty.',
    },
  ])

  const visibleBuildCategories = computed(() => {
    const cats = catalog.value?.categories || []
    return cats
      .filter((cat) => {
        if (cat.id === 'advanced') return false
        if (!cat.requires) return true
        return Boolean(form.value?.buildConfig?.[cat.requires])
      })
      .map((cat) => ({
        ...cat,
        // Default unknown categories to collapsed so the dialog stays calm
        collapsed: cat.collapsed !== false && cat.id !== 'backends',
      }))
  })

  function optionVisible(option) {
    return !option.requires || Boolean(form.value?.buildConfig?.[option.requires])
  }

  function visibleOptions(category) {
    return (category.options || []).filter(optionVisible)
  }

  const categories = computed(() =>
    visibleBuildCategories.value.map((cat) => {
      const isBackends = cat.id === 'backends'
      const options = (
        isBackends ? (cat.options || []).filter(optionVisible) : visibleOptions(cat)
      ).map((opt) => {
        const primary = opt.primary !== false
        return {
          ...opt,
          disabled: isBackends
            ? primary && backendToggleDisabled(opt.key)
            : Boolean(buildUi.value.disableBuildExamples && opt.key === 'build_examples'),
          disabledReason: isBackends && primary ? backendBlockReason(opt.key) : '',
          placeholder: opt.key === 'cuda_architectures' ? 'e.g. 86;89 (blank = auto)' : '',
        }
      })
      let note = ''
      if (isBackends) note = buildUi.value.backendNote || ''
      else if (cat.id === 'artifacts') note = buildUi.value.artifactsNote || ''
      return {
        ...cat,
        layout: isBackends ? 'grid' : 'advanced',
        note,
        options,
      }
    }),
  )

  const notices = computed(() => {
    if (buildCapabilitiesError.value) {
      return [{ text: buildCapabilitiesError.value, role: 'status' }]
    }
    if (buildCapabilities.value) {
      return [
        {
          text:
            `${capabilityLine('CUDA', buildCapabilities.value.cuda)}. ` +
            `${capabilityLine('OpenBLAS', buildCapabilities.value.openblas)}.`,
          tone: 'info',
          role: 'status',
        },
      ]
    }
    return []
  })

  const buildTypes = computed(() => FALLBACK_BUILD_TYPES.map((value) => ({ label: value, value })))

  const toolkitOptions = computed(() => cudaToolkitOptions(store.cudaStatus))

  const frozen = computed(() => frozenVersion.value !== null)
  const frozenVersionLabel = computed(() => String(frozenVersion.value?.version || ''))
  const saveHeld = computed(() => saveHeldForRefresh(notice.value))

  const header = computed(() => {
    if (frozen.value) {
      return `CMake settings — ${label.value} · ${frozenVersionLabel.value}`
    }
    return `Build settings — ${label.value}`
  })

  const actions = computed(() => {
    if (frozen.value) {
      const action = rebuildActionFor(frozenVersion.value)
      return {
        save: {
          label: 'Save',
          loading: saving.value,
          disabled: saveHeld.value,
        },
        ...(action
          ? {
              rebuild: {
                label: action === 'retry' ? 'Save & retry' : 'Save & rebuild',
                loading: saving.value || rebuilding.value,
              },
            }
          : {}),
      }
    }
    return {
      save: {
        label: 'Save settings',
        loading: saving.value,
        disabled: saveHeld.value,
      },
      primary: { label: 'Build now', icon: 'pi pi-cog', loading: building.value },
    }
  })

  const dialogProps = computed(() => ({
    header: header.value,
    form: form.value,
    configKey: 'buildConfig',
    fields: fields.value,
    categories: categories.value,
    buildTypes: buildTypes.value,
    buildTypePlaceholder: 'Release',
    showToolkit: true,
    toolkitOptions: toolkitOptions.value,
    notices: notices.value,
    notice: notice.value,
    optionsLoading: loading.value,
    frozen: frozen.value,
    frozenVersion: frozenVersionLabel.value,
    actions: actions.value,
  }))

  // ── Save / build ─────────────────────────────────────────────────────────
  async function persistVersionConfig() {
    const version = frozenVersion.value
    if (!version) return null
    return store.saveVersionBuildConfig(version.id ?? version.version, {
      ...form.value.buildConfig,
    })
  }

  async function saveVersionConfig() {
    const version = frozenVersion.value
    if (!version) return
    saving.value = true
    try {
      await persistVersionConfig()
      visible.value = false
      notice.value = null
      notifySuccess(
        'Build config saved',
        'This version will use the new CMake options on the next rebuild.',
        3000,
      )
    } catch (error) {
      if (!onDocumentSaveError(error)) notifyError('Save failed', detailText(error, 'Save failed'))
    } finally {
      saving.value = false
    }
  }

  async function saveGlobalSettings() {
    saving.value = true
    try {
      await store.saveBuildSettings(engineKey.value, settingsPayload({ ...form.value.buildConfig }))
      visible.value = false
      notice.value = null
      notifySuccess('Build settings saved', 'Options stored without building.', 2500)
    } catch (error) {
      if (!onDocumentSaveError(error)) notifyError('Save failed', detailText(error, 'Save failed'))
    } finally {
      saving.value = false
    }
  }

  /** Dialog Save: frozen versions save their config, otherwise global settings. */
  function save() {
    return frozen.value ? saveVersionConfig() : saveGlobalSettings()
  }

  async function saveAndRebuild() {
    const version = frozenVersion.value
    if (!version) return
    const action = rebuildActionFor(version)
    const versionId = version.id ?? version.version
    saving.value = true
    rebuilding.value = true
    try {
      await persistVersionConfig()
      visible.value = false
      if (action === 'retry') {
        await store.retryVersion(versionId)
        notifySuccess('Retry started', 'Track progress in notifications.', 3500)
      } else if (action === 'sync') {
        await store.syncVersion(versionId)
        notifySuccess('Sync started', 'Track progress in notifications.', 3500)
      } else {
        notifySuccess(
          'Build config saved',
          'This version will use the new CMake options on the next rebuild.',
          3000,
        )
      }
    } catch (error) {
      notifyError('Save failed', detailText(error, 'Save failed'))
    } finally {
      saving.value = false
      rebuilding.value = false
    }
  }

  /** "Build now" from the global dialog: persist settings, then build the ref. */
  async function buildNow() {
    const config = { ...form.value.buildConfig }
    const ref = String(form.value.commitSha || '').trim() || String(buildUi.value.defaultRef || '')
    if (!ref) {
      toast.add({
        severity: 'warn',
        summary: 'Ref required',
        detail: 'Enter the tag, branch, or commit to build.',
        life: 3000,
      })
      return
    }
    building.value = true
    try {
      await store.saveBuildSettings(engineKey.value, settingsPayload(config))
      await store.buildSource({
        commit_sha: ref,
        repository_source: repositorySource.value,
        version_suffix: form.value.versionSuffix || undefined,
        build_config: config,
        auto_activate: false,
        source_ref_type: inferSourceRefType(ref),
      })
      visible.value = false
      notifySuccess('Build started', 'Track progress in notifications.', 3000)
    } catch (error) {
      notifyError('Build failed', detailText(error, 'Build failed'))
    } finally {
      building.value = false
    }
  }

  // ── Persistence refresh / retry ──────────────────────────────────────────
  function retry() {
    return frozen.value ? saveVersionConfig() : saveGlobalSettings()
  }

  async function refresh() {
    const draftNotice = notice.value
    try {
      if (frozen.value) throw new Error('reload failed')
      await loadGlobalForm()
      notice.value = null
    } catch {
      // A failed reload leaves the in-progress draft untouched.
      notice.value =
        draftNotice?.committed === true
          ? {
              ...draftNotice,
              detail:
                'The document was replaced, but it could not be reloaded. Your edits are still here. Refresh before trying again.',
              refresh: true,
              retry: false,
            }
          : classifyPersistenceError(new Error('reload failed'))
    }
  }

  // ── Verify / scan / source install ───────────────────────────────────────
  async function verify(versionId) {
    verifyVisible.value = true
    verifyLoading.value = true
    verifyError.value = ''
    verifyResult.value = null
    try {
      verifyResult.value = await store.verifyLlamaVersion(versionId)
    } catch (error) {
      verifyError.value = detailText(error, 'Could not verify this build.')
    } finally {
      verifyLoading.value = false
    }
  }

  async function scanParams() {
    try {
      const data = await store.scanEngineParams(engineKey.value)
      if (data?.ok) {
        toast.add({
          severity: 'success',
          summary: 'CLI parameters scanned',
          detail: `Indexed ${data.param_count ?? 0} options for ${engineKey.value}. Open the progress card for the help scan log.`,
          life: 4500,
        })
      } else {
        toast.add({
          severity: 'warn',
          summary: 'Scan failed',
          detail: data?.scan_error || 'Unknown error',
          life: 6000,
        })
      }
    } catch (error) {
      toast.add({
        severity: 'error',
        summary: 'Scan failed',
        detail: detailText(error, 'Scan failed'),
        life: 5000,
      })
    }
  }

  /** Merged CMake options for a source install (saved settings + defaults). */
  async function configForBuild() {
    await ensureCatalog()
    return splitSavedSettings(await loadSavedSettings()).config
  }

  /** Prefill for the source-install dialog (repo override + tracked ref). */
  async function sourceDefaults() {
    let saved = {}
    try {
      saved = await loadSavedSettings()
    } catch {
      // Source install can still proceed; defaults will be shown, not saved.
    }
    return {
      repoUrl: String(saved.repository_url || ''),
      ref: String(saved.tracking_ref || '').trim() || String(buildUi.value.defaultRef || ''),
    }
  }

  return {
    // state
    catalog,
    form,
    loading,
    saving,
    notice,
    frozenVersion,
    visible,
    buildCapabilities,
    buildCapabilitiesError,
    verifyVisible,
    verifyLoading,
    verifyError,
    verifyResult,
    // derived dialog data
    dialogProps,
    // actions
    openGlobal,
    openVersion,
    save,
    saveAndRebuild,
    buildNow,
    verify,
    scanParams,
    retry,
    refresh,
    reset,
    configForBuild,
    sourceDefaults,
  }
}
