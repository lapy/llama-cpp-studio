/**
 * GenericEnginePanel: one descriptor-driven card + dialog for every engine
 * the server describes. The store is mocked at the module boundary, and the
 * shared PrimeVue services are replaced so the panel's own wiring is what is
 * under test.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'

const { confirmRequire, toastAdd, store } = vi.hoisted(() => ({
  confirmRequire: vi.fn(),
  toastAdd: vi.fn(),
  store: {
    engineDescriptors: [],
    serverStatuses: {},
    serverVersions: {},
    venvFetchStatus: vi.fn(),
    venvGetBuildSettings: vi.fn(),
    venvSaveBuildSettings: vi.fn(),
    fetchEngineSettingsSchema: vi.fn(),
    fetchEngineLog: vi.fn(),
    venvInstall: vi.fn(),
    venvInstallFromSource: vi.fn(),
    venvRemove: vi.fn(),
    venvCancel: vi.fn(),
    venvCheckUpdates: vi.fn(),
    activateVersion: vi.fn(),
    syncVersion: vi.fn(),
    retryVersion: vi.fn(),
    deleteVersion: vi.fn(),
    fetchLlamaVersions: vi.fn(),
    fetchBuildOptionsForEngine: vi.fn(),
    fetchBuildSettings: vi.fn(),
    saveBuildSettings: vi.fn(),
    saveVersionBuildConfig: vi.fn(),
    fetchBuildCapabilities: vi.fn(),
    verifyLlamaVersion: vi.fn(),
    buildSource: vi.fn(),
    scanEngineParams: vi.fn(),
    cudaStatus: {},
  },
}))

vi.mock('@/stores/engines', () => ({ useEnginesStore: () => store }))
vi.mock('primevue/useconfirm', () => ({ useConfirm: () => ({ require: confirmRequire }) }))
vi.mock('primevue/usetoast', () => ({ useToast: () => ({ add: toastAdd }) }))

import GenericEnginePanel from './GenericEnginePanel.vue'
import { DEFAULT_AUDIO_ENGINE_ID } from '@/engines/registry'

enableAutoUnmount(afterEach)

// The audio engine id comes from the registry (one identity source); restating
// it here would be a new engine-ID literal site outside engines/.
const AUDIO_ENGINE_ID = DEFAULT_AUDIO_ENGINE_ID

const CRAFTY_DESCRIPTOR = {
  id: 'yamlcraft',
  label: 'Crafty',
  repository_source: 'Crafty Runtime',
  install_kind: 'python_venv',
  ui_kind: 'venv',
  artifact_formats: ['fixture_only'],
  generic_lifecycle: true,
  installed_versions: 0,
  active_version: null,
  runnable: false,
  generic_verbs: [
    'check-updates',
    'status',
    'build-settings',
    'install',
    'install-source',
    'remove',
    'cancel',
  ],
}

const BASE_SETTINGS = {
  source_repo: 'https://github.com/example-org/yamlcraft.git',
  source_branch: 'main',
  pip_version: '',
}

/** Installer-backed venv engine: the Crafty lifecycle plus the `logs` verb. */
const LOGS_DESCRIPTOR = {
  ...CRAFTY_DESCRIPTOR,
  generic_verbs: [...CRAFTY_DESCRIPTOR.generic_verbs, 'logs'],
}

/** Release-only native lifecycle: three verbs, no status/settings/source/remove. */
const RELEASE_ONLY_DESCRIPTOR = {
  id: 'yamlrelease',
  label: 'Releasey',
  repository_source: 'Releasey Runtime',
  install_kind: 'prebuilt',
  ui_kind: 'native',
  generic_lifecycle: true,
  installed_versions: 0,
  active_version: null,
  runnable: false,
  generic_verbs: ['check-updates', 'install', 'cancel'],
}

/**
 * CMake-build engine described ONLY by the server payload: `build_options`
 * is what marks it cmake-capable (`presentationForEngine`), so the native
 * surface needs no local registry entry and no engine-id branch.
 */
const CMAKE_DESCRIPTOR = {
  id: 'cmakecraft',
  label: 'Cmakey',
  repository_source: 'Cmakey Runtime',
  install_kind: 'cmake',
  ui_kind: 'native',
  build_options: true,
  version_actions: ['activate', 'delete', 'sync', 'retry', 'verify', 'build-config'],
  generic_lifecycle: true,
  installed_versions: 0,
  active_version: null,
  runnable: false,
  generic_verbs: ['check-updates', 'build-settings', 'install', 'install-source', 'cancel'],
}

/**
 * audio.cpp as the server describes it: a cmake generic lifecycle whose
 * presentation lives in the local registry (ui_kind `audio`, cmakeCapable,
 * a declared feature flag) and whose version actions deliberately exclude
 * `verify` (the llama-family binary probe does not apply).
 */
const AUDIO_DESCRIPTOR = {
  id: AUDIO_ENGINE_ID,
  label: 'audio.cpp',
  repository_source: 'audio.cpp',
  install_kind: 'cmake',
  ui_kind: 'audio',
  build_options: true,
  version_actions: ['activate', 'delete', 'sync', 'retry', 'build-config'],
  generic_lifecycle: true,
  installed_versions: 0,
  active_version: null,
  runnable: false,
  maturity_surfaces: {
    speech_asr: 'stable',
    generic_tasks: 'stable',
    heuristic_discovery: 'experimental',
  },
  generic_verbs: [
    'check-updates',
    'status',
    'build-settings',
    'build-options',
    'install',
    'install-source',
    'cancel',
  ],
}

const AUDIO_BUILD_SETTINGS = {
  build_type: 'RelWithDebInfo',
  cuda: true,
  backend: 'cuda',
  build_examples: false,
  tracking_ref: 'release-0.5.1',
  repository_url: 'https://github.com/0xShug0/audio.cpp.git',
}

const DialogStub = {
  name: 'DialogStub',
  props: ['visible', 'header'],
  emits: ['update:visible'],
  template: `
    <div v-if="visible" data-testid="dialog" :data-header="header">
      <div v-if="header">{{ header }}</div>
      <slot name="header" :headerId="'generic-engine-dialog-heading'" />
      <slot />
      <slot name="footer" />
    </div>
  `,
}

const ButtonStub = {
  props: [
    'label',
    'disabled',
    'loading',
    'ariaLabel',
    'icon',
    'severity',
    'outlined',
    'text',
    'size',
  ],
  emits: ['click'],
  template: `
    <button
      type="button"
      :data-label="label"
      :aria-label="ariaLabel || label"
      :disabled="disabled"
      :data-loading="loading ? 'true' : 'false'"
      @click="$emit('click')"
    >{{ label }}</button>
  `,
}

const InputTextStub = {
  props: ['modelValue', 'placeholder', 'id'],
  emits: ['update:modelValue'],
  template: `
    <input
      :id="id"
      :value="modelValue"
      :placeholder="placeholder"
      @input="$emit('update:modelValue', $event.target.value)"
    />
  `,
}

const CheckboxStub = {
  props: ['modelValue', 'inputId', 'binary', 'ariaLabel'],
  emits: ['update:modelValue'],
  template: `
    <input
      type="checkbox"
      :id="inputId"
      :aria-label="ariaLabel"
      :checked="Boolean(modelValue)"
      @change="$emit('update:modelValue', $event.target.checked)"
    />
  `,
}

function mountPanel(descriptor = CRAFTY_DESCRIPTOR, mountOptions = {}) {
  return mount(GenericEnginePanel, {
    props: { descriptor },
    ...mountOptions,
    global: {
      directives: { tooltip: () => {} },
      stubs: {
        EngineCard: {
          props: ['card', 'cta'],
          emits: ['open'],
          template: `
            <button
              type="button"
              data-testid="card"
              :data-title="card.title"
              :data-count="card.count"
              :data-cta="cta"
              :data-subtitle="card.subtitle"
              :data-active="card.active ? card.active.version : ''"
              :data-badge="card.badge ? card.badge.value : ''"
              @click="$emit('open')"
            ></button>
          `,
        },
        Dialog: DialogStub,
        Button: ButtonStub,
        InputText: InputTextStub,
        Checkbox: CheckboxStub,
        Tag: {
          props: ['value', 'severity'],
          template: '<span data-testid="tag" :data-severity="severity">{{ value }}</span>',
        },
        EngineDialogHeader: {
          props: ['title', 'headingId'],
          template: `
            <div>
              <h2 :id="headingId">{{ title }}</h2>
              <slot name="leading" />
              <slot name="tags" />
              <slot name="actions" />
              <slot name="more" />
            </div>
          `,
        },
        EngineBuildSettingsHint: {
          props: ['engineKey'],
          emits: ['open-settings'],
          template: `
            <div data-testid="build-settings-hint">
              <button type="button" data-label="Open build settings" @click="$emit('open-settings')">
                Open build settings
              </button>
            </div>
          `,
        },
        EngineCheckUpdatesCta: {
          props: ['loading', 'hint'],
          emits: ['check'],
          template: `
            <div data-testid="check-updates-cta">
              <span>{{ hint }}</span>
              <button
                type="button"
                data-label="Check for updates"
                :data-loading="loading ? 'true' : 'false'"
                @click="$emit('check')"
              >Check for updates</button>
            </div>
          `,
        },
        EngineUpdateBanner: {
          props: [
            'available',
            'checked',
            'latestVersion',
            'currentVersion',
            'linkUrl',
            'linkLabel',
            'updating',
            'updateTooltip',
          ],
          emits: ['update'],
          template: `
            <div
              data-testid="update-banner"
              :data-available="String(available)"
              :data-checked="String(checked)"
              :data-latest="latestVersion"
              :data-current="currentVersion"
              :data-link="linkUrl"
              :data-updating="String(updating)"
            >
              <span v-if="available">Update available: {{ latestVersion }}</span>
              <span v-else-if="checked">Up to date</span>
              <a v-if="available && linkUrl" :href="linkUrl">{{ linkLabel }}</a>
              <button
                v-if="available"
                type="button"
                data-label="Update"
                :disabled="updating"
                @click="$emit('update')"
              >Update</button>
            </div>
          `,
        },
        EngineInstallPanel: {
          props: ['title', 'subtitle'],
          template: '<div data-testid="install-panel" :data-subtitle="subtitle"><slot /></div>',
        },
        EngineVersionsBlock: {
          template: '<div data-testid="versions-block"><slot /></div>',
        },
        VersionTable: {
          props: [
            'versions',
            'activating',
            'syncing',
            'retrying',
            'deleting',
            'emptyMessage',
            'canVerify',
          ],
          emits: ['activate', 'sync', 'retry', 'delete', 'edit-config', 'verify'],
          template: `
            <div
              data-testid="version-table"
              :data-count="versions.length"
              :data-empty="emptyMessage"
              :data-can-verify="String(canVerify)"
            >
              <button
                type="button"
                data-testid="activate"
                :data-loading="activating || ''"
                @click="$emit('activate', versions[0] ? (versions[0].id ?? versions[0].version) : '')"
              >Activate</button>
              <button
                type="button"
                data-testid="sync"
                :data-loading="syncing || ''"
                @click="$emit('sync', versions[0] ? (versions[0].id ?? versions[0].version) : '')"
              >Sync</button>
              <button
                type="button"
                data-testid="retry"
                :data-loading="retrying || ''"
                @click="$emit('retry', versions[0] ? (versions[0].id ?? versions[0].version) : '')"
              >Retry</button>
              <button
                type="button"
                data-testid="edit-config"
                @click="$emit('edit-config', versions[0] ? (versions[0].id ?? versions[0].version) : '')"
              >Edit config</button>
              <button
                v-if="canVerify"
                type="button"
                data-testid="verify"
                @click="$emit('verify', versions[0] ? (versions[0].id ?? versions[0].version) : '')"
              >Verify</button>
              <button
                type="button"
                data-testid="delete"
                :data-loading="deleting || ''"
                @click="$emit('delete', versions[0] ? (versions[0].id ?? versions[0].version) : '')"
              >Delete</button>
            </div>
          `,
        },
        EngineBuildOptionsDialog: {
          props: [
            'visible',
            'header',
            'form',
            'configKey',
            'fields',
            'categories',
            'buildTypes',
            'buildTypePlaceholder',
            'showToolkit',
            'toolkitOptions',
            'notes',
            'notice',
            'optionsLoading',
            'frozen',
            'frozenVersion',
            'actions',
          ],
          emits: [
            'update:visible',
            'field',
            'option',
            'save',
            'rebuild',
            'build',
            'retry',
            'refresh',
          ],
          template: `
            <div
              v-if="visible"
              data-testid="build-options-dialog"
              :data-header="header"
              :data-frozen="String(frozen)"
              :data-version="frozenVersion"
              :data-loading-options="String(optionsLoading)"
            >
              <span data-testid="build-options-notice">{{ notice ? notice.summary : '' }}</span>
              <button
                type="button"
                data-label="Save build options"
                @click="$emit('save')"
              >Save</button>
              <button
                v-if="frozen && actions.rebuild"
                type="button"
                :data-label="actions.rebuild.label"
                @click="$emit('rebuild')"
              >Rebuild</button>
              <button
                v-if="!frozen"
                type="button"
                :data-label="actions.primary ? actions.primary.label : 'Build now'"
                @click="$emit('build')"
              >Build</button>
            </div>
          `,
        },
        LoadingState: {
          props: ['message', 'inline', 'small'],
          template: '<div data-testid="loading-state">{{ message }}</div>',
        },
        StateBanner: {
          props: ['severity', 'message'],
          template: `
            <div data-testid="state-banner" :data-severity="severity">
              <slot>{{ message }}</slot>
              <slot name="actions" />
            </div>
          `,
        },
      },
    },
  })
}

function buttonByLabel(wrapper, label) {
  const buttons = wrapper.findAll('button')
  const match = buttons.find((button) => button.attributes('data-label') === label)
  if (!match) {
    throw new Error(
      `No button labelled "${label}". Labels: ${buttons
        .map((button) => button.attributes('data-label'))
        .filter(Boolean)
        .join(', ')}`,
    )
  }
  return match
}

async function openPanel(wrapper) {
  await wrapper.get('[data-testid="card"]').trigger('click')
  await flushPromises()
}

/** The visible dialog whose header starts with `prefix` (dialogs share one stub). */
function dialogByHeader(wrapper, prefix) {
  return wrapper
    .findAll('[data-testid="dialog"]')
    .find((dialog) => (dialog.attributes('data-header') || '').startsWith(prefix))
}

/** The dialog COMPONENT (for emitting model updates), matched by header. */
function dialogComponentByHeader(wrapper, prefix) {
  return wrapper
    .findAllComponents({ name: 'DialogStub' })
    .find((dialog) => String(dialog.props('header') || '').startsWith(prefix))
}

function hasButton(wrapper, label) {
  return wrapper.findAll('button').some((button) => button.attributes('data-label') === label)
}

beforeEach(() => {
  confirmRequire.mockReset()
  toastAdd.mockReset()
  for (const value of Object.values(store)) {
    if (value?.mockReset) value.mockReset()
  }
  store.engineDescriptors = [CRAFTY_DESCRIPTOR]
  store.serverStatuses = {}
  store.serverVersions = {}
  store.venvFetchStatus.mockResolvedValue({})
  store.venvGetBuildSettings.mockResolvedValue({ ...BASE_SETTINGS })
  store.venvSaveBuildSettings.mockResolvedValue({})
  store.fetchEngineSettingsSchema.mockResolvedValue({
    engine: 'yamlcraft',
    kind: 'none',
    fields: [],
  })
  store.fetchEngineLog.mockResolvedValue({
    engine: 'yamlcraft',
    log_path: '/tmp/yamlcraft-install.log',
    text: '',
    max_bytes: 16384,
  })
  store.venvInstall.mockResolvedValue({ message: 'Crafty installation started' })
  store.venvInstallFromSource.mockResolvedValue({ message: 'Crafty source installation started' })
  store.venvRemove.mockResolvedValue({})
  store.venvCancel.mockResolvedValue({})
  store.venvCheckUpdates.mockResolvedValue({
    update_available: true,
    latest_version: '0.2.0',
    current_version: '0.1.0',
    url: 'https://example.test/releases/0.2.0',
  })
  store.activateVersion.mockResolvedValue({})
  store.syncVersion.mockResolvedValue({})
  store.retryVersion.mockResolvedValue({})
  store.deleteVersion.mockResolvedValue({})
  store.fetchLlamaVersions.mockResolvedValue([])
  store.fetchBuildOptionsForEngine.mockResolvedValue({
    categories: [],
    defaults: { enable_cuda: false, build_type: 'Release' },
    build_types: ['Release', 'Debug'],
  })
  store.fetchBuildSettings.mockResolvedValue({})
  store.saveBuildSettings.mockResolvedValue({})
  store.saveVersionBuildConfig.mockResolvedValue({})
  store.fetchBuildCapabilities.mockResolvedValue({
    cuda: { available: true },
    openblas: { available: true },
  })
  store.verifyLlamaVersion.mockResolvedValue({
    all_available: true,
    verification: { 'engine-server': true },
    commands: { 'engine-server': '/opt/engine-server' },
  })
  store.buildSource.mockResolvedValue({})
  store.scanEngineParams.mockResolvedValue({ ok: true, param_count: 3 })
})

describe('GenericEnginePanel card', () => {
  it('renders a full card from the presentation overlay and descriptor', () => {
    const wrapper = mountPanel()
    const card = wrapper.get('[data-testid="card"]')

    expect(card.attributes('data-title')).toBe('Crafty')
    expect(card.attributes('data-count')).toBe('0')
    expect(card.attributes('data-cta')).toBe('Install')
    expect(card.attributes('data-subtitle')).toBe('Safetensors via a Python environment.')
    expect(wrapper.get('section').element.style.order).toBe('2')
  })

  it('summarises state in the dialog header and puts status before actions', async () => {
    store.serverStatuses = { yamlcraft: { installed: false } }
    const wrapper = mountPanel()
    await openPanel(wrapper)

    const dialog = wrapper.get('[data-testid="dialog"]')
    expect(dialog.text()).toContain('Not installed')
    expect(dialog.text()).toContain('Safetensors via a Python environment.')
    const html = dialog.html()
    expect(html.indexOf('Not installed')).toBeLessThan(html.indexOf('Install release'))
  })

  it('reloads versions and served status from the dialog header', async () => {
    const wrapper = mountPanel()
    await openPanel(wrapper)
    store.fetchLlamaVersions.mockClear()
    store.venvFetchStatus.mockClear()

    const reload = wrapper
      .findAll('button')
      .find((button) => button.attributes('aria-label') === 'Reload versions and status')
    expect(reload).toBeTruthy()
    await reload.trigger('click')
    await flushPromises()

    expect(store.fetchLlamaVersions).toHaveBeenCalledTimes(1)
    expect(store.venvFetchStatus).toHaveBeenCalledWith('yamlcraft')
  })

  it('offers Activate for an installed engine that is not active', () => {
    store.serverStatuses = { yamlcraft: { installed: true, version: '0.1.0' } }
    store.serverVersions = {
      yamlcraft: [{ id: 'yamlcraft:0.1.0', version: '0.1.0', build_status: 'ready' }],
    }
    const wrapper = mountPanel()
    const card = wrapper.get('[data-testid="card"]')

    expect(card.attributes('data-cta')).toBe('Activate')
    expect(card.attributes('data-count')).toBe('1')
    expect(card.attributes('data-active')).toBe('')
    expect(wrapper.get('section').element.style.order).toBe('1')
  })

  it('offers Manage and sorts first when the active version is known', async () => {
    store.serverVersions = {
      yamlcraft: [
        { id: 'yamlcraft:0.1.0', version: '0.1.0', build_status: 'ready' },
        { id: 'yamlcraft:0.2.0', version: '0.2.0', build_status: 'ready', is_active: true },
      ],
    }
    const wrapper = mountPanel()
    const card = wrapper.get('[data-testid="card"]')

    expect(card.attributes('data-cta')).toBe('Manage')
    expect(card.attributes('data-active')).toBe('0.2.0')
    expect(wrapper.get('section').element.style.order).toBe('0')

    await openPanel(wrapper)
    expect(wrapper.text()).toContain('0.2.0')
  })

  it('uses the descriptor active version when no version rows are loaded', () => {
    const wrapper = mountPanel({
      ...CRAFTY_DESCRIPTOR,
      active_version: '1.0.0',
      runnable: true,
      installed_versions: 1,
    })
    const card = wrapper.get('[data-testid="card"]')

    expect(card.attributes('data-cta')).toBe('Manage')
    expect(card.attributes('data-active')).toBe('1.0.0')
    expect(wrapper.get('section').element.style.order).toBe('0')
  })

  it('shows a badge only when one is derivable', () => {
    const wrapper = mountPanel()
    expect(wrapper.get('[data-testid="card"]').attributes('data-badge')).toBe('')

    store.serverStatuses = {
      yamlcraft: {
        installed: false,
        operation: 'install_release',
        progress_task_id: 'task-1',
      },
    }
    const busyWrapper = mountPanel()
    expect(busyWrapper.get('[data-testid="card"]').attributes('data-badge')).toBe('Working')
  })

  it('disables the card when the server feature gate reports the engine off', async () => {
    store.engineDescriptors = [{ ...AUDIO_DESCRIPTOR, enabled: false }]
    const wrapper = mountPanel({ ...AUDIO_DESCRIPTOR, enabled: false })

    // The disabled label is declared by the presentation's feature badge; the
    // card cannot open while the server says the engine is off.
    expect(wrapper.get('[data-testid="card"]').attributes('data-badge')).toBe('Disabled')
    await openPanel(wrapper)
    expect(wrapper.find('[data-testid="dialog"]').exists()).toBe(false)
    expect(store.venvFetchStatus).not.toHaveBeenCalled()
  })
})

describe('GenericEnginePanel dialog', () => {
  it('renders curated status rows and never dumps raw status keys', async () => {
    store.serverStatuses = {
      yamlcraft: {
        installed: true,
        venv_path: '/data/venvs/yamlcraft',
        python_version: '3.12',
        cuda_version: '12.8',
        cuda_path: '/opt/cuda-12.8',
        install_type: 'pip',
        source_repo: 'https://example.test/repo.git',
        source_branch: 'main',
        last_error: 'last run failed',
        mystery_platform_key: 'must-not-render',
      },
    }
    store.serverVersions = {
      yamlcraft: [
        { id: 'yamlcraft:0.1.0', version: '0.1.0', build_status: 'ready', is_active: true },
      ],
    }
    const wrapper = mountPanel()
    await openPanel(wrapper)

    const text = wrapper.text()
    expect(text).toContain('Install type:')
    expect(text).toContain('pip')
    expect(text).toContain('Venv:')
    expect(text).toContain('/data/venvs/yamlcraft')
    expect(text).toContain('Python:')
    expect(text).toContain('3.12')
    expect(text).toContain('CUDA:')
    expect(text).toContain('12.8 · /opt/cuda-12.8')
    expect(text).toContain('Source:')
    expect(text).toContain('https://example.test/repo.git (main)')
    expect(text).toContain('Active version:')
    expect(text).toContain('Last error:')
    expect(text).toContain('last run failed')
    expect(text).not.toContain('mystery_platform_key')
  })

  it('opens build settings from the hint', async () => {
    const wrapper = mountPanel()
    await openPanel(wrapper)

    expect(wrapper.get('[data-testid="build-settings-hint"]').exists()).toBe(true)
    expect(hasButton(wrapper, 'Settings')).toBe(true)
    await buttonByLabel(wrapper, 'Open build settings').trigger('click')
    await flushPromises()

    expect(wrapper.text()).toContain('Install settings — Crafty')
    expect(wrapper.text()).toContain('Source repo URL')
  })
})

describe('GenericEnginePanel updates', () => {
  it('checks updates and installs the discovered release version', async () => {
    let finishInstall
    store.venvInstall.mockImplementation(
      () =>
        new Promise((resolve) => {
          finishInstall = resolve
        }),
    )
    const wrapper = mountPanel()
    await openPanel(wrapper)

    await buttonByLabel(wrapper, 'Check for updates').trigger('click')
    await flushPromises()

    expect(store.venvCheckUpdates).toHaveBeenCalledWith('yamlcraft')
    const banner = wrapper.get('[data-testid="update-banner"]')
    expect(banner.attributes('data-available')).toBe('true')
    expect(banner.attributes('data-checked')).toBe('true')
    expect(banner.attributes('data-latest')).toBe('0.2.0')
    expect(banner.attributes('data-current')).toBe('0.1.0')
    expect(banner.attributes('data-link')).toBe('https://example.test/releases/0.2.0')

    await buttonByLabel(wrapper, 'Update').trigger('click')
    await flushPromises()
    expect(banner.attributes('data-updating')).toBe('true')

    finishInstall({ message: 'Update started' })
    await flushPromises()

    expect(store.venvInstall).toHaveBeenCalledWith('yamlcraft', { version: '0.2.0' })
    expect(store.venvFetchStatus).toHaveBeenCalledWith('yamlcraft')
    expect(store.fetchLlamaVersions).toHaveBeenCalled()
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', detail: 'Update started' }),
    )
  })

  it('does not pass a commit SHA as a release version', async () => {
    store.venvCheckUpdates.mockResolvedValue({
      latest_version: 'abcdef123456',
      latest_commit: 'abcdef1234567890abcdef1234567890abcdef12',
      current_version: '111111111111',
      update_available: true,
      url: 'https://example.test/commit/abcdef123456',
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Check for updates').trigger('click')
    await flushPromises()

    expect(wrapper.get('[data-testid="update-banner"]').attributes('data-available')).toBe('true')
    await buttonByLabel(wrapper, 'Update').trigger('click')
    await flushPromises()

    expect(store.venvInstall).toHaveBeenCalledWith('yamlcraft', {})
  })

  it('derives availability for GitHub release payloads without update_available', async () => {
    store.serverStatuses = { yamlcraft: { installed: true, version: '0.2.0' } }
    store.serverVersions = {
      yamlcraft: [
        { id: 'yamlcraft:0.2.0', version: '0.2.0', build_status: 'ready', is_active: true },
      ],
    }
    store.venvCheckUpdates.mockResolvedValue({
      latest_version: '0.3.0',
      releases: ['0.2.0', '0.3.0'],
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Check for updates').trigger('click')
    await flushPromises()

    const banner = wrapper.get('[data-testid="update-banner"]')
    expect(banner.attributes('data-available')).toBe('true')
    expect(banner.attributes('data-current')).toBe('0.2.0')

    await buttonByLabel(wrapper, 'Update').trigger('click')
    await flushPromises()
    expect(store.venvInstall).toHaveBeenCalledWith('yamlcraft', { version: '0.3.0' })
  })

  it('reports a failed update check without leaving the CTA loading', async () => {
    store.venvCheckUpdates.mockRejectedValueOnce({
      response: { data: { detail: 'Update source is unreachable' } },
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Check for updates').trigger('click')
    await flushPromises()

    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'warn', detail: 'Update source is unreachable' }),
    )
    expect(wrapper.get('[data-testid="check-updates-cta"] button').attributes('data-loading')).toBe(
      'false',
    )
  })
})

describe('GenericEnginePanel install', () => {
  it('does not offer a release install when the definition prefers source', async () => {
    store.engineDescriptors = [{ ...CRAFTY_DESCRIPTOR, prefer_source_install: true }]
    const wrapper = mountPanel({ ...CRAFTY_DESCRIPTOR, prefer_source_install: true })
    await openPanel(wrapper)

    expect(hasButton(wrapper, 'Install release')).toBe(false)
    expect(hasButton(wrapper, 'From source')).toBe(true)
    expect(wrapper.get('[data-testid="install-panel"]').attributes('data-subtitle')).toBe(
      'Build a versioned environment from a git checkout.',
    )
  })

  it('installs a release through the version dialog', async () => {
    const wrapper = mountPanel()
    await openPanel(wrapper)

    await buttonByLabel(wrapper, 'Install release').trigger('click')
    expect(wrapper.text()).toContain('Install Crafty release')

    const versionInput = wrapper
      .findAll('input')
      .find((input) => input.attributes('placeholder') === 'Blank = latest')
    await versionInput.setValue('0.3.0')
    await buttonByLabel(wrapper, 'Install').trigger('click')
    await flushPromises()

    expect(store.venvInstall).toHaveBeenCalledWith('yamlcraft', { version: '0.3.0' })
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', detail: 'Crafty installation started' }),
    )
    expect(store.venvFetchStatus).toHaveBeenCalledWith('yamlcraft')
    expect(store.fetchLlamaVersions).toHaveBeenCalled()
  })

  it('installs from source with the saved repo and branch prefilled', async () => {
    store.venvGetBuildSettings.mockResolvedValue({
      source_repo: 'https://github.com/example-org/yamlcraft.git',
      source_branch: 'stable',
      pip_version: '',
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)

    await buttonByLabel(wrapper, 'From source').trigger('click')
    await flushPromises()

    const repo = wrapper
      .findAll('input')
      .find((input) => input.attributes('placeholder')?.includes('github.com/org/repo.git'))
    const branch = wrapper
      .findAll('input')
      .find((input) => input.attributes('placeholder') === 'main')
    expect(repo.element.value).toBe('https://github.com/example-org/yamlcraft.git')
    expect(branch.element.value).toBe('stable')

    await repo.setValue('https://github.com/example-org/yamlcraft-fork.git')
    await buttonByLabel(wrapper, 'Install from source').trigger('click')
    await flushPromises()

    expect(store.venvInstallFromSource).toHaveBeenCalledWith('yamlcraft', {
      repo_url: 'https://github.com/example-org/yamlcraft-fork.git',
      branch: 'stable',
    })
  })

  it('confirms a withheld source install before retrying it', async () => {
    store.venvInstallFromSource
      .mockRejectedValueOnce({
        response: {
          data: {
            detail: {
              code: 'ACTION_RETRY_WITHHELD',
              operation_id: 'install_yamlcraft_install_source_1',
              state_token: 'confirm-current-operation',
              message: 'Prior work may already have happened.',
            },
          },
        },
      })
      .mockResolvedValueOnce({ started: true })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'From source').trigger('click')
    await flushPromises()
    await buttonByLabel(wrapper, 'Install from source').trigger('click')
    await flushPromises()

    expect(confirmRequire).toHaveBeenCalledTimes(1)
    const options = confirmRequire.mock.calls[0][0]
    expect(options.header).toBe('Confirm source install')
    expect(options.message).toContain('Prior work may already have happened.')
    await options.accept()
    await flushPromises()

    expect(store.venvInstallFromSource).toHaveBeenLastCalledWith('yamlcraft', {
      repo_url: 'https://github.com/example-org/yamlcraft.git',
      branch: 'main',
      confirm_operation_id: 'install_yamlcraft_install_source_1',
      confirm_state: 'confirm-current-operation',
    })
  })
})

describe('GenericEnginePanel release-only lifecycle', () => {
  it('never probes status and describes a published-release-only install', async () => {
    store.engineDescriptors = [RELEASE_ONLY_DESCRIPTOR]
    const wrapper = mountPanel(RELEASE_ONLY_DESCRIPTOR)
    await flushPromises()

    // No `status` verb: mount must not build a /status request for it.
    expect(store.venvFetchStatus).not.toHaveBeenCalled()

    await openPanel(wrapper)

    // Opening the dialog must not probe status or settings either.
    expect(store.venvFetchStatus).not.toHaveBeenCalled()
    expect(store.venvGetBuildSettings).not.toHaveBeenCalled()

    const installPanel = wrapper.get('[data-testid="install-panel"]')
    expect(installPanel.attributes('data-subtitle')).toBe(
      'Add a versioned install from a published release only. This engine has no source build.',
    )
    expect(installPanel.attributes('data-subtitle')).not.toContain('git checkout')

    expect(hasButton(wrapper, 'Install release')).toBe(true)
    expect(hasButton(wrapper, 'From source')).toBe(false)
    expect(hasButton(wrapper, 'Settings')).toBe(false)
    expect(hasButton(wrapper, 'Remove engine')).toBe(false)
    expect(wrapper.find('[data-testid="check-updates-cta"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="build-settings-hint"]').exists()).toBe(false)
  })
})

describe('GenericEnginePanel settings', () => {
  it('renders every settings key with typed controls and saves all of them', async () => {
    store.venvGetBuildSettings.mockResolvedValue({
      source_repo: 'https://github.com/example-org/yamlcraft.git',
      source_branch: 'main',
      pip_version: '',
      compat_sm70: false,
      custom_new_key: 'original',
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Settings').trigger('click')
    await flushPromises()

    const text = wrapper.text()
    expect(text).toContain('Source repo URL')
    expect(text).toContain('Default PyPI version')
    expect(text).toContain('Use CUDA 12 PyTorch wheels (SM70)')
    expect(text).toContain('Custom new key')

    const checkbox = wrapper.get('input[type="checkbox"]')
    expect(checkbox.element.checked).toBe(false)
    await checkbox.setValue(true)

    const customInput = wrapper
      .findAll('input')
      .find((input) => input.element.type === 'text' && input.element.value === 'original')
    await customInput.setValue('updated')

    await buttonByLabel(wrapper, 'Save settings').trigger('click')
    await flushPromises()

    expect(store.venvSaveBuildSettings).toHaveBeenCalledWith(
      'yamlcraft',
      expect.objectContaining({
        source_repo: 'https://github.com/example-org/yamlcraft.git',
        source_branch: 'main',
        pip_version: '',
        compat_sm70: true,
        custom_new_key: 'updated',
      }),
    )
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', detail: 'Settings saved' }),
    )
  })

  it('keeps edits and offers a retry when persistence is busy', async () => {
    store.venvGetBuildSettings.mockResolvedValue({
      source_repo: 'https://github.com/example-org/yamlcraft.git',
      source_branch: 'main',
      pip_version: '',
    })
    store.venvSaveBuildSettings.mockRejectedValueOnce({
      response: { data: { code: 'STORE_QUEUE_FULL' } },
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Settings').trigger('click')
    await flushPromises()
    await buttonByLabel(wrapper, 'Save settings').trigger('click')
    await flushPromises()

    expect(wrapper.text()).toContain('Save paused')
    const retry = wrapper.findAll('button').find((button) => button.text() === 'Try again')
    expect(retry).toBeTruthy()

    store.venvSaveBuildSettings.mockResolvedValueOnce({})
    await retry.trigger('click')
    await flushPromises()
    expect(store.venvSaveBuildSettings).toHaveBeenCalledTimes(2)
  })

  it('uses the install-settings schema for order, groups and control types', async () => {
    store.venvGetBuildSettings.mockResolvedValue({
      source_repo: 'https://github.com/example-org/yamlcraft.git',
      compat_sm70: false,
      retries: 3,
      custom_new_key: 'original',
    })
    store.fetchEngineSettingsSchema.mockResolvedValue({
      engine: 'yamlcraft',
      kind: 'install_settings',
      fields: [
        { key: 'retries', type: 'number', default: 3, group: 'Install' },
        { key: 'compat_sm70', type: 'boolean', default: false, group: 'Compatibility' },
        { key: 'source_repo', type: 'string', default: '', group: 'Source' },
      ],
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    expect(store.fetchEngineSettingsSchema).toHaveBeenCalledWith('yamlcraft')
    await buttonByLabel(wrapper, 'Settings').trigger('click')
    await flushPromises()

    const dialog = dialogByHeader(wrapper, 'Install settings')
    // Declared number -> type="number" with a free step.
    const numberInput = dialog.get('input[type="number"]')
    expect(numberInput.attributes('step')).toBe('any')
    expect(numberInput.element.value).toBe('3')
    // Declared boolean stays a checkbox.
    const checkbox = dialog.get('input[type="checkbox"]')
    expect(checkbox.element.checked).toBe(false)

    // Groups follow the schema's declared field order; unknown keys sort last.
    expect(dialog.findAll('fieldset legend').map((legend) => legend.text())).toEqual([
      'Install',
      'Compatibility',
      'Source',
      'Other',
    ])
    // Copy still merges from the local key metadata.
    expect(dialog.text()).toContain('Use CUDA 12 PyTorch wheels (SM70)')
    expect(dialog.text()).toContain('Source repo URL')
    const text = dialog.text()
    expect(text.indexOf('Custom new key')).toBeGreaterThan(text.indexOf('Source repo URL'))
  })

  it('falls back to local field inference when the schema cannot be loaded', async () => {
    store.venvGetBuildSettings.mockResolvedValue({
      compat_sm70: false,
      retries: 3,
      custom_new_key: 'original',
    })
    store.fetchEngineSettingsSchema.mockRejectedValueOnce(new Error('schema unavailable'))
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Settings').trigger('click')
    await flushPromises()

    const dialog = dialogByHeader(wrapper, 'Install settings')
    expect(store.fetchEngineSettingsSchema).toHaveBeenCalledWith('yamlcraft')
    // No schema: a numeric document value renders as the local text input.
    expect(dialog.find('input[type="number"]').exists()).toBe(false)
    const retriesInput = dialog
      .findAll('input')
      .find((input) => input.element.value === '3' && input.element.type === 'text')
    expect(retriesInput).toBeTruthy()
    expect(dialog.findAll('fieldset legend').map((legend) => legend.text())).toEqual([
      'Compatibility',
      'Other',
    ])
  })

  it('keeps the last successful schema when a later reload fails', async () => {
    store.venvGetBuildSettings.mockResolvedValue({ retries: 3 })
    store.fetchEngineSettingsSchema.mockResolvedValue({
      engine: 'yamlcraft',
      kind: 'install_settings',
      fields: [{ key: 'retries', type: 'number', default: 3, group: 'Install' }],
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Settings').trigger('click')
    await flushPromises()
    expect(dialogByHeader(wrapper, 'Install settings').get('input[type="number"]')).toBeTruthy()

    await buttonByLabel(wrapper, 'Cancel').trigger('click')
    await flushPromises()
    store.fetchEngineSettingsSchema.mockRejectedValueOnce(new Error('schema unavailable'))
    await buttonByLabel(wrapper, 'Settings').trigger('click')
    await flushPromises()

    const dialog = dialogByHeader(wrapper, 'Install settings')
    expect(store.fetchEngineSettingsSchema).toHaveBeenCalledTimes(3)
    expect(dialog.get('input[type="number"]').exists()).toBe(true)
    expect(dialog.findAll('fieldset legend').map((legend) => legend.text())).toEqual(['Install'])
  })

  it('never applies a schema that is not install settings', async () => {
    store.venvGetBuildSettings.mockResolvedValue({ retries: 3 })
    store.fetchEngineSettingsSchema.mockResolvedValue({
      engine: 'yamlcraft',
      kind: 'build_options',
      fields: [{ key: 'retries', type: 'number', default: 3, group: 'Install' }],
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Settings').trigger('click')
    await flushPromises()

    const dialog = dialogByHeader(wrapper, 'Install settings')
    expect(dialog.find('input[type="number"]').exists()).toBe(false)
    expect(dialog.findAll('fieldset legend').map((legend) => legend.text())).toEqual(['Other'])
  })
})

describe('GenericEnginePanel install log', () => {
  it('offers the log action only when served and never reads it before opening', async () => {
    const withoutLogs = mountPanel()
    await openPanel(withoutLogs)
    expect(hasButton(withoutLogs, 'View install log')).toBe(false)

    const wrapper = mountPanel(LOGS_DESCRIPTOR)
    await openPanel(wrapper)
    expect(hasButton(wrapper, 'View install log')).toBe(true)
    expect(store.fetchEngineLog).not.toHaveBeenCalled()
  })

  it('loads the installer log on open and refetches it on Refresh', async () => {
    store.fetchEngineLog.mockResolvedValue({
      engine: 'yamlcraft',
      log_path: '/tmp/yamlcraft-install.log',
      text: 'Collecting torch\nERROR: build failed',
      max_bytes: 16384,
    })
    const wrapper = mountPanel(LOGS_DESCRIPTOR)
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'View install log').trigger('click')
    await flushPromises()

    expect(store.fetchEngineLog).toHaveBeenCalledWith('yamlcraft')
    const dialog = dialogByHeader(wrapper, 'Install log')
    expect(dialog.attributes('data-header')).toBe('Install log — Crafty')
    expect(dialog.get('pre').text()).toContain('Collecting torch')
    expect(dialog.get('pre').text()).toContain('ERROR: build failed')

    store.fetchEngineLog.mockResolvedValue({
      engine: 'yamlcraft',
      log_path: '/tmp/yamlcraft-install.log',
      text: 'second read',
      max_bytes: 16384,
    })
    await buttonByLabel(dialog, 'Refresh').trigger('click')
    await flushPromises()
    expect(store.fetchEngineLog).toHaveBeenCalledTimes(2)
    expect(dialog.get('pre').text()).toBe('second read')
  })

  it('shows a loading state until the log arrives', async () => {
    let resolveLog
    store.fetchEngineLog.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveLog = resolve
        }),
    )
    const wrapper = mountPanel(LOGS_DESCRIPTOR)
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'View install log').trigger('click')
    await flushPromises()

    const dialog = dialogByHeader(wrapper, 'Install log')
    expect(dialog.get('[data-testid="loading-state"]').text()).toContain('Loading the install log')

    resolveLog({ engine: 'yamlcraft', log_path: '', text: 'line one', max_bytes: 16384 })
    await flushPromises()
    expect(dialog.find('[data-testid="loading-state"]').exists()).toBe(false)
    expect(dialog.get('pre').text()).toBe('line one')
  })

  it('describes an empty log instead of rendering an empty block', async () => {
    const wrapper = mountPanel(LOGS_DESCRIPTOR)
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'View install log').trigger('click')
    await flushPromises()

    const dialog = dialogByHeader(wrapper, 'Install log')
    expect(dialog.find('pre').exists()).toBe(false)
    expect(dialog.text()).toContain('The log is empty or has not been written yet.')
  })

  it('keeps the dialog open on failure and retries from the error banner', async () => {
    store.fetchEngineLog.mockRejectedValueOnce({
      response: { data: { detail: 'installer log is unavailable' } },
    })
    const wrapper = mountPanel(LOGS_DESCRIPTOR)
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'View install log').trigger('click')
    await flushPromises()

    const dialog = dialogByHeader(wrapper, 'Install log')
    expect(dialog.get('[data-testid="state-banner"]').attributes('data-severity')).toBe('error')
    expect(dialog.text()).toContain('installer log is unavailable')
    expect(dialog.find('pre').exists()).toBe(false)

    store.fetchEngineLog.mockResolvedValue({
      engine: 'yamlcraft',
      log_path: '',
      text: 'retried output',
      max_bytes: 16384,
    })
    await buttonByLabel(dialog, 'Retry').trigger('click')
    await flushPromises()
    expect(store.fetchEngineLog).toHaveBeenCalledTimes(2)
    expect(dialog.get('pre').text()).toBe('retried output')
  })

  it('closes the dialog and returns focus to its opener', async () => {
    store.fetchEngineLog.mockResolvedValue({
      engine: 'yamlcraft',
      log_path: '',
      text: 'line one',
      max_bytes: 16384,
    })
    const wrapper = mountPanel(LOGS_DESCRIPTOR, { attachTo: document.body })
    await openPanel(wrapper)
    const opener = buttonByLabel(wrapper, 'View install log')
    opener.element.focus()
    expect(document.activeElement).toBe(opener.element)

    await opener.trigger('click')
    await flushPromises()
    let dialog = dialogByHeader(wrapper, 'Install log')
    expect(dialog).toBeTruthy()
    // The real dialog takes focus on open; the close must come back to the opener.
    dialog.get('pre').element.focus()
    expect(document.activeElement).not.toBe(opener.element)

    await buttonByLabel(dialog, 'Close').trigger('click')
    await flushPromises()
    expect(dialogByHeader(wrapper, 'Install log')).toBeUndefined()
    expect(document.activeElement).toBe(opener.element)

    // PrimeVue Dialog reports Escape as update:visible=false; that close path
    // must restore focus too.
    await opener.trigger('click')
    await flushPromises()
    dialog = dialogByHeader(wrapper, 'Install log')
    dialog.get('pre').element.focus()
    dialogComponentByHeader(wrapper, 'Install log').vm.$emit('update:visible', false)
    await flushPromises()
    expect(dialogByHeader(wrapper, 'Install log')).toBeUndefined()
    expect(document.activeElement).toBe(opener.element)
  })
})

describe('GenericEnginePanel versions', () => {
  beforeEach(() => {
    store.serverVersions = {
      yamlcraft: [
        {
          id: 'yamlcraft:0.2.0',
          version: '0.2.0',
          build_status: 'failed',
          retryable: true,
          install_type: 'source',
          source_branch: 'main',
        },
      ],
    }
  })

  it('activates, syncs and retries the version the table emits', async () => {
    const wrapper = mountPanel()
    await openPanel(wrapper)

    await wrapper.get('[data-testid="activate"]').trigger('click')
    await flushPromises()
    expect(store.activateVersion).toHaveBeenCalledWith('yamlcraft:0.2.0')
    expect(store.venvFetchStatus).toHaveBeenCalledWith('yamlcraft')
    expect(store.fetchLlamaVersions).toHaveBeenCalled()

    await wrapper.get('[data-testid="sync"]').trigger('click')
    await flushPromises()
    expect(store.syncVersion).toHaveBeenCalledWith('yamlcraft:0.2.0')

    await wrapper.get('[data-testid="retry"]').trigger('click')
    await flushPromises()
    expect(store.retryVersion).toHaveBeenCalledWith('yamlcraft:0.2.0')
  })

  it('confirms delete and marks the row while the request is in flight', async () => {
    let finishDelete
    store.deleteVersion.mockImplementation(
      () =>
        new Promise((resolve) => {
          finishDelete = resolve
        }),
    )
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await wrapper.get('[data-testid="delete"]').trigger('click')

    expect(confirmRequire).toHaveBeenCalledTimes(1)
    const options = confirmRequire.mock.calls[0][0]
    expect(options.message).toContain('0.2.0')

    const pending = options.accept()
    await flushPromises()
    expect(wrapper.get('[data-testid="delete"]').attributes('data-loading')).toBe('yamlcraft:0.2.0')

    finishDelete({})
    await pending
    await flushPromises()
    expect(store.deleteVersion).toHaveBeenCalledWith('yamlcraft:0.2.0', undefined)
    expect(wrapper.get('[data-testid="delete"]').attributes('data-loading')).toBe('')
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'info', summary: 'Version deleted' }),
    )
  })

  it('retries a delete that is blocked by a retained launch reference', async () => {
    store.deleteVersion
      .mockRejectedValueOnce({
        response: {
          data: {
            detail: {
              code: 'RETAINED_LAUNCH_REFERENCE',
              message: 'This install is referenced by a launch generation',
            },
          },
        },
      })
      .mockResolvedValueOnce({})
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await wrapper.get('[data-testid="delete"]').trigger('click')
    await confirmRequire.mock.calls[0][0].accept()
    await flushPromises()

    expect(confirmRequire).toHaveBeenCalledTimes(2)
    const retry = confirmRequire.mock.calls[1][0]
    expect(retry.message).toMatch(/launch generation/)
    await retry.accept()
    await flushPromises()

    expect(store.deleteVersion).toHaveBeenLastCalledWith('yamlcraft:0.2.0', {
      retire_launch_references: true,
    })
  })

  it('refuses to delete the active version selected by models', async () => {
    store.serverVersions = {
      yamlcraft: [
        {
          id: 'yamlcraft:0.2.0',
          version: '0.2.0',
          build_status: 'ready',
          is_active: true,
          selected_models: ['model-a'],
        },
      ],
    }
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await wrapper.get('[data-testid="delete"]').trigger('click')

    expect(confirmRequire).not.toHaveBeenCalled()
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'warn', summary: 'Engine is in use' }),
    )
    expect(store.deleteVersion).not.toHaveBeenCalled()
  })
})

describe('GenericEnginePanel remove and cancel', () => {
  it('removes the engine behind confirmation', async () => {
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Remove engine').trigger('click')

    expect(confirmRequire).toHaveBeenCalledTimes(1)
    const options = confirmRequire.mock.calls[0][0]
    expect(options.message).toContain('ACTIVE installed version')
    await options.accept()
    await flushPromises()

    expect(store.venvRemove).toHaveBeenCalledWith('yamlcraft', {})
  })

  it('confirms retirement when a launch reference blocks removal', async () => {
    store.venvRemove.mockRejectedValueOnce({
      response: {
        data: {
          detail: {
            code: 'RETAINED_LAUNCH_REFERENCE',
            message: 'This install is referenced by a launch generation',
          },
        },
      },
    })
    const wrapper = mountPanel()
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Remove engine').trigger('click')
    await confirmRequire.mock.calls[0][0].accept()
    await flushPromises()

    expect(confirmRequire).toHaveBeenCalledTimes(2)
    const retry = confirmRequire.mock.calls[1][0]
    expect(retry.message).toMatch(/launch generation/)
    await retry.accept()
    expect(store.venvRemove).toHaveBeenLastCalledWith('yamlcraft', {
      retire_launch_references: true,
    })
  })

  it('exposes a running operation with cancel wired to the generic verb', async () => {
    store.serverStatuses = {
      yamlcraft: {
        installed: false,
        operation: 'install_release',
        progress_task_id: 'install_yamlcraft',
      },
    }
    const wrapper = mountPanel()
    await openPanel(wrapper)

    const row = wrapper.get('[data-testid="operation-row"]')
    expect(row.text()).toContain('install_release')
    await buttonByLabel(wrapper, 'Cancel').trigger('click')
    await flushPromises()

    expect(store.venvCancel).toHaveBeenCalledWith('yamlcraft', 'install_yamlcraft')
    expect(store.venvFetchStatus).toHaveBeenCalledWith('yamlcraft')
  })

  it('does not invent an operation from a nested object', async () => {
    store.serverStatuses = { yamlcraft: { installed: false, operation: { task_id: 't9' } } }
    const wrapper = mountPanel()

    expect(wrapper.find('[data-testid="operation-row"]').exists()).toBe(false)
    expect(hasButton(wrapper, 'Cancel')).toBe(false)
    expect(wrapper.get('[data-testid="card"]').attributes('data-cta')).toBe('Install')
  })

  it('hides every action the lifecycle does not advertise', async () => {
    const restricted = { ...CRAFTY_DESCRIPTOR, generic_verbs: ['status'] }
    const wrapper = mountPanel(restricted)
    await openPanel(wrapper)

    for (const label of [
      'Install release',
      'From source',
      'Settings',
      'Check for updates',
      'Save settings',
      'Remove engine',
      'Cancel',
    ]) {
      expect(hasButton(wrapper, label)).toBe(false)
    }
    expect(store.venvGetBuildSettings).not.toHaveBeenCalled()
    expect(wrapper.get('[data-testid="card"]').attributes('data-cta')).toBe('Install')
  })
})

describe('GenericEnginePanel native CMake engines', () => {
  beforeEach(() => {
    store.engineDescriptors = [CMAKE_DESCRIPTOR]
    store.serverVersions = {
      cmakecraft: [
        {
          id: 'cmakecraft:source-main',
          version: 'source-main',
          build_status: 'ready',
          install_type: 'source',
          source_branch: 'main',
        },
      ],
    }
    store.fetchBuildOptionsForEngine.mockResolvedValue({
      categories: [
        {
          id: 'backends',
          label: 'Backends',
          options: [
            {
              key: 'cuda',
              type: 'bool',
              label: 'CUDA',
              desc: 'CUDA backend',
              primary: true,
            },
          ],
        },
      ],
      defaults: { cuda: true, build_type: 'Release' },
      build_types: ['Release', 'Debug'],
    })
    store.fetchBuildSettings.mockResolvedValue({
      cuda: true,
      build_examples: false,
      tracking_ref: 'master',
      repository_url: 'https://example.test/cmakecraft.git',
    })
    store.venvInstall.mockResolvedValue({ message: 'Build queued' })
    store.venvInstallFromSource.mockResolvedValue({ message: 'Source build queued' })
  })

  it('labels the native actions and builds the latest upstream without a release dialog', async () => {
    const wrapper = mountPanel(CMAKE_DESCRIPTOR)
    await openPanel(wrapper)

    expect(hasButton(wrapper, 'Build latest')).toBe(true)
    expect(hasButton(wrapper, 'Build from source')).toBe(true)
    expect(hasButton(wrapper, 'Build options')).toBe(true)
    expect(hasButton(wrapper, 'Scan parameters')).toBe(true)
    expect(hasButton(wrapper, 'Install release')).toBe(false)
    expect(hasButton(wrapper, 'Settings')).toBe(false)
    expect(wrapper.get('[data-testid="install-panel"]').attributes('data-subtitle')).toContain(
      'Build the latest upstream source',
    )
    expect(wrapper.get('[data-testid="version-table"]').attributes('data-can-verify')).toBe('true')

    await buttonByLabel(wrapper, 'Build latest').trigger('click')
    await flushPromises()
    expect(store.venvInstall).toHaveBeenCalledWith('cmakecraft', {})
    expect(hasButton(wrapper, 'Install release')).toBe(false)
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', detail: 'Build queued' }),
    )
  })

  it('opens the shared build-options dialog for global settings and saves them', async () => {
    const wrapper = mountPanel(CMAKE_DESCRIPTOR)
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Build options').trigger('click')
    await flushPromises()

    const dialog = wrapper.get('[data-testid="build-options-dialog"]')
    expect(dialog.attributes('data-header')).toBe('Build settings — Cmakey')
    expect(dialog.attributes('data-frozen')).toBe('false')
    expect(store.fetchBuildOptionsForEngine).toHaveBeenCalledWith('cmakecraft')
    expect(store.fetchBuildSettings).toHaveBeenCalledWith('cmakecraft')
    // The CMake branch owns its build-options fields; no install-settings schema.
    expect(store.fetchEngineSettingsSchema).not.toHaveBeenCalled()

    await buttonByLabel(wrapper, 'Save build options').trigger('click')
    await flushPromises()
    expect(store.saveBuildSettings).toHaveBeenCalledWith(
      'cmakecraft',
      expect.objectContaining({ cuda: true, tracking_ref: 'master' }),
    )
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ detail: 'Options stored without building.' }),
    )
  })

  it('opens the frozen per-version config and saves only that version', async () => {
    const wrapper = mountPanel(CMAKE_DESCRIPTOR)
    await openPanel(wrapper)
    await wrapper.get('[data-testid="edit-config"]').trigger('click')
    await flushPromises()

    const dialog = wrapper.get('[data-testid="build-options-dialog"]')
    expect(dialog.attributes('data-header')).toBe('CMake settings — Cmakey · source-main')
    expect(dialog.attributes('data-frozen')).toBe('true')
    expect(dialog.attributes('data-version')).toBe('source-main')
    // Frozen versions hide the global ref/suffix fields.
    expect(wrapper.find('[data-testid="build-options-dialog"]').text()).not.toContain('Build Name')

    await buttonByLabel(wrapper, 'Save build options').trigger('click')
    await flushPromises()
    expect(store.saveVersionBuildConfig).toHaveBeenCalledWith(
      'cmakecraft:source-main',
      expect.objectContaining({ cuda: true }),
    )
    expect(store.saveBuildSettings).not.toHaveBeenCalled()
  })

  it('verifies a version through the native verify dialog', async () => {
    const wrapper = mountPanel(CMAKE_DESCRIPTOR)
    await openPanel(wrapper)
    await wrapper.get('[data-testid="verify"]').trigger('click')
    await flushPromises()

    expect(store.verifyLlamaVersion).toHaveBeenCalledWith('cmakecraft:source-main')
    expect(wrapper.text()).toContain('All required commands are present.')
    expect(wrapper.text()).toContain('/opt/engine-server')
  })

  it('builds from source with the native install-source payload', async () => {
    const wrapper = mountPanel(CMAKE_DESCRIPTOR)
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Build from source').trigger('click')
    await flushPromises()

    const sourceDialog = wrapper
      .findAll('[data-testid="dialog"]')
      .find((node) => node.attributes('data-header') === 'Build Cmakey from source')
    expect(sourceDialog).toBeTruthy()
    const submit = sourceDialog
      .findAll('button')
      .find((button) => button.attributes('data-label') === 'Build from source')
    expect(submit).toBeTruthy()
    await submit.trigger('click')
    await flushPromises()

    expect(store.venvInstallFromSource).toHaveBeenCalledWith('cmakecraft', {
      commit_sha: 'master',
      repository_source: 'Cmakey Runtime',
      repository_url: 'https://example.test/cmakecraft.git',
      build_config: expect.objectContaining({ cuda: true }),
      auto_activate: false,
    })
    expect(hasButton(wrapper, 'Install release')).toBe(false)
  })

  it('scans CLI parameters through the native verb', async () => {
    const wrapper = mountPanel(CMAKE_DESCRIPTOR)
    await openPanel(wrapper)
    await buttonByLabel(wrapper, 'Scan parameters').trigger('click')
    await flushPromises()

    expect(store.scanEngineParams).toHaveBeenCalledWith('cmakecraft')
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'CLI parameters scanned' }),
    )
  })

  it('offers Scan parameters for release-only engines as well', async () => {
    store.scanEngineParams.mockResolvedValue({ ok: true, param_count: 4 })
    const wrapper = mountPanel(RELEASE_ONLY_DESCRIPTOR)
    await openPanel(wrapper)

    expect(hasButton(wrapper, 'Scan parameters')).toBe(true)
    await buttonByLabel(wrapper, 'Scan parameters').trigger('click')
    await flushPromises()
    expect(store.scanEngineParams).toHaveBeenCalledWith('yamlrelease')
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'CLI parameters scanned' }),
    )
  })
})

describe('GenericEnginePanel audio.cpp generic lifecycle', () => {
  const AUDIO_VERSIONS = [
    {
      id: `${AUDIO_ENGINE_ID}:release-0.5.1-1700000000`,
      version: 'release-0.5.1-1700000000',
      build_status: 'ready',
      is_active: true,
      install_type: 'source',
      source_ref: 'release-0.5.1',
      source_ref_type: 'release',
      build_config: { backend: 'cuda' },
      server_binary_path: '/opt/audio/builds/release-0.5.1/bin/audiocpp_server',
    },
  ]

  beforeEach(() => {
    store.engineDescriptors = [AUDIO_DESCRIPTOR]
    store.serverVersions = { [AUDIO_ENGINE_ID]: AUDIO_VERSIONS }
    store.fetchBuildOptionsForEngine.mockResolvedValue({
      categories: [
        {
          id: 'backends',
          label: 'Backends',
          options: [{ key: 'cuda', type: 'bool', label: 'CUDA', primary: true }],
        },
      ],
      defaults: { cuda: true, backend: 'cuda', build_type: 'RelWithDebInfo' },
      build_types: ['Debug', 'Release', 'RelWithDebInfo', 'MinSizeRel'],
    })
    store.fetchBuildSettings.mockResolvedValue({ ...AUDIO_BUILD_SETTINGS })
    store.venvInstall.mockResolvedValue({ message: 'audio.cpp update started' })
    store.venvInstallFromSource.mockResolvedValue({ message: 'Build started' })
  })

  it('renders the native CMake surface with Binary/Backend rows and no Verify action', async () => {
    const wrapper = mountPanel(AUDIO_DESCRIPTOR)
    await openPanel(wrapper)

    // Presentation comes from the registry's audio descriptor (cmakeCapable),
    // so the cmake labels and build-options dialog apply — no engine-id check.
    expect(hasButton(wrapper, 'Build latest')).toBe(true)
    expect(hasButton(wrapper, 'Build from source')).toBe(true)
    expect(hasButton(wrapper, 'Build options')).toBe(true)
    expect(hasButton(wrapper, 'Scan parameters')).toBe(true)
    expect(hasButton(wrapper, 'Install release')).toBe(false)
    expect(hasButton(wrapper, 'Settings')).toBe(false)

    // `version_actions` without `verify` hides the llama-family binary probe.
    expect(wrapper.get('[data-testid="version-table"]').attributes('data-can-verify')).toBe('false')
    expect(wrapper.find('[data-testid="verify"]').exists()).toBe(false)

    // Generic status rows from the audio status/version payload shape.
    expect(wrapper.text()).toContain('Binary:')
    expect(wrapper.text()).toContain('/opt/audio/builds/release-0.5.1/bin/audiocpp_server')
    expect(wrapper.text()).toContain('Backend:')
    expect(wrapper.text()).toContain('CUDA')

    // The declared feature flag + maturity surfaces produce the card badge.
    expect(wrapper.get('[data-testid="card"]').attributes('data-badge')).toBe('Speech/ASR ready')
  })

  it('wires audio build options and the source install payload', async () => {
    const wrapper = mountPanel(AUDIO_DESCRIPTOR)
    await openPanel(wrapper)

    await buttonByLabel(wrapper, 'Build options').trigger('click')
    await flushPromises()

    expect(store.fetchBuildOptionsForEngine).toHaveBeenCalledWith(AUDIO_ENGINE_ID)
    expect(store.fetchBuildSettings).toHaveBeenCalledWith(AUDIO_ENGINE_ID)
    const dialog = wrapper.get('[data-testid="build-options-dialog"]')
    expect(dialog.attributes('data-header')).toBe('Build settings — audio.cpp')

    await buttonByLabel(wrapper, 'Save build options').trigger('click')
    await flushPromises()
    expect(store.saveBuildSettings).toHaveBeenCalledWith(
      AUDIO_ENGINE_ID,
      expect.objectContaining({
        cuda: true,
        backend: 'cuda',
        build_type: 'RelWithDebInfo',
        tracking_ref: 'release-0.5.1',
      }),
    )

    // Source build: saved repo URL + tracked release ref, audio source payload.
    await buttonByLabel(wrapper, 'Build from source').trigger('click')
    await flushPromises()

    const repo = wrapper
      .findAll('input')
      .find((input) => input.attributes('placeholder')?.includes('github.com/org/repo.git'))
    const ref = wrapper.findAll('input').find((input) => input.attributes('placeholder') === 'main')
    expect(repo.element.value).toBe('https://github.com/0xShug0/audio.cpp.git')
    expect(ref.element.value).toBe('release-0.5.1')

    const sourceDialog = wrapper
      .findAll('[data-testid="dialog"]')
      .find((node) => node.attributes('data-header') === 'Build audio.cpp from source')
    const submit = sourceDialog
      .findAll('button')
      .find((button) => button.attributes('data-label') === 'Build from source')
    await submit.trigger('click')
    await flushPromises()

    expect(store.venvInstallFromSource).toHaveBeenCalledWith(AUDIO_ENGINE_ID, {
      commit_sha: 'release-0.5.1',
      repository_source: 'audio.cpp',
      build_config: expect.objectContaining({ cuda: true, backend: 'cuda' }),
      auto_activate: false,
      repository_url: 'https://github.com/0xShug0/audio.cpp.git',
    })
  })

  it('asks Update for the published release when check-updates reports one', async () => {
    store.venvCheckUpdates.mockResolvedValue({
      current_version: 'abcdef1234567890abcdef1234567890abcdef12',
      latest_version: 'release-0.5.1',
      update_available: true,
      latest_commit: { sha: 'abcdef1234567890abcdef1234567890abcdef12' },
      latest_release: {
        tag_name: 'release-0.5.1',
        html_url: 'https://github.com/0xShug0/audio.cpp/releases/tag/release-0.5.1',
      },
      update_channel: 'release',
      tracking_ref: 'release-0.5.1',
      repository_url: 'https://github.com/0xShug0/audio.cpp.git',
    })
    const wrapper = mountPanel(AUDIO_DESCRIPTOR)
    await openPanel(wrapper)

    await buttonByLabel(wrapper, 'Check for updates').trigger('click')
    await flushPromises()

    expect(store.venvCheckUpdates).toHaveBeenCalledWith(AUDIO_ENGINE_ID)
    expect(wrapper.get('[data-testid="update-banner"]').attributes('data-available')).toBe('true')

    await buttonByLabel(wrapper, 'Update').trigger('click')
    await flushPromises()

    expect(store.venvInstall).toHaveBeenCalledWith(AUDIO_ENGINE_ID, { from_release: true })
    expect(store.venvFetchStatus).toHaveBeenCalledWith(AUDIO_ENGINE_ID)
    expect(store.fetchLlamaVersions).toHaveBeenCalled()
  })
})
