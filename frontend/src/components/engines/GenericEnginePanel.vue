<template>
  <section class="generic-engine-panel" :style="{ order: cardOrder }">
    <EngineCard :card="card" :cta="cta" :disabled="engineDisabled" @open="openDialog" />

    <Dialog
      v-model:visible="visible"
      modal
      class="dialog-width-lg generic-engine-dialog"
      @hide="restoreMainDialogFocus"
    >
      <template #header="{ headerId }">
        <EngineDialogHeader :title="displayLabel" :heading-id="headerId">
          <template #leading>
            <img
              v-if="headerLogo"
              :src="headerLogo"
              :class="['engine-dialog-logo', presentation.card?.mark?.className]"
              alt=""
              aria-hidden="true"
            />
            <i v-else :class="headerIconClass" aria-hidden="true" />
          </template>
          <template #tags>
            <span
              v-if="activeVersion"
              class="engine-dialog-tag-clip"
              :title="activeVersion.version"
            >
              <Tag :value="activeVersionLabel" severity="success" class="engine-version-tag" />
            </span>
            <Tag v-else :value="headerStatus.label" :severity="headerStatus.severity" />
          </template>
          <template #actions>
            <Button
              icon="pi pi-refresh"
              text
              severity="secondary"
              size="small"
              aria-label="Reload versions and status"
              v-tooltip.top="'Reload versions and status'"
              :loading="refreshing"
              @click="refreshFromHeader"
            />
          </template>
        </EngineDialogHeader>
      </template>

      <div class="dialog-stack generic-engine-body">
        <p v-if="presentation.card?.subtitle" class="generic-engine-subtitle">
          {{ presentation.card.subtitle }}
        </p>

        <div v-if="operation" class="generic-engine-operation" data-testid="operation-row">
          <span class="generic-engine-operation__label">Operation:</span>
          <code class="generic-engine-operation__name">{{ operation }}</code>
          <Button
            v-if="operationTaskId && serves('cancel')"
            label="Cancel"
            size="small"
            severity="secondary"
            outlined
            :loading="Boolean(cancelling)"
            @click="cancelOperation"
          />
        </div>

        <EngineActiveStatus :rows="statusRows" />

        <EngineBuildSettingsHint
          v-if="serves('build-settings')"
          :key="`${engineId}-${hintRevision}`"
          :engine-key="engineId"
          @open-settings="openBuildSettings"
        />

        <template v-if="serves('check-updates')">
          <EngineCheckUpdatesCta :loading="checking" :hint="checkHint" @check="checkUpdates" />
          <EngineUpdateBanner
            :available="Boolean(updateInfo?.update_available)"
            :checked="updateChecked"
            :latest-version="updateInfo?.latest_version || ''"
            :current-version="updateInfo?.current_version || ''"
            :link-url="updateInfo?.url || ''"
            :link-label="updateLinkLabel"
            :updating="updating"
            :update-tooltip="updateTooltip"
            @update="installUpdate"
          />
        </template>

        <EngineInstallPanel v-if="hasInstallActions" :subtitle="installSubtitle">
          <Button
            v-if="releaseInstallAvailable"
            :label="primaryInstallLabel"
            :icon="primaryInstallIcon"
            severity="success"
            outlined
            :loading="installingRelease"
            :disabled="busy || installingSource"
            @click="installPrimary"
          />
          <Button
            v-if="sourceInstallAvailable"
            :label="sourceInstallLabel"
            icon="pi pi-code"
            severity="info"
            outlined
            :loading="installingSource"
            :disabled="busy || installingRelease"
            @click="openSourceDialog"
          />
          <Button
            v-if="buildOptionsAvailable"
            label="Build options"
            icon="pi pi-cog"
            severity="secondary"
            outlined
            @click="openBuildSettings"
          />
          <Button
            v-else-if="serves('build-settings')"
            label="Settings"
            icon="pi pi-cog"
            severity="secondary"
            outlined
            @click="openSettings"
          />
          <Button
            v-if="serves('logs')"
            label="View install log"
            icon="pi pi-file"
            severity="secondary"
            outlined
            @click="openLogDialog"
          />
        </EngineInstallPanel>

        <EngineVersionsBlock>
          <div class="engine-scan-actions">
            <Button
              label="Scan parameters"
              icon="pi pi-book"
              severity="secondary"
              outlined
              size="small"
              @click="scanParameters"
            />
          </div>
          <VersionTable
            :versions="versions"
            :activating="activating"
            :syncing="syncing"
            :retrying="retrying"
            :deleting="deleting"
            :can-verify="versionActions.includes('verify')"
            :empty-message="versionsEmptyMessage"
            @activate="activateVersionRow"
            @sync="syncVersionRow"
            @retry="retryVersionRow"
            @edit-config="editVersionConfig"
            @verify="verifyVersion"
            @delete="confirmDeleteVersion"
          />
        </EngineVersionsBlock>
      </div>

      <template #footer>
        <div class="dialog-actions">
          <Button
            v-if="serves('remove')"
            label="Remove engine"
            severity="danger"
            text
            :disabled="busy || removing"
            @click="removeEngine"
          />
        </div>
      </template>
    </Dialog>

    <!-- Native CMake build options: global settings or one frozen version. -->
    <EngineBuildOptionsDialog
      v-model:visible="buildOptionsVisible"
      :header="buildOptionsDialogProps.header"
      :form="buildOptionsDialogProps.form"
      :config-key="buildOptionsDialogProps.configKey"
      :fields="buildOptionsDialogProps.fields"
      :categories="buildOptionsDialogProps.categories"
      :build-types="buildOptionsDialogProps.buildTypes"
      :build-type-placeholder="buildOptionsDialogProps.buildTypePlaceholder"
      :show-toolkit="buildOptionsDialogProps.showToolkit"
      :toolkit-options="buildOptionsDialogProps.toolkitOptions"
      :notes="buildOptionsDialogProps.notices"
      :notice="buildOptionsDialogProps.notice"
      :options-loading="buildOptionsDialogProps.optionsLoading"
      :frozen="buildOptionsDialogProps.frozen"
      :frozen-version="buildOptionsDialogProps.frozenVersion"
      :actions="buildOptionsDialogProps.actions"
      @field="setBuildOptionField"
      @option="setBuildOption"
      @retry="retryBuildOptions"
      @refresh="refreshBuildOptions"
      @save="saveBuildOptions"
      @rebuild="saveBuildOptionsAndRebuild"
      @build="buildFromOptions"
    />

    <Dialog
      v-model:visible="verifyDialogVisible"
      header="Verify engine binaries"
      modal
      class="dialog-width-sm"
    >
      <div class="dialog-stack">
        <LoadingState
          v-if="verifyDialogLoading"
          inline
          small
          message="Checking the required engine binaries…"
        />
        <StateBanner v-else-if="verifyDialogError" severity="error">{{
          verifyDialogError
        }}</StateBanner>
        <template v-else-if="verifyDialogResult">
          <p class="generic-engine-verify-summary">
            {{
              verifyDialogResult.all_available
                ? 'All required commands are present.'
                : 'Some required commands are missing.'
            }}
          </p>
          <ul class="generic-engine-verify-commands">
            <li v-for="(ok, name) in verifyDialogResult.verification || {}" :key="name">
              <span>{{ name }}: {{ ok ? 'present' : 'missing' }}</span>
              <code v-if="verifyDialogResult.commands?.[name]">{{
                verifyDialogResult.commands[name]
              }}</code>
            </li>
          </ul>
        </template>
      </div>
      <template #footer>
        <div class="dialog-actions">
          <Button
            label="Close"
            severity="secondary"
            outlined
            @click="verifyDialogVisible = false"
          />
        </div>
      </template>
    </Dialog>

    <Dialog
      v-model:visible="releaseVisible"
      :header="`Install ${displayLabel} release`"
      modal
      class="dialog-width-sm"
    >
      <div class="dialog-stack">
        <div class="page-form page-form--single">
          <div class="page-form__field">
            <label class="page-form__label" :for="releaseVersionId">Version</label>
            <InputText
              :id="releaseVersionId"
              v-model="releaseVersion"
              placeholder="Blank = latest"
              class="w-full"
            />
            <p class="page-form__hint">
              Installs the published release in a fresh Studio-managed environment.
            </p>
          </div>
        </div>
      </div>
      <template #footer>
        <div class="dialog-actions">
          <Button label="Cancel" severity="secondary" outlined @click="releaseVisible = false" />
          <Button
            label="Install"
            icon="pi pi-download"
            severity="success"
            :loading="installingRelease"
            :disabled="busy"
            @click="installRelease"
          />
        </div>
      </template>
    </Dialog>

    <Dialog
      v-model:visible="sourceVisible"
      :header="sourceDialogHeader"
      modal
      class="dialog-width-md"
    >
      <div class="dialog-stack">
        <div class="page-form page-form--single">
          <div class="page-form__field">
            <label class="page-form__label" :for="sourceRepoId">Repo URL</label>
            <InputText
              :id="sourceRepoId"
              v-model="sourceRepo"
              :placeholder="sourceRepoPlaceholder"
              class="w-full"
            />
            <p v-if="cmakeCapable" class="page-form__hint">
              Official repo or any fork with the same layout.
            </p>
          </div>
          <div class="page-form__field">
            <label class="page-form__label" :for="sourceBranchId">{{ sourceRefLabel }}</label>
            <InputText
              :id="sourceBranchId"
              v-model="sourceBranch"
              :placeholder="sourceRefPlaceholder"
              class="w-full"
            />
            <p v-if="sourceRefHint" class="page-form__hint">{{ sourceRefHint }}</p>
          </div>
        </div>
      </div>
      <template #footer>
        <div class="dialog-actions">
          <Button label="Cancel" severity="secondary" outlined @click="sourceVisible = false" />
          <Button
            :label="sourceSubmitLabel"
            icon="pi pi-code"
            severity="info"
            :loading="installingSource"
            :disabled="busy"
            @click="installSource()"
          />
        </div>
      </template>
    </Dialog>

    <Dialog
      v-model:visible="settingsVisible"
      :header="`Install settings — ${displayLabel}`"
      modal
      class="dialog-width-md"
    >
      <div class="dialog-stack">
        <PersistenceAlert :notice="saveNotice" @retry="saveSettings" @refresh="refreshSettings" />
        <div v-if="settingsGroups.length" class="page-form page-form--single">
          <fieldset
            v-for="group in settingsGroups"
            :key="group.name"
            class="generic-engine-settings-group"
          >
            <legend class="page-form__label">{{ group.name }}</legend>
            <div v-for="field in group.fields" :key="field.key" class="page-form__field">
              <div v-if="field.type === 'boolean'" class="generic-engine-checkbox-row">
                <Checkbox
                  :input-id="field.id"
                  v-model="settingsForm[field.key]"
                  binary
                  :aria-label="field.label"
                />
                <label class="page-form__label" :for="field.id">{{ field.label }}</label>
              </div>
              <template v-else>
                <label class="page-form__label" :for="field.id">{{ field.label }}</label>
                <InputText
                  :id="field.id"
                  v-model="settingsForm[field.key]"
                  :type="field.type === 'number' ? 'number' : 'text'"
                  :step="field.type === 'number' ? 'any' : undefined"
                  :placeholder="field.placeholder"
                  class="w-full"
                />
              </template>
              <p v-if="field.hint" class="page-form__hint">{{ field.hint }}</p>
            </div>
          </fieldset>
        </div>
        <p v-else class="page-form__hint">This engine does not expose install settings.</p>
      </div>
      <template #footer>
        <div class="dialog-actions">
          <Button label="Cancel" severity="secondary" outlined @click="settingsVisible = false" />
          <Button
            label="Save settings"
            icon="pi pi-save"
            :loading="saving"
            :disabled="saveHeld"
            @click="saveSettings"
          />
        </div>
      </template>
    </Dialog>

    <!-- Installer log: read on open (never eagerly), refetched on demand. -->
    <Dialog
      v-model:visible="logVisible"
      :header="logDialogHeader"
      modal
      class="dialog-width-lg generic-engine-log-dialog"
    >
      <div class="dialog-stack">
        <LoadingState v-if="logLoading" inline small message="Loading the install log…" />
        <StateBanner v-else-if="logError" severity="error">
          {{ logError }}
          <template #actions>
            <Button
              label="Retry"
              icon="pi pi-refresh"
              size="small"
              severity="secondary"
              outlined
              @click="loadLog"
            />
          </template>
        </StateBanner>
        <pre
          v-else-if="logText"
          class="generic-engine-log-text"
          tabindex="0"
          aria-label="Install log text"
          >{{ logText }}</pre>
        <p v-else class="page-form__hint">The log is empty or has not been written yet.</p>
      </div>
      <template #footer>
        <div class="dialog-actions">
          <Button
            label="Refresh"
            icon="pi pi-refresh"
            severity="secondary"
            outlined
            :loading="logLoading"
            @click="loadLog"
          />
          <Button label="Close" severity="secondary" outlined @click="logVisible = false" />
        </div>
      </template>
    </Dialog>
  </section>
</template>

<script setup>
/**
 * First-class management panel for any engine the server describes.
 *
 * The card, dialog copy, verbs and presentation family all come from
 * GET /api/engines (`descriptor`) plus the optional presentation overlay
 * (`presentationForEngine`). Nothing here branches on an engine id or name:
 * an engine that declares a generic lifecycle gets the same install, update,
 * settings, status and version journey as every other server-described engine.
 * Every verb is guarded by the descriptor's `generic_verbs`, so a release-only
 * engine (check-updates/install/cancel) never probes status or build settings.
 *
 * CMake-build engines are the one declared divergence: the presentation
 * overlay's `cmakeCapable` bit selects the native build surface (Build options,
 * frozen per-version config, verify, "Build latest"/"Build from source" copy)
 * from `composables/nativeBuildOptions.js`. That is capability data, not an
 * engine-id check.
 */
import { computed, onBeforeUnmount, onMounted, ref, useId, watch } from 'vue'
import { useConfirm } from 'primevue/useconfirm'
import { useToast } from 'primevue/usetoast'
import Button from 'primevue/button'
import Checkbox from 'primevue/checkbox'
import Dialog from 'primevue/dialog'
import InputText from 'primevue/inputtext'
import Tag from 'primevue/tag'
import LoadingState from '@/components/common/LoadingState.vue'
import PersistenceAlert from '@/components/common/PersistenceAlert.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import EngineCard from '@/components/engines/EngineCard.vue'
import EngineActiveStatus from '@/components/system/EngineActiveStatus.vue'
import EngineBuildOptionsDialog from '@/components/system/EngineBuildOptionsDialog.vue'
import EngineBuildSettingsHint from '@/components/system/EngineBuildSettingsHint.vue'
import EngineCheckUpdatesCta from '@/components/system/EngineCheckUpdatesCta.vue'
import EngineDialogHeader from '@/components/system/EngineDialogHeader.vue'
import EngineInstallPanel from '@/components/system/EngineInstallPanel.vue'
import EngineUpdateBanner from '@/components/system/EngineUpdateBanner.vue'
import EngineVersionsBlock from '@/components/system/EngineVersionsBlock.vue'
import VersionTable from '@/components/system/VersionTable.vue'
import { presentationForEngine } from '@/engines/registry'
import { settingsFieldForKey } from '@/engines/settingsFields'
import { useEnginesStore } from '@/stores/engines'
import { activeVersionDeletePlan } from '@/composables/engineVersionDelete'
import {
  withheldConfirmation,
  versionDeleteErrorText,
  versionDeleteRetry,
} from '@/composables/actionConfirmation'
import { useNativeBuildOptions } from '@/composables/nativeBuildOptions'
import {
  classifyPersistenceError,
  noteDocumentSaveFailure,
  saveHeldForRefresh,
} from '@/composables/persistenceOutcome'
import { requireSingleConfirmation } from '@/composables/singleConfirm'
import { useFocusReturn, watchDialogFocus } from '@/composables/useFocusReturn'

const props = defineProps({
  descriptor: { type: Object, required: true },
})

const store = useEnginesStore()
const toast = useToast()
const confirm = useConfirm()
const fieldIdSuffix = useId()

const engineId = computed(() => String(props.descriptor.id || ''))
const verbs = computed(() =>
  Array.isArray(props.descriptor.generic_verbs) ? props.descriptor.generic_verbs : [],
)
const serves = (verb) => verbs.value.includes(verb)
const presentation = computed(() => presentationForEngine(engineId.value, store.engineDescriptors))
const displayLabel = computed(
  () =>
    String(
      props.descriptor.label || presentation.value.label || engineId.value || 'Engine',
    ).trim() || engineId.value,
)
const headerIconClass = computed(() => {
  const icon = String(presentation.value.icon || 'pi-server').trim()
  return icon.startsWith('pi ') ? icon : `pi ${icon}`
})
const headerLogo = computed(() => presentation.value.card?.mark?.image || '')

// CMake-build engines (declared by the presentation overlay, never by id)
// share one native build surface: build options, frozen per-version config,
// verify, and "Build latest"/"Build from source" copy.
const cmakeCapable = computed(() => presentation.value.cmakeCapable === true)
const versionActions = computed(() =>
  Array.isArray(props.descriptor.version_actions) ? props.descriptor.version_actions : [],
)
const buildOptionsAvailable = computed(() => cmakeCapable.value && serves('build-settings'))
const nativeBuildOptions = useNativeBuildOptions(engineId)
const {
  visible: buildOptionsVisible,
  dialogProps: buildOptionsDialogProps,
  verifyVisible: verifyDialogVisible,
  verifyLoading: verifyDialogLoading,
  verifyError: verifyDialogError,
  verifyResult: verifyDialogResult,
} = nativeBuildOptions
// Every dialog in this panel returns focus to the control that opened it;
// nesting (engine → settings/build options/log) restores one level at a time.
watchDialogFocus(buildOptionsVisible)
watchDialogFocus(verifyDialogVisible)

const status = computed(() => store.serverStatuses?.[engineId.value] || {})
const versions = computed(() => {
  const rows = store.serverVersions?.[engineId.value]
  return Array.isArray(rows) ? rows : []
})

/** Short label for cards/headers — the full version stays in the title. */
function displayVersion(version) {
  const text = String(version ?? '').trim()
  if (!text) return ''
  const iso = text.match(/^([\w.+~-]+)-(\d{4}-\d{2}-\d{2})T/)
  if (iso) return `${iso[1]} · ${iso[2]}`
  return text.length > 22 ? `${text.slice(0, 21)}…` : text
}

const activeVersion = computed(() => {
  const listed = versions.value.find((row) => row?.is_active === true)
  if (listed) return listed
  const declared = String(props.descriptor.active_version || '').trim()
  if (!declared) return null
  return { id: `${engineId.value}:${declared}`, version: declared, is_active: true }
})
const activeVersionLabel = computed(() => displayVersion(activeVersion.value?.version))
const headerStatus = computed(() => {
  if (versions.value.some((row) => row?.is_active)) {
    return { label: 'Active', severity: 'success' }
  }
  if (
    versions.value.some((row) =>
      ['failed', 'error'].includes(String(row?.status || row?.build_status || '').toLowerCase()),
    )
  ) {
    return { label: 'Failed', severity: 'danger' }
  }
  if (versions.value.length) return { label: 'Installed, inactive', severity: 'warn' }
  return { label: 'Not installed', severity: 'secondary' }
})
const installed = computed(
  () =>
    Boolean(activeVersion.value) ||
    versions.value.length > 0 ||
    Number(props.descriptor.installed_versions || 0) > 0 ||
    status.value.installed === true,
)
const runnable = computed(() => Boolean(activeVersion.value) || props.descriptor.runnable === true)
const cardOrder = computed(() => {
  if (runnable.value) return 0
  if (versions.value.length > 0 || Number(props.descriptor.installed_versions || 0) > 0) return 1
  return 2
})
const cta = computed(() => {
  if (activeVersion.value) return 'Manage'
  if (installed.value) return 'Activate'
  return 'Install'
})

const operation = computed(() => {
  const value = status.value.operation
  return typeof value === 'string' && value.trim() ? value : null
})
const operationTaskId = computed(() => {
  const value = status.value.progress_task_id
  if (typeof value === 'string' && value) return value
  if (typeof value === 'number') return String(value)
  return null
})
const busy = computed(() => Boolean(operation.value))
// A server-declared feature gate (`enabled: false`) disables the card; the
// disabled copy comes from the presentation's declared feature-badge data.
const engineDisabled = computed(() => props.descriptor.enabled === false)

/**
 * Card badge from DECLARED data only: a running operation, the presentation's
 * literal badge, a feature-gated engine's disabled label, a maturity tag for
 * an engine whose presentation declares a `featureFlag` (only when the server
 * descriptor reports maturity surfaces), or the descriptor's own `experimental`
 * flag. No engine id is consulted.
 */
const cardBadge = computed(() => {
  if (busy.value) return { value: 'Working', severity: 'warn' }
  if (engineDisabled.value) {
    return {
      value: presentation.value.featureBadge?.disabledLabel || 'Disabled',
      severity: 'secondary',
    }
  }
  const declared = presentation.value.card?.badge
  if (declared?.value) return declared
  const featureBadge = presentation.value.featureBadge
  const surfaces = props.descriptor.maturity_surfaces
  if (
    presentation.value.card?.featureFlag &&
    featureBadge &&
    surfaces &&
    typeof surfaces === 'object'
  ) {
    const rule = (featureBadge.tagRules || []).find(
      (candidate) => surfaces[candidate.surface] === candidate.equals,
    )
    const value = rule?.label || featureBadge.fallbackLabel
    if (value) return { value, severity: rule ? 'success' : 'secondary' }
  }
  if (props.descriptor.experimental === true) {
    return { value: 'Experimental', severity: 'warning' }
  }
  return null
})

const checking = ref(false)
const updating = ref(false)
const updateInfo = ref(null)
const updateChecked = ref(false)
const updateLinkLabel = computed(() =>
  updateInfo.value?.kind === 'commit' ? 'View commit' : 'View release',
)
const updateTooltip = 'Install the latest version in a new environment'

const card = computed(() => ({
  id: engineId.value,
  title: displayLabel.value,
  count: versions.value.length,
  versions: versions.value,
  active: activeVersion.value,
  activeVersionLabel: activeVersionLabel.value,
  mark: presentation.value.card?.mark || {},
  badge: cardBadge.value,
  subtitle: presentation.value.card?.subtitle || '',
  update: updateInfo.value?.update_available ? updateInfo.value : null,
  updateText: updateInfo.value?.latest_version || '',
}))

function detailText(error) {
  const detail = error?.response?.data?.detail
  if (detail && typeof detail === 'object' && !Array.isArray(detail)) {
    return detail.message || detail.code || 'Request failed'
  }
  return detail || error?.message || String(error)
}

function notified(message) {
  toast.add({
    severity: 'success',
    summary: displayLabel.value,
    detail: message,
    life: 4000,
  })
}

function failed(error) {
  toast.add({
    severity: 'error',
    summary: displayLabel.value,
    detail: detailText(error),
    life: 6000,
  })
}

async function refreshAll() {
  // Not every generic lifecycle serves `status` (release-only native engines
  // ride the shared version list), so only ask for a status the engine has.
  const statusRefresh = serves('status') ? store.venvFetchStatus(engineId.value) : Promise.resolve()
  return Promise.allSettled([statusRefresh, store.fetchLlamaVersions()])
}

const refreshing = ref(false)

async function refreshFromHeader() {
  if (refreshing.value) return
  refreshing.value = true
  try {
    const results = await refreshAll()
    if (results.some((result) => result.status === 'rejected')) {
      toast.add({
        severity: 'error',
        summary: 'Some engine information could not be refreshed',
        detail: 'Showing the last available status and versions. Try again.',
        life: 5000,
      })
    }
  } finally {
    refreshing.value = false
  }
}

// ── Updates ────────────────────────────────────────────────────────────────
/**
 * Normalize every check-updates payload the generic lifecycle can serve:
 * PyPI (`latest_version/current_version/update_available/url`), the GitHub
 * commit variant (`latest_commit` carries the SHA while `latest_version` is a
 * short prefix) and the GitHub releases variant (no `update_available` and no
 * `current_version`). `release_version` is empty for a commit update because a
 * commit SHA is not a release version.
 */
function normalizeUpdatePayload(raw, currentFallback = '') {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const latestRelease = raw.latest_release
  const latestCommit = raw.latest_commit
  const releaseTag =
    typeof latestRelease === 'string' ? latestRelease : latestRelease?.tag_name || ''
  const commitSha = typeof latestCommit === 'string' ? latestCommit : latestCommit?.sha || ''
  const latest = String(
    raw.latest_version ||
      raw.latest ||
      releaseTag ||
      (commitSha ? commitSha.slice(0, 12) : '') ||
      '',
  ).trim()
  const current = String(raw.current_version || raw.current || currentFallback || '').trim()
  const releaseKind = Boolean(releaseTag) || latestCommit == null
  const comparable = (value) =>
    String(value || '')
      .trim()
      .replace(/^v/i, '')
  let available
  if (typeof raw.update_available === 'boolean') available = raw.update_available
  else if (!latest) available = false
  else if (!comparable(current)) available = true
  else available = comparable(latest) !== comparable(current)
  const url = String(
    raw.url ||
      raw.release_url ||
      raw.html_url ||
      (latestRelease && typeof latestRelease === 'object' ? latestRelease.html_url : '') ||
      '',
  ).trim()
  return {
    update_available: available,
    latest_version: latest,
    current_version: current,
    release_version: releaseKind ? latest : '',
    // Drift-aware check-updates payloads (audio.cpp) carry the published
    // release the Update action must build; other lifecycles do not.
    latest_release: latestRelease || null,
    url,
    kind: releaseKind ? 'release' : 'commit',
  }
}

function currentVersionForUpdate() {
  return (
    activeVersion.value?.package_version ||
    activeVersion.value?.version ||
    status.value.version ||
    ''
  )
}

async function checkUpdates() {
  checking.value = true
  try {
    updateInfo.value = normalizeUpdatePayload(
      await store.venvCheckUpdates(engineId.value),
      currentVersionForUpdate(),
    )
    updateChecked.value = true
  } catch (error) {
    toast.add({
      severity: 'warn',
      summary: 'Could not check updates',
      detail: detailText(error),
      life: 4000,
    })
  } finally {
    checking.value = false
  }
}

async function installUpdate() {
  if (updating.value) return
  updating.value = true
  try {
    // A drift-aware check-updates payload names the published release Update
    // must build (audio.cpp resolves the tag itself server-side), so the verb
    // is asked for the release channel instead of a version. Native install
    // verbs ignore payload keys they do not read.
    const releaseVersion = String(updateInfo.value?.release_version || '').trim()
    const payload = updateInfo.value?.latest_release
      ? { from_release: true }
      : releaseVersion
        ? { version: releaseVersion }
        : {}
    const response = await store.venvInstall(engineId.value, payload)
    notified(response?.message || 'Update started')
    await refreshAll()
    startPolling()
  } catch (error) {
    failed(error)
  } finally {
    updating.value = false
  }
}

// ── Install ────────────────────────────────────────────────────────────────
const prefersSourceInstall = computed(() => props.descriptor.prefer_source_install === true)
const releaseInstallAvailable = computed(() => serves('install') && !prefersSourceInstall.value)
const sourceInstallAvailable = computed(() => serves('install-source'))
const primaryInstallLabel = computed(() =>
  cmakeCapable.value ? 'Build latest' : 'Install release',
)
const primaryInstallIcon = computed(() => (cmakeCapable.value ? 'pi pi-bolt' : 'pi pi-download'))
const sourceInstallLabel = computed(() =>
  cmakeCapable.value ? 'Build from source' : 'From source',
)
const sourceSubmitLabel = computed(() =>
  cmakeCapable.value ? 'Build from source' : 'Install from source',
)
const installSubtitle = computed(() => {
  if (prefersSourceInstall.value) {
    return 'Build a versioned environment from a git checkout.'
  }
  if (!sourceInstallAvailable.value) {
    // Release-only lifecycle: no `install-source` verb to offer.
    return 'Add a versioned install from a published release only. This engine has no source build.'
  }
  if (cmakeCapable.value) {
    return (
      presentation.value.buildUi?.installSubtitle ||
      'Build the latest upstream source, or any git ref. Each build is a version you can activate.'
    )
  }
  return 'Add a versioned install from a published release or a git checkout.'
})
const hasInstallActions = computed(
  () =>
    releaseInstallAvailable.value ||
    sourceInstallAvailable.value ||
    serves('build-settings') ||
    serves('logs'),
)
const versionsEmptyMessage = computed(() =>
  cmakeCapable.value
    ? 'No versions yet. Build the latest upstream source or any git ref to create one.'
    : 'No versions yet. Install a release or a source build to create one.',
)

const releaseVisible = ref(false)
watchDialogFocus(releaseVisible)
const releaseVersion = ref('')
const releaseVersionId = `generic-engine-release-version-${fieldIdSuffix}`
const installingRelease = ref(false)

function openReleaseDialog() {
  releaseVersion.value = ''
  releaseVisible.value = true
}

/** Primary install action: cmake engines build upstream, others pick a release. */
function installPrimary() {
  if (cmakeCapable.value) return installLatestBuild()
  return openReleaseDialog()
}

async function installLatestBuild() {
  installingRelease.value = true
  try {
    const response = await store.venvInstall(engineId.value, {})
    notified(response?.message || 'Build started')
    await refreshAll()
    startPolling()
  } catch (error) {
    failed(error)
  } finally {
    installingRelease.value = false
  }
}

async function installRelease() {
  installingRelease.value = true
  try {
    const version = releaseVersion.value.trim()
    const response = await store.venvInstall(engineId.value, version ? { version } : {})
    notified(response?.message || 'Installation started')
    releaseVisible.value = false
    await refreshAll()
    startPolling()
  } catch (error) {
    failed(error)
  } finally {
    installingRelease.value = false
  }
}

const sourceVisible = ref(false)
watchDialogFocus(sourceVisible)
const sourceRepo = ref('')
const sourceBranch = ref('main')
const sourceRepoId = `generic-engine-source-repo-${fieldIdSuffix}`
const sourceBranchId = `generic-engine-source-branch-${fieldIdSuffix}`
const installingSource = ref(false)
const sourceDialogHeader = computed(
  () => `${cmakeCapable.value ? 'Build' : 'Install'} ${displayLabel.value} from source`,
)
const sourceRepoPlaceholder = computed(
  () => presentation.value.buildUi?.sourceRepoPlaceholder || 'https://github.com/org/repo.git',
)
const sourceRefLabel = computed(() => {
  if (!cmakeCapable.value) return 'Branch'
  return presentation.value.buildUi?.sourceRefLabel || 'Tag / branch / commit'
})
const sourceRefPlaceholder = computed(() => {
  if (!cmakeCapable.value) return 'main'
  return (
    presentation.value.buildUi?.sourceRefPlaceholder ||
    presentation.value.buildUi?.refPlaceholder ||
    'main'
  )
})
const sourceRefHint = computed(() => {
  if (!cmakeCapable.value) return ''
  return presentation.value.buildUi?.sourceRefHint || presentation.value.buildUi?.refHint || ''
})

async function openSourceDialog() {
  if (cmakeCapable.value) {
    const defaults = await nativeBuildOptions.sourceDefaults()
    sourceRepo.value = defaults.repoUrl
    sourceBranch.value = defaults.ref
  } else {
    if (!(await loadSettings())) {
      toast.add({
        severity: 'error',
        summary: 'Could not load install settings',
        detail: 'No settings were changed. Retry when the Studio API is reachable.',
        life: 5000,
      })
      return
    }
    if (settingsForm.value.source_repo) sourceRepo.value = String(settingsForm.value.source_repo)
    if (settingsForm.value.source_branch) {
      sourceBranch.value = String(settingsForm.value.source_branch)
    }
  }
  sourceVisible.value = true
}

async function installSource(confirmation = null) {
  installingSource.value = true
  try {
    const retryConfirmation = confirmation
      ? {
          confirm_operation_id: confirmation.confirm_operation_id,
          confirm_state: confirmation.confirm_state,
        }
      : {}
    if (cmakeCapable.value) {
      const ref = String(sourceBranch.value || '').trim()
      if (!ref) {
        toast.add({
          severity: 'warn',
          summary: 'Ref required',
          detail: 'Enter the tag, branch, or commit to build.',
          life: 3000,
        })
        return
      }
      const repoUrl = String(sourceRepo.value || '').trim()
      await store.venvInstallFromSource(engineId.value, {
        commit_sha: ref,
        repository_source: String(
          props.descriptor.repository_source || presentation.value.repoSource || '',
        ),
        build_config: await nativeBuildOptions.configForBuild(),
        auto_activate: false,
        ...(repoUrl ? { repository_url: repoUrl } : {}),
        ...retryConfirmation,
      })
    } else {
      await store.venvInstallFromSource(engineId.value, {
        repo_url: sourceRepo.value,
        branch: sourceBranch.value,
        ...retryConfirmation,
      })
    }
    notified(cmakeCapable.value ? 'Build started' : 'Source installation started')
    sourceVisible.value = false
    await refreshAll()
    startPolling()
  } catch (error) {
    const withheld = withheldConfirmation(error)
    if (withheld) {
      // The previous process may have started the build before it stopped.
      // Refresh the visible state before the user decides whether to retry it.
      if (serves('status')) await store.venvFetchStatus(engineId.value).catch(() => {})
      requireSingleConfirmation(confirm, {
        header: 'Confirm source install',
        message: `${withheld.message} Start a new install?`,
        icon: 'pi pi-exclamation-triangle',
        accept: () => installSource(withheld),
      })
      return
    }
    failed(error)
  } finally {
    installingSource.value = false
  }
}

// ── Settings ───────────────────────────────────────────────────────────────
const settingsVisible = ref(false)
watchDialogFocus(settingsVisible)
const settingsForm = ref({})
const saving = ref(false)
const saveNotice = ref(null)
const saveHeld = computed(() => saveHeldForRefresh(saveNotice.value))
const hintRevision = ref(0)
/** Last successfully loaded install-settings schema (null until one arrives). */
const settingsSchema = ref(null)

function applySettings(settings) {
  const next = settings && typeof settings === 'object' && !Array.isArray(settings) ? settings : {}
  settingsForm.value = { ...next }
}

/**
 * Fetch the server-declared field schema alongside the settings document.
 * A failure keeps the last successful schema (or none) and is deliberately
 * silent: `settingsFieldForKey` still renders every key the document carries.
 * CMake engines render build options instead, so they never ask for it.
 */
async function loadSettingsSchema() {
  if (!serves('build-settings') || buildOptionsAvailable.value) return
  try {
    const schema = await store.fetchEngineSettingsSchema(engineId.value)
    settingsSchema.value =
      schema && typeof schema === 'object' && !Array.isArray(schema) ? schema : null
  } catch {
    // Local field metadata is the fallback; keep whatever schema we had.
  }
}

async function loadSettings() {
  if (!serves('build-settings')) return true
  const schemaLoad = loadSettingsSchema()
  try {
    const loaded = await store.venvGetBuildSettings(engineId.value)
    if (!loaded || typeof loaded !== 'object' || Array.isArray(loaded)) {
      throw new Error('Install settings response was not an object')
    }
    applySettings(loaded)
    return true
  } catch {
    return false
  } finally {
    await schemaLoad
  }
}

async function openSettings() {
  if (!(await loadSettings())) {
    toast.add({
      severity: 'error',
      summary: 'Could not load install settings',
      detail: 'No settings were changed. Retry when the Studio API is reachable.',
      life: 5000,
    })
    return
  }
  settingsVisible.value = true
}

/** The header/hint/install "settings" action: native engines get build options. */
function openBuildSettings() {
  if (buildOptionsAvailable.value) return nativeBuildOptions.openGlobal()
  return openSettings()
}

// ── Native CMake build options ─────────────────────────────────────────────
function setBuildOptionField(key, value) {
  nativeBuildOptions.form.value[key] = value
}

function setBuildOption(key, value) {
  nativeBuildOptions.form.value.buildConfig[key] = value
}

function saveBuildOptions() {
  return nativeBuildOptions.save()
}

function saveBuildOptionsAndRebuild() {
  return nativeBuildOptions.saveAndRebuild()
}

function buildFromOptions() {
  return nativeBuildOptions.buildNow()
}

function retryBuildOptions() {
  return nativeBuildOptions.retry()
}

function refreshBuildOptions() {
  return nativeBuildOptions.refresh()
}

function scanParameters() {
  return nativeBuildOptions.scanParams()
}

function editVersionConfig(versionOrId) {
  const version = listedVersion(versionOrId)
  if (!version) {
    toast.add({
      severity: 'warn',
      summary: 'Version not found',
      detail: 'Refresh engines and try again.',
      life: 3000,
    })
    return
  }
  return nativeBuildOptions.openVersion(version)
}

function verifyVersion(versionOrId) {
  return nativeBuildOptions.verify(versionIdOf(versionOrId))
}

async function refreshSettings() {
  const draft = { ...settingsForm.value }
  try {
    applySettings(await store.venvGetBuildSettings(engineId.value))
    saveNotice.value = null
    return true
  } catch {
    settingsForm.value = draft
    saveNotice.value = classifyPersistenceError(new Error('reload failed'))
    return false
  }
}

/** The schema only describes installer settings; any other kind is ignored. */
const settingsSchemaFields = computed(() => {
  const schema = settingsSchema.value
  if (!schema || schema.kind !== 'install_settings' || !Array.isArray(schema.fields)) return null
  return schema.fields
})

/** Server schema type -> control type. Unlisted types fall back to the value. */
const SETTINGS_SCHEMA_CONTROL = Object.freeze({
  boolean: 'boolean',
  number: 'number',
  string: 'text',
})

const settingsFields = computed(() => {
  const schemaFields = settingsSchemaFields.value
  const schemaByKey = new Map()
  for (const [index, field] of (schemaFields || []).entries()) {
    if (field && typeof field.key === 'string' && !schemaByKey.has(field.key)) {
      schemaByKey.set(field.key, { field, index })
    }
  }
  return Object.entries(settingsForm.value || {})
    .map(([key, value]) => {
      const meta = settingsFieldForKey(key)
      const declared = schemaByKey.get(key)
      const declaredType = SETTINGS_SCHEMA_CONTROL[declared?.field?.type] || ''
      return {
        key,
        value,
        label: meta.label,
        hint: meta.hint,
        placeholder: meta.placeholder,
        // Schema fields keep the server's declared order; keys the schema does
        // not know keep the local ordering and sort after every schema field.
        order: declared ? declared.index : schemaByKey.size + (Number(meta.order) || 0),
        group: declared?.field?.group || meta.group || 'Other',
        type: declaredType || (typeof value === 'boolean' ? 'boolean' : 'text'),
        id: `generic-engine-setting-${fieldIdSuffix}-${key}`,
      }
    })
    .sort((left, right) => left.order - right.order || left.label.localeCompare(right.label))
})
const settingsGroups = computed(() => {
  const groups = []
  const byName = new Map()
  for (const field of settingsFields.value) {
    if (!byName.has(field.group)) {
      const group = { name: field.group, fields: [] }
      byName.set(field.group, group)
      groups.push(group)
    }
    byName.get(field.group).fields.push(field)
  }
  return groups
})

async function saveSettings() {
  if (!serves('build-settings')) return
  saving.value = true
  const draft = { ...settingsForm.value }
  try {
    const saved = await store.venvSaveBuildSettings(engineId.value, {
      ...settingsForm.value,
    })
    if (saved && typeof saved === 'object') applySettings(saved)
    settingsVisible.value = false
    saveNotice.value = null
    notified('Settings saved')
  } catch (error) {
    settingsForm.value = draft
    const outcome = noteDocumentSaveFailure(toast, error)
    if (outcome) {
      saveNotice.value = outcome
      if (outcome.committed === true) {
        const reloaded = await refreshSettings()
        saveNotice.value = reloaded
          ? { ...outcome, refresh: false, retry: false }
          : {
              ...outcome,
              detail:
                'The document was replaced, but it could not be reloaded. Your edits are still here. Refresh before trying again.',
              refresh: true,
              retry: false,
            }
      }
    } else {
      toast.add({
        severity: 'error',
        summary: 'Save failed',
        detail: detailText(error),
        life: 5000,
      })
    }
  } finally {
    saving.value = false
  }
}

// ── Installer log ──────────────────────────────────────────────────────────
// The log is only read when the dialog opens (installer-backed engines only);
// Refresh re-reads the tail, and a failure keeps the dialog open with retry.
const logVisible = ref(false)
const logLoading = ref(false)
const logError = ref('')
const logText = ref('')
const logDialogHeader = computed(() => `Install log — ${displayLabel.value}`)

async function loadLog() {
  if (!serves('logs')) return
  logLoading.value = true
  logError.value = ''
  try {
    const payload = await store.fetchEngineLog(engineId.value)
    logText.value = typeof payload?.text === 'string' ? payload.text : ''
  } catch (error) {
    logText.value = ''
    logError.value = detailText(error)
  } finally {
    logLoading.value = false
  }
}

function openLogDialog() {
  if (!serves('logs')) return
  logText.value = ''
  logError.value = ''
  logVisible.value = true
  loadLog()
}

watchDialogFocus(logVisible)

// ── Active status ──────────────────────────────────────────────────────────
const statusRows = computed(() => {
  const info = status.value
  const active = activeVersion.value || {}
  const rows = [
    {
      label: 'Status:',
      tag: headerStatus.value.label,
      tagSeverity: headerStatus.value.severity,
    },
  ]
  const installType = info.install_type || active.install_type || active.type
  if (installType) {
    const kind = String(installType)
    rows.push({
      label: 'Install type:',
      tag: kind,
      tagSeverity: kind === 'source' || kind === 'fork' ? 'warning' : 'info',
    })
  }
  const venvPath = info.venv_path || active.venv_path
  if (venvPath) rows.push({ label: 'Venv:', code: String(venvPath) })
  const pythonVersion = info.python_version || active.python_version
  if (pythonVersion) rows.push({ label: 'Python:', code: String(pythonVersion) })
  const cudaVersion = info.cuda_version || active.cuda_version
  const cudaPath = info.cuda_path || active.cuda_path
  if (cudaVersion || cudaPath) {
    rows.push({
      label: 'CUDA:',
      code: [cudaVersion, cudaPath].filter(Boolean).join(' · '),
    })
  }
  // Native installs report the executable at the top level; engine hosts that
  // keep more than one artifact (audio.cpp: server + CLI) record them on the
  // active version row. Either shape renders the same generic row.
  const binaryPath =
    info.binary_path || active.binary_path || active.server_binary_path || active.cli_binary_path
  if (binaryPath) rows.push({ label: 'Binary:', code: String(binaryPath) })
  const buildConfig = [info.build_config, active.build_config].find(
    (candidate) => candidate && typeof candidate === 'object' && !Array.isArray(candidate),
  )
  const backend = buildConfig?.backend
  if (backend) {
    rows.push({
      label: 'Backend:',
      tag: String(backend).toUpperCase(),
      tagSeverity: 'secondary',
    })
  }
  const sourceRepo = info.source_repo || active.source_repo
  const sourceBranch = info.source_branch || active.source_branch || active.source_ref
  if (sourceRepo || sourceBranch) {
    rows.push({
      label: 'Source:',
      code: [sourceRepo, sourceBranch ? `(${sourceBranch})` : ''].filter(Boolean).join(' '),
    })
  }
  const activeLabel = active.version || (activeVersion.value ? info.version : '')
  if (activeLabel) rows.push({ label: 'Active version:', code: String(activeLabel) })
  if (info.last_error) {
    rows.push({ label: 'Last error:', code: String(info.last_error), error: true })
  }
  return rows
})

const checkHint = 'Compare the installed version to the latest upstream release.'

// ── Versions ───────────────────────────────────────────────────────────────
const activating = ref(null)
const syncing = ref(null)
const retrying = ref(null)
const deleting = ref(null)
const cancelling = ref(null)
const removing = ref(false)

function versionIdOf(versionOrId) {
  if (versionOrId && typeof versionOrId === 'object') {
    return versionOrId.id ?? versionOrId.version ?? ''
  }
  return versionOrId ?? ''
}

function listedVersion(versionOrId) {
  if (versionOrId && typeof versionOrId === 'object') return versionOrId
  const id = versionIdOf(versionOrId)
  return versions.value.find((row) => (row.id ?? row.version) === id) || null
}

async function activateVersionRow(versionOrId) {
  const id = versionIdOf(versionOrId)
  if (!id) return
  const row = listedVersion(versionOrId)
  activating.value = id
  try {
    await store.activateVersion(id)
    if (serves('status')) await store.venvFetchStatus(engineId.value)
    await store.fetchLlamaVersions()
    notified(`Activated ${row?.version || id}`)
  } catch (error) {
    failed(error)
  } finally {
    activating.value = null
  }
}

async function syncVersionRow(versionOrId) {
  const id = versionIdOf(versionOrId)
  if (!id) return
  syncing.value = id
  try {
    await store.syncVersion(id)
    toast.add({
      severity: 'success',
      summary: 'Source sync started',
      detail: 'Track progress in notifications.',
      life: 3000,
    })
  } catch (error) {
    toast.add({
      severity: 'error',
      summary: 'Sync failed',
      detail: detailText(error),
      life: 5000,
    })
  } finally {
    syncing.value = null
  }
}

async function retryVersionRow(versionOrId) {
  const id = versionIdOf(versionOrId)
  if (!id) return
  retrying.value = id
  try {
    await store.retryVersion(id)
    toast.add({
      severity: 'success',
      summary: 'Retry started',
      detail: 'Track progress in notifications.',
      life: 3000,
    })
  } catch (error) {
    toast.add({
      severity: 'error',
      summary: 'Retry failed',
      detail: detailText(error),
      life: 5000,
    })
  } finally {
    retrying.value = null
  }
}

async function removeVersion(id, version, params) {
  deleting.value = id
  try {
    await store.deleteVersion(id, params)
    toast.add({
      severity: 'info',
      summary: 'Version deleted',
      detail: version?.version || id,
      life: 2500,
    })
  } catch (error) {
    const retry = versionDeleteRetry(error)
    if (retry) {
      requireSingleConfirmation(confirm, {
        header: 'Confirm Delete',
        message: retry.message,
        icon: 'pi pi-exclamation-triangle',
        acceptClass: 'p-button-danger',
        accept: () => removeVersion(id, version, retry.params),
      })
      return
    }
    toast.add({
      severity: 'error',
      summary: 'Delete failed',
      detail: versionDeleteErrorText(error),
      life: 5000,
    })
  } finally {
    deleting.value = null
  }
}

function confirmDeleteVersion(versionOrId) {
  const id = versionIdOf(versionOrId)
  const version = listedVersion(versionOrId) || { id, version: id }
  const plan = activeVersionDeletePlan(version)
  if (!plan.allowed) {
    toast.add({
      severity: 'warn',
      summary: 'Engine is in use',
      detail: plan.message,
      life: 5000,
    })
    return
  }
  requireSingleConfirmation(confirm, {
    header: 'Delete engine version',
    message: plan.message,
    icon: 'pi pi-exclamation-triangle',
    acceptClass: 'p-button-danger',
    accept: () => removeVersion(id, version),
  })
}

// ── Remove engine / cancel ─────────────────────────────────────────────────
async function cancelOperation() {
  if (!operationTaskId.value) return
  cancelling.value = operationTaskId.value
  try {
    await store.venvCancel(engineId.value, operationTaskId.value)
    if (serves('status')) await store.venvFetchStatus(engineId.value)
  } catch (error) {
    failed(error)
  } finally {
    cancelling.value = null
  }
}

async function performRemove(params) {
  removing.value = true
  try {
    await store.venvRemove(engineId.value, params)
    notified('Engine removed')
    startPolling()
  } catch (error) {
    const retry = versionDeleteRetry(error)
    if (!retry) {
      failed(error)
      return
    }
    confirm.require({
      header: `Retire launch references for ${displayLabel.value}?`,
      message: retry.message,
      accept: async () => {
        try {
          removing.value = true
          await store.venvRemove(engineId.value, retry.params)
          notified('Engine removed')
          startPolling()
        } catch (nextError) {
          failed(nextError)
        } finally {
          removing.value = false
        }
      },
    })
  } finally {
    removing.value = false
  }
}

function removeEngine() {
  confirm.require({
    header: `Remove ${displayLabel.value}`,
    message:
      'This removes the ACTIVE installed version and its version row. ' +
      'Other installed versions of this engine are kept.',
    accept: () => performRemove({}),
  })
}

// ── Dialog / polling ───────────────────────────────────────────────────────
const visible = ref(false)
const mainDialogFocus = useFocusReturn()

function restoreMainDialogFocus() {
  // PrimeVue emits `hide` while the overlay is still transitioning; focusing
  // the background before it is interactive would be lost, so wait it out.
  window.setTimeout(() => mainDialogFocus.restore(), 350)
}

async function openDialog(event) {
  if (engineDisabled.value) return
  // WebKit does not focus buttons on click, so the card is captured from the
  // event rather than `document.activeElement`; otherwise focus returns to the
  // document body after the modal closes.
  mainDialogFocus.remember(event?.currentTarget)
  visible.value = true
  await Promise.allSettled([
    serves('status') ? store.venvFetchStatus(engineId.value) : Promise.resolve(),
    serves('build-settings') ? loadSettings() : Promise.resolve(),
  ])
}

let pollTimer = null
function startPolling() {
  if (pollTimer) return
  pollTimer = setInterval(async () => {
    try {
      if (serves('status')) await store.venvFetchStatus(engineId.value)
      if (!busy.value) {
        await store.fetchLlamaVersions()
        stopPolling()
      }
    } catch (error) {
      console.error(`Failed to refresh ${engineId.value}:`, error)
    }
  }, 4000)
}
function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}

onMounted(async () => {
  // Engines without a `status` verb (release-only native engines) have no
  // per-engine status to load or poll; their rows arrive with the versions.
  // A feature-gated (disabled) engine is not reachable, so do not probe it.
  if (!serves('status') || engineDisabled.value) return
  // A reload in the middle of an operation must still show progress: the
  // descriptor may arrive after the first status pass, so fetch it here and
  // let the busy watcher start polling as soon as the operation is visible.
  try {
    await store.venvFetchStatus(engineId.value)
  } catch (error) {
    console.error(`Failed to load ${engineId.value} status:`, error)
  }
  if (busy.value) startPolling()
})
watch(busy, (isBusy) => {
  if (isBusy) startPolling()
  else stopPolling()
})
onBeforeUnmount(stopPolling)
</script>

<style scoped>
.generic-engine-panel {
  min-width: 0;
  width: 100%;
}

.engine-scan-actions {
  display: flex;
  justify-content: flex-end;
  margin-bottom: 0.5rem;
}

.generic-engine-panel :deep(.engine-card) {
  width: 100%;
}

.generic-engine-body {
  min-width: 0;
}

.generic-engine-subtitle {
  margin: 0;
  color: var(--text-secondary);
  font-size: var(--text-sm);
  line-height: 1.5;
}

.generic-engine-operation {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  color: var(--text-secondary);
  font-size: var(--text-sm);
}

.generic-engine-operation__name {
  font-size: var(--text-xs);
}

.generic-engine-settings-group {
  margin: 0;
  padding: 0;
  border: 0;
}

.generic-engine-settings-group legend {
  padding: 0;
}

.generic-engine-checkbox-row {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.generic-engine-log-text {
  max-height: 24rem;
  margin: 0;
  padding: 0.75rem;
  overflow: auto;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 65%, transparent);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: var(--text-sm);
  line-height: 1.45;
  white-space: pre-wrap;
  word-break: break-word;
  user-select: text;
}

.generic-engine-log-text:focus-visible {
  outline: 2px solid var(--accent-primary, #a5b4fc);
  outline-offset: -2px;
}

.generic-engine-verify-summary {
  margin: 0;
  font-size: var(--text-sm);
}

.generic-engine-verify-commands {
  display: grid;
  gap: 0.45rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.generic-engine-verify-commands code {
  display: block;
  margin-top: 0.15rem;
  overflow-wrap: anywhere;
  font-size: var(--text-xs);
}
</style>
