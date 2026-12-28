import { ENGINE_DESCRIPTORS } from '@/engines/registry'
import { MODEL_CONFIG_OVERVIEW_TAB } from '@/composables/useModelConfigSections'

const DEFAULT_CONFIG_TABS = Object.freeze([
  Object.freeze({ id: 'runtime', label: 'Runtime', icon: 'pi pi-server' }),
  Object.freeze({ id: 'launch', label: 'Launch', icon: 'pi pi-play' }),
])

/**
 * Identity comes before engine behavior: names are routing metadata, not a
 * runtime parameter, so the tab sits directly after Overview instead of being
 * buried between engine-specific tabs and Launch.
 */
const NAMES_CONFIG_TAB = Object.freeze({ id: 'names', label: 'Names', icon: 'pi pi-tags' })

/**
 * Task-generation models have no serving runtime/launch settings; they are
 * configured through Overview (task generation section) and Names.
 */
export function modelConfigPageTabs(model, config) {
  const engineTabs = model?.task_generation?.managed
    ? []
    : ENGINE_DESCRIPTORS[config?.engine]?.configTabs || DEFAULT_CONFIG_TABS
  const launchTabs = engineTabs.filter((tab) => tab.id === 'launch')
  const parameterTabs = engineTabs.filter((tab) => tab.id !== 'launch')
  return [MODEL_CONFIG_OVERVIEW_TAB, NAMES_CONFIG_TAB, ...parameterTabs, ...launchTabs]
}
