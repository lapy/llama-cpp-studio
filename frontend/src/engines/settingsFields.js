/**
 * Install/build-settings field metadata, keyed by SETTING KEY.
 *
 * The settings document an engine serves comes from its YAML definition
 * (`settings_defaults`), so a definition can add a key without a frontend
 * edit. This table only supplies presentation for keys Studio recognizes;
 * `settingsFieldForKey` humanizes anything else so an unknown key renders with
 * a usable label instead of a raw identifier. Keying by engine id is
 * deliberately unsupported: the same key means the same thing for every
 * engine that declares it.
 */

const SETTINGS_FIELD_META = Object.freeze({
  source_repo: Object.freeze({
    label: 'Source repo URL',
    hint: 'Git repository Studio checks out for a source install.',
    placeholder: 'https://github.com/org/repo.git',
    type: 'text',
    order: 10,
    group: 'Source',
  }),
  source_branch: Object.freeze({
    label: 'Source branch',
    hint: 'Branch or tag used when the repository is checked out.',
    placeholder: 'main',
    type: 'text',
    order: 20,
    group: 'Source',
  }),
  pip_version: Object.freeze({
    label: 'Default PyPI version',
    hint: 'Blank installs the latest published release.',
    placeholder: 'Blank = latest',
    type: 'text',
    order: 30,
    group: 'Release',
  }),
  release_version: Object.freeze({
    label: 'Default release version',
    hint: 'Blank installs the latest published release.',
    placeholder: 'Blank = latest',
    type: 'text',
    order: 40,
    group: 'Release',
  }),
  compat_sm70: Object.freeze({
    label: 'Use CUDA 12 PyTorch wheels (SM70)',
    hint: 'Install a CUDA 12 PyTorch build so V100 / SM70 kernels are available.',
    placeholder: '',
    type: 'boolean',
    order: 50,
    group: 'Compatibility',
  }),
  compat_torch_index_url: Object.freeze({
    label: 'PyTorch wheel index URL',
    hint: 'Extra package index used for the compatibility PyTorch install.',
    placeholder: 'https://download.pytorch.org/whl/cu126',
    type: 'text',
    order: 60,
    group: 'Compatibility',
  }),
  compat_torch_spec: Object.freeze({
    label: 'PyTorch compatibility spec',
    hint: 'Exact torch/torchvision requirement installed when compatibility is on.',
    placeholder: 'torch==2.8.0+cu126 torchvision==0.23.0+cu126',
    type: 'text',
    order: 70,
    group: 'Compatibility',
  }),
})

const FALLBACK_ORDER = 1000
const FALLBACK_GROUP = 'Other'

/** Turn `compat_torch_index_url` / `releaseVersion` into "Compat torch index url". */
export function humanizeSettingKey(key) {
  const words = String(key ?? '')
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase()
  if (!words) return 'Setting'
  return words.charAt(0).toUpperCase() + words.slice(1)
}

/**
 * Metadata for one install-settings key.
 *
 * Always returns a fresh object: known keys get the curated label/hint/type/
 * order/group, unknown keys get a humanized label in the `Other` group.
 */
export function settingsFieldForKey(key) {
  const name = String(key ?? '').trim()
  const known = Object.prototype.hasOwnProperty.call(SETTINGS_FIELD_META, name)
    ? SETTINGS_FIELD_META[name]
    : null
  if (known) return { key: name, ...known }
  return {
    key: name,
    label: humanizeSettingKey(name),
    hint: '',
    placeholder: '',
    type: 'text',
    order: FALLBACK_ORDER,
    group: FALLBACK_GROUP,
  }
}
