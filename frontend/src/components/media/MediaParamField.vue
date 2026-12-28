<template>
  <div class="page-form__field media-param" :class="{ 'media-param--invalid': Boolean(error) }">
    <label :id="labelId" class="page-form__label media-param__label" :for="controlId">
      {{ label }}
      <span v-if="spec.required" class="media-param__required" aria-hidden="true">*</span>
      <span v-if="spec.unit" class="media-param__unit">{{ spec.unit }}</span>
    </label>

    <Select
      v-if="isEnum"
      :input-id="controlId"
      :model-value="modelValue"
      :options="choiceOptions"
      option-label="label"
      option-value="value"
      :placeholder="placeholder"
      :invalid="Boolean(error)"
      :disabled="disabled"
      :aria-labelledby="labelId"
      :aria-describedby="describedBy"
      :aria-invalid="error ? 'true' : undefined"
      :pt="selectPt"
      class="param-input media-param__control"
      @update:model-value="$emit('update:modelValue', $event)"
    />
    <InputNumber
      v-else-if="isNumeric"
      :input-id="controlId"
      :model-value="modelValue"
      :min="spec.min ?? undefined"
      :max="spec.max ?? undefined"
      :step="spec.step ?? undefined"
      :min-fraction-digits="specialDigits"
      :max-fraction-digits="specialDigits"
      :use-grouping="false"
      :placeholder="placeholder"
      :invalid="Boolean(error)"
      :disabled="disabled"
      :aria-describedby="describedBy"
      :aria-invalid="error ? 'true' : undefined"
      :pt="numberPt"
      class="param-input media-param__control"
      @update:model-value="$emit('update:modelValue', $event)"
    />
    <ToggleSwitch
      v-else-if="isBoolean"
      :input-id="controlId"
      :model-value="Boolean(modelValue)"
      :invalid="Boolean(error)"
      :disabled="disabled"
      :aria-labelledby="labelId"
      :aria-describedby="describedBy"
      :aria-invalid="error ? 'true' : undefined"
      :pt="togglePt"
      class="media-param__toggle"
      @update:model-value="$emit('update:modelValue', $event)"
    />
    <InputText
      v-else
      :id="controlId"
      :model-value="stringValue"
      :placeholder="placeholder"
      :invalid="Boolean(error)"
      :disabled="disabled"
      :aria-invalid="error ? 'true' : undefined"
      :aria-describedby="describedBy"
      class="param-input media-param__control"
      @update:model-value="$emit('update:modelValue', $event)"
    />

    <p v-if="hint" :id="hintId" class="page-form__hint">{{ hint }}</p>
    <p v-if="error" :id="errorId" class="page-form__error" role="alert">{{ error }}</p>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import Select from 'primevue/select'
import InputNumber from 'primevue/inputnumber'
import ToggleSwitch from 'primevue/toggleswitch'
import InputText from 'primevue/inputtext'
import { humanizeMediaKey } from './mediaParams'

const props = defineProps({
  id: { type: String, default: '' },
  spec: { type: Object, required: true },
  modelValue: { type: [String, Number, Boolean, Object, Array], default: null },
  error: { type: String, default: '' },
  disabled: { type: Boolean, default: false },
})

defineEmits(['update:modelValue'])

const controlId = computed(() => props.id || `media-param-${props.spec.key}`)
const labelId = computed(() => `${controlId.value}-label`)
const hintId = computed(() => `${controlId.value}-hint`)
const errorId = computed(() => `${controlId.value}-error`)

const label = computed(
  () => String(props.spec.label || '').trim() || humanizeMediaKey(props.spec.key),
)

const isNumeric = computed(() => props.spec.type === 'integer' || props.spec.type === 'number')
const isBoolean = computed(() => props.spec.type === 'boolean')
const isEnum = computed(
  () =>
    props.spec.type === 'enum' &&
    Array.isArray(props.spec.choices) &&
    props.spec.choices.length > 0,
)

const choiceOptions = computed(() =>
  isEnum.value
    ? props.spec.choices.map((choice) =>
        choice && typeof choice === 'object'
          ? { value: choice.value, label: String(choice.label ?? choice.value) }
          : { value: choice, label: String(choice) },
      )
    : [],
)

const placeholder = computed(() => {
  if (props.spec.placeholder) return props.spec.placeholder
  const fallback = props.spec.default
  return fallback === null || fallback === undefined ? '' : String(fallback)
})

const specialDigits = computed(() => {
  if (props.spec.type === 'integer') return 0
  const step = props.spec.step
  if (step === null || step === undefined) return 4
  const text = String(step)
  if (!text.includes('.')) return 0
  return Math.min(6, text.split('.')[1].length)
})

const stringValue = computed(() =>
  props.modelValue === null || props.modelValue === undefined ? '' : String(props.modelValue),
)

const hint = computed(() => {
  const parts = []
  if (props.spec.description) parts.push(String(props.spec.description))
  if (isNumeric.value) {
    const bounds = []
    if (props.spec.min !== null && props.spec.max !== null) {
      bounds.push(`Range ${props.spec.min}–${props.spec.max}`)
    } else if (props.spec.min !== null) {
      bounds.push(`Minimum ${props.spec.min}`)
    } else if (props.spec.max !== null) {
      bounds.push(`Maximum ${props.spec.max}`)
    }
    if (props.spec.step !== null) bounds.push(`Step ${props.spec.step}`)
    if (bounds.length) parts.push(bounds.join(' · '))
  }
  if (!isNumeric.value && !isBoolean.value && !isEnum.value) {
    if (props.spec.max_length !== null) parts.push(`Maximum ${props.spec.max_length} characters`)
    else if (props.spec.min_length !== null) {
      parts.push(`Minimum ${props.spec.min_length} characters`)
    }
  }
  return parts.join(' · ')
})

const describedBy = computed(() => {
  const ids = []
  if (hint.value) ids.push(hintId.value)
  if (props.error) ids.push(errorId.value)
  return ids.length ? ids.join(' ') : undefined
})

const selectPt = computed(() => ({
  label: {
    'aria-describedby': describedBy.value,
    'aria-invalid': props.error ? 'true' : undefined,
  },
}))

const numberPt = computed(() => ({
  pcInputText: {
    root: {
      'aria-describedby': describedBy.value,
      'aria-invalid': props.error ? 'true' : undefined,
    },
  },
}))

const togglePt = computed(() => ({
  input: {
    'aria-describedby': describedBy.value,
  },
}))
</script>

<style scoped>
.media-param__label {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.3rem;
}

.media-param__required {
  color: var(--status-error);
}

.media-param__unit {
  color: var(--text-muted);
  font-size: var(--text-xs);
  font-weight: 400;
}

.media-param__control {
  width: 100%;
}

.media-param__toggle {
  justify-self: start;
}
</style>
