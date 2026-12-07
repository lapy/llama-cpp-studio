<template>
  <StateBanner v-if="hasCatalog && scanError" severity="warning" role="status">
    Could not read {{ sglangDiffusion ? 'SGLang diffusion' : 'engine' }} CLI help: {{ scanError }}.
    Rescan the engine's CLI parameters, then reopen this page.
    <template #actions>
      <Button
        label="Rescan runtime parameters"
        icon="pi pi-refresh"
        size="small"
        severity="secondary"
        outlined
        :loading="rescanning"
        @click="$emit('rescan')"
      />
      <Button
        label="Open Engines"
        icon="pi pi-server"
        size="small"
        severity="secondary"
        outlined
        @click="$emit('open-engines')"
      />
    </template>
  </StateBanner>
  <StateBanner v-else-if="hasCatalog && scanPending" severity="info" role="status">
    {{ sglangDiffusion ? 'SGLang diffusion CLI parameters are' : 'CLI parameters are' }}
    not loaded for this engine yet. Activate the engine on the Engines page, then reopen this page.
    <template #actions>
      <Button
        label="Rescan runtime parameters"
        icon="pi pi-refresh"
        size="small"
        severity="secondary"
        outlined
        :loading="rescanning"
        @click="$emit('rescan')"
      />
      <Button
        label="Open Engines"
        icon="pi pi-server"
        size="small"
        severity="secondary"
        outlined
        @click="$emit('open-engines')"
      />
    </template>
  </StateBanner>
  <StateBanner v-for="warning in compatibilityWarnings" :key="warning" severity="warning">
    {{ warning }}
  </StateBanner>
</template>

<script setup>
import Button from 'primevue/button'

import StateBanner from '@/components/common/StateBanner.vue'

defineProps({
  hasCatalog: { type: Boolean, default: false },
  scanError: { type: String, default: '' },
  scanPending: { type: Boolean, default: false },
  sglangDiffusion: { type: Boolean, default: false },
  rescanning: { type: Boolean, default: false },
  compatibilityWarnings: { type: Array, default: () => [] },
})

defineEmits(['rescan', 'open-engines'])
</script>
