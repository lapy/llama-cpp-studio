<template>
  <StateBanner severity="error" role="status">
    Runtime engines could not be loaded. Showing no engine cards until the catalog is available.
    <template #actions>
      <Button
        label="Retry"
        icon="pi pi-refresh"
        size="small"
        severity="secondary"
        outlined
        :loading="retrying"
        @click="$emit('retry')"
      />
    </template>
  </StateBanner>
</template>

<script setup>
import Button from 'primevue/button'
import StateBanner from '@/components/common/StateBanner.vue'

defineProps({ retrying: Boolean })
defineEmits(['retry'])
</script>
