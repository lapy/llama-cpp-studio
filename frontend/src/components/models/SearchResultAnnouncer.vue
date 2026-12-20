<template>
  <p class="sr-only" role="status">{{ label ? `${label} loaded` : '' }}</p>
</template>

<script setup>
defineProps({ label: { type: String, default: '' } })
</script>
