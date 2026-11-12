<script setup lang="ts">
withDefaults(defineProps<{ size?: number; radius?: number }>(), { size: 18, radius: 6 })
</script>

<template>
  <span class="logo" :style="{ width: `${size}px`, height: `${size}px`, borderRadius: `${radius}px` }">
    <WfIcon name="shieldCheck" :size="Math.round(size * 0.6)" :stroke="2.2" />
  </span>
</template>

<style scoped>
/* Monochrome mark: inverts with the theme (white tile on dark, black tile on light). */
.logo { flex: none; display: inline-flex; align-items: center; justify-content: center; background: var(--text); color: var(--bg); }
</style>
