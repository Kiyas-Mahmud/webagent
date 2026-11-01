<script setup lang="ts">
withDefaults(defineProps<{ size?: number; radius?: number }>(), { size: 18, radius: 6 })
</script>

<template>
  <span class="logo" :style="{ width: `${size}px`, height: `${size}px`, borderRadius: `${radius}px` }">
    <WfIcon name="shieldCheck" :size="Math.round(size * 0.6)" :stroke="2.4" />
  </span>
</template>

<style scoped>
.logo {
  flex: none; display: inline-flex; align-items: center; justify-content: center; color: #fff;
  background: linear-gradient(135deg, #8F7BFF, #D63A97);
}
</style>
