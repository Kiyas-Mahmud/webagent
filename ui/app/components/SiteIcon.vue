<script setup lang="ts">
// The site's own favicon, like any browser tab; a coloured letter tile if it cannot be loaded.
const props = withDefaults(defineProps<{ host?: string | null; size?: number; round?: boolean }>(), { size: 18, round: false })
const failed = ref(false)
watch(() => props.host, () => { failed.value = false })

const name = computed(() => siteName(props.host))
const letter = computed(() => (name.value[0] || '?').toUpperCase())
const PALETTE = [['#F5E6CF', '#8A3A12'], ['#2563EB', '#FFFFFF'], ['#F59E0B', '#1F1300'], ['#DB2777', '#FFFFFF'],
                 ['#0F766E', '#FFFFFF'], ['#7C3AED', '#FFFFFF'], ['#DCFCE7', '#14532D'], ['#E0E7FF', '#312E81']]
const colors = computed(() => {
  let hash = 0
  for (const c of name.value) hash = (hash * 31 + c.charCodeAt(0)) >>> 0
  return PALETTE[hash % PALETTE.length]!
})
const src = computed(() => (props.host ? `https://${props.host}/favicon.ico` : ''))
</script>

<template>
  <span class="site" :class="{ round }"
        :style="{ width: `${size}px`, height: `${size}px`, background: failed || !host ? colors[0] : '#fff', color: colors[1],
                  fontSize: `${Math.round(size * 0.5)}px` }">
    <img v-if="host && !failed" :src="src" alt="" :width="Math.round(size * 0.7)" :height="Math.round(size * 0.7)"
         referrerpolicy="no-referrer" @error="failed = true">
    <span v-else aria-hidden="true">{{ letter }}</span>
  </span>
</template>

<style scoped>
.site { flex: none; display: inline-flex; align-items: center; justify-content: center; border-radius: 6px; font-weight: 800; overflow: hidden; }
.site.round { border-radius: 50%; }
img { display: block; object-fit: contain; }
</style>
