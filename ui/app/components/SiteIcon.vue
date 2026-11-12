<script setup lang="ts">
// The site's real favicon (fetched and cached by the server, /api/favicon); a neutral globe
// tile when the site has none, as a normal browser would show.
const props = withDefaults(defineProps<{ host?: string | null; size?: number; round?: boolean }>(), { size: 18, round: false })
const api = useApi()
const failed = ref(false)
watch(() => props.host, () => { failed.value = false })
const src = computed(() => (props.host ? api.faviconUrl(props.host) : ''))
</script>

<template>
  <span class="site" :class="{ round, empty: failed || !host }" :style="{ width: `${size}px`, height: `${size}px` }">
    <img v-if="host && !failed" :src="src" alt="" :width="Math.round(size * 0.72)" :height="Math.round(size * 0.72)" @error="failed = true">
    <WfIcon v-else name="globe" :size="Math.round(size * 0.6)" :stroke="1.8" />
  </span>
</template>

<style scoped>
.site { flex: none; display: inline-flex; align-items: center; justify-content: center; border-radius: 6px; overflow: hidden; background: #FFFFFF; border: 1px solid var(--line); box-sizing: border-box; }
.site.round { border-radius: 50%; }
.site.empty { background: var(--chip); color: var(--muted); }
img { display: block; object-fit: contain; }
</style>
