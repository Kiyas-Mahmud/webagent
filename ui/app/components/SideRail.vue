<script setup lang="ts">
const store = useSessions()
const ui = useUi()
// Shortcuts: the most recent session for each of the last four sites.
const recentSites = computed(() => {
  const seen = new Map<string, string>()
  for (const item of store.history) if (item.site && !seen.has(item.site)) seen.set(item.site, item.id)
  return [...seen].slice(0, 4).map(([site, id]) => ({ site, id }))
})
</script>

<template>
  <nav aria-label="Shortcuts" class="rail glass a-slide">
    <NuxtLink to="/" aria-label="New tab" class="lift"><AppLogo :size="40" :radius="20" /></NuxtLink>
    <NuxtLink v-for="item in recentSites" :key="item.site" :to="`/session/${item.id}`" :aria-label="item.site" :title="item.site" class="lift">
      <SiteIcon :host="item.site" :size="40" round />
    </NuxtLink>
    <span class="divider" />
    <button class="icon-btn bare round" aria-label="History" @click="ui.openHistory()"><WfIcon name="history" :size="18" /></button>
  </nav>
</template>

<style scoped>
.rail { align-self: center; display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 12px 10px; border-radius: 30px; box-shadow: var(--shadow); }
.rail a { display: flex; }
.divider { width: 24px; height: 1px; background: var(--line2); margin: 4px 0; }
.round { width: 40px; height: 40px; border-radius: 50%; }
</style>
