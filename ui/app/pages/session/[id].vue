<script setup lang="ts">
const route = useRoute()
const store = useSessions()
watch(() => route.params.id as string, (id) => { if (id) store.open(id) }, { immediate: true })
</script>

<template>
  <div class="session-page">
    <WebView />
  </div>
</template>

<style scoped>
.session-page { flex: 1; min-height: 0; display: flex; }
</style>
