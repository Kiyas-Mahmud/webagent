<script setup lang="ts">
const ui = useUi()
const store = useSessions()
const route = useRoute()
// Pages that show a web page edge to edge, like a normal browser.
const onSession = computed(() => route.path.startsWith('/session/') || route.path === '/browse')

// Shortcuts: ⌘/Ctrl+K ask bar · ⌘/Ctrl+J assistant · "/" message box · Esc close / back.
function typing(target: EventTarget | null) {
  const el = target as HTMLElement | null
  return !!el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable)
}
function focus(id: string) {
  nextTick(() => document.getElementById(id)?.focus())
}
function onKey(event: KeyboardEvent) {
  const mod = event.metaKey || event.ctrlKey
  const key = event.key.toLowerCase()
  if (mod && key === 'k') {
    event.preventDefault()
    if (onSession.value) navigateTo('/')
    focus('wf-omnibox')
  } else if (mod && key === 'j') {
    event.preventDefault()
    ui.sideOpen = !ui.sideOpen
  } else if (key === '/' && !mod && !typing(event.target)) {
    event.preventDefault()
    ui.sideOpen = true
    ui.sideView = 'chat'
    focus('wf-composer')
  } else if (key === 'escape') {
    if (typing(event.target)) (event.target as HTMLElement).blur()
    else if (ui.sideView === 'history') ui.sideView = 'chat'
    else if (ui.sideOpen && window.innerWidth <= 900) ui.sideOpen = false
  }
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <div class="wf wf-root" :class="[ui.theme, { 'on-session': onSession }]">
    <ChromeBar />
    <Transition name="fade">
      <div v-if="store.connectionLost && !store.connected && !ui.needToken" class="offline" role="status">
        <span class="spinner" />Reconnecting to the WebFARM server…
      </div>
    </Transition>
    <div class="wf-body">
      <div class="wf-main">
        <SideRail v-if="!onSession" class="wf-rail" />
        <main class="wf-page">
          <slot />
        </main>
      </div>
      <div v-if="ui.sideOpen" class="wf-scrim" aria-hidden="true" @click="ui.sideOpen = false" />
      <Transition name="side">
        <AssistantSidebar v-if="ui.sideOpen" class="wf-side" />
      </Transition>
    </div>
    <ToastHost />
    <TokenGate v-if="ui.needToken" />
  </div>
</template>

<style scoped>
.offline { position: relative; z-index: 3; display: flex; align-items: center; justify-content: center; gap: 10px; padding: 7px 12px; font-size: 13px; color: var(--muted); background: var(--surface2); border-bottom: 1px solid var(--line); }
.offline .spinner { border-color: var(--line2); border-top-color: var(--text); }
</style>
