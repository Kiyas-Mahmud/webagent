<script setup lang="ts">
const ui = useUi()
const store = useSessions()
const route = useRoute()

const onSession = computed(() => route.path.startsWith('/session/'))
const session = computed(() => (onSession.value ? store.current : null))
const url = computed(() => session.value?.frame?.url ?? session.value?.startUrl ?? '')
const host = computed(() => hostOf(url.value))
const running = computed(() => !!session.value && ['running', 'recovering'].includes(session.value.status.state))
// The agent opened a link by URL: show it in the address bar (no on-page cursor for this action).
const navigating = computed(() => running.value && session.value?.action?.type === 'NAVIGATE')

const STATUS_STYLE: Record<string, [string, string]> = {
  running: ['var(--accent)', 'var(--accentSoft)'], recovering: ['var(--warn)', 'var(--warnSoft)'],
  paused: ['var(--muted)', 'var(--chip)'], done: ['var(--accent)', 'var(--accentSoft)'], failed: ['var(--warn)', 'var(--warnSoft)'],
}
const pill = computed(() => {
  if (!store.connected) return { label: 'Offline', color: 'var(--muted)', bg: 'var(--chip)', blink: false }
  if (!session.value) return { label: store.health?.live ? 'Agent ready' : 'Replay mode', color: 'var(--ok)', bg: 'var(--okSoft)', blink: false }
  const [color, bg] = STATUS_STYLE[session.value.status.state] ?? ['var(--muted)', 'var(--chip)']
  return { label: session.value.status.label, color, bg, blink: session.value.status.state === 'recovering' }
})

const address = ref('')
const modKey = import.meta.client && /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl+'
function submitAddress() {
  if (!address.value.trim()) return
  ui.toast(store.health?.live ? 'Starting live tasks from the address bar comes with Phase C.'
                              : 'Live browsing needs the agent backend (Phase C). Try a recorded run from the new tab.')
}
</script>

<template>
  <header class="chrome">
    <div class="tabs">
      <NuxtLink to="/" class="tab hov" :class="{ active: !onSession }">
        <AppLogo :size="18" />
        <span class="tab-title">New tab</span>
      </NuxtLink>
      <NuxtLink v-if="store.current" :to="`/session/${store.current.id}`" class="tab hov hide-sm" :class="{ active: onSession }">
        <SiteIcon :host="hostOf(store.current.frame?.url ?? store.current.startUrl)" :size="18" />
        <span class="tab-title">{{ store.current.goal || 'Session' }}</span>
        <span v-if="['running', 'recovering'].includes(store.current.status.state)" class="spinner" />
      </NuxtLink>
      <button class="icon-btn bare" aria-label="New chat" @click="store.newChat()"><WfIcon name="plus" :size="15" /></button>
      <span class="grow" />
      <button class="icon-btn" :aria-label="ui.theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'" @click="ui.toggleTheme()">
        <WfIcon :name="ui.theme === 'dark' ? 'sun' : 'moon'" />
      </button>
    </div>

    <div class="toolbar">
      <button class="icon-btn bare" aria-label="Back" @click="$router.back()"><WfIcon name="back" :size="17" /></button>
      <button class="icon-btn bare" aria-label="Forward" @click="$router.forward()"><WfIcon name="forward" :size="17" /></button>
      <label class="omnibox chip" :class="{ nav: navigating }">
        <span class="sr">{{ session ? 'Address' : 'Ask WebFARM or type a URL' }}</span>
        <SiteIcon v-if="session" :host="host" :size="16" />
        <WfIcon v-else name="shield" :size="15" style="color: var(--accent)" />
        <input v-if="session" :value="url" readonly>
        <input v-else id="wf-omnibox" v-model="address" placeholder="Ask WebFARM or type a URL" @keydown.enter="submitAddress">
        <kbd v-if="!session" class="hide-sm" aria-hidden="true">{{ modKey }}K</kbd>
      </label>
      <div class="pill" :style="{ color: pill.color, background: pill.bg }">
        <span class="dot" :class="{ 'a-blink': pill.blink, 'a-pulse': running && !pill.blink }" :style="{ background: pill.color }" />
        <span class="hide-sm">{{ pill.label }}</span>
      </div>
      <button class="btn" :style="{ background: ui.sideOpen ? 'var(--accentSoft)' : 'var(--chip)' }"
              aria-label="Toggle assistant sidebar" :title="`Assistant (${modKey}J)`" aria-keyshortcuts="Control+J Meta+J" @click="ui.sideOpen = !ui.sideOpen">
        <WfIcon name="chat" />
        <span class="hide-sm">Assistant</span>
      </button>
    </div>
  </header>
</template>

<style scoped>
.chrome { position: relative; z-index: 2; background: var(--chrome); backdrop-filter: blur(24px); -webkit-backdrop-filter: blur(24px); border-bottom: 1px solid var(--line); }
.tabs { display: flex; align-items: center; gap: 6px; padding: 8px 12px 0; }
.tab {
  display: flex; align-items: center; gap: 8px; height: 36px; padding: 0 10px; min-width: 150px; max-width: 280px;
  border-radius: 10px 10px 0 0; color: var(--muted); text-decoration: none; font-size: 13px; font-weight: 500;
  border: 1px solid transparent; border-bottom: none;
}
.tab.active { background: var(--glass2); border-color: var(--line); color: var(--text); }
.tab-title { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.grow { flex: 1; }
.toolbar { display: flex; align-items: center; gap: 6px; padding: 8px 12px 10px; }
.omnibox { flex: 1; min-width: 0; display: flex; align-items: center; gap: 10px; height: 38px; padding: 0 14px; border-radius: 12px; }
.omnibox { transition: box-shadow 0.4s ease, border-color 0.4s ease; }
.omnibox.nav { border-color: var(--text); box-shadow: 0 0 0 3px var(--accentSoft); }
.omnibox input { flex: 1; min-width: 0; background: transparent; border: none; outline: none; color: var(--text); font-size: 14px; }
.pill { display: flex; align-items: center; gap: 8px; height: 38px; padding: 0 12px; border-radius: 12px; font-size: 13px; font-weight: 600; white-space: nowrap; transition: background 0.3s ease, color 0.3s ease; }
.dot { width: 7px; height: 7px; border-radius: 50%; }
</style>
