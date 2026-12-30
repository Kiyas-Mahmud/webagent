<script setup lang="ts">
const ui = useUi()
const store = useSessions()
const route = useRoute()

const onSession = computed(() => route.path.startsWith('/session/'))
const session = computed(() => (onSession.value ? store.current : null))
// The live browser is on screen: /browse, or a live session's page.
const liveView = computed(() => route.path === '/browse' || (onSession.value && session.value?.mode === 'live'))
const url = computed(() => (liveView.value ? store.browser.url : session.value?.frame?.url ?? session.value?.startUrl ?? ''))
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
  if (!session.value) {
    if (store.health?.live) return { label: `${MODEL.name} ready`, color: 'var(--ok)', bg: 'var(--okSoft)', blink: false }
    if (store.liveState === 'loading') return { label: `${MODEL.name} loading…`, color: 'var(--muted)', bg: 'var(--chip)', blink: true }
    return { label: 'Replay mode', color: 'var(--muted)', bg: 'var(--chip)', blink: false }
  }
  const [color, bg] = STATUS_STYLE[session.value.status.state] ?? ['var(--muted)', 'var(--chip)']
  return { label: session.value.status.label, color, bg, blink: session.value.status.state === 'recovering' }
})

const address = ref('')
const modKey = import.meta.client && /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl+'
const WEB_ADDRESS = /^(https?:\/\/\S+|[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}(:\d+)?([/?#]\S*)?)$/i
const browserReady = computed(() => store.browser.state === 'ready')
// New tab: a web address opens in the live browser; anything else is a task for the agent.
function submitAddress() {
  const text = address.value.trim()
  if (!text) return
  if (WEB_ADDRESS.test(text) && browserReady.value) {
    store.browserCommand('navigate', text)
    address.value = ''
    navigateTo('/browse')
  } else if (store.startTask(text)) {
    address.value = ''
  }
}

// Live browser: an editable address bar that follows the real page unless the user is typing in it.
const liveAddress = ref('')
const editing = ref(false)
watch(() => store.browser.url, (value) => { if (!editing.value) liveAddress.value = value }, { immediate: true })
const canDrive = computed(() => liveView.value && browserReady.value && !store.agentDriving)
function submitLive(event: KeyboardEvent) {
  if (!canDrive.value || !liveAddress.value.trim()) return
  store.browserCommand('navigate', liveAddress.value)
  editing.value = false;
  (event.target as HTMLInputElement).blur()
}
function history(cmd: 'back' | 'forward' | 'reload') {
  if (liveView.value) {
    if (canDrive.value) store.browserCommand(cmd)
    else ui.toast(`${MODEL.name} is driving the browser. Stop it to take control.`)
  } else if (cmd === 'back') $router.back()
  else if (cmd === 'forward') $router.forward()
}
const $router = useRouter()
const browserTabTitle = computed(() => store.browser.title || hostOf(store.browser.url) || 'Browser')
</script>

<template>
  <header class="chrome">
    <div class="tabs">
      <NuxtLink to="/" class="tab hov" :class="{ active: route.path === '/' }">
        <AppLogo :size="18" />
        <span class="tab-title">New tab</span>
      </NuxtLink>
      <NuxtLink v-if="browserReady && store.current?.mode !== 'live'" to="/browse" class="tab hov hide-sm"
                :class="{ active: route.path === '/browse' }">
        <SiteIcon v-if="store.browser.url.startsWith('http')" :host="hostOf(store.browser.url)" :size="18" />
        <WfIcon v-else name="globe" :size="16" />
        <span class="tab-title">{{ browserTabTitle }}</span>
      </NuxtLink>
      <NuxtLink v-if="store.current" :to="`/session/${store.current.id}`" class="tab hov hide-sm" :class="{ active: onSession }">
        <SiteIcon :host="hostOf(store.current.mode === 'live' ? store.browser.url : store.current.frame?.url ?? store.current.startUrl)" :size="18" />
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
      <button class="icon-btn bare" aria-label="Back" @click="history('back')"><WfIcon name="back" :size="17" /></button>
      <button class="icon-btn bare" aria-label="Forward" @click="history('forward')"><WfIcon name="forward" :size="17" /></button>
      <button v-if="liveView" class="icon-btn bare" aria-label="Reload" @click="history('reload')"><WfIcon name="reload" :size="16" /></button>
      <label class="omnibox chip" :class="{ nav: navigating }">
        <span class="sr">{{ liveView || session ? 'Address' : 'Ask WebFARM or type a URL' }}</span>
        <SiteIcon v-if="(liveView || session) && url.startsWith('http')" :host="host" :size="16" />
        <WfIcon v-else-if="liveView || session" name="globe" :size="15" />
        <WfIcon v-else name="shield" :size="15" style="color: var(--accent)" />
        <input v-if="liveView" id="wf-address" v-model="liveAddress" :readonly="!canDrive" spellcheck="false"
               placeholder="Search or type a web address" @focus="editing = true; ($event.target as HTMLInputElement).select()"
               @blur="editing = false; liveAddress = store.browser.url" @keydown.enter="submitLive">
        <input v-else-if="session" :value="url" readonly>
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
