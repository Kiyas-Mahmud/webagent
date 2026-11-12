<script setup lang="ts">
const ui = useUi()
const store = useSessions()

const session = computed(() => store.current)
const working = computed(() => !!session.value && ['running', 'recovering'].includes(session.value.status.state))
const subtitle = computed(() => {
  if (!session.value) return 'Assistant · current tab'
  if (working.value && session.value.thinking) return `${session.value.thinking.label}…`
  return session.value.mode === 'replay' ? `Recorded run · ${session.value.status.label}` : session.value.status.label
})

// History: search + day groups
const query = ref('')
let timer: ReturnType<typeof setTimeout> | undefined
watch(query, (value) => { clearTimeout(timer); timer = setTimeout(() => store.refreshHistory(value), 250) })
const groups = computed(() => {
  const out: { label: string; items: typeof store.history }[] = []
  for (const item of store.history) {
    const label = dayGroup(item.created_at)
    const last = out[out.length - 1]
    if (last?.label === label) last.items.push(item)
    else out.push({ label, items: [item] })
  }
  return out
})
function result(item: (typeof store.history)[number]) {
  if (item.completion == null) return item.finished_at ? 'ended' : 'in progress'
  return item.completion ? 'done' : stopReason(item.stop_reason)
}
function openItem(id: string) {
  ui.sideView = 'chat'
  navigateTo(`/session/${id}`)
}
const starters = computed(() => store.featured.slice(0, 3))
const blocks = computed(() => (session.value ? chatBlocks(session.value.messages) : []))
</script>

<template>
  <aside class="side glass" aria-label="WebFARM assistant">
    <!-- header -->
    <div class="head">
      <template v-if="ui.sideView === 'chat'">
        <span class="avatar-wrap" :class="{ orbit: working }"><AppLogo :size="34" :radius="11" /></span>
        <div class="titles">
          <span class="title">{{ session?.goal || 'New chat' }}</span>
          <span class="subtitle" :class="{ 'a-shimmer': working }">{{ subtitle }}</span>
        </div>
      </template>
      <template v-else>
        <button class="icon-btn bare" aria-label="Back to chat" @click="ui.sideView = 'chat'"><WfIcon name="back" :size="17" /></button>
        <span class="title grow">History</span>
      </template>
      <button v-if="ui.sideView === 'chat' && session" class="icon-btn hov" :aria-pressed="ui.details"
              :aria-label="ui.details ? 'Show the chat' : 'Show technical details'" :title="ui.details ? 'Show the chat' : 'Technical details'"
              :style="{ background: ui.details ? 'var(--accentSoft)' : 'var(--chip)' }" @click="ui.toggleDetails()"><WfIcon name="details" /></button>
      <button class="icon-btn hov" aria-label="Chat history" :style="{ background: ui.sideView === 'history' ? 'var(--accentSoft)' : 'var(--chip)' }"
              @click="ui.openHistory()"><WfIcon name="history" /></button>
      <button class="btn hov" style="height: 34px; padding: 0 10px" @click="store.newChat()"><WfIcon name="plus" :size="15" />New</button>
      <button class="icon-btn bare" aria-label="Close sidebar" @click="ui.sideOpen = false"><WfIcon name="x" :size="13" :stroke="2.4" /></button>
    </div>

    <!-- history -->
    <div v-if="ui.sideView === 'history'" class="history a-slide">
      <label class="search chip">
        <span class="sr">Search chats</span>
        <WfIcon name="search" :size="14" style="color: var(--muted)" />
        <input id="wf-history-search" v-model="query" placeholder="Search chats">
      </label>
      <p v-if="!store.history.length" class="empty">No sessions yet. Replay a recorded run from the new tab.</p>
      <template v-for="group in groups" :key="group.label">
        <span class="eyebrow group">{{ group.label }}</span>
        <button v-for="(item, i) in group.items" :key="item.id" class="history-item hov a-up"
                :class="{ active: item.id === store.currentId }" :style="{ animationDelay: `${i * 0.04}s` }" @click="openItem(item.id)">
          <SiteIcon :host="item.site" :size="28" />
          <span class="history-text">
            <span class="history-title">{{ item.title }}</span>
            <span class="history-meta">{{ siteName(item.site) }} · {{ result(item) }}<template v-if="item.mode === 'replay'"> · replay</template></span>
          </span>
        </button>
      </template>
    </div>

    <!-- chat -->
    <template v-else>
      <div class="thread-scroll" :class="{ welcoming: !session }">
        <div class="thread">
          <div v-if="!session" class="welcome a-up">
            <span class="welcome-title">New chat</span>
            <span class="muted">Watch WebFARM catch failed steps and recover on real websites. Pick a recorded run, or start one from the new tab.</span>
            <button v-for="episode in starters" :key="episode.episode_dir" class="starter hov" @click="store.startReplay(episode.episode_dir, 1)">
              <WfIcon name="play" :size="14" style="color: var(--accent)" />
              <span>{{ episode.goal }}</span>
            </button>
          </div>
          <TransitionGroup v-else-if="ui.details" name="msg" tag="div" class="messages" role="log" aria-live="polite" aria-label="Agent activity, technical details">
            <ThreadItem v-for="msg in session.messages" :key="msg.id" :msg="msg" />
          </TransitionGroup>
          <TransitionGroup v-else name="msg" tag="div" class="messages chat" role="log" aria-live="polite" aria-label="Conversation">
            <ChatMessage v-for="block in blocks" :key="block.id" :block="block" />
          </TransitionGroup>
          <div v-if="working && session?.thinking" class="thinking">
            <span class="dots"><span class="a-dot" /><span class="a-dot" style="animation-delay: .15s" /><span class="a-dot" style="animation-delay: .3s" /></span>
            <span class="a-shimmer">{{ session.thinking.label }}</span>
          </div>
        </div>
      </div>

      <ChatComposer :working="working" />
    </template>
  </aside>
</template>

<style scoped>
.side { display: flex; flex-direction: column; overflow: hidden; border: none; border-left: 1px solid var(--line); border-radius: 0; backdrop-filter: blur(28px); -webkit-backdrop-filter: blur(28px); }
.head { display: flex; align-items: center; gap: 8px; padding: 12px 12px 12px 14px; border-bottom: 1px solid var(--line); }
.avatar-wrap { display: flex; border-radius: 11px; }
.titles { display: flex; flex-direction: column; flex: 1; min-width: 0; }
.title { font-size: 14px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.grow { flex: 1; font-size: 15px; }
.subtitle { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.history { flex: 1; min-height: 0; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 4px; }
.search { display: flex; align-items: center; gap: 8px; height: 40px; padding: 0 12px; margin-bottom: 6px; border-radius: 12px; }
.search input { flex: 1; min-width: 0; background: transparent; border: none; outline: none; color: var(--text); font-size: 13px; }
.group { padding: 10px 8px 4px; }
.history-item { display: flex; align-items: center; gap: 10px; width: 100%; min-height: 52px; padding: 8px 10px; border-radius: 12px; border: 1px solid transparent; background: transparent; color: var(--text); text-align: left; cursor: pointer; }
.history-item.active { border-color: var(--line2); background: var(--chip); }
.history-text { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 2px; }
.history-title { font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.history-meta { font-size: 12px; color: var(--muted); }
.empty { color: var(--muted); font-size: 13px; padding: 8px; }
.thread-scroll { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column-reverse; }
.thread-scroll.welcoming { flex-direction: column; justify-content: center; }
.thread { display: flex; flex-direction: column; gap: 12px; padding: 16px 14px; }
.messages { display: flex; flex-direction: column; gap: 12px; }
.welcome { display: flex; flex-direction: column; gap: 12px; font-size: 14px; line-height: 1.55; }
.welcome-title { font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }
.muted { color: var(--muted); }
.starter { display: flex; align-items: center; gap: 10px; min-height: 44px; padding: 10px 12px; border-radius: 14px; border: 1px solid var(--line); background: var(--chip); color: var(--text); font-size: 13px; font-weight: 500; text-align: left; cursor: pointer; }
.thinking { display: flex; align-items: center; gap: 10px; padding: 4px 2px; font-size: 13px; font-weight: 600; }
.dots { display: flex; gap: 4px; }
.dots span { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
.messages.chat { gap: 14px; }
</style>
