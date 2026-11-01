<script setup lang="ts">
// The agent's tab, shown edge to edge like a normal browser viewport.
// Replay: recorded screenshots at their real size ratio; live (Phase C): screencast frames sized to this area.
const store = useSessions()
const api = useApi()
const session = computed(() => store.current)
const state = computed(() => session.value?.status.state ?? 'idle')
const working = computed(() => ['running', 'recovering'].includes(state.value))
const src = computed(() => {
  const s = session.value
  return s?.frame?.image != null ? api.frameUrl(s.id, s.frame.image) : null
})
const ratio = computed(() => {
  const f = session.value?.frame
  return f ? `${f.width} / ${f.height}` : '16 / 9'
})
// A scroll moves the new page in from the scroll direction; anything else cross-fades.
const frameTransition = computed(() => {
  const a = session.value?.action
  if (a?.type === 'SCROLL') return a.scroll?.direction === 'up' ? 'pg-up' : 'pg-down'
  return 'fade'
})

// Keep the agent's hand in view when the page is taller than the area.
const scroller = ref<HTMLElement | null>(null)
watch(() => session.value?.cursor, (cursor) => {
  const el = scroller.value
  if (!cursor || !el) return
  const f = session.value?.frame
  const screenHeight = el.clientWidth * ((f?.height ?? 9) / (f?.width ?? 16))
  const y = cursor.y * screenHeight
  if (y < el.scrollTop + 40 || y > el.scrollTop + el.clientHeight - 80) {
    el.scrollTo({ top: Math.max(0, y - el.clientHeight / 2), behavior: 'smooth' })
  }
})
</script>

<template>
  <section class="view" :class="{ working, recovering: state === 'recovering' }" aria-label="Agent tab">
    <div v-if="working" class="bar" aria-hidden="true"><div class="a-bar" /></div>

    <div ref="scroller" class="scroller">
      <div v-if="src" class="screen" :style="{ aspectRatio: ratio }">
        <Transition :name="frameTransition">
          <img :key="src" :src="src" class="shot" :alt="`Screenshot of ${session?.frame?.url ?? 'the page'}`">
        </Transition>
        <div v-if="working && session?.thinking?.stage === 'reading'" class="scan a-scan" aria-hidden="true" />
        <AgentCursor :action="session?.action ?? null" :cursor="session?.cursor ?? null" :working="working" />
      </div>
      <div v-else class="placeholder">
        <AppLogo :size="48" :radius="15" class="a-float" />
        <span>{{ session ? 'Waiting for the first screenshot…' : 'No session' }}</span>
      </div>
    </div>

    <div class="edge" aria-hidden="true" />

    <div v-if="working || state === 'paused'" class="agent-pill a-up">
      <span class="dot" :class="{ 'a-pulse': working }" />
      <span class="grow">{{ state === 'paused' ? 'Paused' : session?.mode === 'replay' ? 'Replaying a recorded run' : 'Agent is browsing' }}</span>
      <button @click="store.control(state === 'paused' ? 'resume' : 'pause')">{{ state === 'paused' ? 'Resume' : 'Pause' }}</button>
    </div>

    <div v-if="state === 'recovering' && session?.failure" class="fail-label a-shake mono">
      <WfIcon name="x" :size="13" :stroke="2.4" />
      {{ session.failure.label }}<template v-if="session.failure.pFailure != null"> · P(failure) {{ percent(session.failure.pFailure) }}</template>
    </div>

    <div v-if="session?.choice" :key="session.choice.label" class="choice a-pop">
      <span class="mono num">{{ session.choice.n }}</span>
      <span class="choice-text">{{ session.choice.label }}</span>
      <span class="badge">agent chose</span>
    </div>

    <div v-if="session?.finished" class="result a-pop" :class="{ ok: session.completion }">
      <WfIcon :name="session.completion ? 'check' : 'x'" :size="14" :stroke="2.6" />
      {{ session.completion ? 'Task complete' : 'Not finished' }}
    </div>
  </section>
</template>

<style scoped>
.view { position: relative; flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; background: #fff; overflow: hidden; }
.scroller { flex: 1; min-height: 0; overflow-y: auto; overflow-x: hidden; background: #fff; }
.screen { position: relative; width: 100%; overflow: hidden; }
.shot { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.placeholder { height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 14px; color: #5E667A; font-size: 14px; background: var(--bg); }
.edge { position: absolute; inset: 0; pointer-events: none; z-index: 7; transition: box-shadow 0.5s ease; }
.working .edge { box-shadow: inset 0 0 0 2px #8F7BFF, inset 0 0 60px rgba(124, 92, 255, 0.35); }
.recovering .edge { box-shadow: inset 0 0 0 2px #F28A2E, inset 0 0 70px rgba(242, 138, 46, 0.35); }
.bar { position: absolute; z-index: 8; left: 0; right: 0; top: 0; height: 3px; overflow: hidden; background: rgba(124, 92, 255, 0.15); }
.bar div { width: 30%; height: 100%; background: linear-gradient(90deg, transparent, #8F7BFF, #D63A97, transparent); }
.scan { position: absolute; z-index: 4; left: 0; right: 0; top: 0; height: 120px; pointer-events: none; background: linear-gradient(180deg, rgba(143,123,255,0) 0%, rgba(143,123,255,0.16) 70%, rgba(143,123,255,0.55) 100%); border-bottom: 1px solid rgba(143,123,255,0.8); }
.fail-label { position: absolute; z-index: 8; left: 16px; bottom: 16px; max-width: calc(100% - 32px); display: flex; align-items: center; gap: 8px; background: #2A1705; color: #FFD7A6; font-size: 12px; padding: 7px 11px; border-radius: 8px; box-shadow: 0 8px 24px rgba(0,0,0,0.25); }
.choice { position: absolute; z-index: 8; left: 16px; right: 16px; bottom: 56px; display: flex; align-items: center; gap: 10px; padding: 10px 12px; border-radius: 12px; background: rgba(16,14,30,0.9); color: #EEEAFE; border: 1px solid #8F7BFF; box-shadow: 0 0 30px rgba(124,92,255,0.45); font-size: 13px; }
.choice .num { color: #A194FF; }
.choice-text { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.badge { font-size: 11px; font-weight: 700; color: #0B0A14; background: #A194FF; border-radius: 6px; padding: 2px 7px; }
.result { position: absolute; z-index: 8; right: 16px; top: 16px; display: flex; align-items: center; gap: 6px; padding: 7px 12px; border-radius: 999px; background: #2A1705; color: #FFD7A6; font-size: 13px; font-weight: 700; box-shadow: 0 8px 24px rgba(0,0,0,0.25); }
.result.ok { background: #1B1638; color: #DCD6FF; }
/* top-right, clear of the page's own header; the result badge takes this corner once finished */
.agent-pill { position: absolute; z-index: 8; right: 14px; top: 12px; display: flex; align-items: center; gap: 10px; padding: 6px 6px 6px 14px; border-radius: 999px; background: rgba(16,14,30,0.86); backdrop-filter: blur(16px); color: #EEEAFE; font-size: 13px; font-weight: 500; white-space: nowrap; box-shadow: 0 10px 30px rgba(0,0,0,0.3); }
.agent-pill .dot { width: 8px; height: 8px; border-radius: 50%; background: #A194FF; }
.agent-pill button { height: 30px; padding: 0 12px; border-radius: 999px; border: none; background: #fff; color: #141225; font-size: 12px; font-weight: 700; cursor: pointer; }
.grow { flex: 1; }
@media (max-width: 760px) {
  .agent-pill { left: 10px; right: 10px; top: auto; bottom: 10px; font-size: 12px; }
  .agent-pill .grow { overflow: hidden; text-overflow: ellipsis; }
  .choice { bottom: 100px; left: 10px; right: 10px; }
  .fail-label { left: 10px; bottom: 56px; max-width: calc(100% - 20px); }
}
</style>
