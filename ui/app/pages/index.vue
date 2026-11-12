<script setup lang="ts">
const store = useSessions()
const ui = useUi()
const speed = ref(2)
const text = ref('')
const showAll = ref(false)
const filter = ref('')

function submit() {
  if (!text.value.trim()) return
  ui.toast(store.health?.live ? 'Starting live tasks comes with Phase C.'
                              : 'Live tasks need the agent backend (Phase C). Replay a recorded run below.')
}

const allRuns = computed(() => {
  const q = filter.value.toLowerCase()
  return store.episodes.filter((e) => !q || e.goal.toLowerCase().includes(q) || (e.site ?? '').includes(q) || e.run.includes(q))
})
const counts = computed(() => ({
  withFarm: store.episodes.filter((e) => e.system === 'C').length,
  rescues: store.featured.length,
}))
const last = computed(() => store.history[0])
</script>

<template>
  <div class="home">
    <div class="hero">
      <AppLogo :size="56" :radius="18" class="a-float logo" />
      <h1 class="a-up" style="animation-delay: .05s">Hi there, I'm <span class="accent">WebFARM</span></h1>
      <p class="a-up" style="animation-delay: .15s">Your browser agent. I act on real websites, check every step, and recover when I get stuck.</p>
    </div>

    <form class="prompt ring on a-up" style="animation-delay: .25s" @submit.prevent="submit">
      <div class="prompt-inner">
        <label class="field">
          <span class="sr">Ask anything or give the agent a task</span>
          <textarea v-model="text" :placeholder="`Ask ${MODEL.name} anything, or give it a task on the web…`" @keydown.enter.exact.prevent="submit" />
        </label>
        <div class="prompt-bar">
          <span class="chip tag model-tag" :title="MODEL.detail"><WfIcon name="shieldCheck" :size="13" />{{ MODEL.name }}</span>
          <span class="chip tag hide-sm"><WfIcon name="shield" :size="13" />WebFARM on</span>
          <span style="flex: 1" />
          <button type="submit" class="send-btn lift" aria-label="Run task" style="width: 40px; height: 40px"><WfIcon name="send" :size="18" :stroke="2.4" /></button>
        </div>
      </div>
    </form>

    <section class="runs a-up" style="animation-delay: .35s" aria-labelledby="runs-title">
      <div class="runs-head">
        <h2 id="runs-title" class="eyebrow">Watch WebFARM recover · recorded runs</h2>
        <span style="flex: 1" />
        <label class="speed">
          <span class="sr">Replay speed</span>
          <select v-model.number="speed" class="chip">
            <option :value="1">1×</option><option :value="2">2×</option><option :value="4">4×</option>
          </select>
        </label>
      </div>
      <div class="cards" :aria-busy="!store.episodesLoaded">
        <template v-if="!store.episodesLoaded">
          <div v-for="n in 6" :key="n" class="skeleton" style="min-height: 120px" />
        </template>
        <button v-for="(episode, i) in store.featured.slice(0, 6)" :key="episode.episode_dir" class="card glass hov a-up"
                :style="{ animationDelay: `${0.4 + i * 0.06}s` }" @click="store.startReplay(episode.episode_dir, speed)">
          <span class="card-top">
            <SiteIcon :host="episode.site" :size="22" />
            <span class="card-site">{{ siteName(episode.site) }}</span>
            <WfIcon name="play" :size="14" class="play" />
          </span>
          <span class="card-goal">{{ episode.goal }}</span>
          <span class="card-meta">{{ episode.steps }} steps · {{ episode.recovery_attempts }} recover{{ episode.recovery_attempts === 1 ? 'y' : 'ies' }} · {{ episode.run }}</span>
        </button>
      </div>
      <button class="link" @click="showAll = !showAll">{{ showAll ? 'Hide' : 'Browse' }} all recorded runs ({{ store.episodes.length }})</button>
      <div v-if="showAll" class="all glass a-up">
        <label class="search chip">
          <span class="sr">Filter runs</span>
          <WfIcon name="search" :size="14" style="color: var(--muted)" />
          <input v-model="filter" placeholder="Filter by goal, site or run">
        </label>
        <div class="all-list">
          <button v-for="episode in allRuns" :key="episode.episode_dir" class="all-item hov" @click="store.startReplay(episode.episode_dir, speed)">
            <SiteIcon :host="episode.site" :size="20" />
            <span class="all-goal">{{ episode.goal }}</span>
            <span class="mono small">{{ episode.system === 'C' ? 'WebFARM' : 'baseline' }}</span>
            <span class="small" :style="{ color: episode.completion ? 'var(--ok)' : 'var(--warn)' }">{{ episode.completion ? 'done' : 'not done' }}</span>
            <span class="mono small faint">{{ episode.run }}</span>
          </button>
        </div>
      </div>
    </section>

    <section class="widgets">
      <NuxtLink v-if="last" :to="`/session/${last.id}`" class="widget glass hov a-up" style="animation-delay: .5s">
        <span class="eyebrow">Last session</span>
        <span class="w-title">{{ last.title }}</span>
        <span class="w-meta">{{ siteName(last.site) }} · {{ last.completion == null ? 'in progress' : last.completion ? 'done' : stopReason(last.stop_reason) }}</span>
      </NuxtLink>
      <div class="widget glass a-up" style="animation-delay: .56s">
        <span class="eyebrow">Recorded runs</span>
        <span class="w-big mono">{{ counts.withFarm }}</span>
        <span class="w-meta">with WebFARM attached · {{ counts.rescues }} distinct tasks with a recovery</span>
      </div>
      <div class="widget glass a-up" style="animation-delay: .62s">
        <span class="eyebrow">Agent</span>
        <span class="w-title">{{ store.connected ? (store.health?.live ? 'Live agent ready' : 'Replay mode') : 'Server offline' }}</span>
        <span class="w-meta">{{ store.health?.live ? 'Tasks run in a real Chromium tab.' : 'Live browsing arrives with Phase C.' }}</span>
      </div>
    </section>
  </div>
</template>

<style scoped>
.home { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; align-items: center; gap: 26px; padding: 28px 20px 40px; }
/* In a scrolling flex column, overflow:hidden children (the prompt's ring) would shrink to nothing. */
.home > * { flex-shrink: 0; }
.hero { display: flex; flex-direction: column; align-items: center; gap: 12px; text-align: center; }
.logo { box-shadow: var(--shadow); }
h1 { margin: 0; font-size: clamp(30px, 4vw, 46px); line-height: 1.1; font-weight: 700; letter-spacing: -0.03em; }
.accent { color: var(--accent); }
.hero p { margin: 0; font-size: 16px; line-height: 1.55; color: var(--muted); max-width: 540px; }
.prompt { width: 100%; max-width: 720px; border-radius: 23px; box-shadow: var(--shadow); }
.prompt-inner { display: flex; flex-direction: column; gap: 10px; padding: 14px; border-radius: 22px; background: var(--solid); }
.field { display: flex; }
.field textarea { flex: 1; min-height: 64px; resize: none; padding: 6px; background: transparent; border: none; outline: none; color: var(--text); font-size: 16px; line-height: 1.5; }
.prompt-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.tag { display: inline-flex; align-items: center; gap: 6px; height: 32px; padding: 0 12px; border-radius: 10px; font-size: 13px; font-weight: 500; }
.model-tag { font-weight: 700; letter-spacing: 0.04em; }
.runs { width: 100%; max-width: 900px; display: flex; flex-direction: column; gap: 12px; }
.runs-head { display: flex; align-items: center; gap: 10px; }
.runs-head h2 { margin: 0; }
.speed select { height: 32px; padding: 0 8px; border-radius: 10px; color: var(--text); font-size: 13px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }
.card { display: flex; flex-direction: column; gap: 8px; padding: 14px; border-radius: 18px; color: var(--text); text-align: left; cursor: pointer; min-height: 120px; }
.card-top { display: flex; align-items: center; gap: 8px; }
.card-site { flex: 1; font-size: 12px; color: var(--muted); font-weight: 600; }
.play { color: var(--accent); }
.card-goal { font-size: 14px; font-weight: 600; line-height: 1.4; flex: 1; }
.card-meta { font-size: 12px; color: var(--muted); }
.link { align-self: center; background: none; border: none; color: var(--accent); font-size: 13px; font-weight: 600; cursor: pointer; padding: 6px; }
.all { border-radius: 18px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
.search { display: flex; align-items: center; gap: 8px; height: 40px; padding: 0 12px; border-radius: 12px; }
.search input { flex: 1; min-width: 0; background: transparent; border: none; outline: none; color: var(--text); font-size: 13px; }
.all-list { max-height: 320px; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
.all-item { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 10px; border: none; background: transparent; color: var(--text); text-align: left; cursor: pointer; font-size: 13px; }
.all-goal { flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.small { font-size: 11px; }
.faint { color: var(--faint); }
.widgets { width: 100%; max-width: 900px; display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
.widget { display: flex; flex-direction: column; gap: 8px; padding: 14px; border-radius: 18px; min-height: 110px; text-decoration: none; color: var(--text); }
.w-title { font-size: 14px; font-weight: 600; line-height: 1.4; }
.w-big { font-size: 30px; font-weight: 500; color: var(--accent); }
.w-meta { font-size: 12px; color: var(--muted); line-height: 1.45; }
</style>
