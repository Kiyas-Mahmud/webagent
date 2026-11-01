<script setup lang="ts">
import type { Msg } from '~/utils/reduce'

const props = defineProps<{ msg: Msg }>()
const m = computed(() => props.msg as any)

const noteSummary = computed(() => {
  const first = (m.value.text || '').split('\n')[0].replace(/^FAILURE MONITOR:\s*/, '')
  return first ? first[0].toUpperCase() + first.slice(1) : ''
})
const factLines = computed(() => {
  const f = m.value.facts || {}
  const lines: string[] = []
  if (f.scroll?.at_bottom) lines.push('At the bottom of the page')
  if (f.field?.value) lines.push(`Unsubmitted text: “${f.field.value}”`)
  if (f.goal_links?.length) lines.push(`${f.goal_links.length} link${f.goal_links.length > 1 ? 's' : ''} match the task`)
  if (f.search_boxes?.length) lines.push('This page has a search box')
  return lines
})
function worked(example: any) {
  const ok = (example.recovery_attempts || []).find((a: any) => a.assessed_outcome === 'SUCCESS')
  if (!ok) return 'nothing worked'
  return ok.value ? `${ok.action_type.toLowerCase().replace('_', ' ')} “${ok.value}”` : ok.action_type.toLowerCase()
}
</script>

<template>
  <!-- user -->
  <div v-if="m.kind === 'user'" class="user">{{ m.text }}</div>

  <!-- agent narration -->
  <div v-else-if="m.kind === 'agent'" class="agent">
    <span class="avatar"><WfIcon name="shield" :size="14" /></span>
    <div class="agent-text">{{ m.text }}</div>
  </div>

  <!-- executed step + P1 verdict -->
  <div v-else-if="m.kind === 'step'" class="row chip" :class="{ fail: m.outcome === 'FAILURE' }">
    <span class="state" :class="m.outcome === 'FAILURE' ? 'bad' : m.outcome ? 'good' : 'wait'">
      <span v-if="!m.outcome" class="spinner" />
      <WfIcon v-else-if="m.outcome === 'FAILURE'" name="x" :size="12" :stroke="3" />
      <svg v-else aria-hidden="true" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path class="a-draw" d="M5 12l5 5 9-10" /></svg>
    </span>
    <span class="label">
      {{ m.label }}
      <span v-if="m.recovery" class="tag">recovery</span>
      <span v-if="m.status !== 'executed'" class="tag warn">not executed</span>
    </span>
    <span class="meta mono" :class="{ warn: m.outcome === 'FAILURE' }">
      step {{ m.step }}<template v-if="m.pFailure != null"> · P {{ percent(m.pFailure) }}</template>
    </span>
  </div>

  <!-- no executed action -->
  <div v-else-if="m.kind === 'noop'" class="row chip muted">
    <span class="state wait"><WfIcon name="ban" :size="12" /></span>
    <span class="label">{{ m.reason === 'done' ? 'Agent finished' : `No action: ${m.reason}` }}</span>
    <span class="meta mono">step {{ m.step }}</span>
  </div>

  <!-- P4 memory hits -->
  <div v-else-if="m.kind === 'memory'" class="card memory a-pop">
    <div class="card-head"><WfIcon name="db" :size="16" style="color: var(--accent)" /><b>I have been stuck here before</b></div>
    <div v-for="(example, i) in m.examples" :key="i" class="memory-item">
      <span class="mono small faint">similarity {{ percent(example.similarity) }} · {{ example.incident_outcome }}</span>
      <span>{{ example.past_task }}</span>
      <span class="small muted">{{ example.failed_action?.action_type?.toLowerCase() }} failed → {{ worked(example) }}</span>
    </div>
  </div>

  <!-- recovery: note + numbered options + the actor's pick -->
  <div v-else-if="m.kind === 'recovery'" class="card recovery" :class="m.text ? 'a-warnglow' : 'a-pop'">
    <div class="card-head">
      <WfIcon :name="m.text ? 'shieldAlert' : 'arrowRight'" :size="16" style="color: var(--warn)" />
      <b>{{ m.text ? 'WebFARM caught a failed step' : 'Follow-up options' }}</b>
      <span v-if="m.pFailure != null" class="mono small warn">{{ percent(m.pFailure) }}</span>
    </div>
    <p v-if="noteSummary" class="muted">{{ noteSummary }}</p>
    <ul v-if="factLines.length" class="facts">
      <li v-for="line in factLines" :key="line">{{ line }}</li>
    </ul>
    <details v-if="m.text" class="told">
      <summary>What the agent was told</summary>
      <pre>{{ m.text }}</pre>
    </details>
    <div v-if="m.options.length" class="options">
      <span class="eyebrow">Recovery options from the page</span>
      <div v-for="(option, i) in m.options" :key="option.n" class="option a-up"
           :class="{ chosen: m.chosen === option.n }" :style="{ animationDelay: `${0.1 + Number(i) * 0.08}s` }">
        <span class="mono num">{{ option.n }}</span>
        <span class="option-label">{{ option.label }}</span>
        <span v-if="m.chosen === option.n" class="badge a-pop">agent chose</span>
      </div>
      <span v-if="m.chosen === 0" class="small muted">The agent chose none of these and decided itself.</span>
    </div>
  </div>

  <!-- repeat guard -->
  <div v-else-if="m.kind === 'guard'" class="row dashed">
    <span class="state wait" style="color: var(--warn)"><WfIcon name="ban" :size="14" /></span>
    <span class="label">Blocked a repeat: {{ m.reason }}</span>
    <span class="meta mono">try {{ m.attempt }}/2</span>
  </div>

  <!-- P4 write -->
  <div v-else-if="m.kind === 'memoryWritten'" class="line a-up">
    <WfIcon name="db" :size="14" />
    Saved to memory for {{ siteName(hostOf(m.page)) }} <span class="mono small faint">P(store) {{ percent(m.storeProbability) }}</span>
  </div>

  <!-- end of session -->
  <div v-else-if="m.kind === 'finished'" class="card done a-pop">
    <div class="card-head">
      <svg aria-hidden="true" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="10" opacity="0.35" />
        <path v-if="m.completion" class="a-draw" d="M7 12.5l3.2 3.2L17 9" />
        <path v-else d="M9 9l6 6M15 9l-6 6" />
      </svg>
      <b>{{ m.completion ? 'Task complete' : 'Not finished' }}</b>
    </div>
    <p class="muted">
      {{ stopReason(m.stopReason) }}<template v-if="m.steps != null"> · {{ m.steps }} steps</template><template v-if="m.elapsed"> · {{ duration(m.elapsed) }}</template>
    </p>
    <div v-if="m.counters && Object.keys(m.counters).length" class="stats">
      <span class="chip stat"><b>{{ m.counters.assessments ?? 0 }}</b> {{ (m.counters.assessments ?? 0) === 1 ? 'check' : 'checks' }}</span>
      <span class="chip stat"><b>{{ m.counters.executed_recoveries ?? 0 }}</b> {{ (m.counters.executed_recoveries ?? 0) === 1 ? 'recovery' : 'recoveries' }}</span>
      <span class="chip stat"><b>{{ m.counters.memory_writes ?? 0 }}</b> {{ (m.counters.memory_writes ?? 0) === 1 ? 'memory' : 'memories' }} saved</span>
    </div>
  </div>

  <div v-else-if="m.kind === 'error'" class="line warn">{{ m.text }}</div>
</template>

<style scoped>
.user { align-self: flex-end; max-width: 85%; padding: 10px 14px; border-radius: 18px 18px 4px 18px; background: var(--accent); color: var(--accentInk); font-size: 14px; font-weight: 500; line-height: 1.5; }
.agent { display: flex; gap: 10px; align-items: flex-start; }
.avatar { width: 26px; height: 26px; border-radius: 8px; flex: none; background: var(--accentSoft); color: var(--accent); display: flex; align-items: center; justify-content: center; }
.agent-text { font-size: 14px; line-height: 1.6; }
.row { display: flex; align-items: center; gap: 10px; padding: 9px 12px; border-radius: 14px; }
.row.fail { border-color: var(--warnLine); }
.row.muted { opacity: 0.8; }
.row.dashed { border: 1px dashed var(--warnLine); }
.state { width: 22px; height: 22px; border-radius: 50%; flex: none; display: flex; align-items: center; justify-content: center; }
.state.good { background: var(--okSoft); color: var(--ok); }
.state.bad { background: var(--warn); color: var(--warnInk); }
.state.wait { color: var(--muted); }
.label { flex: 1; min-width: 0; font-size: 13px; font-weight: 500; overflow-wrap: anywhere; }
.tag { margin-left: 6px; font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 5px; background: var(--accentSoft); color: var(--accent); vertical-align: 1px; }
.tag.warn { background: var(--warnSoft); color: var(--warn); }
.meta { font-size: 11px; color: var(--faint); white-space: nowrap; }
.warn { color: var(--warn); }
.card { display: flex; flex-direction: column; gap: 10px; padding: 14px; border-radius: 18px; font-size: 13px; }
.card p { margin: 0; line-height: 1.55; }
.card-head { display: flex; align-items: center; gap: 8px; font-size: 14px; }
.card-head b { flex: 1; }
.recovery { background: var(--warnSoft); border: 1px solid var(--warnLine); }
.memory { background: var(--accentSoft); border: 1px solid var(--line2); }
.done { background: var(--accentSoft); border: 1px solid var(--line2); }
.memory-item { display: flex; flex-direction: column; gap: 3px; padding: 10px 12px; border-radius: 12px; background: var(--chip); }
.facts { margin: 0; padding-left: 18px; color: var(--muted); line-height: 1.6; }
.told summary { cursor: pointer; color: var(--muted); font-size: 12px; }
.told pre { white-space: pre-wrap; font-family: 'JetBrains Mono', monospace; font-size: 11px; line-height: 1.5; color: var(--muted); background: var(--chip); padding: 10px; border-radius: 10px; margin: 8px 0 0; max-height: 220px; overflow: auto; }
.options { display: flex; flex-direction: column; gap: 6px; }
.option { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 10px; border: 1px solid var(--line); background: var(--chip); transition: background 0.3s ease, border-color 0.3s ease; }
.option.chosen { border-color: var(--accent); background: var(--accentSoft); }
.num { font-size: 12px; color: var(--faint); width: 14px; }
.option.chosen .num { color: var(--accent); }
.option-label { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.badge { font-size: 11px; font-weight: 700; color: var(--accentInk); background: var(--accent); border-radius: 6px; padding: 2px 7px; white-space: nowrap; }
.line { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--muted); }
.stats { display: flex; gap: 6px; flex-wrap: wrap; }
.stat { font-size: 12px; padding: 4px 9px; border-radius: 8px; color: var(--muted); }
.stat b { color: var(--text); }
.small { font-size: 11px; }
.muted { color: var(--muted); }
.faint { color: var(--faint); }
</style>
