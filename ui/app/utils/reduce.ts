// Turns the server's event stream (docs/WEBFARM_BROWSER_PLAN.md §5) into what the UI shows.
// Pure and order-driven: live, replay and an opened history entry all go through apply().

export interface WfEvent { type: string; session_id: string; seq: number; ts: number; [key: string]: any }
export interface Option { n: number; label: string; url: string | null }
/** Normalised (0..1) position on the page viewport. */
export interface Pointer { x: number; y: number; kind?: 'click' | 'input' }
/** The agent's latest executed action, for the cursor and page overlays. */
export interface AgentAction {
  step: number; type: string; label: string; value: string | null; pointer: Pointer | null
  box: [number, number, number, number] | null; scroll: { direction: 'up' | 'down'; pages: number | null } | null
  key: string | null; outcome: string | null
}

export type Msg =
  | { id: string; kind: 'user'; text: string }
  | { id: string; kind: 'agent'; text: string }
  | { id: string; kind: 'step'; step: number; label: string; actionType: string; status: string; recovery: boolean;
      outcome: string | null; pFailure: number | null; gate: string | null }
  | { id: string; kind: 'noop'; step: number; reason: string }
  | { id: string; kind: 'memory'; step: number; examples: any[] }
  | { id: string; kind: 'recovery'; step: number; text: string | null; facts: Record<string, any>; pFailure: number | null;
      options: Option[]; chosen: number | null }
  | { id: string; kind: 'guard'; step: number; reason: string; attempt: number }
  | { id: string; kind: 'memoryWritten'; memoryId: string; page: string; resolved: boolean; storeProbability: number }
  | { id: string; kind: 'finished'; completion: boolean; stopReason: string; steps: number | null;
      elapsed: number | null; counters: Record<string, number> }
  | { id: string; kind: 'error'; text: string }

export interface SessionState {
  id: string
  goal: string
  startUrl: string | null
  site: string | null
  mode: string
  source: string | null
  status: { state: string; label: string }
  thinking: { stage: string; label: string } | null
  frame: { sequence: number; url: string | null; image: number | null; width: number; height: number } | null
  action: AgentAction | null
  cursor: Pointer | null
  messages: Msg[]
  lastSeq: number
  finished: boolean
  completion: boolean | null
  lastStep: Extract<Msg, { kind: 'step' }> | null
  failure: { label: string; pFailure: number | null } | null
  choice: Option | null
  scrolling: boolean
}

export function emptySession(id: string): SessionState {
  return {
    id, goal: '', startUrl: null, site: null, mode: 'replay', source: null,
    status: { state: 'idle', label: 'Agent ready' }, thinking: null, frame: null, messages: [],
    action: null, cursor: null, lastSeq: -1, finished: false, completion: null, lastStep: null, failure: null, choice: null, scrolling: false,
  }
}

const ACTIVE = new Set(['running', 'recovering'])

function lastIndex<T>(items: T[], test: (item: T) => boolean): number {
  for (let i = items.length - 1; i >= 0; i--) if (test(items[i]!)) return i
  return -1
}

export function apply(s: SessionState, e: WfEvent): SessionState {
  if (e.seq <= s.lastSeq) return s // duplicate after a reconnect
  s.lastSeq = e.seq
  const id = `${e.session_id}:${e.seq}`
  const push = (m: any) => s.messages.push({ id, ...m })

  switch (e.type) {
    case 'session.started':
      Object.assign(s, { goal: e.goal, startUrl: e.start_url, site: e.site ?? null, mode: e.mode, source: e.source })
      push({ kind: 'user', text: e.goal })
      break
    case 'status':
      s.status = { state: e.state, label: e.label }
      if (!ACTIVE.has(e.state)) s.thinking = null
      if (e.state === 'running') s.failure = null
      break
    case 'thinking':
      s.thinking = { stage: e.stage, label: e.label }
      if (e.stage === 'reading') s.choice = null
      break
    case 'agent.message':
      push({ kind: 'agent', text: e.text })
      break
    case 'step.executed': {
      push({ kind: 'step', step: e.step, label: e.label, actionType: e.action_type, status: e.status,
             recovery: e.recovery, outcome: null, pFailure: null, gate: null })
      s.lastStep = s.messages[s.messages.length - 1] as any
      s.scrolling = e.action_type === 'SCROLL'
      s.action = { step: e.step, type: e.action_type, label: e.label, value: e.value ?? null, pointer: e.pointer ?? null,
                   box: e.box ?? null, scroll: e.scroll ?? null, key: e.key ?? null, outcome: null }
      if (e.pointer) s.cursor = { x: e.pointer.x, y: e.pointer.y, kind: e.pointer.kind }
      break
    }
    case 'step.noop':
      push({ kind: 'noop', step: e.step, reason: e.reason })
      s.scrolling = false
      break
    case 'frame':
      s.frame = { sequence: e.sequence, url: e.url, image: e.image, width: e.width ?? 1280, height: e.height ?? 720 }
      break
    case 'assessment': {
      const i = lastIndex(s.messages, (m) => m.kind === 'step' && m.step === e.step)
      if (i >= 0) Object.assign(s.messages[i]!, { outcome: e.outcome, pFailure: e.p_failure, gate: e.gate })
      const action = s.action
      if (action && action.step === e.step) action.outcome = e.outcome
      s.scrolling = false
      if (e.gate === 'triggered') {
        const step = i >= 0 ? (s.messages[i] as any) : null
        s.failure = { label: step?.label ?? 'last action', pFailure: e.p_failure }
      }
      break
    }
    case 'memory.hits':
      push({ kind: 'memory', step: e.step, examples: e.examples })
      break
    case 'recovery.note':
      push({ kind: 'recovery', step: e.step, text: e.text, facts: e.facts, pFailure: s.failure?.pFailure ?? null,
             options: [], chosen: null })
      break
    case 'recovery.options': {
      // Options belong to the recovery card opened after the last executed step; otherwise
      // they are a follow-up (e.g. "open a result" after a search) and get their own card.
      const card = lastIndex(s.messages, (m) => m.kind === 'recovery')
      const step = lastIndex(s.messages, (m) => m.kind === 'step')
      const target = s.messages[card] as any
      if (card > step && target && !target.options.length) target.options = e.options
      else push({ kind: 'recovery', step: e.step, text: null, facts: {}, pFailure: null, options: e.options, chosen: null })
      break
    }
    case 'recovery.choice': {
      const card = lastIndex(s.messages, (m) => m.kind === 'recovery' && m.options.length > 0)
      if (card >= 0) {
        const target = s.messages[card] as Extract<Msg, { kind: 'recovery' }>
        target.chosen = e.n
        s.choice = e.n > 0 ? target.options.find((o) => o.n === e.n) ?? null : null
      }
      break
    }
    case 'guard.blocked':
      push({ kind: 'guard', step: e.step, reason: e.reason, attempt: e.attempt })
      break
    case 'memory.written':
      push({ kind: 'memoryWritten', memoryId: e.memory_id, page: e.page, resolved: e.resolved,
             storeProbability: e.store_probability })
      break
    case 'session.finished':
      push({ kind: 'finished', completion: e.completion, stopReason: e.stop_reason, steps: e.steps,
             elapsed: e.elapsed_seconds, counters: e.counters })
      Object.assign(s, { finished: true, completion: e.completion, thinking: null, failure: null, scrolling: false })
      break
    case 'error':
      push({ kind: 'error', text: e.message })
      break
  }
  return s
}

export function reduce(id: string, events: WfEvent[]): SessionState {
  return events.reduce(apply, emptySession(id))
}
