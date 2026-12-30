// The clean chat view of a session: what the agent says, not how the machinery ran.
// Each executed step is folded into the message that announced it (a small ✓ / ✗), a WebFARM
// recovery becomes one plain sentence, and errors, guard blocks, scores and memory writes stay
// out (they remain in the technical "details" view, ThreadItem).
import type { Msg } from './reduce'

export type StepStatus = 'working' | 'ok' | 'fail' | null
export type ChatBlock =
  | { id: string; kind: 'user'; text: string }
  | { id: string; kind: 'agent'; text: string; status: StepStatus; recovery: boolean }
  | { id: string; kind: 'done'; completion: boolean; steps: number | null; elapsed: number | null }

/** "Search this site for 'x' (type it into the search box, then press Enter)" -> "Search this site for 'x'" */
export function cleanOption(label: string): string {
  return label.replace(/\s*\([^()]*\)\s*$/, '').trim()
}

function sentence(text: string): string {
  const t = text.trim()
  return t ? t[0]!.toUpperCase() + t.slice(1) : t
}

export function chatBlocks(messages: Msg[]): ChatBlock[] {
  const blocks: ChatBlock[] = []
  let open: Extract<ChatBlock, { kind: 'agent' }> | null = null   // message still waiting for its step
  let remembered = false

  for (const m of messages) {
    switch (m.kind) {
      case 'user':
        blocks.push({ id: m.id, kind: 'user', text: m.text })
        break
      case 'agent': {
        // The model sometimes repeats the previous line word for word (its own, or the user's task).
        const text = sentence(m.text)
        const last = blocks[blocks.length - 1]
        if ((last?.kind === 'agent' || last?.kind === 'user') && last.text.trim() === text.trim()) break
        open = { id: m.id, kind: 'agent', text, status: null, recovery: false }
        blocks.push(open)
        break
      }
      case 'memory':
        remembered = true
        break
      case 'recovery': {
        const choice = m.chosen && m.chosen > 0 ? m.options.find((o) => o.n === m.chosen) : null
        if (m.text === null) {
          // follow-up options: only worth a line when the agent took one
          if (!choice) break
          open = { id: m.id, kind: 'agent', text: sentence(cleanOption(choice.label)), status: null, recovery: true }
        } else {
          const lead = remembered ? "That didn't work — I've seen this page before." : "That didn't work."
          const text = choice ? `${lead} Trying: ${cleanOption(choice.label)}` : `${lead} Looking for another way.`
          open = { id: m.id, kind: 'agent', text, status: null, recovery: true }
          remembered = false
        }
        blocks.push(open)
        break
      }
      case 'step': {
        const status: StepStatus = m.outcome === 'FAILURE' ? 'fail' : m.outcome ? 'ok' : 'working'
        if (open && open.status === null) {
          open.status = status
        } else {
          blocks.push({ id: m.id, kind: 'agent', text: sentence(m.label), status, recovery: m.recovery })
        }
        open = null
        break
      }
      case 'finished':
        blocks.push({ id: m.id, kind: 'done', completion: m.completion, steps: m.steps, elapsed: m.elapsed })
        open = null
        break
      // noop, guard, memoryWritten, error: technical detail only
    }
  }
  return blocks
}
