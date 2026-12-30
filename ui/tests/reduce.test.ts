import { describe, expect, it } from 'vitest'
import { apply, emptySession, reduce, type WfEvent } from '../app/utils/reduce'
import { chatBlocks } from '../app/utils/chat'
import events from './fixtures/marie_curie_events.json'

// Fixture: the server's replay of web-v3 0-wikipedia-wiki-marie-curie-C (src/webfarm_browser/replay.py).
const stream = events as WfEvent[]

describe('reduce (Marie Curie rescue)', () => {
  const s = reduce('mc', stream)

  it('ends complete and idle', () => {
    expect(s.finished).toBe(true)
    expect(s.completion).toBe(true)
    expect(s.status.state).toBe('done')
    expect(s.thinking).toBeNull()
    expect(s.failure).toBeNull()
    expect(s.lastSeq).toBe(stream.length - 1)
    expect(s.frame?.url).toBe('https://en.wikipedia.org/wiki/Marie_Curie')
  })

  it('attaches the P1 verdict to each step', () => {
    const steps = s.messages.filter((m) => m.kind === 'step') as any[]
    expect(steps.map((m) => [m.step, m.outcome])).toEqual([[0, 'SUCCESS'], [1, 'FAILURE'], [2, 'FAILURE'], [3, 'SUCCESS']])
    expect(steps[1].pFailure).toBeCloseTo(0.99976, 4)
    expect(steps[1].gate).toBe('triggered')
    expect(steps.map((m) => m.recovery)).toEqual([false, false, true, true])
  })

  it('puts options on the open recovery card and follow-ups on their own card', () => {
    const cards = s.messages.filter((m) => m.kind === 'recovery') as any[]
    expect(cards.map((c) => [c.text !== null, c.options.length, c.chosen])).toEqual([[true, 5, 4], [true, 1, 1], [false, 3, 0]])
    expect(cards[0].pFailure).toBeCloseTo(0.99976, 4)
    expect(cards[0].options[0].url).toContain('Special%3ASearch')
  })

  it('keeps the message order of the run', () => {
    const kinds = s.messages.map((m) => m.kind)
    expect(kinds[0]).toBe('user')
    expect(kinds.indexOf('memory')).toBeLessThan(kinds.indexOf('recovery'))
    expect(kinds.filter((k) => k === 'memoryWritten')).toHaveLength(1)
    expect(kinds[kinds.length - 1]).toBe('finished')
  })

  it('ignores events it has already seen (reconnect backlog)', () => {
    const state = emptySession('mc')
    for (const e of stream.slice(0, 20)) apply(state, e)
    const before = state.messages.length
    for (const e of stream.slice(0, 20)) apply(state, e)
    expect(state.messages.length).toBe(before)
    for (const e of stream.slice(20)) apply(state, e)
    expect(state.messages).toEqual(s.messages)
  })

  it('shows the failure only while recovering', () => {
    const state = emptySession('mc')
    const failureAt = stream.findIndex((e) => e.type === 'status' && e.state === 'recovering')
    for (const e of stream.slice(0, failureAt + 1)) apply(state, e)
    expect(state.failure?.label).toBe('click <span>')
    const resumedAt = stream.findIndex((e, i) => i > failureAt && e.type === 'status' && e.state === 'running')
    for (const e of stream.slice(failureAt + 1, resumedAt + 1)) apply(state, e)
    expect(state.failure).toBeNull()
  })

  it('tracks the agent cursor from recorded click and typing positions', () => {
    const state = emptySession('mc')
    const at = (step: number) => stream.findIndex((e) => e.type === 'step.executed' && e.step === step)
    for (const e of stream.slice(0, at(0) + 1)) apply(state, e)
    expect(state.action?.type).toBe('TYPE')
    expect(state.cursor?.kind).toBe('input')
    expect(state.cursor?.x).toBeCloseTo(468.1484375 / 1280, 4)
    expect(state.action?.box).toEqual([0.207813, 0.023611, 0.315857, 0.044444])
    for (const e of stream.slice(at(0) + 1, at(1) + 1)) apply(state, e)
    expect(state.cursor).toEqual({ x: 0.2125, y: expect.closeTo(33 / 720, 4), kind: 'click' })
    const failedAt = stream.findIndex((e) => e.type === 'assessment' && e.step === 1)
    for (const e of stream.slice(at(1) + 1, failedAt + 1)) apply(state, e)
    expect(state.action?.outcome).toBe('FAILURE')
    for (const e of stream.slice(failedAt + 1, at(3) + 1)) apply(state, e)
    expect(state.action?.key).toBe('Enter')
    expect(state.cursor?.kind).toBe('input')            // Enter has no position: the hand stays put
    expect(s.frame).toMatchObject({ width: 1280, height: 720 })
  })
})

describe('chat view (Marie Curie rescue)', () => {
  const blocks = chatBlocks(reduce('mc', stream).messages)

  it('reads as a short conversation', () => {
    expect(blocks.map((b) => (b.kind === 'agent' ? `${b.text} [${b.status}]` : b.kind === 'user' ? `user: ${b.text}` : `done: ${b.completion}`))).toEqual([
      'user: Search Wikipedia for "Marie Curie" and open her article.',
      "Type 'Marie Curie' into the search bar. [ok]",
      'Click the search button to initiate the search for Marie Curie. [fail]',
      "That didn't work — I've seen this page before. Trying: Search this site for 'Marie Curie' [fail]",
      "That didn't work. Trying: Press Enter to submit the search [ok]",
      'done: true',
    ])
  })

  it('keeps errors and machinery out of the chat', () => {
    const text = JSON.stringify(blocks)
    expect(text).not.toMatch(/Invalid model output|P\(store\)|similarity|FAILURE MONITOR/)
  })
})

describe('chat view details', () => {
  it('says a repeated sentence once', () => {
    const msgs: any[] = [
      { id: '1', kind: 'agent', text: 'No further actions are needed.' },
      { id: '2', kind: 'step', step: 0, label: 'click', actionType: 'CLICK', status: 'executed', recovery: false, outcome: 'SUCCESS', pFailure: 0.1, gate: 'none' },
      { id: '3', kind: 'agent', text: 'No further actions are needed.' },
      { id: '4', kind: 'agent', text: 'Visited the page.' },
    ]
    expect(chatBlocks(msgs).map((b: any) => b.text)).toEqual(['No further actions are needed.', 'Visited the page.'])
  })

  it('does not echo the task back', () => {
    const msgs: any[] = [
      { id: '1', kind: 'user', text: 'Search for Marie Curie and open her article.' },
      { id: '2', kind: 'agent', text: 'Search for Marie Curie and open her article.' },
      { id: '3', kind: 'agent', text: 'Click the search button.' },
    ]
    expect(chatBlocks(msgs).map((b: any) => b.kind)).toEqual(['user', 'agent'])
  })
})
