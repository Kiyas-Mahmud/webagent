export function hostOf(url?: string | null): string | null {
  if (!url) return null
  try { return new URL(url).hostname } catch { return null }
}

/** "en.wikipedia.org" -> "wikipedia.org" for labels and letter tiles. */
export function siteName(host?: string | null): string {
  if (!host) return ''
  return host.replace(/^(www|en|m)\./, '')
}

export function percent(p?: number | null): string {
  return p == null ? '—' : p.toFixed(2)
}

export function duration(seconds?: number | null): string {
  if (seconds == null) return ''
  return seconds < 90 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`
}

export function dayGroup(epochSeconds: number, now = Date.now()): string {
  const day = (t: number) => new Date(t).toDateString()
  const t = epochSeconds * 1000
  if (day(t) === day(now)) return 'Today'
  if (day(t) === day(now - 86_400_000)) return 'Yesterday'
  if (now - t < 7 * 86_400_000) return 'This week'
  return 'Earlier'
}

const STOP_REASONS: Record<string, string> = {
  environment_terminal: 'reached the target page',
  agent_done: 'agent said done',
  budget: 'step limit reached',
  native_max_failures: 'too many invalid outputs',
  wall_clock: 'time limit reached',
  user_stop: 'stopped by you',
}
export const stopReason = (reason?: string | null) => (reason ? STOP_REASONS[reason] ?? reason.replace(/_/g, ' ') : '')
