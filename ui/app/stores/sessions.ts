import type { SessionState, WfEvent } from '~/utils/reduce'

export interface HistoryItem {
  id: string; title: string; site: string | null; mode: string; source: string | null
  created_at: number; finished_at: number | null; completion: boolean | null; stop_reason: string | null; steps: number | null
}
export interface Episode {
  episode_dir: string; run: string; episode_id: string; system: string; goal: string
  completion: boolean; steps: number; recovery_attempts: number; start_url: string | null; site: string | null
}

export const useSessions = defineStore('sessions', () => {
  const api = useApi()
  const ui = useUi()

  const sessions = reactive<Record<string, SessionState>>({})
  const currentId = ref<string | null>(null)
  const history = ref<HistoryItem[]>([])
  const episodes = ref<Episode[]>([])
  const health = ref<{ live: boolean; replay: boolean; version: string } | null>(null)
  const connected = ref(false)
  const connectionLost = ref(false)
  const episodesLoaded = ref(false)
  const missing = ref<string | null>(null)

  const current = computed(() => (currentId.value ? sessions[currentId.value] ?? null : null))
  /** Recorded WebFARM rescues worth watching: system C, completed, with at least one recovery; final run first. */
  const featured = computed(() => {
    const seen = new Set<string>()
    return [...episodes.value]
      .filter((e) => e.system === 'C' && e.completion && e.recovery_attempts > 0)
      .sort((a, b) => Number(b.run === 'web-v3') - Number(a.run === 'web-v3'))
      .filter((e) => (seen.has(e.goal) ? false : (seen.add(e.goal), true)))
  })
  const active = computed(() => !!current.value && !current.value.finished && current.value.status.state !== 'idle')

  let socket: WebSocket | null = null
  let retry = 0
  let pendingReplay = false
  const outbox: object[] = []
  const subscribed = new Set<string>()

  function ensure(id: string) {
    if (!sessions[id]) sessions[id] = emptySession(id)
    return sessions[id]!
  }

  function connect() {
    if (socket && socket.readyState <= WebSocket.OPEN) return
    socket = new WebSocket(api.wsUrl())
    socket.onopen = () => {
      connected.value = true
      connectionLost.value = false
      retry = 0
      for (const id of subscribed) socket!.send(JSON.stringify({ cmd: 'subscribe', session_id: id }))
      while (outbox.length) socket!.send(JSON.stringify(outbox.shift()))
    }
    socket.onclose = (event) => {
      connected.value = false
      socket = null
      if (event.code === 4401) {
        ui.needToken = true
        return
      }
      connectionLost.value = true
      setTimeout(connect, Math.min(8000, 500 * 2 ** retry++))
    }
    socket.onmessage = (message) => handle(JSON.parse(message.data))
  }

  function send(command: object) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(command))
    else { outbox.push(command); connect() }
  }

  function handle(event: WfEvent) {
    if (event.type === 'hello') return
    if (event.type === 'error' && (!event.session_id || !sessions[event.session_id])) {
      pendingReplay = false
      ui.toast(event.message)
      return
    }
    apply(ensure(event.session_id), event)
    if (event.type === 'session.started' && pendingReplay) {
      pendingReplay = false
      subscribed.add(event.session_id)
      currentId.value = event.session_id
      ui.sideView = 'chat'
      navigateTo(`/session/${event.session_id}`)
    }
    if (event.type === 'session.finished') refreshHistory()
  }

  function startReplay(episodeDir: string, speed = 1) {
    pendingReplay = true
    send({ cmd: 'replay', episode_dir: episodeDir, speed })
  }

  /** Show a session: rebuild it from the stored log, then follow it if it is still running. */
  async function open(id: string) {
    currentId.value = id
    missing.value = null
    if (sessions[id]?.finished) return
    try {
      const events = await api.get<WfEvent[]>(`/api/sessions/${id}/events`)
      const state = ensure(id)
      for (const event of events) apply(state, event)
      if (!state.finished) {
        subscribed.add(id)
        send({ cmd: 'subscribe', session_id: id })
      }
    } catch (error: any) {
      if (/unknown session/i.test(error.message)) missing.value = id
      else ui.toast(`Could not open the session: ${error.message}`)
    }
  }

  function control(command: 'pause' | 'resume' | 'stop') {
    if (currentId.value) send({ cmd: command, session_id: currentId.value })
  }

  async function refreshHistory(query = '') {
    try {
      history.value = await api.get<HistoryItem[]>('/api/sessions' + (query ? `?query=${encodeURIComponent(query)}` : ''))
    } catch (error: any) { ui.toast(error.message) }
  }

  async function loadEpisodes() {
    try { episodes.value = await api.get<Episode[]>('/api/replay/episodes') } catch (error: any) { ui.toast(error.message) }
    finally { episodesLoaded.value = true }
  }

  async function loadHealth() {
    try { health.value = await api.get('/api/health') } catch (error: any) { ui.toast(`WebFARM server: ${error.message}`) }
  }

  /** Connect and load the lists; called at start-up and again after a token is entered. */
  function boot() {
    ui.needToken = false
    retry = 0
    connect()
    loadHealth()
    refreshHistory()
    loadEpisodes()
  }

  function newChat() {
    currentId.value = null
    ui.sideOpen = true
    ui.sideView = 'chat'
    navigateTo('/')
  }

  return { sessions, currentId, current, featured, active, history, episodes, episodesLoaded, health, connected, connectionLost, missing,
           connect, boot, startReplay, open, control, refreshHistory, loadEpisodes, loadHealth, newChat }
})
