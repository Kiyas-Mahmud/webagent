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
  const health = ref<{ live: boolean; live_state: string; live_error: string | null; max_steps: number | null;
                       replay: boolean; version: string } | null>(null)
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

  // The live browser (one Chromium on the server): its tab state and the newest screen frame.
  const browser = ref({ state: 'off', url: '', title: '', width: 1280, height: 720 })
  const screen = ref<string | null>(null)          // object URL of the newest JPEG frame
  let screenViewers = 0
  /** WARD is running a live task: the browser is the agent's until it stops. */
  const agentDriving = computed(() => Object.values(sessions).some(
    (s) => s.mode === 'live' && !s.finished && s.status.state !== 'idle'))

  let socket: WebSocket | null = null
  let retry = 0
  let pendingReplay = false   // a replay or live task was requested; open it when it starts
  const outbox: object[] = []
  const subscribed = new Set<string>()

  function ensure(id: string) {
    if (!sessions[id]) sessions[id] = emptySession(id)
    return sessions[id]!
  }

  function connect() {
    if (socket && socket.readyState <= WebSocket.OPEN) return
    socket = new WebSocket(api.wsUrl())
    socket.binaryType = 'blob'
    socket.onopen = () => {
      connected.value = true
      connectionLost.value = false
      retry = 0
      for (const id of subscribed) socket!.send(JSON.stringify({ cmd: 'subscribe', session_id: id }))
      if (screenViewers > 0) socket!.send(JSON.stringify({ cmd: 'screen', on: true }))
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
    socket.onmessage = (message) => {
      if (typeof message.data !== 'string') {         // a live screen frame (JPEG)
        const previous = screen.value
        screen.value = URL.createObjectURL(message.data as Blob)
        if (previous) setTimeout(() => URL.revokeObjectURL(previous), 1000)
        return
      }
      handle(JSON.parse(message.data))
    }
  }

  function send(command: object) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(command))
    else { outbox.push(command); connect() }
  }

  function handle(event: WfEvent) {
    if (event.type === 'hello') return
    if (event.type === 'browser') {
      browser.value = { state: event.state, url: event.url, title: event.title, width: event.width, height: event.height }
      return
    }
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

  /** A live-browser view is on screen (ref-counted): stream frames only while someone watches. */
  function watchScreen(on: boolean) {
    screenViewers = Math.max(0, screenViewers + (on ? 1 : -1))
    if ((on && screenViewers === 1) || (!on && screenViewers === 0)) {
      if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ cmd: 'screen', on }))
      else connect()
    }
  }

  /** The user's mouse/keyboard on the live screen. Dropped (not queued) when disconnected. */
  function browserInput(event: Record<string, unknown>) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ cmd: 'input', ...event }))
  }

  /** The live area's size in CSS pixels: the page fills it like a normal browser. */
  function browserResize(width: number, height: number) {
    send({ cmd: 'resize', width: Math.round(width), height: Math.round(height) })
  }

  /** Address bar and history buttons of the live browser. */
  function browserCommand(cmd: 'navigate' | 'back' | 'forward' | 'reload', address?: string) {
    send(address ? { cmd, address } : { cmd })
  }

  /** Start a live task (WARD on the real web). Says why not when WARD is not ready. */
  function startTask(goal: string): boolean {
    const text = goal.trim()
    if (!text) return false
    if (!health.value?.live) {
      ui.toast(liveState.value === 'loading'
        ? `${MODEL.name} is still loading (a few minutes after the server starts). Recorded runs work meanwhile.`
        : `The live agent is off on this server. Recorded runs still work.`)
      return false
    }
    pendingReplay = true
    send({ cmd: 'start', goal: text })
    return true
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

  const liveState = computed(() => health.value?.live_state ?? 'off')
  let healthTimer: ReturnType<typeof setTimeout> | undefined
  async function loadHealth() {
    clearTimeout(healthTimer)
    try { health.value = await api.get('/api/health') } catch (error: any) { ui.toast(`WebFARM server: ${error.message}`) }
    // While WARD loads, check again until it is ready.
    if (health.value?.live_state === 'loading') healthTimer = setTimeout(loadHealth, 5000)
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

  return { browser, screen, agentDriving, watchScreen, browserInput, browserCommand, browserResize,
           sessions, currentId, current, featured, active, history, episodes, episodesLoaded, health, liveState, connected, connectionLost, missing, startTask,
           connect, boot, startReplay, open, control, refreshHistory, loadEpisodes, loadHealth, newChat }
})
