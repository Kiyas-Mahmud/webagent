// REST + WebSocket addresses and the access token (printed by `python -m webfarm_browser`).
// The token arrives once as ?token=… and is kept in localStorage.

export function useApi() {
  const config = useRuntimeConfig()
  const base = (config.public.apiBase as string) || ''
  const token = useState<string>('wf-token', () => '')

  function init() {
    if (!import.meta.client) return
    const url = new URL(window.location.href)
    const fromUrl = url.searchParams.get('token')
    if (fromUrl) {
      localStorage.setItem('wf-token', fromUrl)
      url.searchParams.delete('token')
      window.history.replaceState(window.history.state, '', url.pathname + url.search + url.hash)
    }
    token.value = fromUrl || localStorage.getItem('wf-token') || ''
  }

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await fetch(base + path, {
      ...init,
      headers: { 'x-webfarm-token': token.value, 'content-type': 'application/json', ...(init?.headers || {}) },
    })
    if (!response.ok) {
      if (response.status === 401) useUi().needToken = true
      const detail = await response.json().catch(() => ({}))
      throw new Error(detail?.detail || `${response.status} ${response.statusText}`)
    }
    return response.json() as Promise<T>
  }

  function setToken(value: string) {
    token.value = value.trim()
    localStorage.setItem('wf-token', token.value)
  }

  const get = <T>(path: string) => request<T>(path)
  const post = <T>(path: string, body: unknown) => request<T>(path, { method: 'POST', body: JSON.stringify(body) })

  function wsUrl() {
    const origin = base || window.location.origin
    return origin.replace(/^http/, 'ws') + '/ws?token=' + encodeURIComponent(token.value)
  }

  function frameUrl(sessionId: string, sequence: number) {
    return `${base}/api/sessions/${sessionId}/frames/${sequence}?token=${encodeURIComponent(token.value)}`
  }

  function faviconUrl(host: string) {
    return `${base}/api/favicon?host=${encodeURIComponent(host)}&token=${encodeURIComponent(token.value)}`
  }

  return { token, init, setToken, get, post, wsUrl, frameUrl, faviconUrl }
}
