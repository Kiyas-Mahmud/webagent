export const useUi = defineStore('ui', {
  state: () => ({
    theme: 'dark' as 'dark' | 'light',
    sideOpen: true,
    sideView: 'chat' as 'chat' | 'history',
    toasts: [] as { id: number; text: string }[],
    needToken: false,
    details: false,          // technical log instead of the clean chat
  }),
  actions: {
    init() {
      const saved = localStorage.getItem('wf-theme')
      if (saved === 'dark' || saved === 'light') this.theme = saved
      this.details = localStorage.getItem('wf-details') === '1'
      // Docked on wide screens; on narrow ones the sidebar is a drawer, closed until asked for.
      this.sideOpen = window.innerWidth > 900
    },
    toggleTheme() {
      this.theme = this.theme === 'dark' ? 'light' : 'dark'
      localStorage.setItem('wf-theme', this.theme)
    },
    toggleDetails() {
      this.details = !this.details
      localStorage.setItem('wf-details', this.details ? '1' : '0')
    },
    openHistory() {
      this.sideOpen = true
      this.sideView = this.sideView === 'history' ? 'chat' : 'history'
    },
    toast(text: string) {
      if (this.needToken || this.toasts.some((t) => t.text === text)) return
      const id = Date.now() + Math.random()
      this.toasts.push({ id, text })
      setTimeout(() => { this.toasts = this.toasts.filter((t) => t.id !== id) }, 4500)
    },
  },
})
