// WebFARM Browser UI. SPA: all data comes from the FastAPI server over REST + WebSocket.
// Dev: `npm run dev` with NUXT_PUBLIC_API_BASE=http://127.0.0.1:8000 (server allows the dev origin).
// Production: `npm run generate`; the server serves .output/public on its own origin.
export default defineNuxtConfig({
  compatibilityDate: '2026-11-01',
  ssr: false,
  devtools: { enabled: false },
  modules: ['@pinia/nuxt', '@nuxt/fonts'],
  css: ['~/assets/css/tokens.css', '~/assets/css/motion.css', '~/assets/css/layout.css'],
  fonts: {
    families: [
      { name: 'Plus Jakarta Sans', provider: 'google', weights: [400, 500, 600, 700, 800] },
      { name: 'JetBrains Mono', provider: 'google', weights: [400, 500] },
    ],
  },
  runtimeConfig: { public: { apiBase: '' } },
  app: {
    head: {
      title: 'WebFARM Browser',
      htmlAttrs: { lang: 'en' },
      meta: [{ name: 'viewport', content: 'width=device-width, initial-scale=1' }],
      link: [{ rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' }],
    },
  },
})
