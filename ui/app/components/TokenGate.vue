<script setup lang="ts">
const api = useApi()
const sessions = useSessions()
const value = ref('')
function connect() {
  if (!value.value.trim()) return
  api.setToken(value.value)
  sessions.boot()
}
</script>

<template>
  <div class="gate" role="dialog" aria-modal="true" aria-labelledby="gate-title">
    <form class="card glass a-pop" @submit.prevent="connect">
      <AppLogo :size="48" :radius="15" class="a-float" />
      <h2 id="gate-title">Connect to your WebFARM server</h2>
      <p>Open the address printed by <code>python -m webfarm_browser</code>, or paste its access token here.</p>
      <label class="field chip">
        <span class="sr">Access token</span>
        <input v-model="value" type="password" autocomplete="off" placeholder="Access token" autofocus>
      </label>
      <button type="submit" class="btn primary">Connect</button>
    </form>
  </div>
</template>

<style scoped>
.gate { position: fixed; inset: 0; z-index: 40; display: flex; align-items: center; justify-content: center; padding: 20px; background: rgba(7, 7, 13, 0.55); backdrop-filter: blur(6px); }
.card { width: min(420px, 100%); display: flex; flex-direction: column; align-items: center; gap: 14px; padding: 28px; border-radius: 22px; text-align: center; box-shadow: var(--shadow); }
h2 { margin: 0; font-size: 20px; letter-spacing: -0.01em; }
p { margin: 0; color: var(--muted); font-size: 14px; line-height: 1.55; }
code { font-family: 'JetBrains Mono', monospace; font-size: 12px; }
.field { width: 100%; display: flex; height: 44px; padding: 0 14px; border-radius: 12px; box-sizing: border-box; }
.field input { flex: 1; min-width: 0; background: transparent; border: none; outline: none; color: var(--text); font-size: 14px; }
.btn { width: 100%; justify-content: center; height: 44px; }
</style>
