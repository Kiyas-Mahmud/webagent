export default defineNuxtPlugin(() => {
  const api = useApi()
  const ui = useUi()
  api.init()
  ui.init()
  if (api.token.value) useSessions().boot()
  else ui.needToken = true
})
