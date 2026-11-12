<script setup lang="ts">
// One button, like Claude: send when idle; stop while the agent works (typing a hint turns it
// back into send). Pause/resume stays on the page itself (the pill over the web view).
const props = defineProps<{ working: boolean }>()
const store = useSessions()
const ui = useUi()
const text = ref('')
const stopping = computed(() => props.working && !text.value.trim())

function press() {
  if (stopping.value) {
    store.control('stop')
    return
  }
  if (!text.value.trim()) return
  ui.toast(store.health?.live ? 'Sending tasks and hints to the live agent comes with Phase C.'
                              : 'Live tasks need the agent backend (Phase C). For now, replay a recorded run.')
  text.value = ''
}
</script>

<template>
  <form class="composer" @submit.prevent="press">
    <div class="ring" :class="{ on: props.working }" style="border-radius: 19px">
      <div class="inner">
        <label class="field">
          <span class="sr">Message {{ MODEL.name }}</span>
          <input id="wf-composer" v-model="text" :placeholder="props.working ? 'Add a hint for the agent…' : `Message ${MODEL.name}…`">
        </label>
        <div class="bar">
          <span class="model" :title="MODEL.detail"><WfIcon name="shieldCheck" :size="13" />{{ MODEL.name }}</span>
          <span style="flex: 1" />
          <button type="submit" class="send-btn lift" :class="{ stop: stopping }" :aria-label="stopping ? 'Stop the agent' : 'Send'"
                  :title="stopping ? 'Stop' : 'Send'" :disabled="!stopping && !text.trim()">
            <Transition name="swap" mode="out-in">
              <span v-if="stopping" key="stop" class="stop-square" />
              <WfIcon v-else key="send" name="send" :stroke="2.4" />
            </Transition>
          </button>
        </div>
      </div>
    </div>
  </form>
</template>

<style scoped>
.composer { padding: 12px 14px 14px; }
.inner { display: flex; flex-direction: column; gap: 8px; padding: 10px; border-radius: 18px; background: var(--solid); }
.field { display: flex; }
.field input { flex: 1; min-width: 0; height: 30px; padding: 0 4px; background: transparent; border: none; outline: none; color: var(--text); font-size: 14px; }
.bar { display: flex; align-items: center; gap: 6px; }
.model { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 700; letter-spacing: 0.04em; color: var(--muted); padding: 5px 9px; border-radius: 8px; border: 1px solid var(--line2); }
.send-btn:disabled { opacity: 0.35; cursor: default; transform: none; }
.stop-square { width: 11px; height: 11px; border-radius: 2px; background: currentColor; display: block; }
.swap-enter-active, .swap-leave-active { transition: opacity 0.15s ease, transform 0.15s ease; }
.swap-enter-from, .swap-leave-to { opacity: 0; transform: scale(0.6); }
</style>
