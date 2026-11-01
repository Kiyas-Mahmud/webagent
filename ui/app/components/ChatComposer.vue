<script setup lang="ts">
const props = defineProps<{ working: boolean }>()
const store = useSessions()
const ui = useUi()
const text = ref('')

function submit() {
  if (!text.value.trim()) return
  ui.toast(store.health?.live
    ? 'Sending tasks and hints to the live agent comes with Phase C.'
    : 'Live tasks need the agent backend (Phase C). For now, replay a recorded run.')
  text.value = ''
}
</script>

<template>
  <form class="composer" @submit.prevent="submit">
    <div class="ring" :class="{ on: props.working }" style="border-radius: 19px">
      <div class="inner">
        <label class="field">
          <span class="sr">Message the assistant</span>
          <input v-model="text" :placeholder="props.working ? 'Add a hint for the agent…' : 'Ask about this tab or give a task…'">
        </label>
        <div class="bar">
          <span class="model"><span class="dot" />Qwen2.5-VL-7B</span>
          <span class="model hide-sm">{{ store.health?.live ? 'Live' : 'Replay mode' }}</span>
          <span style="flex: 1" />
          <button type="submit" class="send-btn lift" aria-label="Send">
            <span v-if="props.working" class="spinner" style="border-color: rgba(0,0,0,.2); border-top-color: var(--accentInk)" />
            <WfIcon v-else name="send" :stroke="2.4" />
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
.model { display: flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 500; color: var(--muted); padding: 5px 9px; border-radius: 8px; border: 1px solid var(--line2); }
.dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); }
</style>
