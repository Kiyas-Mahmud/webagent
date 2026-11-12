<script setup lang="ts">
import type { ChatBlock } from '~/utils/chat'

defineProps<{ block: ChatBlock }>()
</script>

<template>
  <div v-if="block.kind === 'user'" class="user">{{ block.text }}</div>

  <div v-else-if="block.kind === 'agent'" class="agent">
    <span class="text">{{ block.text }}</span>
    <span v-if="block.status === 'working'" class="mark"><span class="spinner" /></span>
    <span v-else-if="block.status === 'ok'" class="mark ok" title="Step worked"><WfIcon name="check" :size="13" :stroke="2.6" /></span>
    <span v-else-if="block.status === 'fail'" class="mark fail" title="Step didn't work"><WfIcon name="x" :size="13" :stroke="2.6" /></span>
  </div>

  <div v-else-if="block.kind === 'done'" class="done">
    <WfIcon :name="block.completion ? 'check' : 'x'" :size="14" :stroke="2.4" />
    <span>{{ block.completion ? 'Task complete' : "I couldn't finish this task" }}</span>
    <span v-if="block.steps != null" class="meta">· {{ block.steps }} steps<template v-if="block.elapsed"> · {{ duration(block.elapsed) }}</template></span>
  </div>
</template>

<style scoped>
.user { align-self: flex-end; max-width: 85%; padding: 10px 14px; border-radius: 16px 16px 4px 16px; background: var(--chip); border: 1px solid var(--line); font-size: 14px; line-height: 1.5; }
.agent { display: flex; align-items: flex-start; gap: 8px; font-size: 14px; line-height: 1.6; }
.text { flex: 1; min-width: 0; }
.mark { flex: none; width: 18px; height: 18px; margin-top: 3px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; }
.mark.ok { color: var(--good); }
.mark.fail { color: var(--bad); }
.mark .spinner { width: 12px; height: 12px; border-color: var(--line2); border-top-color: var(--text); }
.done { display: flex; align-items: center; gap: 8px; padding-top: 4px; font-size: 13px; font-weight: 600; }
.meta { font-weight: 400; color: var(--muted); }
</style>
