<script setup lang="ts">
// The live browser on its own: the user browses; WARD takes over when given a task.
const store = useSessions()
</script>

<template>
  <div class="browse">
    <LiveScreen :interactive="!store.agentDriving" />
    <div v-if="store.agentDriving" class="pill a-up">
      <span class="dot a-pulse" />{{ MODEL.name }} is driving — stop it in the chat to take control
    </div>
  </div>
</template>

<style scoped>
.browse { position: relative; flex: 1; min-height: 0; display: flex; flex-direction: column; background: #fff; }
.pill { position: absolute; right: 14px; top: 12px; display: flex; align-items: center; gap: 10px; padding: 8px 14px; border-radius: 999px; background: rgba(10,10,10,0.9); color: #FAFAFA; font-size: 13px; box-shadow: 0 10px 30px rgba(0,0,0,0.25); }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #FAFAFA; }
</style>
