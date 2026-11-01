<script setup lang="ts">
const ui = useUi()
const route = useRoute()
const onSession = computed(() => route.path.startsWith('/session/'))
</script>

<template>
  <div class="wf wf-root" :class="[ui.theme, { 'on-session': onSession }]">
    <GlowBackdrop />
    <ChromeBar />
    <div class="wf-body">
      <div class="wf-main">
        <SideRail v-if="!onSession" class="wf-rail" />
        <main class="wf-page">
          <slot />
        </main>
      </div>
      <div v-if="ui.sideOpen" class="wf-scrim" aria-hidden="true" @click="ui.sideOpen = false" />
      <Transition name="side">
        <AssistantSidebar v-if="ui.sideOpen" class="wf-side" />
      </Transition>
    </div>
    <ToastHost />
    <TokenGate v-if="ui.needToken" />
  </div>
</template>
