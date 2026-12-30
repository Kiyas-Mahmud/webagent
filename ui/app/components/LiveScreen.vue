<script setup lang="ts">
// The real browser, live: frames streamed from the server's Chromium (CDP screencast), and — when
// WARD is not driving — the user's mouse, wheel, keyboard and paste sent back to it.
import type { AgentAction, Pointer } from '~/utils/reduce'

const props = defineProps<{ interactive: boolean; action?: AgentAction | null; cursor?: Pointer | null; finished?: boolean }>()
const store = useSessions()
const surface = ref<HTMLElement | null>(null)
const image = ref<HTMLImageElement | null>(null)

// The page fills this area like a normal browser: tell the server its size (it keeps 1280x720
// while WARD drives, the size the failure model was trained on).
let resizeTimer: ReturnType<typeof setTimeout> | undefined
const observer = import.meta.client ? new ResizeObserver(([entry]) => {
  clearTimeout(resizeTimer)
  resizeTimer = setTimeout(() => {
    const box = entry!.contentRect
    if (box.width > 0 && box.height > 0) store.browserResize(box.width, box.height)
  }, 200)
}) : null
onMounted(() => {
  store.watchScreen(true)
  if (surface.value) observer?.observe(surface.value)
})
onBeforeUnmount(() => {
  store.watchScreen(false)
  observer?.disconnect()
  clearTimeout(resizeTimer)
})

const ratio = computed(() => `${store.browser.width} / ${store.browser.height}`)
const BUTTONS = ['left', 'middle', 'right']
const modifiers = (e: MouseEvent | KeyboardEvent | WheelEvent) =>
  (e.altKey ? 1 : 0) | (e.ctrlKey ? 2 : 0) | (e.metaKey ? 4 : 0) | (e.shiftKey ? 8 : 0)

function at(e: MouseEvent) {
  const box = image.value?.getBoundingClientRect()
  if (!box || !box.width) return null
  return {
    x: ((e.clientX - box.left) / box.width) * store.browser.width,
    y: ((e.clientY - box.top) / box.height) * store.browser.height,
  }
}

let pressed = false
let lastMove = 0
function down(e: MouseEvent) {
  if (!props.interactive) return
  surface.value?.focus()
  const p = at(e)
  if (!p) return
  pressed = true
  e.preventDefault()
  store.browserInput({ kind: 'mouse', type: 'mousePressed', ...p, button: BUTTONS[e.button] ?? 'left', clickCount: e.detail || 1, modifiers: modifiers(e) })
}
function up(e: MouseEvent) {
  if (!props.interactive || !pressed) return
  pressed = false
  const p = at(e)
  if (!p) return
  store.browserInput({ kind: 'mouse', type: 'mouseReleased', ...p, button: BUTTONS[e.button] ?? 'left', clickCount: e.detail || 1, modifiers: modifiers(e) })
}
function move(e: MouseEvent) {
  if (!props.interactive) return
  const now = performance.now()
  if (now - lastMove < 40) return            // ~25 moves/s is enough for hover menus and drags
  lastMove = now
  const p = at(e)
  if (p) store.browserInput({ kind: 'mouse', type: 'mouseMoved', ...p, button: pressed ? 'left' : 'none', modifiers: modifiers(e) })
}
function wheel(e: WheelEvent) {
  if (!props.interactive) return
  e.preventDefault()
  const p = at(e)
  if (p) store.browserInput({ kind: 'wheel', ...p, deltaX: e.deltaX, deltaY: e.deltaY })
}
function key(e: KeyboardEvent) {
  if (!props.interactive) return
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'v') return      // the paste event sends the text
  e.preventDefault()
  store.browserInput({ kind: 'key', key: e.key, code: e.code, modifiers: modifiers(e) })
}
function paste(e: ClipboardEvent) {
  if (!props.interactive) return
  const text = e.clipboardData?.getData('text')
  if (text) store.browserInput({ kind: 'text', text })
  e.preventDefault()
}
</script>

<template>
  <div ref="surface" class="live" :class="{ interactive }" :tabindex="interactive ? 0 : -1"
       :aria-label="interactive ? 'Live browser. Click to use it.' : 'Live browser, controlled by the agent'"
       @mousedown="down" @mouseup="up" @mousemove="move" @wheel="wheel" @keydown="key" @paste="paste" @contextmenu.prevent>
    <div class="screen" :style="{ aspectRatio: ratio }">
      <img v-if="store.screen" ref="image" :src="store.screen" class="frame" alt="" draggable="false">
      <div v-else class="waiting">
        <span class="spinner" />
        {{ store.browser.state === 'ready' ? 'Connecting to the browser…' : 'Starting the browser…' }}
      </div>
      <AgentCursor v-if="action || cursor" :action="action ?? null" :cursor="cursor ?? null" :working="!finished" :finished="finished" />
    </div>
  </div>
</template>

<style scoped>
.live { flex: 1; min-height: 0; overflow: hidden; background: #fff; outline: none; }
.live.interactive { cursor: default; }
.live:not(.interactive) .frame { pointer-events: none; }
.screen { position: relative; width: 100%; overflow: hidden; user-select: none; }
.frame { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.waiting { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; gap: 10px; color: #52525B; font-size: 14px; background: #FAFAFA; }
.waiting .spinner { border-color: #E4E4E7; border-top-color: #0A0A0A; }
</style>
