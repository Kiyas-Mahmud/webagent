<script setup lang="ts">
// The agent's hand on the page: glides to where Browser Use clicked or typed (recorded CSS-pixel
// coordinates, normalised), outlines the element, ripples on click, types the text, shows keys and scrolls.
import type { AgentAction, Pointer } from '~/utils/reduce'

const props = defineProps<{ action: AgentAction | null; cursor: Pointer | null; working: boolean; finished?: boolean }>()
// Once the run is over only the resting hand stays; the step's tags and outlines clear.
const live = computed(() => (props.finished ? null : props.action))

const failed = computed(() => props.action?.outcome === 'FAILURE')
const typed = ref('')
let timer: ReturnType<typeof setInterval> | undefined

watch(() => props.action?.step, () => {
  clearInterval(timer)
  typed.value = ''
  const action = props.action
  if (action?.type !== 'TYPE' || !action.value) return
  const text = action.value
  let i = 0
  timer = setInterval(() => {
    typed.value = text.slice(0, ++i)
    if (i >= text.length) clearInterval(timer)
  }, 55)
}, { immediate: true })
onBeforeUnmount(() => clearInterval(timer))

const label = computed(() => {
  const a = props.action
  if (!a) return ''
  switch (a.type) {
    case 'CLICK': return 'click'
    case 'TYPE': return 'type'
    case 'SELECT': return 'select'
    case 'PRESS_KEY': return 'press'
    case 'SCROLL': return `scroll ${a.scroll?.direction ?? ''}`.trim()
    case 'NAVIGATE': return 'open link'
    default: return a.type.toLowerCase()
  }
})
const at = (p: { x: number; y: number }) => ({ left: `${p.x * 100}%`, top: `${p.y * 100}%` })
// Without a known position (scroll, keys before any click) the hand rests mid-right of the page.
const position = computed(() => props.cursor ?? { x: 0.62, y: 0.45 })
const showHand = computed(() => !!props.cursor || props.action?.type === 'SCROLL' || props.action?.type === 'PRESS_KEY')
</script>

<template>
  <div class="layer" aria-hidden="true">
    <!-- element outline -->
    <div v-if="live?.box" :key="`box-${live.step}`" class="box a-pop" :class="{ bad: failed }"
         :style="{ left: `${live.box[0] * 100}%`, top: `${live.box[1] * 100}%`, width: `${live.box[2] * 100}%`, height: `${live.box[3] * 100}%` }" />

    <!-- the hand -->
    <div v-if="showHand" class="hand" :class="{ rest: finished }" :style="at(position)">
      <span v-if="live?.type === 'CLICK' && live.pointer" :key="`ripple-${live.step}`" class="ripple" :class="{ bad: failed }" />
      <svg class="arrow" width="26" height="26" viewBox="0 0 24 24">
        <path d="M4 3l7 17 2.5-7L21 10.5z" fill="#0A0A0A" stroke="#FFFFFF" stroke-width="1.5" stroke-linejoin="round" />
      </svg>
      <span v-if="live" :key="`tag-${live.step}`" class="tag a-pop" :class="{ bad: failed }">{{ label }}</span>

      <!-- typing bubble -->
      <span v-if="live?.type === 'TYPE' && live.value" :key="`type-${live.step}`" class="typing a-pop">
        {{ typed }}<span class="caret" />
      </span>
      <!-- key press -->
      <span v-if="live?.type === 'PRESS_KEY'" :key="`key-${live.step}`" class="keycap a-pop">
        <WfIcon v-if="live.key === 'Enter'" name="enter" :size="13" />{{ live.key }}
      </span>
      <!-- scroll wheel -->
      <span v-if="live?.type === 'SCROLL'" :key="`scroll-${live.step}`" class="wheel a-pop">
        <WfIcon :name="live.scroll?.direction === 'up' ? 'up' : 'chevron'" :size="16" :stroke="2.6" class="a-arrow" />
      </span>
    </div>
  </div>
</template>

<style scoped>
.layer { position: absolute; inset: 0; pointer-events: none; z-index: 5; }
.box { position: absolute; border-radius: 6px; outline: 2px solid #0A0A0A; outline-offset: 2px; background: rgba(10, 10, 10, 0.05); box-shadow: 0 0 0 5px rgba(255, 255, 255, 0.85); }
.box.bad { outline-color: #DC2626; background: rgba(220, 38, 38, 0.08); }
.hand { position: absolute; width: 0; height: 0; transition: left 0.75s cubic-bezier(0.22, 0.8, 0.2, 1), top 0.75s cubic-bezier(0.22, 0.8, 0.2, 1); }
.hand.rest { opacity: 0.55; }
.arrow { position: absolute; left: -3px; top: -3px; filter: drop-shadow(0 3px 6px rgba(0, 0, 0, 0.4)); }
.ripple { position: absolute; left: -18px; top: -18px; width: 36px; height: 36px; border-radius: 50%; background: rgba(10, 10, 10, 0.3); animation: ripple 0.9s ease-out 0.55s 2 both; }
.ripple.bad { background: rgba(220, 38, 38, 0.4); }
@keyframes ripple { 0% { transform: scale(0.3); opacity: 0.95 } 100% { transform: scale(2.6); opacity: 0 } }
.tag { position: absolute; left: 22px; top: 18px; white-space: nowrap; font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 500; color: #FAFAFA; background: #0A0A0A; padding: 3px 7px; border-radius: 6px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25); }
.tag.bad { background: #DC2626; }
.typing { position: absolute; left: 22px; top: 44px; white-space: nowrap; max-width: 360px; overflow: hidden; text-overflow: ellipsis; font-size: 13px; font-weight: 600; color: #0A0A0A; background: #FFFFFF; padding: 6px 10px; border-radius: 8px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18); border: 1px solid #D4D4D8; }
.caret { display: inline-block; width: 2px; height: 14px; margin-left: 2px; vertical-align: -2px; background: #0A0A0A; animation: wfBlink 0.9s step-end infinite; }
.keycap { position: absolute; left: 22px; top: 44px; display: flex; align-items: center; gap: 6px; white-space: nowrap; font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 500; color: #0A0A0A; background: linear-gradient(#FFFFFF, #F4F4F5); padding: 5px 10px; border-radius: 7px; border: 1px solid #D4D4D8; box-shadow: 0 3px 0 #D4D4D8, 0 8px 20px rgba(0, 0, 0, 0.18); }
.wheel { position: absolute; left: 22px; top: 44px; width: 30px; height: 44px; border-radius: 15px; background: rgba(10, 10, 10, 0.88); color: #FAFAFA; display: flex; align-items: center; justify-content: center; }
</style>
