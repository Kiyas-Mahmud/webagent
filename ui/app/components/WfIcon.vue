<script setup lang="ts">
// App icons from Lucide (https://lucide.dev), under the short names used across the UI.
import {
  ArrowRight, ArrowUp, Globe, Ban, Check, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, CornerDownLeft, Database,
  History, House, Keyboard, Lock, MessageSquare, Mic, Moon, PanelRight, Pause, Play, Plus, RotateCw, Search, Shield,
  ShieldAlert, ShieldCheck, Square, ScrollText, SquarePen, Sun, User, WifiOff, X,
} from '@lucide/vue'

const props = withDefaults(defineProps<{ name: string; size?: number; stroke?: number }>(), { size: 16, stroke: 2 })
const ICONS: Record<string, unknown> = {
  back: ChevronLeft, forward: ChevronRight, reload: RotateCw, lock: Lock, plus: Plus, x: X, chat: MessageSquare,
  panel: PanelRight, history: History, sun: Sun, moon: Moon, send: ArrowUp, mic: Mic, search: Search, play: Play,
  pause: Pause, stop: Square, chevron: ChevronDown, up: ChevronUp, check: Check, shield: Shield,
  shieldCheck: ShieldCheck, shieldAlert: ShieldAlert, db: Database, arrowRight: ArrowRight, ban: Ban, user: User,
  edit: SquarePen, enter: CornerDownLeft, keyboard: Keyboard, wifiOff: WifiOff, home: House, globe: Globe, details: ScrollText,
}
const icon = computed(() => ICONS[props.name] ?? Square)
</script>

<template>
  <component :is="icon" :size="size" :stroke-width="stroke" aria-hidden="true" class="wf-icon" />
</template>

<style scoped>
.wf-icon { flex: none; }
</style>
