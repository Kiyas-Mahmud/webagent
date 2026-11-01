<template>
  <div class="backdrop" aria-hidden="true">
    <div class="blob a-b1" style="width: 580px; height: 580px; left: 12%; top: 14%; background: var(--g1)" />
    <div class="blob a-b2" style="width: 480px; height: 480px; left: 48%; top: 38%; background: var(--g2)" />
    <div class="blob a-b3" style="width: 520px; height: 520px; right: -6%; top: -10%; background: var(--g3)" />
  </div>
</template>

<style scoped>
.backdrop { position: absolute; inset: 0; pointer-events: none; z-index: 0; overflow: hidden; }
.blob { position: absolute; border-radius: 50%; filter: blur(160px); opacity: var(--glowOp); }
</style>
