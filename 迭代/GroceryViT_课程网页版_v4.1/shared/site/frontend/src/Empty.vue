<script setup lang="ts">
defineProps<{ text: string }>();
</script>
<template>
  <div class="empty">
    <img src="/art/fine67.svg" alt="" /><span>{{ text }}</span
    ><slot />
  </div>
</template>
