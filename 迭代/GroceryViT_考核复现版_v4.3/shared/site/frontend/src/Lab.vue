<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { useRoute } from 'vue-router'
const el=ref<HTMLElement>()
const route=useRoute()
let stop:(()=>void)|undefined
onMounted(async()=>{
 const path='/lab/mount.js'
 const mod=await import(/* @vite-ignore */path)
 if(el.value) stop=mod.mount(el.value.attachShadow({mode:'open'}),Number(route.params.id))
})
onBeforeUnmount(()=>stop?.())
</script>
<template><div ref="el"></div></template>
