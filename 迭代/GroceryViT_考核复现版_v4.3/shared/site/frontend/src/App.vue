<script setup lang="ts">
import { ref, watchEffect, onMounted } from "vue";
import { useRoute } from "vue-router";
import { Settings2, Accessibility, Menu, X, TriangleAlert } from "@lucide/vue";
import { useApp, message, failed } from "./store";
const s = useApp(),
  route = useRoute(),
  menu = ref(false),
  error = ref("");
const nav = [
  ["/", "首页"],
  ["/scan", "识别"],
  ["/atlas", "图鉴"],
  ["/journal", "足迹"],
  ["/stars", "收藏"],
  ["/study", "研究室"],
];
onMounted(async () => {
  try {
    await s.init();
  } catch (e) {
    error.value = String(e);
  }
});
watchEffect(() => {
  document.documentElement.style.fontSize = (s.prefs.font || 18) + "px";
  document.body.classList.toggle("high", !!s.prefs.contrast);
  document.body.classList.toggle("still", !!s.prefs.reduce);
});
</script>
<template>
  <a
    class="skip"
    href="#content"
    @click.prevent="($refs.body as HTMLElement).focus()"
    >跳到正文</a
  >
  <header>
    <div class="wrap bar">
      <RouterLink class="brand" to="/" @click="menu = false"
        ><svg
          viewBox="0 0 48 48"
          width="43"
          fill="none"
          stroke="currentColor"
          stroke-width="3"
          stroke-linecap="round"
        >
          <path
            d="M5 22Q4 11 15 14Q25 18 31 14Q44 11 42 26Q39 45 25 41Q8 46 5 22Z"
          />
          <path
            d="M23 14Q21 2 11 4Q11 13 23 14M24 13Q28 3 38 4Q36 12 24 13"
            fill="currentColor"
          />
          <path d="M17 25v2m13-2v2m-10 5q4 4 8 0" /></svg
        ><b>识物</b><small>Grocery<br />Vision</small></RouterLink
      >
      <nav :class="{ open: menu }" id="menu" @click="menu = false">
        <RouterLink
          v-for="link in nav"
          :key="link[0]"
          :to="link[0]"
          :class="{
            active:
              route.path === link[0] || route.path.startsWith(link[0] + '/'),
          }"
          >{{ link[1] }}</RouterLink
        >
      </nav>
      <div class="tools">
        <RouterLink class="assist" to="/easy" @click="menu = false"
          ><Accessibility />简易模式</RouterLink
        >
        <RouterLink to="/settings" aria-label="设置" @click="menu = false"
          ><Settings2
        /></RouterLink>
        <button
          class="mobile plain"
          aria-label="导航菜单"
          aria-controls="menu"
          :aria-expanded="menu"
          @click="menu = !menu"
        >
          <X v-if="menu" /><Menu v-else />
        </button>
      </div>
    </div>
  </header>
  <main ref="body" id="content" tabindex="-1" class="wrap">
    <div v-if="!s.ready" class="empty" role="status">
      <img src="/art/fine5.svg" alt="" />{{ error || "正在打开图鉴…" }}
    </div>
    <template v-else>
    <div v-if="route.path.startsWith('/study')" class="labnav">
      <RouterLink to="/study">研究室概览</RouterLink>
      <RouterLink v-for="(text,i) in ['模型对比','实验中心','测试中心','错误案例','技术决策']" :key="text" :to="'/study/'+(i+1)">{{text}}</RouterLink>
    </div>
    <RouterView :key="route.path" />
    </template>
  </main>
  <div role="status" aria-live="polite">
    <div v-if="message" class="toast" :class="{ bad: failed }">
      <img v-if="failed" src="/art/fine67.svg" alt="" />{{ message }}
    </div>
  </div>
  <footer class="wrap">
    <span>识物 · Grocery Vision</span><span>本机处理 · 结果仅供参考</span>
  </footer>
</template>
