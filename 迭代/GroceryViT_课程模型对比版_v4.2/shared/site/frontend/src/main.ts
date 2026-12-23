import { createApp, defineAsyncComponent, nextTick } from "vue";
import { createPinia } from "pinia";
import { createRouter, createWebHashHistory } from "vue-router";
import "./style.css";
import App from "./App.vue";
import { notify, message } from "./store";
import Home from "./Home.vue";
import Scan from "./Scan.vue";
import Atlas from "./Atlas.vue";
import Journal from "./Journal.vue";
import Settings from "./Settings.vue";
const router = createRouter({
  history: createWebHashHistory(),
  scrollBehavior: () => ({ top: 0 }),
  routes: [
    { path: "/", component: Home },
    { path: "/scan", component: Scan },
    { path: "/easy", component: Scan },
    { path: "/atlas/:id?", component: Atlas },
    { path: "/journal/:id?", component: Journal },
    { path: "/stars", component: Journal },
    { path: "/settings", component: Settings },
    { path: "/study/:id", component: () => import("./Lab.vue") },
    { path: "/study", component: () => import("./Study.vue") },
    { path: "/:pathMatch(.*)*", redirect: "/" },
  ],
});
router.afterEach(async () => {
  message.value = "";
  await nextTick();
  document.querySelector<HTMLElement>("main")?.focus();
});
const app = createApp(App);
app.config.errorHandler = (e) => notify(String(e), true);
app.use(createPinia()).use(router).mount("#app");
