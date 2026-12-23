<script setup lang="ts">
import { ref, watch, computed } from "vue";
import { useRoute, useRouter } from "vue-router";
import { Heart, ArrowLeft, Trash2, ArrowRight, ScanLine } from "@lucide/vue";
import {
  useApp,
  api,
  call,
  date,
  notify,
  art,
  matches,
  type Page,
  type Entry,
} from "./store";
import Answer from "./Result.vue";
import Empty from "./Empty.vue";
import Correction from "./Correction.vue";
const s = useApp(),
  route = useRoute(),
  router = useRouter(),
  stars = route.path === "/stars",
  rid = String(route.params.id || "");
const q = ref(""),
  day = ref(""),
  old = ref(false),
  group = ref(-1),
  product = ref(Number(route.query.product ?? -1)),
  page = ref(1);
const current = ref<Entry>(),
  list = ref<Page>({ items: [], total: 0 }),
  selected = ref<string[]>([]),
  loaded = ref(false);
const saved = computed(() =>
  s.products.filter(
    (p) =>
      s.star(p.id) &&
      (group.value < 0 || p.parent === group.value) &&
      matches(p, q.value),
  ),
);
const params = computed(() => {
  const x = new URLSearchParams({
    q: q.value,
    old: String(old.value),
    starred: String(stars),
    offset: String(new Date().getTimezoneOffset()),
  });
  if (day.value) x.set("day", day.value);
  if (group.value >= 0) x.set("category", String(group.value));
  if (product.value >= 0) x.set("product", String(product.value));
  return x.toString();
});
let seq = 0;
async function refresh() {
  const n = ++seq;
  if (rid) current.value = await call<Entry>("/records/" + rid);
  else {
    const result = await call<Page>(
      "/records?" + params.value + "&page=" + page.value,
    );
    if (seq !== n) return;
    if (!result.items.length && page.value > 1) {
      page.value--;
      return;
    }
    list.value = result;
    selected.value = [];
  }
  loaded.value = true;
}
watch(params, () => (page.value = 1));
watch([params, page], refresh, { immediate: true });
async function remove(ids: string[]) {
  if (
    !confirm(
      "确认删除 " + ids.length + " 条记录及不再使用的原图？此操作无法撤销。",
    )
  )
    return;
  await call("/remove", "POST", { ids });
  await s.refresh();
  notify("已删除");
  if (rid) router.replace("/journal");
  else await refresh();
}
async function toggle(id: string) {
  await s.toggle(id);
  if (stars) await refresh();
}
async function note() {
  await call("/records/" + rid, "PATCH", { note: current.value!.note });
  notify("备注已保存");
}
</script>
<template>
  <template v-if="rid">
    <RouterLink to="/journal"><ArrowLeft />全部足迹</RouterLink>
    <div v-if="current" class="workspace">
      <div>
        <h1>识别记录</h1>
        <p>{{ date(current.created) }}</p>
        <img
          class="original"
          v-if="current.asset"
          :src="api + '/images/' + current.asset"
          alt="识别时保存的原始照片"
        />
        <Empty v-else text="仅保存了结果，未留存原图。" />
        <p v-if="current.result.rotation || current.result.crop">
          识别输入已顺时针旋转 {{ current.result.rotation }}°
          {{
            current.result.crop
              ? "，裁剪区域 " + current.result.crop.join(" / ")
              : ""
          }}
        </p>
        <div class="actions">
          <RouterLink v-if="current.asset" class="btn" :to="'/scan?from=' + rid"
            ><ScanLine />重新识别</RouterLink
          >
          <button @click="toggle(rid)" :aria-pressed="!!s.star(rid)">
            <Heart />{{ s.star(rid) ? "取消收藏" : "收藏记录" }}
          </button>
        </div>
      </div>
      <div>
        <Answer :r="current.result" />
        <label
          >备注<textarea
            v-model="current.note"
            maxlength="1000"
            rows="3"
          ></textarea>
        </label>
        <button @click="note">保存备注</button>
        <p v-if="current.correction !== null">
          已纠正为 {{ s.products[current.correction].name }}
        </p>
        <Correction :id="rid" @updated="refresh" />
        <button class="danger" @click="remove([rid])">
          <Trash2 />删除记录
        </button>
      </div>
    </div>
  </template>
  <template v-else>
    <div class="heading">
      <h1>{{ stars ? "我的收藏" : "识别足迹" }}</h1>
      <span>{{ list.total }} 条记录</span>
    </div>
    <div class="filters">
      <label
        >搜索<input type="search" v-model="q" placeholder="商品、模型或备注"
      /></label>
      <label
        >大类<select v-model="group">
          <option :value="-1">全部大类</option>
          <option v-for="g in s.groups" :value="g.id" :key="g.id">
            {{ g.name }}
          </option>
        </select></label
      >
      <label>识别日期<input type="date" v-model="day" /></label
      ><label
        >排序<select v-model="old">
          <option :value="false">最新在前</option>
          <option :value="true">最早在前</option>
        </select></label
      >
    </div>
    <button v-if="product >= 0" @click="product = -1">
      {{ s.products[product]?.name }} ×
    </button>
    <template v-if="stars"
      ><h2>收藏商品</h2>
      <div class="atlas">
        <article v-for="p in saved" :key="p.id">
          <RouterLink :to="'/atlas/' + p.id"
            ><img :src="art(p.id)" alt="" />{{ p.name }}</RouterLink
          >
          <button
            class="plain heart"
            aria-pressed="true"
            :aria-label="'取消收藏' + p.name"
            @click="s.toggle(p.id)"
          >
            <Heart />
          </button>
        </article>
      </div>
      <Empty v-if="!saved.length" text="这里还没有匹配的收藏商品。" />
      <h2>收藏记录</h2></template
    >
    <div v-if="list.total" class="actions">
      <a class="btn" :href="api + '/export?fmt=csv&' + params">导出 CSV</a
      ><a class="btn" :href="api + '/export?fmt=json&' + params">导出 JSON</a>
      <button v-if="selected.length" class="danger" @click="remove(selected)">
        删除选中 ({{ selected.length }})
      </button>
    </div>
    <article v-for="r in list.items" class="entry" :key="r.id">
      <input
        type="checkbox"
        :aria-label="'选择记录 ' + date(r.created)"
        :value="r.id"
        v-model="selected"
      />
      <RouterLink :to="'/journal/' + r.id"
        ><img
          v-if="r.asset"
          :src="api + '/images/' + r.asset + '?thumb=true'"
          alt=""
          class="thumb"
        />
        <img :src="s.icon(r.result)" width="56" alt="" />
        <div>
          <small>{{ date(r.created) }} · {{ r.result.model }}</small>
          <h3>{{ s.title(r.result) }}</h3>
          <small v-if="r.correction !== null"
            >纠正为 {{ s.products[r.correction].name }}</small
          >
          <p v-if="r.note">{{ r.note }}</p>
        </div></RouterLink
      >
      <button
        class="plain"
        :aria-pressed="!!s.star(r.id)"
        aria-label="收藏记录"
        @click="toggle(r.id)"
      >
        <Heart />
      </button>
    </article>
    <Empty v-if="loaded && !list.total" text="没有找到识别记录"
      ><RouterLink to="/scan">去识别 <ArrowRight /></RouterLink
    ></Empty>
    <div class="actions" v-if="list.total > 12">
      <button :disabled="page === 1" @click="page--">上一页</button>{{ page }} /
      {{ Math.ceil(list.total / 12)
      }}<button :disabled="page * 12 >= list.total" @click="page++">
        下一页
      </button>
    </div>
  </template>
</template>
