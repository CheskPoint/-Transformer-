<script setup lang="ts">
import { computed, ref } from "vue";
import { useRoute } from "vue-router";
import { Heart, ScanLine, ArrowLeft, Search, History } from "@lucide/vue";
import { useApp, matches, art } from "./store";
import Empty from "./Empty.vue";
const s = useApp(),
  route = useRoute(),
  q = ref(""),
  group = ref(Number(route.query.group ?? -1)),
  fine = ref(-1);
const item = computed(() =>
  route.params.id ? s.products[Number(route.params.id)] : undefined,
);
const shown = computed(() =>
  s.products.filter(
    (p) =>
      (group.value < 0 || p.parent === group.value) &&
      (fine.value < 0 || fine.value === p.id) &&
      (matches(p, q.value) || matches(s.groups[p.parent], q.value)),
  ),
);
const related = computed(() =>
  s.products.filter(
    (p) => p.id !== item.value?.id && p.parent === item.value?.parent,
  ),
);
</script>
<template>
  <template v-if="item"
    ><RouterLink to="/atlas"><ArrowLeft />返回图鉴</RouterLink>
    <section class="detail">
      <div class="portrait">
        <img :src="art(item.id)" :alt="item.name + '插画'" />
      </div>
      <div>
        <RouterLink :to="'/atlas?group=' + item.parent"
          >{{ s.groups[item.parent].name }} ·
          {{ s.groups[item.parent].en }}</RouterLink
        >
        <h1>{{ item.name }}</h1>
        <p>{{ item.en }}</p>
        <p class="muted">
          图鉴收录的细分类别。插画用于辨认类别，实际包装与颜色可能不同。
        </p>
        <div class="actions">
          <RouterLink class="btn primary" to="/scan"
            ><ScanLine />去识别</RouterLink
          >
          <button :aria-pressed="!!s.star(item.id)" @click="s.toggle(item.id)">
            <Heart />{{ s.star(item.id) ? "取消收藏" : "收藏商品" }}
          </button>
          <RouterLink :to="'/journal?product=' + item.id"
            ><History />相关预测</RouterLink
          >
        </div>
      </div>
    </section>
    <h2>{{ related.length ? "同类商品" : "继续浏览图鉴" }}</h2>
    <div class="strip">
      <RouterLink
        v-for="p in (related.length
          ? related
          : s.products.filter((x) => x.id !== item?.id)
        ).slice(0, 6)"
        :key="p.id"
        :to="'/atlas/' + p.id"
        ><img :src="art(p.id)" alt="" />{{ p.name }}</RouterLink
      >
    </div>
  </template>
  <template v-else
    ><div class="heading">
      <h1>商品图鉴</h1>
      <small>{{ s.groups.length }} 个大类 · {{ shown.length }} 种商品</small>
    </div>
    <div class="filters">
      <label
        >搜索商品<input
          type="search"
          placeholder="输入中文或英文名"
          v-model="q"
      /></label>
      <label
        >大类<select v-model="group" @change="fine = -1">
          <option :value="-1">全部大类</option>
          <option v-for="g in s.groups" :value="g.id" :key="g.id">
            {{ g.name }} · {{ g.en }}
          </option>
        </select></label
      >
      <label
        >品种<select v-model="fine">
          <option :value="-1">全部品种</option>
          <option
            v-for="p in s.products.filter(
              (p) => group < 0 || p.parent === group,
            )"
            :value="p.id"
            :key="p.id"
          >
            {{ p.name }}
          </option>
        </select></label
      >
    </div>
    <div class="atlas">
      <article v-for="p in shown" :key="p.id">
        <RouterLink :to="'/atlas/' + p.id"
          ><img :src="art(p.id)" alt="" /><small>{{
            s.groups[p.parent].name
          }}</small
          ><strong>{{ p.name }}</strong
          ><small>{{ p.en }}</small></RouterLink
        >
        <button
          class="plain heart"
          :aria-label="'收藏' + p.name"
          :aria-pressed="!!s.star(p.id)"
          @click="s.toggle(p.id)"
        >
          <Heart />
        </button>
      </article>
    </div>
    <Empty v-if="!shown.length" text="没有匹配的商品"
      ><button
        @click="
          q = '';
          group = -1;
          fine = -1;
        "
      >
        清除筛选
      </button></Empty
    >
  </template>
</template>
