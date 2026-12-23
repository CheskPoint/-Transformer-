<script setup lang="ts">
import { ref, onMounted, computed } from "vue";
import {
  ScanLine,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Heart,
  History,
} from "@lucide/vue";
import { useApp, art, call, type Page, type Entry, date } from "./store";
import Empty from "./Empty.vue";
const s = useApp(),
  recent = ref<Entry[]>([]),
  saved = ref<Entry[]>([]);
onMounted(async () => {
  recent.value = (await call<Page>("/records?limit=3")).items;
  saved.value = (await call<Page>("/records?starred=true&limit=3")).items;
});
const stars = computed(() =>
  s.products.filter((p) => s.star(p.id)).slice(0, 5),
);
</script>
<template>
  <section class="hero">
    <div class="intro">
      <div class="kicker"><i></i>随身商品图鉴</div>
      <h1>
        拍一张，<br />认出<span
          >手边好物<svg viewBox="0 0 320 16" preserveAspectRatio="none">
            <path
              d="M3 12 Q135 -2 317 8 Q255 5 170 13"
              stroke="currentColor"
              stroke-width="4"
              fill="none"
              stroke-linecap="round"
            /></svg
        ></span>
      </h1>
      <p>
        从新鲜果蔬到冷藏饮品，拍照或上传图片，<br
          class="desktop"
        />听一听它的名字。
      </p>
      <div class="actions">
        <RouterLink to="/scan" class="btn primary"
          ><ScanLine />开始识别<ArrowRight /></RouterLink
        ><RouterLink to="/atlas" class="btn"><BookOpen />浏览图鉴</RouterLink>
      </div>
    </div>
    <div
      class="scene"
      role="img"
      aria-label="装着牛奶、胡萝卜和苹果的纸袋，旁边有香蕉和牛油果"
    >
      <svg viewBox="0 0 540 440" class="back">
        <path
          fill="#2e392c"
          d="M86 340C0 225 154 20 311 39C454 43 523 158 475 304C430 443 161 429 86 340Z"
        />
        <ellipse cx="274" cy="387" rx="226" ry="16" fill="#111810" />
        <g
          fill="none"
          stroke="#abb699"
          stroke-width="2.2"
          stroke-linecap="round"
        >
          <path
            d="M82 311C-25 169 274 -25 400 65Q525 132 469 268"
            stroke-dasharray="4 10"
          />
          <path
            d="M122 99l-22 -16m14 35l-28 -3m54 -31l-8 -23M435 169l21 -18m-12 39l29 -6"
          />
          <path
            d="M65 214q18 0 18 -22q0 22 18 22q-18 0 -18 22q0 -22 -18 -22M392 53q12 0 12 -17q0 17 12 17q-12 0 -12 17q0 -17 -12 -17"
            fill="#efc678"
            stroke="#efc678"
          />
        </g>
        <path
          d="M165 247Q125 8 281 153L361 244"
          stroke="#ae8052"
          stroke-width="12"
          fill="none"
        />
      </svg>
      <img
        v-for="i in [62, 41, 4, 61, 6, 5]"
        :key="i"
        :class="'fruit f' + i"
        :src="art(i)"
        alt=""
      />
      <svg viewBox="0 0 540 440" class="bag">
        <g stroke="#252c22" stroke-width="4" stroke-linejoin="round">
          <path
            d="M140 204L190 215L397 198L367 379L329 395L160 380Z"
            fill="#a06d49"
          />
          <path
            d="M144 197L161 207L180 200L204 211L224 204L245 214L271 206L293 215L314 205L344 214L331 394L151 380Z"
            fill="#d5ae76"
          />
          <path
            d="M344 214L363 201L376 206L398 192L368 378L331 394Z"
            fill="#b98756"
          />
          <path
            d="M368 227L352 358L332 391M352 358L367 375M165 363L317 375"
            fill="none"
            stroke="#805934"
            stroke-width="2"
          />
          <path
            d="M190 238C179 324 287 327 293 242"
            stroke="#694933"
            stroke-width="9"
            fill="none"
            stroke-linecap="round"
          />
          <g
            transform="translate(239 341) rotate(4)"
            fill="#405038"
            stroke="none"
          >
            <path
              d="M0 -12C-42 -26 -19 27 0 18C26 29 37 -26 0 -12M0 -14Q-20 -15 -19 -27Q-3 -28 0 -14M1 -14Q3 -29 18 -28Q16 -15 1 -14"
            />
            <path
              d="M-8 -2v3m16-3v3M-4 6q4 4 8 0"
              stroke="#eed1a2"
              stroke-linecap="round"
              fill="none"
              stroke-width="3"
            />
          </g>
        </g>
      </svg>
    </div>
  </section>
  <section class="shelf">
    <div class="heading">
      <h2>图鉴一角</h2>
      <RouterLink to="/atlas"
        >全部 {{ s.products.length }} 种 <ArrowUpRight
      /></RouterLink>
    </div>
    <div class="strip">
      <RouterLink
        v-for="i in [5, 4, 6, 41, 67, 71]"
        :key="i"
        :to="'/atlas/' + i"
        ><img :src="art(i)" alt="" /><span>{{
          s.groups[s.products[i].parent].name
        }}</span></RouterLink
      >
    </div>
  </section>
  <div class="homeBottom">
    <section>
      <div class="heading">
        <h2><History />最近识别</h2>
        <RouterLink to="/journal">足迹 <ArrowRight /></RouterLink>
      </div>
      <RouterLink
        class="line"
        v-for="item in recent"
        :key="item.id"
        :to="'/journal/' + item.id"
        ><img :src="s.icon(item.result)" alt="" />{{ s.title(item.result)
        }}<small>{{ date(item.created) }}</small></RouterLink
      ><Empty v-if="!recent.length" text="保存一次识别，在这里回看。" />
    </section>
    <section>
      <div class="heading">
        <h2><Heart />我的收藏</h2>
        <RouterLink to="/stars">查看更多 <ArrowRight /></RouterLink>
      </div>
      <div class="actions">
        <RouterLink v-for="p in stars" :key="p.id" :to="'/atlas/' + p.id"
          ><img width="72" :src="art(p.id)" :alt="p.name"
        /></RouterLink>
      </div>
      <RouterLink
        class="line"
        v-for="r in saved"
        :key="r.id"
        :to="'/journal/' + r.id"
        ><img :src="s.icon(r.result)" alt="" />{{
          s.title(r.result)
        }}</RouterLink
      >
      <Empty
        v-if="!stars.length && !saved.length"
        text="把喜欢的商品和记录收在一起。"
      />
    </section>
  </div>
</template>
