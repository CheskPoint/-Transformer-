<script setup lang="ts">
import { Volume2, Heart, ArrowRight } from "@lucide/vue";
import { useApp, pct, speak, art, type Result } from "./store";
defineProps<{ r: Result; easy?: boolean }>();
const s = useApp();
</script>
<template>
  <article class="result">
    <div class="answer">
      <img :src="s.icon(r)" alt="商品示意插画" />
      <div>
        <small>{{
          r.route === "fine"
            ? "具体商品"
            : r.route === "coarse"
              ? "只能确认大类"
              : "置信度不足"
        }}</small>
        <h2>{{ s.title(r) }}</h2>
        <span v-if="r.route !== 'reject'"
          >校准分数
          {{ pct(r.route === "fine" ? r.fine.score : r.coarse.score) }}</span
        >
      </div>
    </div>
    <div class="actions">
      <button v-if="s.prefs.speech" @click="speak(s.title(r), s.prefs)">
        <Volume2 />朗读结果
      </button>
      <template v-if="r.route === 'fine'"
        ><button
          :aria-pressed="!!s.star(r.fine.id)"
          @click="s.toggle(r.fine.id)"
        >
          <Heart />{{ s.star(r.fine.id) ? "取消收藏" : "收藏商品" }}</button
        ><RouterLink :to="'/atlas/' + r.fine.id"
          >商品详情 <ArrowRight /></RouterLink
      ></template>
      <RouterLink
        v-if="r.route === 'coarse'"
        :to="'/atlas?group=' + r.coarse.id"
        >查看这类商品 <ArrowRight
      /></RouterLink>
    </div>
    <slot name="save" />
    <p v-if="r.route === 'reject'">
      请让一件商品居中，保持光线均匀，再试一次。
    </p>
    <details :open="!easy">
      <summary>模型候选与分数</summary>
      <p class="muted">候选仅供比对，未确认的品种不能当作识别结果。</p>
      <div class="line">
        <span>粗类 · {{ s.groups[r.coarse.id].name }}</span
        ><small>{{ pct(r.coarse.score) }}</small>
      </div>
      <div v-for="c in r.candidates" :key="c.id" class="line">
        <RouterLink :to="'/atlas/' + c.id"
          ><img :src="art(c.id)" alt="" />{{
            s.products[c.id].name
          }}</RouterLink
        ><small>{{ pct(c.score) }}</small>
      </div>
      <details>
        <summary>原始分数与校准</summary>
        <p>
          原始细类 Logit {{ r.fine.logit?.toFixed(3) }}，Softmax
          {{ pct(r.fine.softmax) }}，校准后 {{ pct(r.fine.score) }}。
        </p>
        <p>
          {{
            r.coarse.logit === null
              ? "按父类聚合，校准前"
              : "粗头 Logit " + r.coarse.logit.toFixed(3) + "，Softmax "
          }}{{ pct(r.coarse.softmax) }}，校准后
          {{ pct(r.coarse.score) }}。两级预测{{
            r.consistent ? "一致" : "不一致"
          }}。
        </p>
        <small>{{ r.version }} · SHA-256 {{ r.weight.slice(0, 12) }}</small>
      </details>
    </details>
    <small
      >{{ r.model }} · {{ r.device.toUpperCase() }} · 前向
      {{ r.ms.toFixed(1) }} ms · 含处理 {{ r.total_ms.toFixed(1) }} ms</small
    >
  </article>
</template>
