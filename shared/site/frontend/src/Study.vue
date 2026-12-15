<script setup lang="ts">
import {
  computed,
  ref,
  watch,
  onMounted,
  onBeforeUnmount,
  nextTick,
} from "vue";
import * as echarts from "echarts/core";
import { BarChart, LineChart, HeatmapChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  AriaComponent,
  VisualMapComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
echarts.use([
  BarChart,
  LineChart,
  HeatmapChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  AriaComponent,
  VisualMapComponent,
  CanvasRenderer,
]);
import type { SeriesOption } from "echarts";
import { useApp, api, call, download, pct } from "./store";
type Row = Record<string, string>;
const featured = ref<{ row: Row; source: number }>();
const featuredError = ref("");
async function loadFeatured() {
  try {
    const registryResponse = await fetch("/api/config");
    if (!registryResponse.ok) throw Error();
    const registry = await registryResponse.json();
    const source = registry.files.findIndex((file: { source: string }) => file.source === "official/scores.csv");
    if (source < 0) return;
    const response = await fetch("/api/table/" + source);
    if (!response.ok) throw Error();
    const rows: Row[] = await response.json();
    const row = rows.find(item => item.model === registry.default && Number(item.seed) === registry.seed && item.mode === registry.mode && item.split === "official");
    if (!row) throw Error();
    featured.value = { row, source };
  } catch {
    featuredError.value = "暂时无法读取默认模型的正式测试结果。";
  }
}
const percent = (value: string) => (Number(value) * 100).toFixed(2) + "%";
type Report = {
  target: number;
  runs: number;
  key: string;
  epoch: number;
  accuracy: Row[];
  training: Row[];
  speed: Row;
  strategies: Row[];
  calibration: Row[];
  robust: Row[];
  fine: number[][];
  coarse: number[][];
  cases: Row[];
  sources: string[];
};
const s = useApp(),
  model = ref("M4_42"),
  level = ref<"fine" | "coarse">("fine"),
  data = ref<Report>(),
  chart = ref<HTMLElement>(),
  mode = ref(0);
const tabs = [
  "测试对比",
  "训练与验证",
  "损失",
  "混淆矩阵",
  "分级识别",
  "校准",
  "环境扰动",
];
let ec: echarts.ECharts | undefined;
const scale = (v: string) => +(+v * 100).toFixed(2);
const names = computed(() => (level.value === "fine" ? s.products : s.groups));
const rows = computed(
  () => data.value?.accuracy.filter((r) => r.level === level.value) || [],
);
const cases = computed(() => data.value?.cases || []);
function draw() {
  const d = data.value;
  if (!d || !ec) return;
  let x: string[] = [],
    series: SeriesOption[] = [];
  const bar = (name: string, values: number[], type: "bar" | "line" = "bar") =>
    series.push({ name, type, data: values, barMaxWidth: 46 } as SeriesOption);
  let label = "百分比 (%)";
  if (mode.value === 0) {
    x = rows.value.map((r) => r.model);
    bar(
      "Accuracy",
      rows.value.map((r) => scale(r.accuracy_mean)),
    );
    bar(
      "Macro F1",
      rows.value.map((r) => scale(r.macro_f1_mean)),
    );
  } else if (mode.value < 3) {
    const loss = mode.value === 2;
    if (loss) label = "Loss";
    x = d.training.map((r) => r.epoch);
    for (const k of ["train", "val"])
      bar(
        k === "train" ? "训练" : "验证",
        d.training.map((r) =>
          loss
            ? +r[k + "_loss"]
            : scale(r[k + "_" + level.value + "_accuracy"]),
        ),
        "line",
      );
  } else if (mode.value === 3) {
    x = names.value.map((n) => n.name);
    label = "真实类别";
    series = [
      {
        type: "heatmap",
        data: d[level.value].flatMap((row, i) => row.map((n, j) => [j, i, n])),
        progressive: 0,
      },
    ];
  } else if (mode.value === 4) {
    x = d.strategies.map((r) => r.strategy);
    for (const [k, n] of [
      ["coverage", "覆盖"],
      ["error_rate", "错误 / 全部"],
      ["risk", "错误 / 已输出"],
    ])
      bar(
        n,
        d.strategies.map((r) => scale(r[k + "_mean"])),
      );
  } else if (mode.value === 5) {
    label = "均值";
    const a = d.calibration.filter((r) => r.level === level.value);
    x = ["ECE", "NLL", "Brier"];
    for (const row of a)
      bar(
        row.stage === "raw" ? "校准前" : "校准后",
        x.map((k) => +row[k.toLowerCase() + "_mean"]),
      );
  } else {
    const a = d.robust.filter((r) => r.level === level.value);
    x = a.map((r) => r.condition);
    bar(
      "Accuracy",
      a.map((r) => scale(r.accuracy_mean)),
    );
    bar(
      "Macro F1",
      a.map((r) => scale(r.macro_f1_mean)),
    );
  }
  const matrix = mode.value === 3;
  const axis = {
    axisLabel: { color: "#d5ddcc" },
    axisLine: { lineStyle: { color: "#768473" } },
    splitLine: { lineStyle: { color: "#41493e" } },
  };
  ec.setOption(
    {
      animation: false,
      aria: { enabled: true },
      color: ["#b1ce97", "#dfae75", "#e59380"],
      textStyle: { color: "#eee" },
      tooltip: {
        trigger: matrix ? "item" : "axis",
        confine: true,
        renderMode: "richText",
      },
      legend: {
        data: series.map((v) => String(v.name)),
        show: !matrix,
        textStyle: { color: "#e0e2d5" },
      },
      grid: {
        top: 75,
        bottom: mode.value === 6 ? 118 : 62,
        left: matrix ? 110 : 56,
        right: 20,
      },
      xAxis: {
        ...axis,
        type: "category",
        data: x,
        axisLabel: {
          color: "#d5ddcc",
          rotate: mode.value === 6 ? 48 : 0,
          hideOverlap: true,
          overflow: "truncate",
          width: 100,
        },
      },
      yAxis: {
        ...axis,
        name: label,
        type: matrix ? "category" : "value",
        data: matrix ? x : undefined,
        inverse: matrix,
        axisLabel: { color: "#d5ddcc", overflow: "truncate", width: 96 },
      },
      visualMap: matrix
        ? {
            min: 0,
            max: Math.max(...d[level.value].flat()),
            orient: "horizontal",
            bottom: 0,
            left: "center",
            inRange: { color: ["#262f26", "#a8c48e", "#ffc582"] },
            textStyle: { color: "#eee" },
          }
        : undefined,
      series,
    },
    true,
  );
}
function image() {
  if (ec) {
    const a = document.createElement("a");
    a.href = ec.getDataURL({ pixelRatio: 2, backgroundColor: "#191d19" });
    a.download = model.value + "-" + tabs[mode.value] + ".png";
    a.click();
  }
}
function exportData() {
  download(
    new Blob([JSON.stringify(data.value, null, 2)], {
      type: "application/json",
    }),
    model.value + ".json",
  );
}
const resize = () => ec?.resize();
onMounted(() => {
  void loadFeatured();
  ec = echarts.init(chart.value!);
  window.addEventListener("resize", resize);
  draw();
});
onBeforeUnmount(() => {
  ec?.dispose();
  window.removeEventListener("resize", resize);
});
watch(
  model,
  async (m) => {
    const d = await call<Report>("/experiments?model=" + m);
    if (m === model.value) {
      data.value = d;
      await nextTick();
      draw();
    }
  },
  { immediate: true },
);
watch([mode, level], draw);
</script>
<template>
  <h1>研究室</h1>
  <section v-if="featured" class="featured-result" aria-label="默认模型正式测试">
    <div><small>课设默认模型 · 官方测试</small>
      <h2>{{ featured.row.model }}</h2>
      <p>{{ featured.row.n }} 张商品图片 · seed {{ featured.row.seed }} · 固定温度与阈值</p>
      <RouterLink to="/scan">识别商品 →</RouterLink>　<a :href="'/api/file/' + featured.source">下载原始结果</a>
    </div>
    <dl>
      <div><dt>细类 Top-1</dt><dd>{{ percent(featured.row.fine_accuracy) }}</dd></div>
      <div><dt>粗类 Top-1</dt><dd>{{ percent(featured.row.coarse_accuracy) }}</dd></div>
      <div><dt>细类 Macro-F1</dt><dd>{{ percent(featured.row.fine_f1_macro_present) }}</dd></div>
    </dl>
  </section>
  <p v-if="featuredError" role="status">{{ featuredError }}</p>
  <h2>V2 历史基准 · M1–M5</h2>
  <p class="muted">下表展示早期对照实验。更多模型与跨域测试见 <RouterLink to="/study/2">实验中心</RouterLink>。</p>
  <div class="filters">
    <label
      >实验模型与种子<select v-model="model">
        <option v-for="m in [1,2,3,4,5].flatMap(i=>[42,43,44].map(n=>`M${i}_${n}`))" :key="m">{{ m }}</option>
      </select></label
    ><label
      >分类层级<select v-model="level">
        <option value="fine">细粒度</option>
        <option value="coarse">粗粒度</option>
      </select></label
    >
  </div>
  <p>
    {{
      model.startsWith("M1")
        ? "ResNet18 冻结主干"
        : model.match(/^M[23]/)
          ? "DeiT-Tiny 冻结主干"
          : "DeiT-Tiny 微调末块与归一化层"
    }}
    · {{ model.match(/^M[34]/) ? "独立双头" : "单头与父类概率聚合" }}
  </p>
  <div class="tabs">
    <button
      v-for="(t, i) in tabs"
      :key="t"
      :aria-pressed="mode === i"
      @click="mode = i"
    >
      {{ t }}
    </button>
  </div>
  <p>
    {{
      [1, 2, 3].includes(mode)
        ? model + " 单次运行，最佳轮次 " + data?.epoch
        : mode === 0
          ? "全部模型 · 三种子测试均值"
          : model.slice(0, 2) + " · 三种子测试均值"
    }}{{
      mode === 3
        ? " · 行为真值，列为预测"
        : mode === 4
          ? " · 两层联合决策，分母见图例"
          : ""
    }}
  </p>
  <div
    ref="chart"
    class="chart"
    role="img"
    :aria-label="tabs[mode] + '，下方可下载完整数据'"
  ></div>
  <div v-if="data">
    <p v-if="mode === 4">
      S0 直接给出细类，S1 允许拒识，S2 可回退到大类，S3 增加父类一致性检查，S4
      还使用温度校准。
    </p>
    <div class="actions">
      <button @click="image">导出图表 PNG</button
      ><button @click="exportData">下载实验 JSON</button>
    </div>
    <h2>测试表现 · {{ level === "fine" ? "细类" : "粗类" }}</h2>
    <p>每组 2485 张。三种子均值 ± 样本标准差，P、R、F1 按类别等权。</p>
    <div class="scroll" tabindex="0">
      <table>
        <thead>
          <tr>
            <th>模型</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in rows" :key="r.model">
            <th>{{ r.model }}</th>
            <td
              v-for="k in [
                'accuracy',
                'macro_precision',
                'macro_recall',
                'macro_f1',
              ]"
              :key="k"
            >
              {{ scale(r[k + "_mean"]) }} ± {{ scale(r[k + "_std"]) }}%
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <h2>单次运行 · {{ model }}</h2>
    <p>
      {{ Number(data.speed.total).toLocaleString() }} 个参数，训练参数
      {{ Number(data.speed.trainable).toLocaleString() }} 个。CPU 单图前向中位数
      {{ (+data.speed.forward_ms_median).toFixed(2) }} ms，端到端 P95
      {{ (+data.speed.total_ms_p95).toFixed(2) }} ms。
    </p>
    <h2>真实案例 · {{ model }}</h2>
    <p v-if="!cases.length">该组未入选 P6 的十个案例。可切换到 M4_42。</p>
    <div class="examples">
      <figure v-for="r in cases" :key="r.preview">
        <img
          :src="api + '/cases/' + r.preview"
          :alt="r.truth_f + ' ' + r.condition"
        />
        <figcaption>
          {{ r.condition }} · 真值 {{ r.truth_f }}<br />细预测 {{ r.fine }}（{{
            pct(+r.scaled_pf)
          }}）<br />S4 输出 {{ r.output }}
        </figcaption>
      </figure>
    </div>
    <details>
      <summary>数据来源与限制</summary>
      <p v-for="src in data.sources" :key="src">{{ src }}</p>
      同一验证集用于选轮、校准与选阈值。独立测试中，S4 的双 95% 经验目标有
      {{ data.target }} / {{ data.runs }} 组达标。合成扰动不能代表实际用户测试。
    </details>
  </div>
</template>


<style scoped>
.featured-result{display:flex;align-items:center;justify-content:space-between;gap:2rem;flex-wrap:wrap;padding:1.4rem 1.6rem;margin-bottom:2rem;border:1px solid var(--line);border-left:4px solid var(--leaf);border-radius:12px;background:var(--panel)}
.featured-result h2{margin:.3rem 0;overflow-wrap:anywhere}
.featured-result p,.featured-result dt{color:var(--mute)}
.featured-result dl{display:flex;flex-wrap:wrap;gap:1.4rem;margin:0}
.featured-result dd{margin:0;color:var(--leaf);font-size:1.65rem;font-weight:700;font-variant-numeric:tabular-nums}
@media(max-width:600px){.featured-result{padding:1rem;gap:1rem}.featured-result dl{gap:.8rem}.featured-result dd{font-size:1.25rem}}
</style>
