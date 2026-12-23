<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { useApp } from "./store";

type Row = Record<string, string>;
type Source = { title: string; source: string };
type Registry = {
  default: string;
  seed: number;
  models: string[];
  files: Source[];
  temperature: number[];
  legacy_thresholds: number[];
};

const paths = {
  official: "official/scores.csv",
  website: "web_v2/scores.csv",
  resnet: "resnet.csv",
  speed: "GroceryViT/results/p6/speed/efficiency.csv",
  officialMean: "official/means.csv",
  websiteMean: "web_v2/means.csv",
  resnetMean: "GroceryViT/results/p5/classification_summary.csv",
  speedMean: "GroceryViT/results/p6/speed/summary.csv",
} as const;
type FileKey = keyof typeof paths;
type EvidenceFile = { index: number; rows: Row[] };

const app = useApp();
const registry = ref<Registry>();
const files = ref<Partial<Record<FileKey, EvidenceFile>>>({});
const level = ref<"fine" | "coarse">("fine");
const multi = ref(false);
const problem = ref("");
const metrics = [
  ["accuracy", "accuracy", "Accuracy"],
  ["precision_present", "macro_precision", "Precision"],
  ["recall_present", "macro_recall", "Recall"],
  ["f1_macro_present", "macro_f1", "F1"],
] as const;

async function read<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw Error(path);
  return response.json();
}
onMounted(async () => {
  try {
    const config = await read<Registry>("/api/config");
    const entries = Object.entries(paths).map(async ([key, source]) => {
      const index = config.files.findIndex((file) => file.source === source);
      if (index < 0) throw Error(source);
      const rows = await read<Row[]>("/api/table/" + index);
      return [key, { index, rows }] as const;
    });
    files.value = Object.fromEntries(await Promise.all(entries));
    registry.value = config;
  } catch {
    problem.value = "无法读取封存结果，请检查本机服务与实验文件后刷新。";
  }
});

function find(file: FileKey, filters: Row) {
  return files.value[file]?.rows.find((row) =>
    Object.entries(filters).every(([key, value]) => row[key] === value),
  );
}
const comparisons = computed(() => {
  if (!registry.value) return [];
  const seed = String(registry.value.seed);
  const seeds = "42/43/44";
  return registry.value.models.filter(m => m !== "F42-Attention").flatMap((model) => {
    const resnet = model === "ResNet18";
    const mode = resnet ? "raw+sum" : "fixed";
    const run = { model, mode, ...(multi.value ? { seeds } : { seed }) };
    const official = resnet && multi.value
      ? find("resnetMean", { model: "M1", split: "test", level: level.value, stage: "raw" })
      : find(resnet ? "resnet" : multi.value ? "officialMean" : "official", { ...run, split: "official" });
    if (!official && multi.value) return [];
    const website = multi.value ? "websiteMean" : "website";
    const known = find(website, { ...run, split: "known_test" });
    const unknown = find(website, { ...run, split: "unknown_test" });
    const speed = resnet
      ? find(multi.value ? "speedMean" : "speed", { model: "M1", ...(multi.value ? {} : { seed }) })
      : known;
    const speedKey = resnet ? "total_ms_median" : "cpu_fixed_median_ms";
    const version = app.models.find((registered) => registered.id === model)?.weight;
    return [{
      model, mode, version, resnet, known, unknown,
      speedValue: speed?.[multi.value && resnet ? speedKey + "_mean" : speedKey],
      speedSd: multi.value ? speed?.[speedKey + (resnet ? "_std" : "_sd")] : undefined,
      officialValues: metrics.map(([metric, legacy]) => {
        const key = level.value + "_" + metric;
        if (multi.value && resnet) {
          return percent(official?.[legacy + "_mean"], official?.[legacy + "_std"]);
        }
        return percent(official?.[key], multi.value ? official?.[key + "_sd"] : undefined);
      }),
    }];
  });
});
function count(row?: Row) {
  return row?.n ? Number(row.n).toLocaleString("zh-CN") : "—";
}
const counts = computed(() => ({
  official: count(find("official", { split: "official" })),
  known: count(find("website", { split: "known_test", mode: "fixed" })),
  unknown: count(find("website", { split: "unknown_test", mode: "fixed" })),
}));

function fixed(value?: string, scale = 1) {
  return value?.trim() && Number.isFinite(Number(value)) ? (Number(value) * scale).toFixed(2) : "";
}
function percent(value?: string, sd?: string) {
  const result = fixed(value, 100);
  const variation = fixed(sd, 100);
  return result ? result + "%" + (variation ? " ± " + variation : "") : "—";
}
function latency(value?: string, sd?: string) {
  const result = fixed(value);
  const variation = fixed(sd);
  return result ? result + (variation ? " ± " + variation : "") + " ms" : "—";
}
const sourceList = computed(() =>
  (multi.value
    ? [["officialMean", "官方多种子"], ["websiteMean", "web_v2 多种子"], ["resnetMean", "ResNet18 官方 P5"], ["speedMean", "ResNet18 P6 耗时"]]
    : [["official", "官方逐种子"], ["website", "web_v2 逐种子"], ["resnet", "ResNet18 官方"], ["speed", "ResNet18 P6 耗时"]]
  ).map(([key, label]) => ({ index: files.value[key as FileKey]?.index, label })),
);
</script>

<template>
  <section aria-labelledby="performance-title">
    <h2 id="performance-title">历史版本 · 六模型对比</h2>
    <p v-if="problem" role="alert">{{ problem }}</p>
    <p v-else-if="!registry" role="status">正在读取封存结果…</p>
    <template v-else>
      <div class="filters">
        <label>统计范围
          <select v-model="multi">
            <option :value="false">单种子 · Seed {{ registry.seed }}</option>
            <option :value="true">多种子 · 42 / 43 / 44</option>
          </select>
        </label>
        <label>分类层级
          <select v-model="level">
            <option value="fine">细类</option>
            <option value="coarse">粗类</option>
          </select>
        </label>
        <RouterLink to="/scan">商品识别 →</RouterLink>
        <RouterLink to="/study/1">同图即时对比 →</RouterLink>
      </div>
      <p v-if="multi" class="muted">仅列出有三个封存种子的模型。± 为样本标准差，比例指标用百分点，耗时用毫秒。</p>
      <div class="scroll" role="region" aria-label="当前模型综合性能表" tabindex="0">
        <table>
          <thead>
            <tr>
              <th rowspan="2" scope="col">模型与口径</th>
              <th colspan="4" scope="colgroup">官方测试 · {{ counts.official }} 张</th>
              <th scope="colgroup">web_v2 · 已知 {{ counts.known }} 张</th>
              <th scope="colgroup">web_v2 · 未知 {{ counts.unknown }} 张</th>
              <th rowspan="2" scope="col">CPU 单图中位耗时</th>
            </tr>
            <tr>
              <th v-for="metric in metrics" :key="metric[0]" scope="col">{{ metric[2] }}</th>
              <th scope="col">跨域 Top-1</th>
              <th scope="col">误接收率</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in comparisons" :key="row.model" :class="{ selected: row.model === registry.default }">
              <th scope="row">
                {{ row.model }}<small v-if="row.model === registry.default">课设默认模型</small>
                <small>{{ row.mode === "fixed" ? "fixed" : "raw + 父类概率聚合" }}</small>
                <small v-if="!multi && row.version" :title="row.version">SHA-256 {{ row.version.slice(0, 12) }}</small>
              </th>
              <td v-for="(value, i) in row.officialValues" :key="i">{{ value }}</td>
              <td>{{ percent(row.known?.[level + "_accuracy"], multi ? row.known?.[level + "_accuracy_sd"] : undefined) }}<small v-if="row.resnet">未测试</small></td>
              <td>
                {{ percent(row.unknown?.false_accept, multi ? row.unknown?.false_accept_sd : undefined) }}
                <small v-if="!multi && row.unknown">{{ Number(row.unknown.fine_accepted) + Number(row.unknown.coarse_accepted) }} / {{ row.unknown.n }}</small>
                <small v-else-if="row.resnet">未测试</small>
              </td>
              <td>{{ latency(row.speedValue, row.speedSd) }}<small>{{ row.resnet ? "历史 P6" : "web_v2" }}</small></td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="muted">
        Accuracy 为所选层级的 Top-1。Precision、Recall、F1 按该测试集出现的类别做宏平均。
        未知误接收率以 {{ counts.unknown }} 张未知图为分母，接受为细类或粗类均计为误接收。
      </p>
      <details>
        <summary>评价口径与原始结果</summary>
        <p>fixed 用细类和粗类温度 {{ registry.temperature.join(" / ") }}，分级阈值 {{ registry.legacy_thresholds.map(t => t.toFixed(2)).join(" / ") }}。ResNet18 对应早期 M1 的锁定权重，使用原始细类概率及父类聚合。</p>
        <p>web_v2 计时包含解码、预处理与分级决策，排除首次加载。ResNet18 使用历史 P6 端到端计时，环境与 web_v2 有差异。多种子耗时为逐种子中位数的均值和标准差。</p>
        <p>web_v1 为独立的历史网络集，可在实验中心按数据集查看。<RouterLink to="/study/2">实验中心 →</RouterLink></p>
        <ul>
          <li v-for="source in sourceList" :key="source.label"><a :href="'/api/file/' + source.index">下载{{ source.label }} CSV</a></li>
        </ul>
      </details>
    </template>
  </section>
</template>

<style scoped>
th, td { vertical-align: top; }
td { white-space: nowrap; font-variant-numeric: tabular-nums; }
th small, td small { display: block; color: var(--mute); font-weight: 400; }
.selected { background: var(--panel); }
.selected > th { color: var(--leaf); }
</style>
