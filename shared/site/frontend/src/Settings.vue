<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from "vue";
import {
  useApp,
  call,
  notify,
  download,
  request,
  speak,
  type Settings,
  type Config,
} from "./store";
const s = useApp(),
  p = ref({ ...s.prefs }),
  space = ref<Config>(),
  voices = ref<SpeechSynthesisVoice[]>([]),
  health = ref<{ device: string; version: string }>();
function voicesChanged() {
  voices.value =
    window.speechSynthesis?.getVoices().filter((v) => v.localService) || [];
}
async function load() {
  s.models = await call<typeof s.models>("/models");
  space.value = await call<Config>("/settings");
  health.value = await call("/health");
}
onMounted(() => {
  voicesChanged();
  window.speechSynthesis?.addEventListener("voiceschanged", voicesChanged);
  load();
});
onBeforeUnmount(() =>
  window.speechSynthesis?.removeEventListener("voiceschanged", voicesChanged),
);
async function save() {
  s.prefs = await call<Settings>("/settings", "PATCH", p.value);
  p.value = { ...s.prefs };
  notify("设置已保存");
}
async function backup() {
  download(
    await (await request("/backup", "POST")).blob(),
    "GroceryVision-" + Date.now() + ".zip",
  );
  notify("备份已生成，请妥善保管");
}
async function restore(e: Event) {
  const el = e.target as HTMLInputElement,
    file = el.files?.[0];
  el.value = "";
  if (
    !file ||
    !confirm(
      "将以备份替换当前设置、记录和收藏。恢复前会保存安全副本，确认继续？",
    )
  )
    return;
  const name = await call<string>("/restore", "POST", file);
  await s.init();
  p.value = { ...s.prefs };
  await load();
  notify("已恢复。安全副本存于 storage/exports/" + name);
}
async function clear() {
  if (confirm("确定清空全部识别记录、纠错与相关原图？已导出的备份不会删除。")) {
    await call("/records?confirm=true", "DELETE");
    await s.refresh();
    await load();
    notify("历史已清空");
  }
}
</script>
<template>
  <h1>设置</h1>
  <form @submit.prevent="save">
    <section class="setting">
      <h2>阅读与操作</h2>
      <div>
        <label
          >字体大小 · {{ p.font }} px<input
            type="range"
            min="16"
            max="28"
            v-model.number="p.font"
        /></label>
        <label><input type="checkbox" v-model="p.contrast" />高对比度</label>
        <label><input type="checkbox" v-model="p.reduce" />减少动画</label>
      </div>
    </section>
    <section class="setting">
      <h2>语音辅助</h2>
      <div>
        <label><input type="checkbox" v-model="p.speech" />启用朗读</label>
        <label
          ><input
            type="checkbox"
            v-model="p.autoSpeak"
            :disabled="!p.speech"
          />识别后自动播报</label
        >
        <label
          >语速 · {{ p.rate }} 倍<input
            type="range"
            min=".5"
            max="2"
            step=".1"
            v-model.number="p.rate"
        /></label>
        <label
          >本机语音<select v-model="p.voice">
            <option value="">系统中文语音</option>
            <option v-for="v in voices" :value="v.voiceURI" :key="v.voiceURI">
              {{ v.name }}
            </option>
          </select></label
        >
        <button
          type="button"
          :disabled="!p.speech"
          @click="speak('欢迎使用识物。请拍摄一件商品。', p)"
        >
          试听
        </button>
      </div>
    </section>
    <section class="setting">
      <h2>保存与隐私</h2>
      <div>
        <label
          ><input
            type="checkbox"
            v-model="p.privacy"
            @change="p.autoSave = false"
          />隐私模式</label
        >
        <p>
          隐私模式下不保存新照片和识别结果。已有记录和主动收藏的图鉴商品仍然保留。
        </p>
        <label
          >保存方式<select v-model="p.autoSave" :disabled="p.privacy">
            <option :value="false">手动保存</option>
            <option :value="true">识别后自动保存</option>
          </select></label
        >
        <label
          ><input
            type="checkbox"
            v-model="p.images"
            :disabled="p.privacy"
          />保留原图，以便重新识别</label
        >
        <small>保存的原图包括裁剪范围外的内容和原文件元数据。</small>
      </div>
    </section>
    <section class="setting">
      <h2>本机模型</h2>
      <div>
        <label
          >识别模型<select v-model="p.model">
            <option v-for="m in s.models.filter(m => m.recognition)" :value="m.id" :key="m.id">
              {{ m.recognition }} · {{ m.id }} · {{ m.status }}
            </option>
          </select></label
        >
        <p>
          {{ health?.device.toUpperCase() }} · 权重
          {{ s.models.find((m) => m.id === p.model)?.weight.slice(0, 16) }}…
        </p>
        <small>默认 SingleAttention+Melon（42）。识别前验证模型文件，切换后首次加载可能稍慢。</small>
      </div>
    </section>
    <div class="savebar"><button class="primary">保存设置</button></div>
  </form>
  <section class="setting">
    <h2>数据管理</h2>
    <div>
      <p>
        {{ space?.count }} 条记录 · 本机占用
        {{ ((space?.size || 0) / 1048576).toFixed(2) }} MiB
      </p>
      <div class="actions">
        <button @click="backup">备份 ZIP</button
        ><button @click="($refs.file as HTMLInputElement).click()">
          恢复备份</button
        ><input type="file" hidden ref="file" accept=".zip" @change="restore" />
        <button class="danger" @click="clear">清空历史</button>
      </div>
      <small>恢复依赖本机 backup.key。备份包含私人数据，未经加密。</small>
    </div>
  </section>
  <section class="setting">
    <h2>关于识物</h2>
    <div>
      Grocery Vision {{ health?.version }}
      <p>基于轻量化视觉 Transformer 的视障辅助商品细粒度分类与层次化识别研究</p>
      <p>
        仅支持 Grocery Store Dataset
        中的已知类别。拒识不能检测所有未知商品。本应用未经过真实视障人士使用验证。
      </p>
    </div>
  </section>
</template>
