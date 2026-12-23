<script setup lang="ts">
import { ref, computed, onBeforeUnmount, nextTick, onMounted } from "vue";
import { useRoute } from "vue-router";
import {
  Camera,
  Upload,
  RotateCw,
  Crop,
  Trash2,
  ScanLine,
  Save,
  Settings2,
} from "@lucide/vue";
import {
  api,
  useApp,
  call,
  speak,
  notify,
  recognize,
  type Result,
  type Entry,
} from "./store";
import Answer from "./Result.vue";
import Correction from "./Correction.vue";
const route = useRoute(),
  s = useApp(),
  easy = route.path === "/easy";
const selectedModel = ref(s.prefs.model);
const recognitionModels = computed(() => s.models.filter((m) => m.recognition));
const input = ref<HTMLInputElement>(),
  video = ref<HTMLVideoElement>(),
  preview = ref<HTMLCanvasElement>();
const original = ref<Blob>(),
  camera = ref(false),
  busy = ref(false),
  saving = ref(false),
  saved = ref(""),
  problem = ref(""),
  dragging = ref(false);
const ticket = ref<{ result: Result; signature: string }>(),
  rotation = ref(0),
  editing = ref(false),
  area = ref<number[]>([]),
  box = ref([0, 0, 1, 1]);
const batchBusy = ref(false);
const batchFiles = ref<File[]>([]);
const batchRows = ref<{ name: string; result?: Result; error?: string }[]>([]);
let stream: MediaStream | undefined,
  img: ImageBitmap | undefined,
  alive = true,
  version = 0,
  anchor: number[] = [];
const dims = computed(() =>
  !original.value || !img
    ? [1, 1]
    : rotation.value % 180
      ? [img.height, img.width]
      : [img.width, img.height],
);
function fail(e: unknown) {
  problem.value = e instanceof Error ? e.message : String(e);
  if (easy || s.prefs.autoSpeak) speak(problem.value, s.prefs);
}
function stop() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = undefined;
  camera.value = false;
}
function resetResult() {
  version++;
  ticket.value = undefined;
  saved.value = "";
  problem.value = "";
}
function clear() {
  stop();
  resetResult();
  img?.close();
  img = undefined;
  original.value = undefined;
  rotation.value = 0;
  area.value = [];
  editing.value = false;
  if (input.value) input.value.value = "";
}
function render() {
  const canvas = preview.value;
  if (!canvas || !img) return;
  const [w, h] = dims.value,
    [x, y, cw, ch] =
      area.value.length && !editing.value ? area.value : [0, 0, w, h];
  const scale = Math.min(1, 1050 / Math.max(cw, ch));
  canvas.width = Math.round(cw * scale) || 1;
  canvas.height = Math.round(ch * scale) || 1;
  const ctx = canvas.getContext("2d")!;
  ctx.scale(scale, scale);
  ctx.translate(w / 2 - x, h / 2 - y);
  ctx.rotate((rotation.value * Math.PI) / 180);
  ctx.drawImage(img, -img.width / 2, -img.height / 2);
  if (editing.value) {
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.beginPath();
    ctx.rect(0, 0, w, h);
    const [a, b, c, d] = box.value;
    ctx.rect(a, b, c, d);
    ctx.fillStyle = "#0009";
    ctx.fill("evenodd");
    ctx.lineWidth = 3 / scale;
    ctx.strokeStyle = "white";
    ctx.strokeRect(a, b, c, d);
  }
}
async function select(f?: Blob) {
  if (!f || busy.value || saving.value || batchBusy.value) return;
  clear();
  const v = version;
  try {
    if (
      f.size > 12 * 1024 ** 2 ||
      !["image/jpeg", "image/png", "image/webp"].includes(f.type)
    )
      throw Error("请选择 12 MiB 内的 JPEG、PNG 或 WebP");
    const bitmap = await createImageBitmap(f);
    if (
      bitmap.width * bitmap.height > 16000000 ||
      Math.max(bitmap.width, bitmap.height) > 8192
    ) {
      bitmap.close();
      throw Error("图片过大，请先缩小至 1600 万像素以内");
    }
    if (v !== version || !alive) {
      bitmap.close();
      return;
    }
    img = bitmap;
    original.value = f;
    rotation.value = 0;
    box.value = [0, 0, img.width, img.height];
    await nextTick();
    render();
  } catch (e) {
    fail(e);
  }
}
function rotate() {
  resetResult();
  rotation.value = (rotation.value + 90) % 360;
  area.value = [];
  editing.value = false;
  render();
}
function crop() {
  if (editing.value) {
    const [x, y, w, h] = box.value;
    if (
      !box.value.every(Number.isInteger) ||
      x < 0 ||
      y < 0 ||
      w < 1 ||
      h < 1 ||
      x + w > dims.value[0] ||
      y + h > dims.value[1]
    )
      return fail("请检查裁剪范围");
    area.value = [...box.value];
  } else box.value = [0, 0, ...dims.value];
  resetResult();
  editing.value = !editing.value;
  render();
}
function point(e: PointerEvent, start = false) {
  if (!editing.value) return;
  const c = preview.value!,
    b = c.getBoundingClientRect();
  const [x, y] = [e.clientX - b.x, e.clientY - b.y].map((v, i) =>
    Math.round(
      Math.max(0, Math.min(1, v / (i ? b.height : b.width))) * dims.value[i],
    ),
  );
  if (start) {
    anchor = [x, y];
    c.setPointerCapture(e.pointerId);
  } else if (c.hasPointerCapture(e.pointerId)) {
    box.value = [
      Math.min(x, anchor[0]),
      Math.min(y, anchor[1]),
      Math.abs(x - anchor[0]),
      Math.abs(y - anchor[1]),
    ];
    render();
  }
}
async function openCamera() {
  clear();
  const v = version;
  try {
    const media = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });
    if (!alive || v !== version) {
      media.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = media;
    camera.value = true;
    await nextTick();
    video.value!.srcObject = media;
  } catch {
    stop();
    fail("无法打开摄像头，请检查设备和浏览器权限，或改用上传图片。");
  }
}
function shoot() {
  const v = video.value!,
    c = document.createElement("canvas");
  if (!v.videoWidth) return fail("摄像头尚未就绪");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d")!.drawImage(v, 0, 0);
  c.toBlob((blob) => blob && select(blob), "image/jpeg", 0.95);
}
async function save() {
  if (!ticket.value || saved.value || saving.value || s.prefs.privacy) return;
  saving.value = true;
  try {
    let image: string | undefined;
    if (s.prefs.images)
      image = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result).split(",")[1]);
        reader.onerror = reject;
        reader.readAsDataURL(original.value!);
      });
    saved.value = await call<string>("/records", "POST", {
      ...ticket.value,
      image,
    });
    notify("已保存至足迹");
  } catch (e) {
    fail("保存失败，" + String(e));
  } finally {
    saving.value = false;
  }
}
async function run() {
  if (!original.value || busy.value || batchBusy.value) return;
  busy.value = true;
  resetResult();
  const v = version;
  try {
    const t = await recognize(selectedModel.value, original.value, rotation.value, area.value);
    if (!alive || v !== version) return;
    ticket.value = t;
    if (easy || s.prefs.autoSpeak) speak(s.title(t.result), s.prefs);
    if (s.prefs.autoSave && !s.prefs.privacy) await save();
  } catch (e) {
    fail(e);
  } finally {
    busy.value = false;
  }
}
async function runBatch() {
  if (batchBusy.value || busy.value || saving.value || !batchFiles.value.length) return;
  const model = selectedModel.value;
  const files = [...batchFiles.value];
  batchBusy.value = true;
  batchRows.value = [];
  try {
    for (const file of files) {
      if (!alive) break;
      try {
        const { result } = await recognize(model, file);
        if (alive) batchRows.value.push({ name: file.name, result });
      } catch (e) {
        if (alive) batchRows.value.push({ name: file.name, error: e instanceof Error ? e.message : String(e) });
      }
    }
  } finally {
    batchBusy.value = false;
  }
}
onMounted(async () => {
  if (route.query.from) {
    const r = await call<Entry>("/records/" + route.query.from);
    if (r.asset) {
      const response = await fetch(api + "/images/" + r.asset);
      await select(await response.blob());
      if (original.value) {
        rotation.value = r.result.rotation;
        area.value = r.result.crop || [];
        render();
        await run();
      }
    }
  }
});
onBeforeUnmount(() => {
  alive = false;
  clear();
  window.speechSynthesis?.cancel();
});
</script>
<template>
  <section :class="{ easy }">
    <div class="heading">
      <h1>{{ easy ? "简易识别" : "识别商品" }}</h1>
      <RouterLink to="/settings"><Settings2 />语音与显示</RouterLink>
    </div>
    <div class="labnav">
      <label>识别模型
        <select v-model="selectedModel" :disabled="busy || saving || batchBusy" @change="resetResult">
          <option v-for="m in recognitionModels" :key="m.id" :value="m.id">{{ m.recognition }} · {{ m.id }}</option>
        </select>
      </label>
      <RouterLink v-if="!easy" to="/study/1">同图对比</RouterLink>
    </div>
      <p class="muted">
      一次拍一件商品，让包装或果蔬清晰入镜。仅支持图鉴内 81 种商品，其他商品也可能被高置信度误认。{{
        s.prefs.privacy
          ? "隐私模式，不保存本次识别。"
          : s.prefs.autoSave
            ? "识别后自动保存。"
            : "仅在你手动保存时写入足迹。"
      }}
    </p>
    <div class="workspace">
      <div>
        <div
          class="frame"
          :class="{ dragging }"
          @dragover.prevent="dragging = true"
          @dragleave="dragging = false"
          @drop.prevent="
            dragging = false;
            select($event.dataTransfer?.files[0]);
          "
        >
          <video
            v-if="camera"
            ref="video"
            autoplay
            muted
            playsinline
            aria-label="摄像头预览"
          ></video>
          <canvas
            v-else-if="original"
            ref="preview"
            :style="{ touchAction: editing ? 'none' : 'auto' }"
            aria-label="已选图片预览"
            @pointerdown="point($event, true)"
            @pointermove="point($event)"
          />
          <div v-else class="center">
            <img width="140" src="/art/fine4.svg" alt="" />
            <h2>选择一张商品照片</h2>
            <p v-if="!easy">也可以把图片拖到这里</p>
            <small>JPEG、PNG、WebP · 最大 12 MiB</small>
          </div>
        </div>
        <input
          ref="input"
          hidden
          type="file"
          accept="image/jpeg,image/png,image/webp"
          @change="select(input?.files?.[0])"
        />
        <fieldset :disabled="busy || saving || batchBusy" class="actions">
          <template v-if="camera"
            ><button class="primary" @click="shoot"><Camera />拍照</button
            ><button @click="stop">取消拍摄</button></template
          >
          <template v-else>
            <button
              v-if="original"
              class="primary"
              :disabled="editing"
              @click="run"
            >
              <ScanLine />{{
                busy ? "正在识别…" : ticket ? "重新识别" : "开始识别"
              }}
            </button>
            <button :class="{ primary: !original }" @click="input?.click()">
              <Upload />{{ original ? "更换图片" : "选择图片" }}
            </button>
            <button @click="openCamera"><Camera />打开摄像头</button>
            <template v-if="original"
              ><button @click="rotate"><RotateCw />旋转</button
              ><button @click="crop">
                <Crop />{{ editing ? "应用裁剪" : "手动裁剪" }}</button
              ><button @click="clear"><Trash2 />清除</button></template
            >
          </template>
        </fieldset>
        <div v-if="editing">
          <p>拖出裁剪范围，或按像素输入坐标。再点“应用裁剪”。</p>
          <div class="edits">
            <label v-for="(label, i) in ['左', '上', '宽', '高']" :key="i"
              >{{ label
              }}<input
                type="number"
                min="0"
                :max="dims[i % 2]"
                v-model.number="box[i]"
                @change="render"
            /></label>
          </div>
          <button
            @click="
              editing = false;
              render();
            "
          >
            取消裁剪
          </button>
        </div>
      </div>
      <div>
        <p role="alert" class="warning" v-if="problem">
          <img width="60" src="/art/fine67.svg" alt="" />{{ problem }}
        </p>
        <div role="status" aria-live="polite" class="sr">
          {{ busy ? "正在识别" : ticket ? s.title(ticket.result) : "" }}
        </div>
        <div v-if="busy" class="empty">
          <img class="pulse" src="/art/fine6.svg" alt="" />模型正在识别…
        </div>
        <template v-else-if="ticket"
          ><Answer :r="ticket.result" :easy="easy"
            ><template #save>
              <div v-if="!s.prefs.privacy && ticket.signature">
                <button
                  class="primary"
                  v-if="!saved"
                  @click="save"
                  :disabled="saving"
                >
                  <Save />保存记录
                </button>
                <template v-else
                  ><RouterLink :to="'/journal/' + saved"
                    >已保存 · 查看记录 →</RouterLink
                  ><Correction :id="saved"
                /></template></div></template></Answer
        ></template>
        <div v-else-if="!easy" class="guide">
          <img src="/art/fine41.svg" alt="" width="96" />
          <h2>拍得更清楚</h2>
          <p>
            避开反光和重叠，让商品尽量占满画面。结果不确定时，可以换个角度再拍。
          </p>
          <RouterLink to="/easy">切换到大字简易模式 →</RouterLink>
        </div>
      </div>
    </div>
    <details v-if="!easy" class="result">
      <summary>批量识别</summary>
      <p class="muted">一次选多张照片，逐张使用当前模型识别。批量结果仅在本页显示。</p>
      <fieldset class="actions" :disabled="busy || saving || batchBusy">
        <label>选择批量图片
          <input type="file" multiple accept="image/jpeg,image/png,image/webp"
            @change="batchFiles = Array.from(($event.target as HTMLInputElement).files ?? []); batchRows = []" />
        </label>
        <button class="primary" :disabled="!batchFiles.length" @click="runBatch">开始批量识别</button>
      </fieldset>
      <p v-if="batchBusy || batchRows.length" role="status">
        {{ batchBusy ? "正在识别" : "批量识别结束" }} · {{ batchRows.length }} / {{ batchFiles.length }}
      </p>
      <ol v-if="batchRows.length">
        <li v-for="(row, i) in batchRows" :key="i">
          <b>{{ row.name }}</b> ·
          <template v-if="row.result">
            {{ row.result.route === "coarse" ? "仅大类 · " : "" }}{{ s.title(row.result) }}
            <small> · {{ row.result.model }} · {{ row.result.ms.toFixed(1) }} ms</small>
          </template>
          <span v-else>失败 · {{ row.error }}</span>
        </li>
      </ol>
    </details>
    <p class="notice">
      仅支持图鉴内的商品，分数不保证正确。请勿仅凭本工具确认过敏原、食品安全或药品。
    </p>
  </section>
</template>

