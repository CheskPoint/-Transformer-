import { defineStore } from "pinia";
import { ref } from "vue";
export type Product = { id: number; name: string; en: string; parent: number };
export type Score = {
  id: number;
  logit: number | null;
  score: number;
  softmax: number;
};
export type Result = {
  id: string;
  model: string;
  version: string;
  device: string;
  weight: string;
  created: string;
  ms: number;
  total_ms: number;
  consistent: boolean;
  rotation: number;
  crop: number[] | null;
  threshold?: [number, number];
  route: "fine" | "coarse" | "reject";
  fine: Score;
  coarse: Score;
  candidates: Score[];
};
export type Entry = {
  id: string;
  result: Result;
  asset: string | null;
  note: string;
  correction: number | null;
  created: string;
  fine: number;
  coarse: number;
};
export type Page = { total: number; items: Entry[] };
export type Settings = {
  font: number;
  contrast: boolean;
  reduce: boolean;
  speech: boolean;
  autoSpeak: boolean;
  rate: number;
  voice: string;
  autoSave: boolean;
  images: boolean;
  privacy: boolean;
  model: string;
};
export type Config = { value: Settings; size: number; count: number };
type Model = {
  id: string;
  status: string;
  weight: string;
  dual: boolean;
  epoch: number;
  recognition: string | null;
};
type Star = { id: number; record: string | null; product: number | null };
export const message = ref(""),
  failed = ref(false);
let timer = 0;
export function notify(msg: string, bad = false) {
  clearTimeout(timer);
  failed.value = bad;
  message.value = msg;
  timer = window.setTimeout(() => (message.value = ""), 5000);
}
export const api = "/api/v1";
export async function request(path: string, method = "GET", data?: unknown) {
  const raw = data instanceof Blob;
  const res = await fetch(api + path, {
    method,
    headers: {
      "X-Vision": "1",
      ...(raw ? {} : { "Content-Type": "application/json" }),
    },
    body: raw ? data : JSON.stringify(data),
    signal: AbortSignal.timeout(path === "/restore" ? 180000 : 80000),
  });
  if (!res.ok) throw Error((await res.json()).error?.message || "请求失败");
  return res;
}
export async function call<T = unknown>(
  path: string,
  method = "GET",
  data?: unknown,
): Promise<T> {
  return (await (await request(path, method, data)).json()).data;
}
export function recognize(model: string, photo: Blob, rotation = 0, crop: number[] = []) {
  const query = new URLSearchParams({ model, rotation: String(rotation), crop: crop.join(",") });
  return call<{ result: Result; signature: string }>("/recognize?" + query, "POST", photo);
}
export function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob),
    a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
export const pct = (n: number) => (100 * n).toFixed(1) + "%";
export const date = (iso: string) =>
  new Date(iso).toLocaleString("zh-CN", { hour12: false });
export const art = (id: number, coarse = false) =>
  "/art/" + (coarse ? "coarse" : "fine") + id + ".svg";
export function matches(p: Product, q: string) {
  return (p.name + " " + p.en)
    .toLowerCase()
    .replaceAll("-", " ")
    .includes(q.trim().toLowerCase().replaceAll("-", " "));
}
export function speak(msg: string, p: Settings) {
  if (!p.speech) return;
  if (!window.speechSynthesis) return notify("浏览器不支持语音合成", true);
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(msg);
  u.lang = "zh-CN";
  u.rate = p.rate;
  const voices = speechSynthesis.getVoices().filter((v) => v.localService);
  const voice =
    voices.find((v) => v.voiceURI === p.voice) ||
    voices.find((v) => v.lang.startsWith("zh"));
  if (!voice) return notify("未找到本机中文语音，请检查系统语音包", true);
  u.voice = voice;
  u.onerror = (e) => {
    if (!["canceled", "interrupted"].includes(e.error))
      notify("无法朗读，请检查本地语音包", true);
  };
  speechSynthesis.speak(u);
}
export const useApp = defineStore("vision", () => {
  const products = ref<Product[]>([]),
    groups = ref<Product[]>([]),
    stars = ref<Star[]>([]),
    models = ref<Model[]>([]);
  const prefs = ref<Settings>({} as Settings),
    ready = ref(false);
  async function refresh() {
    stars.value = await call<Star[]>("/favorites");
  }
  async function init() {
    const [p, g, m, c] = await Promise.all([
      call<Product[]>("/products"),
      call<Product[]>("/categories"),
      call<Model[]>("/models"),
      call<Config>("/settings"),
      refresh(),
    ]);
    products.value = p;
    groups.value = g;
    models.value = m;
    prefs.value = c.value;
    ready.value = true;
  }
  function star(value: number | string) {
    return stars.value.find((v) =>
      typeof value === "number" ? v.product === value : v.record === value,
    );
  }
  async function toggle(value: number | string) {
    const found = star(value);
    if (found) await call("/favorites/" + found.id, "DELETE");
    else
      await call(
        "/favorites",
        "POST",
        typeof value === "number" ? { product: value } : { record: value },
      );
    await refresh();
    notify(found ? "已移出收藏" : "已加入收藏");
  }
  const title = (r: Result) =>
    r.route === "reject"
      ? "不确定，建议重新拍摄"
      : r.route === "fine"
        ? products.value[r.fine.id].name
        : groups.value[r.coarse.id].name;
  const icon = (r: Result) =>
    r.route === "reject"
      ? art(67)
      : r.route === "fine"
        ? art(r.fine.id)
        : art(r.coarse.id, true);
  return {
    products,
    groups,
    stars,
    models,
    prefs,
    ready,
    init,
    refresh,
    star,
    toggle,
    title,
    icon,
  };
});
