<script setup lang="ts">
import {computed,ref,onMounted} from "vue"
type Row=Record<string,string>
const ranking=ref<Row[]>([]), seeds=ref<Row[]>([]), validation=ref<Row[]>([])
const problem=ref(false),source=ref(-1),tab=ref("test")
const pct=(n:string|number)=>(Number(n)*100).toFixed(2)+"%"
const leader=computed(()=>ranking.value[0])
const pool=computed(()=>ranking.value.filter(r=>r.model.startsWith("F42")))
const rates=["0.0003","0.001","0.003"]
function val(m:string,lr:string){
 const r=validation.value.find(r=>r.model===m&&r.head_lr===lr)
 return r?pct(r.val_fine_accuracy):"—"
}
onMounted(async()=>{
 try{
 const res=await fetch("/api/config")
 const files:{source:string}[]=(await res.json()).files
 async function load(name:string){
  const id=files.findIndex(f=>f.source==="course25/"+name+".csv")
  if(name==="official-test")source.value=id
  const response=await fetch("/api/table/"+id)
  if(!response.ok)throw Error(name)
  return await response.json()
 }
 ;[ranking.value,seeds.value,validation.value]=await Promise.all(["official-test","seeds","validation"].map(load))
 }catch{problem.value=true}
})
</script>
<template>
<section class="latest" aria-label="25 轮重训">
<p v-if="problem" role="alert">无法加载重训数据，请检查本地实验文件。</p>
<template v-else-if="leader && seeds.length">
<div class="lead">
<div>
<small>当前主模型　/　DINOv2 · 25 轮 · 种子 42</small>
<h2>{{leader.model}}</h2>
<div class="numbers">
<div><strong>{{pct(leader.fine_accuracy)}}</strong>官方细类准确率</div>
<div><strong>{{pct(leader.fine_macro_f1)}}</strong>宏平均 F1</div>
<div><strong>{{pct(seeds[0].web_accuracy)}}</strong>网络已知类 · 130 张</div>
</div>
</div>
<div class="pool">
<b>池化方式与细类准确率</b>
<div class="barline" v-for="r in pool" :key="r.model">
<span>{{r.model==='F42'?'CLS + 均值':r.model==='F42-CLS'?'仅 CLS':'CLS + 注意力'}}</span>
<span class="track"><i :style="{width:pct(r.fine_accuracy)}"/></span><b>{{pct(r.fine_accuracy)}}</b>
</div>
</div>
</div>
<p>官方测试共 2,485 张，主模型细类首选正确 2,309 张。网站按验证集校准，细类门限 98%，粗类门限 60%。40 张未知图中仍有 {{seeds[0].accepted}} 张被误接收，识别范围限于图鉴内的 81 类商品。</p>
<div class="tabs">
<button v-for="t in [['test','官方测试 · 12 组'],['val','学习率 · 36 组'],['seeds','主模型复验']]" :key="t[0]" :aria-pressed="tab===t[0]" @click="tab=t[0]">{{t[1]}}</button>
<RouterLink to="/study/2">曲线与原始数据 →</RouterLink>
</div>
<template v-if="tab==='seeds'">
<p>固定分类头学习率 0.001。官方和网络已知类均采用未校准细类首选。误接收按各次训练在验证集确定的门限计算。</p>
<div class="scroll"><table><thead><tr><th>种子</th><th>官方准确率</th><th>宏平均 F1</th><th>网络已知类</th><th>未知误接收率</th><th>输出覆盖率</th></tr></thead>
<tbody><tr v-for="s in seeds" :key="s.seed"><th>{{s.seed}}</th><td v-for="k in ['accuracy','macro_f1','web_accuracy','false_accept','coverage']" :key="k">{{pct(s[k])}}</td></tr></tbody></table></div>
<p class="muted">标准差按样本标准差计算。输出覆盖率为官方测试中给出细类或粗类的比例。</p>
</template>
<template v-else>
<p class="muted" v-if="tab==='test'">按未校准细类准确率排序。统一学习率 0.001，种子 42。下方历史模型沿用原权重与评价口径。 <a :href="'/api/file/'+source">下载 CSV</a></p>
<p v-else>各学习率在 296 张验证图上的细类准确率。正式测试预先固定学习率 0.001。</p>
<div class="scroll rankings" tabindex="0"><table>
<thead><tr><th>方案</th><template v-if="tab==='test'"><th>准确率</th><th>宏平均 F1</th><th>参数量</th></template><template v-else><th v-for="lr in rates" :key="lr">{{lr}}</th></template></tr></thead>
<tbody><tr v-for="r in ranking" :key="r.model"><th>{{r.model}}</th><template v-if="tab==='test'"><td>{{pct(r.fine_accuracy)}}</td><td>{{pct(r.fine_macro_f1)}}</td><td>{{(+r.parameters).toLocaleString()}}</td></template><template v-else><td v-for="lr in rates" :key="lr">{{val(r.model,lr)}}</td></template></tr></tbody>
</table></div>
</template>
</template>
<p v-else>正在加载实验记录…</p>
</section>
</template>
<style scoped>
.latest {min-width:0;margin-bottom:2.5rem}
.lead {display:grid;grid-template-columns:1.2fr 1fr;gap:1.8rem;padding:1.4rem;background:var(--panel);border:1px solid var(--line);border-radius:16px;align-items:center}
h2{margin:.3rem 0 1rem;font-size:1.65rem}
small,.numbers{color:var(--mute)}
.numbers,.tabs{display:flex;gap:1rem;flex-wrap:wrap;align-items:center}
.numbers{font-size:.88rem}
strong{display:block;color:var(--leaf);font-size:1.55rem}
.barline{display:grid;grid-template-columns:7rem 1fr 4.6rem;align-items:center;font-size:.9rem;margin:.7rem 0;gap:.35rem}
.track,i{height:.55rem;display:block;border-radius:.3rem;background:var(--line)}
i{background:var(--mute)}
.barline:first-of-type i,button[aria-pressed=true]{background:var(--leaf);color:var(--dark)}
.tabs{gap:.55rem}
th,td{font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
th:first-child{text-align:left}
tbody tr:first-child{color:var(--leaf);background:var(--panel)}
@media(max-width:950px){.lead{grid-template-columns:1fr;gap:1rem;padding:1rem}.barline{grid-template-columns:6.5rem 1fr 4rem}.numbers{gap:.8rem}}
</style>
