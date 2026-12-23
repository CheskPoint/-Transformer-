'use strict'
export function mount(host,id){
host.innerHTML='<link rel="stylesheet" href="/lab/style.css"><h1></h1><div id="view"></div><output role="alert" hidden></output>'
const $=q=>host.querySelector(q), view=$('#view'),pages=['商品识别','模型对比','实验中心','测试中心','错误案例分析','算法演进与技术决策','历史记录']
const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const pct=x=>(100*Number(x)).toFixed(2)+'%',num=x=>typeof x==='number'?Number(x.toFixed(5)):x
const opt=(list,sel)=>list.map(x=>'<option '+(sel===x?'selected':'')+'>'+esc(x)+'</option>').join('')
const table=(h,rows)=>'<div class="wrap"><table><thead><tr>'+h.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(num(x))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
let cfg,timer,toast,picture,preview,page
function warn(e){$('output').hidden=false;$('output').textContent=e.message||e;clearTimeout(toast);toast=setTimeout(()=>$('output').hidden=true,4800)}

async function api(path,method='GET',body){
 const r=await fetch('/api/'+path,{method,body,headers:{'x-lab':'1'}})
 if(!r.ok)throw Error((await r.json().catch(()=>({}))).detail||'操作失败，检查本地服务')
 return r.json()
}
function download(data,name){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download=name+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}
function batch(){
 view.innerHTML='<section class="compact"><p>主模型在官方测试中细类答对 2,309 / 2,485 张，网络已知类答对 84 / 130 张。主模型在官方测试中细类答对 2,309 / 2,485 张，网络已知类答对 84 / 130 张。开发集可复测。官方测试与 web_v2 已锁定，已有批次仅开放结果查阅。正确与错误按细类 Top-1 统计。</p><div class="strip"><select id="ds"><option value="errors29">重复错例 · 29 张</option><option value="val">开发验证 · 296 张</option><option value="official" disabled>官方测试 · 锁定</option><option value="web_v2" disabled>web_v2 · 锁定</option></select><select id="model">'+opt(cfg.models,cfg.default)+'</select><button class="go" id="start">开始测试</button><button id="cancel">取消</button></div><hr><div id="status"></div><div id="formal"></div><a href="/#/study/2">查看正式实验数据 →</a></section>'
 api('formal').then(a=>{if(page===3&&a.length)$('#formal').innerHTML='<h3>历史六模型 · 封存回执</h3>'+table(['数据集','图片数','执行秒数','回执 SHA-256 前缀'],a.map(r=>[r.dataset,r.samples,r.seconds.toFixed(1),r.sha256.slice(0,12)]))+'<p>官方批次包含历史输出复算，网络批次只计成功运行。两者耗时不能直接比较。</p>'}).catch(warn)
 let job
 const poll=async()=>{try{job=await api('jobs')}catch(e){clearInterval(timer);warn(e);return};if(page!==3)return
 const active=['运行中','取消中'].includes(job.state)
 $('#cancel').disabled=job.state!=='运行中';$('#start').disabled=active
 $('#status').innerHTML=!job.id?'<p>暂无任务</p>':'<h2>'+esc(job.model)+' · '+esc(job.dataset)+'　'+job.state+'</h2><progress value="'+job.done+'" max="'+job.total+'"></progress><p>'+job.done+' / '+job.total+'　正确 '+job.correct+'　错误 '+job.wrong+'　耗时 '+job.seconds.toFixed(2)+' s</p>'+esc(job.error)+(job.metrics?table(['最终指标','值'],Object.entries(job.metrics)):'')
 if(!active)clearInterval(timer)}
 $('#start').onclick=async()=>{try{await api('jobs?'+new URLSearchParams({model:$('#model').value,dataset:$('#ds').value}),'POST');clearInterval(timer);timer=setInterval(poll,900);poll()}catch(e){warn(e)}}
 $('#cancel').onclick=async()=>{try{await api('jobs/'+job.id,'DELETE');poll()}catch(e){warn(e)}}
 timer=setInterval(poll,900);poll()
}
async function cases(){
 const rows=await api('cases');if(page!==4)return
 function explain(r){
 if(r.note)return '<p>'+esc(r.note)+'</p>'; const key=r.path.split('/').at(-1)
 const idea={'Avocado_003.jpg':'外形或颜色可能主导粗类判断。可复核果皮纹理，甜瓜专家无法改变该粗类错判。','Cantaloupe_001.jpg':'可能缺少网纹或切面信息。核查品种标注，细类证据不足时只报告 Melon。','Arla-Mild-Vanilla-Yoghurt_001.jpg':'品牌或口味文字可能难辨。可检查反光和朝向，OCR 尚待验证。'}[key]
 return idea?'<p><b class="tag">待验证</b>　'+idea+'</p>':''
 }
 const parent=label=>cfg.labels.coarse_names[cfg.labels.parents[cfg.labels.fine_names.indexOf(label)]]
 view.innerHTML='<p>已核验清单、目录与图像摘要。实物品种、包装遮挡和外观相似等原因仍需核查。重复错例指 SingleAttention 三个种子均错。</p><div class="strip"><select id="group">'+opt([...new Set([...rows].reverse().map(r=>r.group))])+'</select><select id="type">'+opt(['全部父类','Melon','Yoghurt',...new Set(rows.map(r=>r.parent).filter(p=>!['Melon','Yoghurt'].includes(p)))])+'</select><span id="count"></span></div><div class="gallery"></div>'
 function refresh(){let n=0
 $('.gallery').innerHTML=rows.map((r,i)=>{
 if(r.group!==$('#group').value||($('#type').selectedIndex&&r.parent!==$('#type').value))return ''
 n++;return '<article><img loading="lazy" alt="'+esc(r.truth)+'" src="/api/image/'+i+'"><h3>'+esc(r.truth)+' / '+esc(r.parent)+'</h3>'+table(['模型','预测','置信度','与真值比较'],r.pred.map(([m,f,p])=>[m,f,pct(p),f===r.truth?'正确':parent(f)===r.parent?'同父错':'跨父错']))+'<p>相对 F42 · '+esc(r.pred.slice(1).filter(x=>(x[1]===r.truth)!==(r.pred[0][1]===r.truth)).map(x=>x[0]+(x[1]===r.truth?' 纠正':' 新错')).join('、')||'正误未变')+'</p>'+explain(r)+'</article>'}).join('')
 $('#count').textContent=n+' 张'}
 $('#type').onchange=$('#group').onchange=refresh;refresh()
}

function plot(rows,key,file){
 const canvas=$('canvas'),ctx=canvas.getContext('2d'),matrix=file.title.includes('矩阵'),curve=file.stage==='训练曲线'||file.title.endsWith('风险覆盖')
 const cols=Object.keys(rows[0]||{}),keys=cols.slice(1)
 canvas.hidden=!rows.length;canvas.width=1000;canvas.height=matrix?860:330;ctx.font='16px Segoe UI';ctx.fillStyle='#afbfca';canvas.onmousemove=null
 $('#hint').textContent=''
 if(!rows.length)return
 if(matrix){
 const n=keys.length,size=800/n,peak=Math.max(1,...rows.flatMap(r=>keys.map(k=>+r[k])))
 rows.forEach((r,i)=>keys.forEach((k,j)=>{ctx.fillStyle=+r[k]?'rgba('+(j===i?'130,230,187':'255,157,86')+','+(.35+.65*r[k]/peak)+')':'#19242c';ctx.fillRect(70+j*size,30+i*size,size-1,size-1)}))
 ctx.fillStyle='#afbfca';ctx.fillText('纵向真值 ↓     横向预测 →     绿色正确 / 橙色混淆     移动指针查数',68,20)
 canvas.onmousemove=e=>{let x=Math.floor((e.offsetX*1000/canvas.clientWidth-70)/size),y=Math.floor((e.offsetY*860/canvas.clientHeight-30)/size)
 if(rows[y]&&keys[x])$('#hint').textContent=rows[y][cols[0]]+' → '+keys[x]+'　'+rows[y][keys[x]]+' 张'}
 return}
 if(!key){canvas.hidden=true;return}
 const series=curve&&key==='train_loss'?['train_loss','val_loss']:[key]
 let data=rows.filter(r=>r[key]!==''&&Number.isFinite(+r[key]))
 if(!curve)data=data.slice(0,10)
 if(!data.length){canvas.hidden=true;return}if(!curve){canvas.height=data.length*31+14;ctx.font='16px Segoe UI'}
 const max=Math.max(.00001,...data.flatMap(r=>series.map(k=>Math.abs(+r[k]))))
 if(curve){
 for(let i=0;i<5;i++){let y=275-i*57;ctx.fillText((max*i/4).toFixed(3),5,y+5);ctx.fillRect(70,y,890,0.5)}
 series.forEach((k,j)=>{ctx.strokeStyle=ctx.fillStyle=['#83e6bb','#ffc37f'][j];ctx.lineWidth=3;ctx.fillText(k,90+j*240,25);ctx.beginPath();data.forEach((r,i)=>ctx.lineTo(70+890*i/Math.max(1,data.length-1),275-228*r[k]/max));ctx.stroke()})
 ctx.fillText(file.stage==='训练曲线'?'Epoch 1 → '+data.at(-1).epoch:'Coverage 0 → 1',70,310)
 }else{
 $('#hint').textContent=key+' · 按文件顺序显示前 10 条数值，负值保留符号，条长表示绝对值'
 data.forEach((r,i)=>{let y=15+i*31;ctx.fillStyle='#cad7df';ctx.fillText([r.model||r.experiment||r.Experiment||file.title,r.seed,r.mode||r.level].filter(Boolean).join(' · '),0,y+12,365);ctx.fillStyle='#83e6bb';let width=490*Math.abs(r[key])/max;ctx.fillRect(380,y,width,15);ctx.fillText(num(+r[key]),392+width,y+13)})
 }}
function lab(){
 const files=cfg.files
 view.innerHTML='<p>25 轮重训 · 主模型 F42-Attention。官方排名按未校准细类结果，网站使用验证集校准策略。旧版 fixed 数据单独保留。带 pct 的列为百分数，其余比率按 0–1 读取。FCC 对应 fine_correct_coverage。</p><div class="strip"><select id="stage">'+opt(['全部阶段',...new Set(files.map(x=>x.stage))])+'</select><select id="dataset">'+opt(['全部数据集',...new Set(files.map(x=>x.split))])+'</select><select id="file" aria-label="实验文件"></select></div><div id="source" class="cap"></div><div id="charts"></div>'
 let request=0
 function filter(){
 $('#file').innerHTML=files.map((f,i)=>(!$('#stage').selectedIndex||f.stage===$('#stage').value)&&(!$('#dataset').selectedIndex||f.split===$('#dataset').value)?'<option value="'+i+'">'+esc(f.split+' / '+f.title)+'</option>':'').join('');load()}
 async function load(){
 const seq=++request
 $('#charts').innerHTML='';$('#source').textContent=''
 if(!$('#file').value){$('#source').textContent='没有匹配项，请切换阶段或数据集';return}
 const id=$('#file').value,f=files[id]
 $('#source').innerHTML=esc(f.source)+'　<a href="/api/file/'+id+'">下载源数据 ↓</a>'
 const rows=await api('table/'+id);if(seq!==request||page!==2)return
 const cols=Object.keys(rows[0]||{}),ids=['method','model','experiment','Experiment','mode','seed','split','stage','level','strategy','epoch','n','seeds','truth','fine','coarse','state'].filter(k=>cols.includes(k))
 const measures=cols.filter(k=>!ids.includes(k)&&rows.slice(0,120).some(r=>r[k]!==''&&r[k]!=null&&Number.isFinite(+r[k])))
 const first=['train_loss','val_fine_accuracy','fine_risk','fine_accuracy','fine_acc','FineAcc_pct','accuracy_mean','accuracy','params','fine_conf','fine_correct_coverage'].find(k=>measures.includes(k))||measures[0]
 $('#charts').innerHTML='<div class="strip"><input id="filter" placeholder="模型或行关键词"><select aria-label="数据分组" id="partition">'+opt(["所有分组",...new Set(rows.map(r=>r.split).filter(Boolean))])+'</select><select id="mode">'+opt(['全部口径',...new Set(rows.map(r=>r.mode).filter(Boolean))],rows.some(r=>r.mode==='fixed')?'fixed':'全部口径')+'</select><select id="metric" aria-label="指标">'+opt(measures,first)+'</select><button id="down">导出筛选结果</button></div><canvas></canvas><small id="hint"></small><div id="data"></div><div class="strip"><button id="back">上一页</button><span id="position"></span><button id="next">下一页</button></div>'
 let offset=0,filtered=[]
 function update(reset){
 if(reset){offset=0;let text=$('#filter').value.toLowerCase().trim()
 filtered=rows.filter(r=>(!$('#partition').selectedIndex||r.split===$('#partition').value)&&(!$('#mode').selectedIndex||r.mode===$('#mode').value||($('#mode').value==='fixed'&&r.mode==='fixed=dev_grid'))&&(!text||Object.values(r).join(' ').toLowerCase().includes(text)))
 plot(filtered,$('#metric').value,f)}
 const keys=[...new Set([...ids,$('#metric').value,...cols])].filter(Boolean)
 $('#data').innerHTML=table(keys,filtered.slice(offset,offset+40).map(r=>keys.map(k=>r[k])))
 $('#position').textContent=(filtered.length?offset+1:0)+' – '+Math.min(filtered.length,offset+40)+' / '+filtered.length
 $('#back').disabled=!offset;$('#next').disabled=offset+40>=filtered.length}
 $('#partition').onchange=$('#metric').onchange=$('#filter').oninput=$('#mode').onchange=()=>update(true)
 $('#down').onclick=()=>download(filtered,'experiment')
 $('#back').onclick=()=>{offset-=40;update(false)};$('#next').onclick=()=>{offset+=40;update(false)};update(true)}
 $('#stage').onchange=$('#dataset').onchange=filter;$('#file').onchange=load;filter()
}
async function decisions(){
 const rows=await api('decisions');if(page!==5)return
 view.innerHTML='<p>新版在完成原测试后确定主模型，保留原定学习率和种子。以下按阶段列出决策。</p><div class="timeline">'+rows.map(x=>'<section><h2>'+esc(x.title)+'</h2>'+['问题','改进思想','实现','结果','利弊','取舍'].map((k,i)=>'<p><b>'+k+'</b>　'+esc(x.steps[i])+'</p>').join('')+'</section>').join('')+'</div><a href="/#/study/2">查看实验原始文件 →</a>'
}

function compare(){
 view.innerHTML='<p>单张即时推理 · 每行耗时含共用解码、该模型的变换与推理，不含首次加载。共用主干耗时计入对应各行。</p><div class="split"><label class="drop"><span id="preview">点击或拖入图片 · JPEG / PNG / WEBP</span><input aria-label="对比图片" type="file" accept="image/jpeg,image/png,image/webp"></label><section class="panel"><h2>选择模型</h2><div class="strip">'+cfg.models.map(m=>'<label><input class="choose" type="checkbox" value="'+m+'" '+([cfg.default,'F42','DeiT-A42'].includes(m)?'checked':'')+'>'+m+'</label>').join('')+'</div><button class="go">开始对比</button><p>全部使用 seed 42。F42-Attention 为新版，其他六个模型沿用历史权重。ResNet18 使用原始概率与父类聚合，其余模型使用封存温度。对比照片不写入足迹。</p></section></div><div id="answer"></div>'
 $('input[type=file]').onchange=e=>{if(e.target.files.length){if(preview)URL.revokeObjectURL(preview);picture=e.target.files[0];preview=URL.createObjectURL(picture);$('#preview').innerHTML='<img alt="预览" src="'+preview+'">';$('#answer').innerHTML=''}}
 $('.go').onclick=async e=>{
 const names=Array.from(host.querySelectorAll('.choose:checked'),n=>n.value)
 if(!picture||names.length<2)return warn('请选择图片和至少两个模型')
 const b=e.target,src=picture;b.disabled=true;$('#answer').textContent='正在本机推理…'
 try{
 const rows=await api('predict?models='+encodeURIComponent(names.join(',')),'POST',src)
 if(picture!==src)return
 $('#answer').innerHTML='<h3>即时结果</h3>'+table(['模型','输出层级','细类候选','细置信度','粗类','粗置信度','加载参数','权重 MiB','毫秒'],rows.map(r=>[r.model,r.level,r.fine,pct(r.pf),r.coarse,pct(r.pc),r.params,r.bytes/1048576,r.ms.toFixed(1)]))}
 catch(err){$('#answer').textContent=err.message}finally{b.disabled=false}
 }
}
page=[1,2,3,4,5].includes(id)?id:2
$('h1').textContent=pages[page]
api('config').then(x=>{if(page<0)return;cfg=x;return [null,compare,lab,batch,cases,decisions][page]()} ).catch(warn)
return ()=>{page=-1;clearInterval(timer);clearTimeout(toast);if(preview)URL.revokeObjectURL(preview)}
}

