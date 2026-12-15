"""Adapter for the original /api/v1 contracts. Only the registry can choose weights."""
from predict import *
BASE=Path(__file__).resolve().parents[1]
read=s.read
device='cpu'
status={}
history={f"{r['model']}_{r['seed']}":r for r in read(V2/'configs/p5.lock.json')['runs']}
runs={}
def configure(config,resources):
    global default
    default=config['default']
    catalog=read(BASE/'model_registry/catalog.json')
    assert [x['en'] for x in catalog['products']]==labels['fine_names']
    assert [x['parent'] for x in catalog['products']]==par.tolist()
    for row in resources:
        name=row['model']
        if name not in config['models']:continue
        import ast
        hashes=ast.literal_eval(row['version'])
        version=hashes[0] if len(hashes)==1 else hashlib.sha256(''.join(hashes).encode()).hexdigest()
        runs[name]={'weights.pt_sha256':version,'hashes':hashes,'model':name,'directory':'registry/'+name,'best_epoch':{'F42':6,'F1':1,'DeiT-A42':12,'SingleAttention':14,'SingleAttention+Melon':14,'ResNet18':history['M1_42']['best_epoch']}[name]}
    if set(runs)!=set(config['models']):raise ValueError('注册清单不匹配')

def infer(raw,name,rotation,crop):
    if name not in runs:raise HTTPException(404,'未注册的模型')
    start=time.perf_counter()
    source=raw
    if rotation or crop:
        im,_=decode(raw)
        im=im.rotate(-rotation,expand=True)
        if crop:
            x,y,w,h=crop
            if min(x,y)<0 or min(w,h)<1 or x+w>im.width or y+h>im.height:raise HTTPException(422,'裁剪越界')
            im=im.crop((x,y,x+w,y+h))
        buf=io.BytesIO();im.save(buf,'PNG');source=buf.getvalue()
    r,p,q=run(source,name)
    if r['version']!=runs[name]['hashes']:raise HTTPException(409,'权重版本变化')
    status[name]='已校验'
    def score(a,i):return dict(id=i,logit=None,softmax=None,score=float(a[0,i]))
    f=int(p.argmax());c=int(q.argmax())
    return dict(model=name,version='GroceryViT / 42 / '+r['temperature'],weight=runs[name]['weights.pt_sha256'],
        weights=r['version'],mapping=s.sha(s.LOCK),preprocess=r['size'],temperature=r['temperature'],threshold=r['thresholds'],
        device=device,rotation=rotation,crop=crop,sha=hashlib.sha256(raw).hexdigest(),route={'拒识':'reject','细类':'fine','粗类':'coarse'}[r['level']],
        fine=score(p,f),coarse=score(q,c),consistent=bool(par[f]==c),candidates=[score(p,int(i)) for i in p[0].topk(5).indices],
        ms=r['ms'],total_ms=(time.perf_counter()-start)*1000)
