"""Adapter for the original /api/v1 contracts. Only the registry can choose weights."""
import hashlib
from predict import *
BASE=Path(__file__).resolve().parents[1]
read=s.read
device='cpu'
status={}
history={f"{r['model']}_{r['seed']}":r for r in read(V2/'configs/p5.lock.json')['runs']}
runs={}
recognition={}
def configure(config,resources):
    global default
    default=config['default']
    runs.clear()
    status.clear()
    recognition.clear()
    recognition.update(config.get('recognition',{name:name for name in config['models']}))
    if default not in recognition or not recognition.keys() <= set(config['models']):
        raise ValueError('识别模型不在注册清单中')
    if (config['seed']!=42 or config['mode']!='fixed'
        or tuple(config['temperature'])!=tuple(TEMPERATURE)
        or tuple(config['legacy_thresholds'])!=THRESHOLDS or tuple(config['thresholds'])!=MAIN_LIMITS or tuple(MAIN_POLICY['temperatures'])!=tuple(TEMPERATURE)):
        raise ValueError('注册配置与封存推理策略不符')
    catalog=read(BASE/'model_registry/catalog.json')
    assert [x['en'] for x in catalog['products']]==labels['fine_names']
    assert [x['parent'] for x in catalog['products']]==par.tolist()
    for row in resources:
        name=row['model']
        if name not in config['models']:continue
        import ast
        hashes=ast.literal_eval(row['version'])
        version=hashes[0] if len(hashes)==1 else hashlib.sha256(''.join(hashes).encode()).hexdigest()
        runs[name]={'weights.pt_sha256':version,'hashes':hashes,'model':name,'directory':'registry/'+name,'best_epoch':{'F42-Attention':5,'F42':6,'F1':1,'DeiT-A42':12,'SingleAttention':14,'SingleAttention+Melon':14,'ResNet18':history['M1_42']['best_epoch']}[name]}
    if set(runs)!=set(config['models']):raise ValueError('注册清单不匹配')

def check_version(name,hashes):
    if hashes!=runs[name]['hashes']:raise HTTPException(409,'权重版本变化')
    status[name]='已校验'

def warm_default():
    check_version(default,resource(default)['version'])

def infer(raw,name,rotation,crop):
    if name not in recognition:raise HTTPException(404,'该模型不提供日常识别')
    start=time.perf_counter()
    r,p,q=run(raw,name,rotation,crop)
    check_version(name,r['version'])
    def score(a,i):return dict(id=i,logit=None,softmax=None,score=float(a[0,i]))
    f=int(p.argmax());c=int(q.argmax())
    return dict(model=name,version='GroceryViT / 42 / '+r['temperature'],weight=runs[name]['weights.pt_sha256'],
        weights=r['version'],mapping=s.sha(s.LOCK),preprocess=r['size'],temperature=r['temperature'],threshold=r['thresholds'],
        device=device,rotation=rotation,crop=crop,sha=hashlib.sha256(raw).hexdigest(),route={'拒识':'reject','细类':'fine','粗类':'coarse'}[r['level']],
        fine=score(p,f),coarse=score(q,c),consistent=bool(par[f]==c),candidates=[score(p,int(i)) for i in p[0].topk(5).indices],
        ms=r['ms'],total_ms=(time.perf_counter()-start)*1000)
