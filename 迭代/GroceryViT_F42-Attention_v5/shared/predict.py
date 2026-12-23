from core import *
import threading,functools
from fastapi import HTTPException
sys.path.insert(0,str(A))
from GroceryViT.src.models import GroceryClassifier
from GroceryViT.src.transforms import build_transform
from legacy_decode import decode
guard=threading.Lock()
V2=A/'GroceryViT'
TEMPERATURE=s.MODES['fixed']
THRESHOLDS=(s.TF,s.TC)
MAIN_POLICY=s.read(ROOT/'attention/locked.json')
MAIN_LIMITS=(MAIN_POLICY['fine_threshold'], MAIN_POLICY['coarse_threshold'])
@functools.cache
def engine():
    return s.Engine({**lock,'candidates':[r for r in lock['candidates'] if r['seed']==42]})
@functools.cache
def load(name):
    if name=='F42-Attention':
        from attention.train import load_checkpoint
        from attention.data import transform
        path=ROOT/'attention/best.pt'
        policy=s.read(path.with_name('locked.json'))
        if s.sha(path)!=policy['checkpoint_sha256']:
            raise ValueError('F42-Attention checkpoint')
        m,ck=load_checkpoint(path,'cpu')
        if ck['meta']!=labels or ck['config']['pool']!='attention' or ck['config']['seed']!=42:
            raise ValueError('F42-Attention metadata')
        return m.eval(),transform(spec=ck['config']['spec']),[m],[path],None
    if name=='ResNet18':
        plan=s.read(V2/'configs/p5.lock.json')
        rec=next(i for i in plan['runs'] if i['model']=='M1' and i['seed']==42)
        meta=s.read(V2/'results/audit/official-v2/labels.json')
        path=V2/rec['directory']/'weights.pt'
        if s.sha(path)!=rec['weights.pt_sha256'] or [r['fine_name'] for r in meta['fine_classes']]!=labels['fine_names'] or plan['parent']!=par.tolist():raise ValueError('M1 lock')
        m=GroceryClassifier('M1',meta,Path('.'),42,_from_checkpoint=True)
        m.load_state_dict(s.load(path))
        if json.loads(json.dumps(m.preprocess.as_dict()))!=plan['preprocess']:raise ValueError('M1 spec')
        return m.eval(),build_transform(m.preprocess),[m],[path],None
    if name in v.LEGACY:
        folder=v.LEGACY[name]
        m,ck,_=s.locked_model(folder,'cpu')
        if ck['meta']!=labels:raise ValueError('labels')
        return m.eval(),s.transform(spec=ck['config']['spec']),[m],[folder/'best.pt'],None
    r=next(t for t in lock['candidates'] if t['seed']==42 and t['model']==name)
    m=engine()
    mods=[m.model];files=[s.F42/'best.pt']
    if name!= 'F42':
        mods.append(m.heads[42]);files.append(Path(next(t['weight'] for t in lock['candidates'] if t['model']==s.SA and t['seed']==42)))
    if name==s.EX:
        mods.append(m.experts[42]);files.append(Path(r['expert']))
    return m,s.transform(spec=lock['spec']),mods,files,r

@functools.cache
def resource(name):
    _,_,mods,paths,_=load(name)
    return dict(model=name,seed=42,params=sum(p.numel() for m in mods for p in m.parameters()),
                bytes=sum(f.stat().st_size for f in paths),version=[s.sha(f) for f in paths])

def run(raw,name,rotation=0,crop=None):
    return run_many(raw,[name],rotation,crop)[0]

@torch.inference_mode()
def run_many(raw,names,rotation=0,crop=None):
    start=time.perf_counter()
    im,_=decode(raw)
    if rotation:
        im=im.rotate(-rotation,expand=True)
    if crop:
        x,y,w,h=crop
        if min(x,y)<0 or min(w,h)<1 or x+w>im.width or y+h>im.height:
            raise HTTPException(422,'裁剪越界')
        im=im.crop((x,y,x+w,y+h))
    edit_ms=(time.perf_counter()-start)*1000
    with guard:
        # F42, SingleAttention and its expert use the same Engine and patch tokens.
        shared_features=None
        results=[]
        for name in names:
            m,tf,_,_,r=load(name)
            info=resource(name)
            start=time.perf_counter()
            if r and shared_features is not None:
                features,size,base_ms=shared_features
            else:
                x=tf(im)[None]
                size=x.shape[-1]
                features=m.forward(x) if r else m(x)
                base_ms=(time.perf_counter()-start)*1000
                if r:
                    shared_features=features,size,base_ms
                start=time.perf_counter()
            limits=MAIN_LIMITS if name=='F42-Attention' else THRESHOLDS
            if name=='F42-Attention':
                p,q=m.probs(*features,*MAIN_POLICY['temperatures'])
            elif name=='ResNet18':
                p=features.fine_logits.double().softmax(1)
                q=s.aggregate(p,par,len(labels['coarse_names']))
            else:
                logits=m.logits(*features,r) if r else (*features,None)
                p,q=s.probs(logits,par,r,TEMPERATURE)
            state,fi,ci,pf,pc=s.decide(p,q,par,*limits)
            top=[dict(label=labels['fine_names'][i],confidence=float(p[0,i])) for i in p[0].topk(5).indices]
            elapsed=edit_ms+base_ms+(time.perf_counter()-start)*1000
            results.append((dict(**info,ms=elapsed,fine=labels['fine_names'][fi.item()],
                coarse=labels['coarse_names'][ci.item()],coarse_id=ci.item(),
                pf=pf.item(),pc=pc.item(),level=['拒识','粗类','细类'][state.item()],top=top,
                temperature='raw + sum' if name=='ResNet18' else '/'.join(f'{t:g}' for t in TEMPERATURE),
                thresholds=list(limits),size=size),p,q))
        return results
