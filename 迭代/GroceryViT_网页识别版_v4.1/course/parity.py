"""Compare all nine sealed predictors on three development images in two separate processes."""
from pathlib import Path
import subprocess,sys,os,json
root=Path(__file__).resolve().parent.parent
def probe(base):
    core=base/'GroceryViT_V3.2_Core'
    os.chdir(core)
    sys.path[:0]=[str(core),str(core/'web_v2')]
    import protocol as v
    s=v.s
    s.torch.set_num_threads(4)
    lock=s.verify_lock()
    engine=s.Engine(lock)
    legacy={k:s.locked_model(f,'cpu') for k,f in v.LEGACY.items()}
    d=base/'GroceryStoreDataset-master/dataset'
    result={}
    with s.torch.inference_mode():
        for i in [24,51,191]:
            file=d/(d/'val.txt').read_text().splitlines()[i].split(',')[0]
            assert s.sha(file)==s.read(s.BASE/'manifest.json')['val'][i][2]
            x=s.dataset(engine,[dict(file=str(file),y=0)])[0][0][None]
            h,c=engine.forward(x)
            for r in lock['candidates']+[dict(model=k,seed=42) for k in legacy]:
                if r['model'] in legacy:
                    m,ck,_=legacy[r['model']]
                    z=s.Images([(file,0,0)],s.transform(spec=ck['config']['spec']))[0][0][None]
                    logits=(*m(z),None)
                else:logits=engine.logits(h,c,r)
                p,q=s.probs(logits,engine.par,r,[2,1])
                result[str(i)+'/'+s.tag(r)]=[t.item() for t in s.decide(p,q,engine.par,.98,.4)]
    print(json.dumps(result))
if len(sys.argv)>2 and sys.argv[1]=='--probe':
    probe(Path(sys.argv[2]).resolve())
else:
    def run(base):
        return json.loads(subprocess.check_output([sys.executable,'-B','-X','utf8',__file__,'--probe',str(base)]))
    before=run(Path(sys.argv[1]).resolve()) if len(sys.argv)>1 else json.loads((root/'course/reference.json').read_text())
    after=run(root/'shared/archive')
    assert len(before)==27 and before==after
    if not (root/'course/reference.json').exists():
        (root/'course/reference.json').write_text(json.dumps(before,indent=2))
    print('PASS 27/27 states, fine/coarse classes and confidence exact, maximum difference 0')
