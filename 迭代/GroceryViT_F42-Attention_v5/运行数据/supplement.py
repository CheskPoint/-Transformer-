from pathlib import Path
import sys,csv,json,time
root=next(p for p in Path(__file__).resolve().parents if (p / "restore_data.py").is_file())
v=root/'迭代/GroceryViT_V3.1核心实验_v3.1'
sys.path.insert(0,str(v))
import torch
from src import train as t
from src.model import Grocery
from src.data import sha
torch.set_num_threads(8)
group=root/'迭代/GroceryViT_F42-Attention_v5/运行数据/course-retrain-25ep/lr-0.001'
base=group/'F42-Attention'
out=group/'supplement'
out.mkdir(exist_ok=True)
data=root/'迭代/共用数据/GroceryStoreDataset-master/dataset'
web=root/'迭代/GroceryViT_V3.2核心工程_v3.2/web_v2'
def read(p):return json.loads(p.read_text(encoding='utf8'))
cfg=read(base/'config.json')
meta,rows=t.read_data(data)
assert meta==read(base/'labels.json')
wr=[r for r in csv.DictReader(open(web/'release/manifest.csv',encoding='utf-8-sig')) if r['split'].endswith('_test')]
rows['web']=[]
for r in wr:
 p=web/r['path']
 assert sha(p)==r['sha256']
 y=meta['fine_names'].index(r['true_label']) if r['split']=='known_test' else -1
 rows['web'].append((str(p),y,meta['coarse_names'].index(r['family']) if y>=0 else -1))
def batches(key):
 folder=out/key
 folder.mkdir(exist_ok=True)
 for i in range(0,len(rows[key]),8):
  yield folder/f'{i}.pt',rows[key][i:i+8]
def extract():
 m,_=t.load_checkpoint(base/'best.pt','cpu')
 m.eval()
 with torch.no_grad():
  for key in ['web','val','test']:
   for file,rr in batches(key):
    if file.exists():continue
    x,y,z,paths=next(iter(t.validation_loader(rr,cfg)))
    h=m.extract(x)
    t.save_pt((h,y,z,paths),file)
    print(time.ctime(),key,file.stem,flush=True)
if __name__=='__main__' and sys.argv[1]=='extract':extract()

def cached(key):
 for file,rr in batches(key):
  while not file.exists():time.sleep(2)
  h,y,z,paths=torch.load(file,weights_only=True,map_location='cpu')
  assert list(paths)==[r[0] for r in rr]
  yield h,y,z,paths

def train_seeds():
 torch.set_num_threads(3)
 va=list(cached('val'))
 # Frozen backbone with identical input transform. Reuse validation tokens and
 # consume DataLoader RNG exactly once per epoch just like the original loader.
 class Validation:
  def __iter__(self):
   iter(torch.utils.data.DataLoader([0]))
   return iter(va)
 original=Grocery.forward
 def forward(self,x):
  return self.classify(x) if x.ndim==3 and x.shape[1:]==(1370,384) else original(self,x)
 Grocery.forward=forward
 t.validation_loader=lambda *_:Validation()
 class Bar:
  def __init__(self,it,**kw):self.it=it
  def __iter__(self):return iter(self.it)
  def set_postfix(self,**kw):pass
 t.tqdm=Bar
 for seed in [43,44]:
  dest=group/f'F42-Attention-{seed}'
  if (dest/'locked.json').exists():continue
  t.train(data,None,dest,dict(cfg,seed=seed),'cpu',(dest/'last.pt').exists())
if __name__=='__main__' and sys.argv[1]=='train':train_seeds()

from src.model import decide
from src.eval import metrics, stats, calibration_metrics
def savecsv(path,records):
 with path.open('w',encoding='utf-8-sig',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(records[0]))
  writer.writeheader()
  writer.writerows(records)
def write_eval(folder,key,f,c,y,z,paths,model):
 lock=read(folder/'locked.json')
 dest=folder/('web-results' if key=='web' else 'cached-test')
 dest.mkdir(exist_ok=True)
 p,q=model.probs(f,c)
 a,b=model.probs(f,c,*lock['temperatures'])
 tf,tc=lock['fine_threshold'],lock['coarse_threshold']
 state,fi,ci,pf,pc=decide(a,b,model.parents,tf,tc)
 valid=y>=0
 result={'policy':dict(temperatures=lock['temperatures'],tf=tf,tc=tc),
         'selective':stats(a[valid],b[valid],y[valid],z[valid],model.parents,tf,tc)}
 for mode,fp,cp in [('raw',p,q),('calibrated',a,b)]:
  result[mode]={}
  for level,prob,truth in [('fine',fp[valid],y[valid]),('coarse',cp[valid],z[valid])]:
   result[mode][level]=metrics(truth,prob,prob.shape[1])
   result[mode][level+'_calibration']=calibration_metrics(prob,truth)
 if key=='web':
  assert valid.sum()==130 and (~valid).sum()==40
  result['unknown']={'n':40,'accepted':int((state[~valid]>0).sum()),'false_accept':int((state[~valid]>0).sum())/40}
 else:assert len(y)==2485
 records=[]
 for i,path in enumerate(paths):
  records.append(dict(path=Path(path).relative_to(web if key=='web' else data).as_posix(),
    true_fine=meta['fine_names'][y[i]] if valid[i] else 'unknown',true_coarse=meta['coarse_names'][z[i]] if valid[i] else 'unknown',
    raw_fine_candidate=meta['fine_names'][p[i].argmax()],raw_fine_confidence=float(p[i].max()),
    raw_coarse_candidate=meta['coarse_names'][q[i].argmax()],fine_candidate=meta['fine_names'][fi[i]],fine_confidence=float(pf[i]),
    coarse_candidate=meta['coarse_names'][ci[i]],coarse_confidence=float(pc[i]),state=['reject','coarse','fine'][state[i]]))
 savecsv(dest/'predictions.csv',records)
 torch.save(dict(f=f,c=c,y=y,z=z),dest/'logits.pt')
 t.dump(dest/'metrics.json',result)
 print(folder.name,key,result['raw']['fine']['accuracy'],result['calibrated']['fine']['accuracy'],result.get('unknown'),flush=True)
@torch.no_grad()
def evaluate(folders,key):
 torch.set_num_threads(2)
 models=[]
 for folder in folders:
  assert sha(folder/'best.pt')==read(folder/'locked.json')['checkpoint_sha256']
  m,ck=t.load_checkpoint(folder/'best.pt','cpu')
  assert ck['meta']==meta and m.pool=='attention' and m.unfreeze==0 and ck['config']['spec']==cfg['spec']
  if models:assert all(torch.equal(v,models[0].backbone.state_dict()[k]) for k,v in m.backbone.state_dict().items())
  models.append(m)
 ys=[];zs=[];paths=[];preds=[[] for m in models]
 for h,y,z,names in cached(key):
  for model,store in zip(models,preds):store.append(model.classify(h))
  ys.append(y);zs.append(z);paths.extend(names)
 for folder,m,store in zip(folders,models,preds):
  f,c=map(torch.cat,zip(*store))
  write_eval(folder,key,f,c,torch.cat(ys),torch.cat(zs),paths,m)
if __name__=='__main__' and sys.argv[1]=='score':
 evaluate([base],'web')
 more=[group/f'F42-Attention-{seed}' for seed in (43,44)]
 for folder in more:
  while not (folder/'locked.json').exists():time.sleep(5)
  evaluate([base,folder],'web')
 evaluate([base,*more],'test')
