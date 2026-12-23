"""One image per official fine class, selected by smallest sample hash before looking at scores."""
from pathlib import Path
import torch,hashlib,sys,csv,json,time
from PIL import Image,ImageOps
from torchvision.transforms import functional as F
root=next(p for p in Path(__file__).resolve().parents if (p / "restore_data.py").is_file())
sys.path.insert(0,str(root/'迭代/GroceryViT_V3.1核心实验_v3.1'))
from src.train import load_checkpoint
from src.data import transform
from src.eval import stats,metrics
from src.model import decide
torch.set_num_threads(4)
base=root/'迭代/GroceryViT_F42-Attention_v5/运行数据/course-retrain-25ep/lr-0.001/F42-Attention'
out=base/'robust81'
out.mkdir(exist_ok=True)
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,items):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
rows=[r for r in read(root/'迭代/GroceryViT_原始课程工程_v1/results/p6/manifest.csv') if r['condition']=='Clean']
assert len(rows)==2485
subset=[min((r for r in rows if int(r['true_f'])==i),key=lambda r:r['sample_id']) for i in range(81)]
m,ck=load_checkpoint(base/'best.pt','cpu')
lock=json.loads((base/'locked.json').read_text())
tf=transform(spec=ck['config']['spec'])
allresults=[]
with torch.inference_mode():
 for mode in ['clean','brightness0.6','brightness1.4','blur1','blur2','mask10','mask25']:
  preds=[];items=[];file=out/(mode+'.csv')
  for r in subset:
   path=root/'迭代/共用数据/GroceryStoreDataset-master/dataset'/r['path']
   assert hashlib.sha256(path.read_bytes()).hexdigest()==r['original_sha256']
   with Image.open(path) as im:
    x=tf.transforms[1](tf.transforms[0](ImageOps.exif_transpose(im).convert('RGB')))
   assert x.shape==(3,518,518)
   x0=y0=side=''
   if mode.startswith('brightness'):x=(x*float(mode[10:])).clamp(0,1)
   if mode.startswith('blur'):
    sigma=int(mode[-1]);x=F.gaussian_blur(x,6*sigma+1,float(sigma))
   if mode.startswith('mask'):
    side=round(518*(int(mode[4:])/100)**.5)
    h=hashlib.sha256(('2026:'+r['sample_id']).encode()).digest()
    x0,y0=[int.from_bytes(h[i:i+8],'big')%(519-side) for i in (0,8)]
    x[:,y0:y0+side,x0:x0+side]=0
   items.append(dict(path=r['path'],sample_id=r['sample_id'],true_f=r['true_f'],true_c=r['true_c'],x=x0,y=y0,side=side))
   preds.append(tf.transforms[-1](x))
  outputs=[m(b) for b in torch.stack(preds).split(8)]
  f,c=map(torch.cat,zip(*outputs))
  p,q=m.probs(f,c)
  a,b=m.probs(f,c,*lock['temperatures'])
  y=torch.arange(81);z=m.parents[y]
  assert z.tolist()==[int(r['true_c']) for r in items]
  limits=(lock['fine_threshold'],lock['coarse_threshold'])
  state,fi,ci,pf,pc=decide(a,b,m.parents,*limits)
  for i,r in enumerate(items):
   r.update(raw_f=int(p[i].argmax()),raw_c=int(q[i].argmax()),fine=int(fi[i]),coarse=int(ci[i]),pf=float(pf[i]),pc=float(pc[i]),state=int(state[i]))
  save(file,items)
  s=stats(a,b,y,z,m.parents,*limits)
  fm=metrics(y,p,81);cm=metrics(z,q,43)
  if mode=='clean':clean=fm['accuracy'];cc=cm['accuracy']
  result=dict(model=mode,n=81,fine_accuracy=fm['accuracy'],fine_delta_pp=100*(fm['accuracy']-clean),fine_f1=fm['f1_macro_all'],coarse_accuracy=cm['accuracy'],coarse_delta_pp=100*(cm['accuracy']-cc),coarse_f1=cm['f1_macro_all'],coverage=s['coverage'],wrong_rate=s['wrong_rate'])
  print(time.ctime(),result,flush=True)
  allresults.append(result)
  save(out/'summary.csv',allresults)
