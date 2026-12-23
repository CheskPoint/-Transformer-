"""Re-evaluate the three frozen heads on shared image features without modifying the release."""
from pathlib import Path
import argparse,json,sys,hashlib,csv
import torch
from PIL import Image,ImageOps
home=Path(__file__).resolve().parent
root=home.parent
sys.path.insert(0,str(root/'shared'))
from attention.train import load_checkpoint
from attention.data import transform,sha
from attention.model import decide
from attention.eval import metrics
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sample_table(split):
 if split=='test':
  folder=root/'shared/archive/GroceryStoreDataset-master/dataset'
  manifest=read(root/'shared/attention/manifest.json')['test']
  for line,(y,z,digest) in zip((folder/'test.txt').read_text().splitlines(),manifest,strict=True):
   path,a,b=line.split(',')
   assert (int(a),int(b))==(y,z)
   yield folder/path,y,digest
 else:
  folder=root/'shared/archive/GroceryViT_V3.2_Core/web_v2'
  with (folder/'release/manifest.csv').open(encoding='utf-8-sig') as f:
   for r in csv.DictReader(f):
    if r['split'] in ('known_test','unknown_test'):
     yield folder/r['path'],int(r['fine_id']),r['sha256']
@torch.inference_mode()
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('split',choices=['test','web'])
 parser.add_argument('--smoke',action='store_true')
 args=parser.parse_args()
 torch.set_num_threads(4)
 folder=root/'shared/attention'
 model,ck=load_checkpoint(folder/'best.pt','cpu')
 tf=transform(spec=ck['config']['spec'])
 models=[]
 for seed in (42,43,44):
  d=folder if seed==42 else home/'course25'/str(seed)
  lock=read(d/'locked.json')
  if seed==42:
   assert sha(folder/'best.pt')==lock['checkpoint_sha256']
   m=model
  else:
   import copy
   m=copy.deepcopy(model)
   head=torch.load(d/'head.pt',map_location='cpu',weights_only=True)
   assert head['backbone_sha256']==read(folder/'backbone.json')['sha256'] and head['checkpoint_sha256']==lock['checkpoint_sha256']
   missing,extra=m.load_state_dict(head['model'],strict=False)
   assert not extra and all(k.startswith('backbone.') for k in missing)
  models.append((seed,m,lock,[]))
 items=list(sample_table(args.split))
 if args.smoke:items=items[:4]+items[-4:]
 y=torch.tensor([a for _,a,_ in items])
 for i in range(0,len(items),8):
  inputs=[]
  for path,_,digest in items[i:i+8]:
   assert sha(path)==digest
   with Image.open(path) as im:inputs.append(tf(ImageOps.exif_transpose(im).convert('RGB')))
  h=model.extract(torch.stack(inputs))
  for seed,m,lock,outputs in models:outputs.append(m.classify(h))
  print(min(i+8,len(items)),len(items),flush=True)
 for seed,m,lock,outputs in models:
  f,c=map(torch.cat,zip(*outputs))
  p,q=m.probs(f,c)
  a,b=m.probs(f,c,*lock['temperatures'])
  state=decide(a,b,m.parents,lock['fine_threshold'],lock['coarse_threshold'])[0]
  valid=y>=0
  r=metrics(y[valid],p[valid],81)
  print('SMOKE' if args.smoke else 'FULL',args.split,seed,'Accuracy',r['accuracy'],'Macro-F1 present',r['f1_macro_present'],'unknown accepted',int((state[~valid]>0).sum()))
if __name__=='__main__':main()
