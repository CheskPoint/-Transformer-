import hashlib, json, csv
from pathlib import Path
from PIL import Image,ImageOps
import cv2,numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hbits(x):return int.from_bytes(np.packbits(x).tobytes(),'big')
def fp(image):
 gray=image.convert("L")
 tiny=np.array(gray.resize((9,8),Image.Resampling.LANCZOS))
 tmp=np.asarray(gray.resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
 dct=cv2.dct(tmp)[:8,:8]
 return hbits(tiny[:,1:]>tiny[:,:-1]),hbits(dct>np.median(dct))
def features(p,expand=False):
 with Image.open(p) as im:
  a=ImageOps.exif_transpose(im).convert("RGB")
  w,h=a.size
  crops=[a]
  if expand:
   crops.extend([ImageOps.mirror(a),a.crop((w//10,h//10,w-w//10,h-h//10))])
  return [fp(x) for x in crops]
def history():
 dest=Path('historical_hashes.json')
 if dest.exists():return json.loads(dest.read_text())
 root=Path('../../GroceryStoreDataset-master/dataset')
 old=Path('../../GroceryViT_V3/web_v1')
 manifest=json.loads(Path('../runs32/Stage1_01/V32-Base/manifest.json').read_text())
 paths=[]
 for split in ('train','val','test'):
  records=list(csv.reader((root/(split+'.txt')).open(encoding="utf-8-sig")))
  assert len(records)==len(manifest[split])
  for i,row in enumerate(records):
   paths.append((root/row[0],split,manifest[split][i][2]))
 for row in csv.DictReader((old/'web.csv').open(encoding="utf-8-sig")):paths.append((old/row['path'],'web_v1',row['sha256']))
 for p in (root/'iconic-images-and-descriptions').rglob('*'):
  if p.suffix.lower() in ('.jpg','.jpeg','.png'):paths.append((p,'iconic',None))
 result=[]
 for p,group,expected in paths:
  digest=sha(p)
  if expected and digest!=expected:raise ValueError(p)
  result.append([group,str(p),digest,features(p)[0]])
 with dest.open('x') as f:json.dump(result,f)
 return result
def nearest(p,refs):
 vals=features(p,True)
 best=[(65,None,None),(65,None,None)]
 for group,name,h,features0 in refs:
  for i,v in enumerate(vals):
   for j in range(2):
    d=(v[j]^features0[j]).bit_count()
    if d<best[j][0]:best[j]=(d,name,i)
 return best
if __name__=='__main__':
 from collections import Counter
 print(Counter(r[0] for r in history()))
