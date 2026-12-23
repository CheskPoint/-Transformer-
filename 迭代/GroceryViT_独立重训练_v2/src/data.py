import csv, hashlib, json
from pathlib import Path
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

COLS = ('Class ID (int)', 'Class Name (str)', 'Coarse Class ID (int)', 'Coarse Class Name (str)')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def locate(root):
    root=Path(root).resolve()
    for p in (root,root/'dataset',root/'GroceryStoreDataset-master'/'dataset',root/'GroceryStoreDataset'/'dataset'):
        if all((p/n).is_file() for n in ('classes.csv','train.txt','val.txt','test.txt')): return p
    raise FileNotFoundError('找不到官方 dataset 目录及四个标签文件: '+str(root))

def read_data(root, extra=None, audit=False):
    root=locate(root)
    with (root/'classes.csv').open(encoding='utf-8-sig',newline='') as f:
        raw=list(csv.DictReader(f))
    fs={}; cs={}; relation={}
    for r in raw:
        fi,fn,ci,cn=[r[k] for k in COLS]; fi,ci=int(fi),int(ci)
        if fi in fs or (ci in cs and cs[ci]!=cn): raise ValueError('类别映射冲突')
        fs[fi]=fn; cs[ci]=cn; relation[fi]=ci
    fids=sorted(fs); cids=sorted(cs); fm={v:i for i,v in enumerate(fids)}; cm={v:i for i,v in enumerate(cids)}
    meta={'fine_ids':fids,'coarse_ids':cids,'fine_names':[fs[i] for i in fids], 'coarse_names':[cs[i] for i in cids], 'parents':[cm[relation[i]] for i in fids]}
    rows={k:[] for k in ('train','val','test','extra_val','extra_test')}; groups={}; seen={}; digests={}
    def add(path,fi,ci,split,group=None):
        path=path.resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        if relation[fi]!=ci: raise ValueError(f'父类错误: {path}')
        if path in seen: raise ValueError(f'重复路径: {path}')
        seen[path]=split
        if group:
            if group in groups and groups[group]!=split: raise ValueError(f'实拍组跨集合: {group}')
            groups[group]=split
        if audit:
            with Image.open(path) as im: im.verify()
            with Image.open(path) as im: im.convert('RGB').load()
            h=sha(path)
            if h in digests and digests[h]!=split: raise ValueError(f'跨集合相同文件: {path}')
            digests[h]=split
        rows[split].append((str(path),fm[fi],cm[ci]))
    for split in ('train','val','test'):
        with (root/(split+'.txt')).open(encoding='utf-8-sig',newline='') as f:
            for line in csv.reader(f,skipinitialspace=True):
                if not line: continue
                rel,fi,ci=[v.strip() for v in line]; p=(root/rel).resolve()
                if not p.is_relative_to(root): raise ValueError('路径越界')
                add(p,int(fi),int(ci),split)
    if extra:
        extra=Path(extra).resolve()
        with extra.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                split={'train':'train','val':'extra_val','test':'extra_test'}[r['split'].strip()]
                fi=int(r['fine_id']); group=r['group'].strip()
                if not group: raise ValueError('实拍照片必须提供 group')
                p=(extra.parent/r['path']).resolve()
                add(p,fi,relation[fi],split,group)
    if set(x[1] for x in rows['train'])!=set(range(len(fids))): raise ValueError('训练集缺类')
    return meta,rows

def transform(train=False, augment=True):
    # 统一尺寸；轻微几何和亮度扰动，不做强色相变换
    ops=[T.Resize((224,224),interpolation=InterpolationMode.BICUBIC)]
    if train and augment:
        ops += [T.RandomApply([T.RandomAffine(8,translate=(.05,.05),scale=(.92,1.08),interpolation=InterpolationMode.BILINEAR)],p=.6),T.RandomHorizontalFlip(),T.ColorJitter(brightness=.18,contrast=.18,saturation=.08),T.RandomApply([T.GaussianBlur(5,(.1,1.1))],p=.15)]
    return T.Compose(ops+[T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])

class Images(Dataset):
    def __init__(self,rows,tf): self.rows=rows; self.tf=tf
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        p,f,c=self.rows[i]
        with Image.open(p) as im: x=self.tf(ImageOps.exif_transpose(im).convert('RGB'))
        return x,f,c,p

def dump(path,obj): Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
