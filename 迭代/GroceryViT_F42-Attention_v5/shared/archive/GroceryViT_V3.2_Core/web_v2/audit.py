"""Offline only. Build a whitelist from reviewed IDs, never enumerate pool for evaluation."""
import os,csv,json,re,sys,unicodedata
from pathlib import Path
from collections import Counter
from fingerprints import features,sha,nearest,history
if __name__=='__main__':os.chdir(Path(__file__).resolve().parent)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,rows):
 with path.open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def check(b,*v):
 if not b:raise ValueError(v)
def norm(author):
 a=unicodedata.normalize('NFKC',author).casefold().split(' from ')[0].split(' (')[0]
 if 'floro' in a:return 'floro'
 return re.sub(r'[\W_]+','',a)
def build(out):
 labels=read('../runs32/Stage5/candidates.json')['labels']
 with open('../../GroceryStoreDataset-master/dataset/classes.csv',encoding='utf-8-sig') as f:classes=list(csv.reader(f))[1:]
 check(len(classes)==len(labels['fine_ids'])==81)
 for name,num,parent,pid,*_ in classes:
  i=labels['fine_ids'].index(int(num));j=labels['parents'][i]
  check(labels['fine_names'][i]==name and labels['coarse_names'][j]==parent and labels['coarse_ids'][j]==int(pid),name)
 refs=history()
 for _,p,h,_ in refs:check(sha(Path(p))==h,p)
 old={x[2] for x in refs}
 accepted=[];checks=[];groups={};seen=set();previous=[]
 selected=read('selection.json')
 for sheet,buckets in selected.items():
  keys=read(sheet+'.json')
  for bucket,indices in buckets.items():
   for num in indices.split():
    key=str(keys[int(num)]);p=Path('pool',key+'.jpg');r=read(p.with_suffix('.json'))
    check(str(r['id'])==key and sha(p)==r['sha256'] and r['license_url'].startswith(('https://creativecommons.org/','http://creativecommons.org/','//creativecommons.org/')),key)
    idx=r['suggested'];check(-1<=idx<81,key);group=norm(r['author']);check(group and ((idx==-1)==(bucket=='u')),key)
    name=labels['fine_names'][idx] if idx>=0 else {'Strawberries':'Strawberry','Blueberries':'Blueberry'}.get(r['query'],r['query'])
    family=labels['coarse_names'][labels['parents'][idx]] if idx>=0 else 'unknown'
    check(idx>=0 or name.casefold() not in [v.casefold() for v in labels['fine_names']])
    parts=dict(k='calibration',u='unknown_test')
    split=parts.get(bucket,'known_test')
    scene=dict(r='regular',s='similar',c='complex',u='unknown',k='calibration')[bucket]
    origin='Fruits-360' if key.startswith('fruit') else ('OpenImages' if key.startswith('oi') else 'Commons')
    row=dict(key=key,review=sheet+num,path=p.as_posix(),split=split,scene=scene,source=origin,source_group=group,entity_proxy=group,true_label=name,family=family,fine_id=idx,evidence='visual review + '+r['query']+' / '+r['title'],**r)
    dh,ph=nearest(p,refs);v=features(p,True)
    def closest(j):
     return min((((a[j]^b[j]).bit_count(),k) for k,w in previous for a in v for b in w),default=(65,''))
    di,pi=closest(0),closest(1)
    why=''
    if r['sha256'] in old or seen.intersection([r['sha256'],r['sha1_original'],r['url']]):why='exact'
    elif dh[0]<=6 or ph[0]<=8:why='historical-near'
    elif di[0]<=6 or pi[0]<=8:why='internal-near'
    elif groups.get(group,split)!=split:why='group-crossing'
    elif bucket=='u' and sum(a['scene']=='unknown' for a in accepted)>=40:why='reserve'
    checks.append(dict(key=key,review=sheet+num,status=why or 'included',hist_d=dh[0],d_ref=dh[1],hist_p=ph[0],p_ref=ph[1],internal_d=di[0],d_id=di[1],internal_p=pi[0],p_id=pi[1]))
    if why:continue
    seen.update([r['sha256'],r['sha1_original'],r['url']]);groups[group]=split
    accepted.append(row);previous.append((key,v))
 print(Counter(r['scene'] for r in accepted),len(groups),Counter(r['status'] for r in checks))
 print([(r['review'],r['status']) for r in checks if r['status']!='included'])
 out.mkdir()
 save(out/'manifest.csv',accepted);save(out/'screen.csv',checks)
 save(out/'credits.csv',[read(p) for p in sorted(Path('pool').glob('*.json'))])
 for field in ('scene','source','family','true_label','license'):
  print(field,Counter(a[field] for a in accepted if a['split']=='known_test'))
if __name__=='__main__':build(Path(sys.argv[1]))



