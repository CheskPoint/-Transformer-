"""Recount metrics directly from distributed predictions without loading a model."""
from pathlib import Path
import csv,json,math,statistics,hashlib
from collections import Counter
home=Path(__file__).resolve().parent
batch=home/'course25'
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(p):return json.loads(p.read_text(encoding='utf8'))
def same(v,x):
 assert math.isclose(float(v),float(x),abs_tol=1e-7),(v,x)
def count(rs):
 pairs=[(r['true_fine'],r['raw_fine_candidate']) for r in rs]
 expected=Counter(x for x,_ in pairs)
 found=Counter(y for _,y in pairs)
 hits=Counter(x for x,y in pairs if x==y)
 assert len(pairs)==2485 and len(expected)==81
 return sum(hits.values())/len(pairs),statistics.mean(2*hits[x]/(expected[x]+found[x]) for x in expected)
def rel(r):return 'test/'+r['path'].replace(chr(92),'/').split('test/')[-1]
truth=rows(batch/'lr-0.001/F42-Attention/test/predictions.csv')
labels=read(home.parent/'shared/attention/labels.json')
data=home.parent/'shared/archive/GroceryStoreDataset-master/dataset'
test=[line.split(',') for line in (data/'test.txt').read_text().splitlines()]
assert [(rel(r),r['true_fine']) for r in truth]==[(p,labels['fine_names'][int(y)]) for p,y,_ in test]
scores=rows(batch/'official-test.csv')
assert len(scores)==12 and len(rows(batch/'validation.csv'))==36
for record in scores:
 model=record['method']
 path=batch/record['predictions'].replace(chr(92),'/')
 rs=rows(path)
 assert [rel(r) for r in rs]==[rel(r) for r in truth],model
 for r,t in zip(rs,truth):
  if 'true_f' in r:
   r['true_fine']=labels['fine_names'][int(r['true_f'])]
   r['raw_fine_candidate']=r['fine']
  assert r['true_fine']==t['true_fine']
  if 'raw_fine_candidate' not in r:r['raw_fine_candidate']=r['fine_candidate']
 acc,f1=count(rs)
 print(model,round(acc,6),round(f1,6),flush=True)
 same(record['fine_accuracy'],acc);same(record['fine_macro_f1'],f1)
print('PASS 12 models, official order, Accuracy and Macro-F1')
seeds=rows(batch/'seeds.csv')
for r in seeds:
 if not r['seed'].isdigit():continue
 s=r['seed']
 assert (batch/s/'web-results').is_dir()
 off=truth if s=='42' else rows(batch/s/'cached-test/predictions.csv')
 assert [rel(x) for x in off]==[rel(t) for t in truth]
 acc,f1=count(off)
 same(acc,r['accuracy']);same(f1,r['macro_f1'])
 same(sum(x['state']!='reject' for x in off)/2485,r['coverage'])
 web=rows(batch/s/'web-results/predictions.csv')
 known=[x for x in web if x['true_fine']!='unknown']
 unknown=[x for x in web if x['true_fine']=='unknown']
 assert len(known)==130 and len(unknown)==40
 same(sum(x['true_fine']==x['raw_fine_candidate'] for x in known)/130,r['web_accuracy'])
 same(sum(x['state']!='reject' for x in unknown)/40,r['false_accept'])
 print('PASS seed',s,'official and web')
assert [r['seed'] for r in seeds[:3]]==['42','43','44'] and len(seeds)==5
if len(seeds)==5:
 for k in ('accuracy','macro_f1','web_accuracy','false_accept','coverage'):
  v=[float(r[k]) for r in seeds[:3]]
  same(statistics.mean(v),seeds[3][k]);same(statistics.stdev(v),seeds[4][k])
 print('PASS multi-seed means and sample standard deviations')
