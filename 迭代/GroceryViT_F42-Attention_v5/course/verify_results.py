"""Read-only recount from distributed sample tables. No inference."""
from pathlib import Path
import csv,json,statistics,hashlib,math
from collections import defaultdict
root=Path(__file__).resolve().parent
ev=root/'evidence'
def read(p):return json.loads(p.read_text(encoding='utf8'))
idx=read(ev/'index.json')
def get(split,name):
    e=next(e for e in idx if e['source']==split+'/'+name+'.csv')
    path=ev/e['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==e['sha256']
    with path.open(encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))
def same(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-7),(x,y)
def key(x):return x['split'],x['model'],x['seed']
def avgkey(x):return x['split'],x['model']
def fixed(rs):return [x for x in rs if x['mode']=='fixed']
labels=read(root.parent/'shared/archive/GroceryViT_V3.2_Core/runs32/Stage5/candidates.json')['labels']
parent=dict(zip(labels['fine_names'],[labels['coarse_names'][i] for i in labels['parents']]))
for split in ['official','web_v2']:
    stamp=read(root/split/'complete.json')
    if split=='web_v2':assert stamp['protocol']=='218fdbfaa5f9cc229ada86a3af1234b7f2a715487b053b0e8c3cc900902962f7'
    samples=fixed(get(split,'samples'))
    groups=defaultdict(list)
    for x in samples:groups[key(x)].append(x)
    scores=fixed(get(split,'scores'))
    assert len(scores)==len(groups)==(9 if split=='official' else 18)
    families=defaultdict(list)
    for score in scores:
        families[avgkey(score)].append(score)
        group=groups[key(score)]
        n=len(group)
        assert n==int(score['n'])=={'official':2485,'known_test':130,'unknown_test':40}[score['split']]
        assert len(set(x.get('key',x.get('path')) for x in group))==n
        for x in group:
            state=0 if float(x['coarse_conf'])<.4 else 2 if float(x['fine_conf'])>=.98 and parent[x['fine']]==x['coarse'] else 1
            assert state==int(x['state'])
        covered=sum(x['state']!='0' for x in group)
        if score['split']=='unknown_test':
            same(score['false_accept'],covered/n)
            continue
        goodf=sum(x['fine']==x['truth'] for x in group)
        goodc=sum(x['coarse']==parent[x['truth']] for x in group)
        outfine=sum(x['state']=='2' and x['fine']==x['truth'] for x in group)
        outcoarse=sum(x['state']=='1' and x['coarse']==parent[x['truth']] for x in group)
        siblings=sum(x['fine']!=x['truth'] and parent[x['fine']]==parent[x['truth']] for x in group)
        for k,v in dict(fine_accuracy=goodf/n,coarse_accuracy=goodc/n,fine_correct_coverage=outfine/n,wrong_rate=(covered-outfine-outcoarse)/n,coverage=covered/n,sibling_errors=siblings).items():
            same(score[k],v)
    means=fixed(get(split,'means'))
    assert len(means)==len(families)
    for row in means:
        group=families[avgkey(row)]
        for k in ['fine_accuracy','fine_f1_macro_present','coarse_accuracy','fine_ece_10','fine_nll','fine_brier','fine_correct_coverage','coverage','wrong_rate','false_accept']:
            if row.get(k):
                values=[float(x[k]) for x in group]
                same(row[k],statistics.mean(values))
                if len(values)>1:same(row[k+'_sd'],statistics.stdev(values))
    print('PASS',split,len(samples),'fixed rows',len(scores),'scores',len(means),'means')
