"""Dedicated network evaluation. No evaluation or model construction in Check/Seal."""
import os,sys,argparse,csv,json,statistics,platform
from pathlib import Path
from collections import defaultdict,Counter
from time import perf_counter
W=Path(__file__).resolve().parent
os.chdir(W.parent)
sys.path.insert(0,str(W.parent))
import numpy as np
import stage5 as s
from stage5 import torch,require
from sklearn.metrics import precision_recall_fscore_support
from audit import save
D=W/'release'
SEAL=D/'protocol.json'
LEGACY={'DeiT-A42':s.F42.parent/'GLH-DeiT-Tiny-A42','F1':s.F42.parent/'GLH-DINOv2-F1-42'}
def preflight():
 lock=s.verify_lock()
 files=[s.LOCK,D/'manifest.csv',D/'screen.csv',W/'protocol.py',W/'audit.py',W/'fingerprints.py',W/'historical_hashes.json',W/'selection.json',W/'staging_history.csv',W/'staging_pairs.csv',W/'pool_audit.py',W/'run.ps1',W/'PROTOCOL.md']
 for folder in LEGACY.values():
  cfg=s.read(folder/'config.json');rule=s.read(folder/'locked.json')
  require(s.sha(folder/'best.pt')==rule['checkpoint_sha256'] and lock['labels']==s.read(folder/'labels.json'),'legacy weights or labels')
  require(cfg['mode']=='hier' and cfg['tta']==rule['policy']=='single_view' and s.digest(cfg)==rule['config_sha256'],'legacy config')
  files.extend(folder/x for x in ('best.pt','labels.json','locked.json','config.json'))
 data=s.rows(D/'manifest.csv')
 reviewed={r['key'] for r in s.rows(D/'screen.csv') if r['status']=='included'}
 require(reviewed=={r['key'] for r in data} and len(reviewed)==len(data),'audit')
 seen=set();groups={};labels=lock['labels']
 for r in data:
  p=(W/r['path']).resolve()
  require(p.parent==W/'pool' and s.sha(p)==r['sha256'] and r['sha256'] not in seen,'image')
  seen.add(r['sha256'])
  split=r['split']
  for k in ('source_group','entity_proxy','url','sha1_original'):
   require(r[k] and groups.setdefault((k,r[k]),split)==split,'leak '+k)
  y=int(r['fine_id'])
  if split=='unknown_test':
   require(y==-1 and r['true_label'] not in labels['fine_names'],'unknown')
  else:
   require(split in ('known_test','calibration') and y in labels['fine_ids'] and labels['fine_names'][y]==r['true_label'],'label')
  r.update(y=y,file=str(p),hash=r['sha256'])
 info=dict(files={os.path.relpath(f):s.sha(f) for f in files},splits=dict(Counter(r['split'] for r in data)),primary=[2,1,.98,.4],target=False,threads=4)
 require(set(info['splits'])=={'known_test','calibration','unknown_test'},'split')
 return lock,data,info

def summarize(p,q,y,par,tf,tc):
 state,fi,ci,pf,pc=s.decide(p,q,par,tf,tc)
 if y[0]<0:
  return dict(n=len(y),false_accept=float((state>0).double().mean()),fine_accepted=int((state==2).sum()),coarse_accepted=int((state==1).sum()))
 result=s.summary(p,q,y,par)
 if (tf,tc)!=(s.TF,s.TC):
  vals=s.stats(p,q,y,par,tf,tc)
  for k in ('fine_n','coarse_n','reject_n','fine_correct_coverage','coverage','wrong_rate','selective_error'):result[k]=vals[k]
  for k in ('fine_risk_at_common_coverage','policy_risk_at_common_coverage'):result.pop(k,None)
 for level,a,b in [('fine',y,fi),('coarse',par[y],ci)]:
  pr,re,_,_=precision_recall_fscore_support(a.numpy(),b.numpy(),labels=a.unique().tolist(),average='macro',zero_division=0)
  result[level+'_precision_present']=float(pr);result[level+'_recall_present']=float(re)
 result['high_wrong']=int((((state==2)&(fi!=y)&(pf>=.9))|((state==1)&(ci!=par[y])&(pc>=.9))).sum())
 return result

def pairs(rows):
 table=defaultdict(dict)
 for r in rows:
  if r['mode']=='fixed':table[r['model'],r['seed']][r['key']]=r
 changes=[];intervals=[]
 for a,b in [('F42',s.SA),('F42',s.EX),(s.SA,s.EX),('F42','F1'),('F42','DeiT-A42')]:
  for split in ('known_test','unknown_test'):
   for metric in (['fine_ok','wrong','fcc'] if split=='known_test' else ['accepted']):
    groups=defaultdict(list);wins=losses=0
    for key,row in table['F42',42].items():
     if row['split']!=split:continue
     delta=[]
     for seed in (s.SEEDS if b in (s.SA,s.EX) else [42]):
      x=table[a,42 if a=='F42' else seed][key];z=table[b,seed][key]
      diff=z[metric]-x[metric];delta.append(diff)
      wins+=int(diff>0)/ (3 if b in (s.SA,s.EX) else 1)
      losses+=int(diff<0)/ (3 if b in (s.SA,s.EX) else 1)
      if diff:changes.append(dict(split=split,baseline=a,candidate=b,seed=seed,key=key,metric=metric,delta=diff,truth=row['truth'],before=x['fine'],after=z['fine'],state_before=x['state'],state_after=z['state']))
     groups[row['source_group']].append(statistics.mean(delta))
    sums=np.array([sum(g) for g in groups.values()]);sizes=np.array([len(g) for g in groups.values()])
    ix=np.random.default_rng(42).integers(len(groups),size=(10000,len(groups)))
    ci=np.quantile(sums[ix].sum(1)/sizes[ix].sum(1),[.025,.975]) if len(groups)>=2 else [None,None]
    intervals.append(dict(split=split,baseline=a,candidate=b,metric=metric,n=int(sum(sizes)),clusters=len(groups),increases=wins,decreases=losses,delta=float(sum(sums)/sum(sizes)),lo=ci[0],hi=ci[1]))
 return intervals,changes

@torch.inference_mode()
def evaluate(lock,data,out):
 engine=s.Engine(lock);par=engine.par
 legacy={};models=list(lock['candidates'])
 for name,folder in LEGACY.items():
  m,ck,rule=s.locked_model(folder,'cpu')
  require(ck['meta']==lock['labels'] and torch.equal(m.parents,par),'legacy parents')
  legacy[name]=(m.eval(),ck['config']['spec'])
  models.append(dict(model=name,seed=42,temperatures={**s.MODES,'dev_grid':rule['temperatures']},historical_raw_policy=dict(tf=rule['fine_threshold'],tc=rule['coarse_threshold'])))
 scores=[];details=[];groups=[]
 for split in ('known_test','unknown_test'):
  batch=sorted([r for r in data if r['split']==split],key=lambda r:r['sha256'])
  ds=s.dataset(engine,batch)
  old={k:s.Images([(x['file'],x['y'],-1) for x in batch],s.transform(spec=spec)) for k,(_,spec) in legacy.items()}
  logs=defaultdict(list);times=defaultdict(list)
  for i in range(len(batch)):
   offset=i%len(models)
   for r in models[offset:]+models[:offset]:
    name=r['model'];key=s.tag(r)
    start=perf_counter()
    if name in legacy:
     f,c=legacy[name][0](old[name][i][0][None]);logits=(f,c,None)
    else:
     h,c=engine.forward(ds[i][0][None]);logits=engine.logits(h,c,r)
    p,q=s.probs(logits,par,r,[2,1]);s.decide(p,q,par,.98,.4)
    times[key].append((perf_counter()-start)*1000);logs[key].append(logits)
  y=torch.tensor([x['y'] for x in batch]);ref=None
  for r in models:
   key=s.tag(r);ms=times[key];logits=s.stack(logs[key])
   modes=dict(r['temperatures'])
   if r['model'] in (s.SA,s.EX):modes['historical_raw']=modes['raw']
   for mode,t in modes.items():
    tf,tc=.98,.4
    if mode=='historical_raw' or (mode=='dev_grid' and r['model'] in legacy):
     policy=r['historical_raw_policy'];tf,tc=policy['tf'],policy['tc']
    p,q=s.probs(logits,par,r,t)
    require(torch.isfinite(p).all() and torch.isfinite(q).all(),'probabilities')
    torch.testing.assert_close(s.aggregate(p,par,q.size(1)),q,rtol=1e-10,atol=1e-10)
    if r['model'] not in legacy:
     if ref is None:ref=q
     torch.testing.assert_close(ref,q,rtol=1e-10,atol=1e-10)
    state,fi,ci,pf,pc=s.decide(p,q,par,tf,tc)
    meta=dict(split=split,model=r['model'],seed=r['seed'],mode=mode,temp_f=t[0],temp_c=t[1],tf=tf,tc=tc)
    score=dict(**meta,**summarize(p,q,y,par,tf,tc),cpu_fixed_mean_ms=statistics.mean(ms),cpu_fixed_median_ms=statistics.median(ms),cpu_fixed_p95_ms=float(np.quantile(ms,.95)))
    # Common coverage statistics apply to the shared coarse gate only.
    if r['model'] in legacy:
     for field in ('fine_risk_at_common_coverage','policy_risk_at_common_coverage'):score.pop(field,None)
    if split=='known_test':
     k=int(.9*len(batch))
     rank=pc.argsort(descending=True,stable=True)[:k]
     correct=torch.where((pf>=tf) & (par[fi]==ci),fi==y,ci==par[y])
     score['rank_k']=k;score['rank_policy_risk_90']=float((~correct[rank]).double().mean())
     score['rank_fine_risk_90']=float((fi[pf.argsort(descending=True,stable=True)[:k]]!=y[pf.argsort(descending=True,stable=True)[:k]]).double().mean())
    scores.append(score)
    for i,x in enumerate(batch):
     st=int(state[i]);fine=int(fi[i]);coarse=int(ci[i]);truth=x['y']
     ok=int(fine==truth);wrong=int(st==2 and not ok or st==1 and (truth<0 or coarse!=int(par[truth])))
     details.append(dict(**meta,key=x['key'],sha256=x['sha256'],source_group=x['source_group'],truth=x['true_label'],fine=lock['labels']['fine_names'][fine],coarse=lock['labels']['coarse_names'][coarse],state=st,fine_conf=float(pf[i]),coarse_conf=float(pc[i]),fine_ok=ok if truth>=0 else None,wrong=wrong if truth>=0 else None,fcc=int(st==2 and ok) if truth>=0 else None,accepted=int(st>0),cpu_fixed_ms=ms[i]))
    if mode=='fixed':
     for field in (('family','scene','source') if split=='known_test' else ('true_label','source')):
      for value in sorted(set(x[field] for x in batch)):
       ix=[i for i,x in enumerate(batch) if x[field]==value]
       groups.append(dict(**meta,by=field,value=value,**summarize(p[ix],q[ix],y[ix],par,tf,tc)))
 intervals,changes=pairs(details)
 failures=[r for r in details if r['mode']=='fixed' and (r['fine_ok']==0 or r['wrong'] or (r['split']=='unknown_test' and r['accepted']))]
 for name,rows in [('scores',scores),('means',s.averages([r for r in scores if r['mode']!='historical_raw'])),('samples',details),('groups',groups),('pairs',intervals),('changes',changes),('failures',failures)]:
  save(out/(name+'.csv'),rows)

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('action',choices=['Check','Seal','Evaluate'])
 parser.add_argument('--confirm-evaluation',action='store_true')
 opt=parser.parse_args()
 if opt.action=='Evaluate' and not opt.confirm_evaluation:parser.error('explicit confirmation required')
 torch.set_num_threads(4)
 lock,data,info=preflight()
 if opt.action=='Seal':s.save(SEAL,info)
 require(s.read(SEAL)==info,'protocol changed')
 print('verified',info['splits'],s.sha(SEAL))
 if opt.action=='Evaluate':
  out=D/'results';out.mkdir()
  s.save(out/'receipt.json',dict(protocol=info,host=platform.platform(),cpu=platform.processor()))
  evaluate(lock,data,out)
  require(preflight()[2]==info,'inputs changed during run')
  s.save(out/'complete.json',dict(protocol=s.sha(SEAL)))



