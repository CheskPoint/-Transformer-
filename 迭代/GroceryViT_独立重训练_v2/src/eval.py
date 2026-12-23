import torch
import numpy as np
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
from .model import probabilities,decide

def collect(model,loader,device):
    model.eval(); ff=[];cc=[]; yy=[];zz=[];paths=[]; total=0
    with torch.inference_mode():
        for x,y,z,p in loader:
            f,c=model(x.to(device)); total+=float(model.loss(f,c,y.to(device),z.to(device)))*len(y)
            ff.append(f.cpu()); yy.append(y);zz.append(z);paths.extend(p)
            if c is not None: cc.append(c.cpu())
    return torch.cat(ff),torch.cat(cc) if cc else None,torch.cat(yy),torch.cat(zz),paths,total/len(paths)

def metrics(y,p,n):
    y=y.numpy(); pred=p.argmax(1).numpy(); labels=list(range(n)); pr,re,f,_=precision_recall_fscore_support(y,pred,labels=labels,average='macro',zero_division=0)
    _,_,obs,_=precision_recall_fscore_support(y,pred,labels=sorted(set(y)),average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(y,pred)),'precision_macro':float(pr),'recall_macro':float(re),'f1_macro_all':float(f),'f1_macro_present':float(obs),'support':len(y),'covered_classes':len(set(y)),'confusion':confusion_matrix(y,pred,labels=labels).tolist()}

def calibration_metrics(p,y):
    conf,pred=p.max(1); correct=(pred==y).float(); ece=0.
    for i in range(10):
        mask=(conf>=i/10)&((conf<(i+1)/10) if i<9 else (conf<=1))
        if mask.any(): ece+=float(mask.float().mean()*(conf[mask].mean()-correct[mask].mean()).abs())
    return {'nll':float(-p[torch.arange(len(y)),y].clamp_min(1e-12).log().mean()),'ece_10':ece,'brier':float((p-torch.nn.functional.one_hot(y,p.shape[1])).square().sum(1).mean())}

def temperatures(f,c,y,z,parents,nc,mode):
    # Small deterministic grid; fit only on validation; separate coarse temperature where available.
    grid=[.5,.7,.85,1.,1.2,1.5,2.,3.,4.]
    tc=1.
    if c is not None: tc=min(grid,key=lambda t:float(torch.nn.functional.cross_entropy(c/t,z)))
    tf=min(grid,key=lambda t:calibration_metrics(probabilities(f,c,parents,nc,mode,t,tc)[0],y)['nll'])
    return tf,tc

def stats(p,q,y,z,parents,tf,tc):
    st,fi,ci,_,_=decide(p,q,parents,tf,tc); a=st==2;b=st==1; n=len(y); af=int(a.sum());bc=int(b.sum()); goodf=int((a&(fi==y)).sum());goodc=int((b&(ci==z)).sum()); wrong=af+bc-goodf-goodc
    return {'n':n,'fine_n':af,'coarse_n':bc,'reject_n':n-af-bc,'fine_acc':goodf/af if af else None,'coarse_acc':goodc/bc if bc else None,'coverage':(af+bc)/n,'wrong_rate':wrong/n,'selective_error':wrong/(af+bc) if af+bc else None,'correct_output_rate':(goodf+goodc)/n,'consistency':float((parents[fi]==ci).float().mean())}

def thresholds(p,q,y,z,parents,target=.90,min_n=10):
    grid=[.3,.4,.5,.6,.7,.8,.9,.95]; table=[]
    for tf in grid:
        for tc in grid:
            s=stats(p,q,y,z,parents,tf,tc); table.append(dict(tf=tf,tc=tc,**s))
    ok=[r for r in table if r['fine_n']>=min_n and r['coarse_n']>=min_n and r['fine_acc']>=target and r['coarse_acc']>=target]
    chosen=max(ok,key=lambda r:(r['coverage'],r['fine_n'],-r['tf'],-r['tc'])) if ok else max(table,key=lambda r:(r['correct_output_rate'],-r['wrong_rate'],r['fine_n'],-r['tf'],-r['tc']))
    return chosen,bool(ok),table
