import argparse, csv, json, random, time, platform
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image, ImageOps
from src.data import read_data, Images, transform, dump, sha
from src.model import Grocery, decide, probabilities
from src.eval import collect, metrics, temperatures, thresholds, stats, calibration_metrics

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def loader(rows,train,batch,augment=True):
    return DataLoader(Images(rows,transform(train,augment)),batch_size=batch,shuffle=train,num_workers=0)

def build(meta,cfg,pretrained):
    return Grocery(cfg['arch'],cfg['mode'],meta['parents'],len(meta['coarse_ids']),cfg['unfreeze'],pretrained)

def load_checkpoint(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True); model=build(ck['meta'],ck['config'],False); model.load_state_dict(ck['model']); return model.to(device).eval(),ck

def scored(model,out,tf=1.,tc=1.):
    f,c,y,z,paths,loss=out; par=model.parents.cpu(); p,q=probabilities(f,c,par,model.nc,model.mode,tf,tc)
    return p,q,{'loss':loss,'fine':metrics(y,p,p.shape[1]),'coarse':metrics(z,q,q.shape[1]),'fine_calibration':calibration_metrics(p,y),'coarse_calibration':calibration_metrics(q,z)}

def train(a,device):
    meta,rows=read_data(a.data,a.extra,audit=True); run=Path(a.out); run.mkdir(parents=True,exist_ok=False)
    cfg={k:getattr(a,k) for k in ['arch','mode','unfreeze','epochs','batch','seed','lr','head_lr','patience','no_augment','scratch']}; cfg['pretrained']=not a.scratch
    dump(run/'config.json',cfg); dump(run/'labels.json',meta); dump(run/'environment.json',{'python':platform.python_version(),'torch':str(torch.__version__),'device':str(device),'threads':torch.get_num_threads()}); dump(run/'counts.json',{s:len(r) for s,r in rows.items()})
    # Fingerprint exact images and split membership; no test images used for optimization.
    manifest={s:[{'path':p,'fine':f,'coarse':c,'sha256':sha(p)} for p,f,c in rs] for s,rs in rows.items()}; dump(run/'manifest.json',manifest)
    seed_all(a.seed); model=build(meta,cfg,not a.scratch).to(device)
    head=list(model.fine.parameters())+(list(model.coarse.parameters()) if model.coarse is not None else [])
    backbone=[p for p in model.backbone.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{'params':head,'lr':a.head_lr}]+([{'params':backbone,'lr':a.lr}] if backbone else []),weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
    tr=loader(rows['train'],True,a.batch,not a.no_augment); va=loader(rows['val'],False,a.batch)
    best=-1.; stale=0; hist=[]
    for epoch in range(1,a.epochs+1):
        start=time.perf_counter(); model.train(); total=0.; hits=0;n=0
        for x,y,z,_ in tr:
            x,y,z=x.to(device),y.to(device),z.to(device); opt.zero_grad(set_to_none=True); f,c=model(x); loss=model.loss(f,c,y,z)
            if not torch.isfinite(loss): raise RuntimeError('非有限损失，停止训练')
            loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.); opt.step()
            with torch.no_grad(): p,_=model.probs(f,c); hits+=int((p.argmax(1)==y).sum())
            total+=float(loss.detach())*len(y);n+=len(y)
        out=collect(model,va,device); _,_,m=scored(model,out); score=m['fine']['accuracy']; record={'epoch':epoch,'train_loss':total/n,'train_accuracy':hits/n,'val_loss':m['loss'],'val_fine_accuracy':score,'val_coarse_accuracy':m['coarse']['accuracy'],'val_macro_f1':m['fine']['f1_macro_present'],'seconds':time.perf_counter()-start,'head_lr':opt.param_groups[0]['lr']}; hist.append(record); print(json.dumps(record),flush=True)
        with (run/'history.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=record.keys());w.writeheader();w.writerows(hist)
        schedule.step(); ck={'model':model.state_dict(),'meta':meta,'config':cfg,'epoch':epoch}
        torch.save(ck,run/'last.pt')
        if score>best: best=score;stale=0;torch.save(ck,run/'best.pt')
        else: stale+=1
        if a.patience and stale>=a.patience: break
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for name,keys in [('loss',['train_loss','val_loss']),('accuracy',['train_accuracy','val_fine_accuracy','val_coarse_accuracy'])]:
        plt.figure();
        for k in keys: plt.plot([r['epoch'] for r in hist],[r[k] for r in hist],label=k)
        plt.xlabel('Epoch');plt.legend();plt.tight_layout();plt.savefig(run/(name+'.png'),dpi=150);plt.close()
    model,ck=load_checkpoint(run/'best.pt',device); out=collect(model,va,device); f,c,y,z,paths,_=out; par=model.parents.cpu(); t1,t2=temperatures(f,c,y,z,par,model.nc,model.mode); p,q,cal=scored(model,out,t1,t2); _,_,raw=scored(model,out); chosen,ok,table=thresholds(p,q,y,z,par)
    # If targets not met, do not automatically loosen the operating threshold.
    if not ok: chosen=next(r for r in table if r['tf']==.9 and r['tc']==.9)
    lock={'checkpoint_sha256':sha(run/'best.pt'),'fine_temperature':t1,'coarse_temperature':t2,'fine_threshold':chosen['tf'],'coarse_threshold':chosen['tc'],'validation_target_met':ok,'validation_stats':chosen,'target':.9,'min_support':10,'rule':'fine requires both thresholds and matching parent; otherwise coarse or reject','calibration_split':'official val'}
    dump(run/'locked.json',lock); dump(run/'threshold_search.json',table);dump(run/'val_metrics.json',{'raw':raw,'calibrated':cal});torch.save({'fine_logits':f,'coarse_logits':c,'fine_labels':y,'coarse_labels':z,'paths':paths},run/'val_logits.pt');print('完成训练与验证集锁定。正式测试请单独执行 evaluate。')

def locked_model(run,device):
    run=Path(run);lock=json.loads((run/'locked.json').read_text(encoding='utf-8'))
    if sha(run/'best.pt')!=lock['checkpoint_sha256']:raise ValueError('权重与锁定配置不一致')
    model,ck=load_checkpoint(run/'best.pt',device);return model,ck,lock

def evaluate(a,device):
    run=Path(a.run);model,ck,lock=locked_model(run,device);meta,rows=read_data(a.data,a.extra,audit=True)
    if meta!=ck['meta']:raise ValueError('标签不匹配')
    # Require same official/extra split and file hashes as training; portable paths allowed if order/content match.
    saved=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    for s,rs in rows.items():
        if [(f,c,sha(p)) for p,f,c in rs]!=[(r['fine'],r['coarse'],r['sha256']) for r in saved[s]]:raise ValueError('数据版本或划分发生变化: '+s)
    for split in ('test','extra_val','extra_test'):
        if not rows[split]:continue
        dest=run/split;dest.mkdir(exist_ok=False);out=collect(model,loader(rows[split],False,a.batch),device); f,c,y,z,paths,_=out; p,q,m=scored(model,out,lock['fine_temperature'],lock['coarse_temperature']);_,_,raw=scored(model,out); par=model.parents.cpu(); tf,tc=lock['fine_threshold'],lock['coarse_threshold']; st,fi,ci,pf,pc=decide(p,q,par,tf,tc)
        dump(dest/'metrics.json',{'raw':raw,'calibrated':m,'selective':stats(p,q,y,z,par,tf,tc)})
        torch.save({'fine_logits':f,'coarse_logits':c,'fine_probs':p,'coarse_probs':q,'fine_labels':y,'coarse_labels':z,'paths':paths},dest/'predictions.pt')
        with (dest/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as file:
            w=csv.writer(file);w.writerow(['path','true_fine','true_coarse','fine_candidate','coarse_candidate','fine_conf','coarse_conf','decision','final_label']);
            for i,path in enumerate(paths):
                fn=meta['fine_names'][fi[i]];cn=meta['coarse_names'][ci[i]];s=int(st[i]);w.writerow([path,meta['fine_names'][y[i]],meta['coarse_names'][z[i]],fn,cn,float(pf[i]),float(pc[i]),['reject','coarse','fine'][s],fn if s==2 else cn if s==1 else '不确定'])
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        for level in ('fine','coarse'):
            arr=np.array(m[level]['confusion']);np.savetxt(dest/(level+'_confusion.csv'),arr,fmt='%d',delimiter=',');plt.figure(figsize=(9,8));plt.imshow(arr,cmap='Blues');plt.colorbar();plt.xlabel('Predicted index');plt.ylabel('True index');plt.tight_layout();plt.savefig(dest/(level+'_confusion.png'),dpi=140);plt.close()
        print(split,m['fine']['accuracy'],m['coarse']['accuracy'],flush=True)

def predict(a,device):
    model,ck,lock=locked_model(a.run,device); meta=ck['meta']
    with Image.open(a.image) as im: x=transform()(ImageOps.exif_transpose(im).convert('RGB')).unsqueeze(0).to(device)
    start=time.perf_counter()
    with torch.inference_mode():
        f,c=model(x);p,q=model.probs(f,c,lock['fine_temperature'],lock['coarse_temperature']);s,fi,ci,pf,pc=decide(p,q,model.parents,lock['fine_threshold'],lock['coarse_threshold'])
    if device.type=='cuda':torch.cuda.synchronize()
    state=int(s[0]);fn=meta['fine_names'][int(fi[0])];cn=meta['coarse_names'][int(ci[0])]; result={'state':['reject','coarse','fine'][state],'result':fn if state==2 else cn if state==1 else '不确定，建议重新拍摄','fine_candidate':fn,'coarse_candidate':cn,'fine_confidence':float(pf[0]),'coarse_confidence':float(pc[0]),'fine_parent':meta['coarse_names'][int(model.parents[fi[0]])],'forward_and_decision_ms':(time.perf_counter()-start)*1000,'validation_target_met':lock['validation_target_met'],'notice':'仅限已知类别，候选不是确认结果'}; print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=4);p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto');subs=p.add_subparsers(dest='cmd',required=True)
    for name in ('audit','train','evaluate'):
        s=subs.add_parser(name);s.add_argument('--data',required=True);s.add_argument('--extra');
        if name=='train':
            s.add_argument('--out',required=True);s.add_argument('--arch',choices=['deit','resnet'],default='deit');s.add_argument('--mode',choices=['flat','dual','hier'],default='hier');s.add_argument('--unfreeze',type=int,choices=[0,1,2,3,4],default=2);s.add_argument('--epochs',type=int,default=20);s.add_argument('--batch',type=int,default=8);s.add_argument('--seed',type=int,default=42);s.add_argument('--lr',type=float,default=3e-5);s.add_argument('--head-lr',type=float,default=1e-3);s.add_argument('--patience',type=int,default=5);s.add_argument('--no-augment',action='store_true');s.add_argument('--scratch',action='store_true',help='仅用于离线代码验证/明确随机初始化实验')
        if name=='evaluate':s.add_argument('--run',required=True);s.add_argument('--batch',type=int,default=8)
    s=subs.add_parser('predict');s.add_argument('--run',required=True);s.add_argument('--image',required=True)
    a=p.parse_args();torch.set_num_threads(a.threads);device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    if a.cmd=='audit':
        m,r=read_data(a.data,a.extra,audit=True);print(json.dumps({'fine':len(m['fine_ids']),'coarse':len(m['coarse_ids']),'splits':{s:{'images':len(v),'fine_covered':len({i[1] for i in v}),'coarse_covered':len({i[2] for i in v})} for s,v in r.items()}},ensure_ascii=False,indent=2))
    else: {'train':train,'evaluate':evaluate,'predict':predict}[a.cmd](a,device)
if __name__=='__main__':main()
