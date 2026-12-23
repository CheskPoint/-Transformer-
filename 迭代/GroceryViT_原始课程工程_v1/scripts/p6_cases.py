import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from PIL import Image
from scripts.p6_metrics import REF,RUNS,tag,NAMES,KINDS,records
from scripts.p6_check import OUT,ROOT,CFG,DATA,read,digest
from src.p6_images import load,parameters,perturb

DEST = OUT/'cases'


def outcome(row):
    if row.S4_type=='fine':
        return NAMES['fine'][row.S4_fine]
    if row.S4_type=='coarse':
        return NAMES['coarse'][row.S4_coarse]
    return '不确定，建议重新拍摄'


def main():
    cfg = read(CFG)
    DEST.mkdir(exist_ok=True)
    prior = pd.read_csv(ROOT/'cases/index.csv')
    assert len(prior)==96 and prior.image.nunique()==16
    for r in prior.itertuples():
        assert digest(ROOT/'cases'/r.image)==digest(DATA/r.path)
    ids = set(prior.sample_id)
    chosen,used,classes = [],set(),set()
    for key,m,s,kind in [('Lemon_028','M1',43,'Brightness-High'),('Avocado_012','M1',43,'Occlusion-Light'),
                         ('Golden-Delicious_002','M3',42,'Blur-Light'),('Granny-Smith_047','M4',42,'Brightness-Low')]:
        row = prior[(prior.model==m)&(prior.seed==s)&prior.path.str.contains(key)].iloc[0]
        i = REF.index[REF.sample_id==row.sample_id][0]
        chosen.append((kind,f'{m}_{s}',i,'P5 '+row.kind))
        used.add(i)
        classes.add(row.true_f)
    for kind in ['Brightness-Low','Brightness-High','Blur-Light','Blur-Strong','Occlusion-Light','Occlusion-Strong']:
        name = 'M4_42'
        clean,d,other = [pd.read_csv(records(k,m)) for k,m in [('Clean',name),(kind,name),(kind,'M5_42')]]
        lost = (clean.raw_f==clean.true_f)&(d.raw_f!=d.true_f)
        rescued = (d.S4_type=='coarse')&(d.S4_coarse==d.true_c)
        failed = ((d.S4_type=='coarse')&(d.S4_coarse!=d.true_c))|(d.S4_type=='fine')
        difference = (d.raw_f!=other.raw_f)|(d.S4_type!=other.S4_type)|(d.S4_coarse!=other.S4_coarse)
        focus = {'Brightness-Low':failed,'Brightness-High':rescued,'Blur-Light':difference,
                 'Blur-Strong':failed,'Occlusion-Light':rescued,'Occlusion-Strong':d.S4_type=='reject'}[kind]
        candidates = d[lost & ~d.index.isin(used) & ~d.true_f.isin(classes)].copy()
        candidates['focus'] = focus
        candidates['prior'] = candidates.sample_id.isin(ids)
        candidates['pair'] = difference
        candidates['group'] = candidates.path.str.split('/').str[1]
        # Prefer distinct parent classes and include products beyond fruit.
        candidates['novel'] = ~candidates.true_c.isin(REF.loc[list(used),'coarse_idx'])
        candidates['nonfruit'] = candidates.group!='Fruit'
        order = ['focus','novel','nonfruit','prior','pair']
        i = candidates.sort_values(order,ascending=False,kind='stable').index[0]
        chosen.append((kind,name,i,'clean fine hit to perturbed miss'))
        classes.add(d.true_f[i])
        used.add(i)
    manifest = pd.read_csv(OUT/'manifest.csv').set_index(['condition','sample_id'])
    evidence = []
    for number,(kind,name,i,why) in enumerate(chosen,1):
        r = REF.loc[i]
        src = DATA/r.relative_path
        original = DEST/f'{number:02}_original.jpg'
        shutil.copyfile(src,original)
        assert digest(original)==r.sha256
        value = cfg['conditions'][kind]
        params = parameters(kind,value,r.sample_id,cfg['seed'])
        x = load(src).unsqueeze(0)
        for k,img in [('Clean',x),(kind,perturb(x,kind,value,[params]))]:
            sha = hashlib.sha256(img[0].numpy().tobytes()).hexdigest()
            assert sha==manifest.loc[(k,r.sample_id),'tensor_sha256']
            path = DEST/f'{number:02}_{k}.png'
            Image.fromarray((img[0].permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
            for model in dict.fromkeys([name,'M4_'+name[-2:],'M5_'+name[-2:]]):
                run = next(run for run in RUNS if tag(run)==model)
                file = records(k,model)
                row = pd.read_csv(file).iloc[i]
                assert row.sample_id==r.sample_id
                zfile = file.with_suffix('.npy') if k=='Clean' else OUT/'chunks'/k/f'{i//128*128:04}.npz'
                log = 'records/p5/infer.log' if k=='Clean' else ('records/p6/stop.log' if k==KINDS[1] and i<128 else 'records/p6/formal.log')
                evidence.append(dict(case=number,primary=model==name,selection=why,condition=k,model=run['model'],
                    seed=run['seed'],official_row=i,original=original.name,preview=path.name,
                    parameters=json.dumps({'value':value,**params} if k!='Clean' else {}),
                    truth_f=NAMES['fine'][row.true_f],truth_c=NAMES['coarse'][row.true_c],
                    fine=NAMES['fine'][row.scaled_f],coarse=NAMES['coarse'][row.scaled_c],
                    output=outcome(row),source=file.as_posix(),logits=zfile.as_posix(),log=log,
                    temperature=json.dumps(run['temperature']),thresholds=json.dumps(run['choices']['S4']),
                    **row.to_dict()))
    df = pd.DataFrame(evidence)
    df.to_csv(DEST/'evidence.csv',index=False,encoding='utf-8-sig')
    print(df[df.primary][['case','condition','model','seed','truth_f','truth_c','fine','coarse','scaled_pf','scaled_pc','S4_type','output']].to_string(index=False))


if __name__=='__main__':
    main()
