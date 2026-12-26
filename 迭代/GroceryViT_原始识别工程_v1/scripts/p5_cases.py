import shutil
import pandas as pd
from scripts.p5_lock import ROOT, DATA, AUDIT, read, digest


def main():
    out = ROOT/'cases'
    out.mkdir(exist_ok=True)
    manifest = pd.read_csv(ROOT/'test/manifest.csv')
    labels = read(AUDIT/'labels.json')
    fine,coarse = [[v[k+'_name'] for v in labels[k+'_classes']] for k in ('fine','coarse')]
    rows,counts = [],[]
    for seed in (42,43,44):
        frames = {f'M{i}':pd.read_csv(ROOT/f'test/M{i}_{seed}.csv') for i in range(1,6)}
        for model,d in frames.items():
            assert d.sample_id.equals(manifest.sample_id)
            f,c = d.scaled_f==d.true_f,d.scaled_c==d.true_c
            masks = dict(fine_correct=f,wrong_fine_correct_coarse=~f&c,
                         successful_fallback=(d.S4_type=='coarse')&c,
                         high_confidence_error=~f&(d.scaled_pf>=.95),
                         inconsistent=~d.scaled_consistent,rejection=d.S4_type=='reject')
            if model=='M4':
                cols = ['scaled_f','scaled_c','S4_type','S4_fine','S4_coarse']
                masks['paired_difference'] = (d[cols]!=frames['M5'][cols]).any(axis=1)
            for kind,mask in masks.items():
                counts.append(dict(model=model,seed=seed,kind=kind,matches=mask.sum()))
                if not mask.any():
                    continue
                i = mask.idxmax()
                file = out/(d.sample_id[i]+'.jpg')
                shutil.copyfile(DATA/d.path[i],file)
                assert digest(file)==manifest.sha256[i]
                for m in ([model,'M5'] if kind=='paired_difference' else [model]):
                    r = frames[m].loc[i]
                    output = (fine[r.S4_fine] if r.S4_type=='fine' else
                              coarse[r.S4_coarse] if r.S4_type=='coarse' else '不确定，建议重新拍摄')
                    rows.append(dict(kind=kind,model=m,seed=seed,image=file.name,actual_f=fine[r.true_f],
                                     actual_c=coarse[r.true_c],predicted_f=fine[r.scaled_f],
                                     predicted_c=coarse[r.scaled_c],output=output,**r.to_dict()))
    pd.DataFrame(rows).to_csv(out/'index.csv',index=False,encoding='utf-8-sig')
    df = pd.DataFrame(counts)
    df.to_csv(out/'counts.csv',index=False)
    print(df.groupby('kind').matches.agg(['min','max','sum']))


if __name__=='__main__':
    main()
