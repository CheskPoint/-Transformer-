"""One fresh process per checkpoint. No feature or image cache."""
import json
import subprocess
import sys
import time
from pathlib import Path

OUT = Path('results/p6/speed')


def measure(index):
    import numpy as np
    import pandas as pd
    import torch
    import psutil
    from scripts.p6_check import read,CFG,LOCK,DATA,TEST,digest
    from scripts.p6_run import network,flatten
    from src.p6_images import load,normalize
    from src.selective import probabilities,predict,decide
    cfg = read(CFG)['efficiency']
    assert digest(LOCK)==read(CFG)['p5_sha256']
    torch.set_num_threads(cfg['threads'])
    lock = read(LOCK)
    run = lock['runs'][index]
    parent = np.array(lock['parent'])
    ch = run['choices']['S4']
    net = network(run)
    m,s = run['model'],run['seed']
    frame = pd.read_csv(TEST/'manifest.csv')
    count = cfg['warmup']+cfg['measure']
    idx = np.linspace(0,len(frame)-1,count,dtype=int)
    tick = time.perf_counter_ns
    rows = []
    with torch.inference_mode():
        for j,i in enumerate(idx):
            path = DATA/frame.relative_path[i]
            a = tick()
            x = normalize(load(path)).unsqueeze(0)
            b = tick()
            output = net(x)
            c = tick()
            z = flatten(output).numpy().astype(float)
            pred = predict(probabilities(z,parent,*run['temperature']),parent)
            d = tick()
            result = decide('S4',*pred[2:],ch['tf'],ch['tc'])
            e = tick()
            rows.append(dict(model=m,seed=s,sample_id=frame.sample_id[i],warmup=j<cfg['warmup'],
                preprocess_ms=(b-a)/1e6,forward_ms=(c-b)/1e6,calibrate_predict_ms=(d-c)/1e6,
                decision_ms=(e-d)/1e6,post_ms=(e-c)/1e6,total_ms=(e-a)/1e6,route=int(result[0])))
    mem = psutil.Process().memory_info()
    peak = getattr(mem,'peak_wset',None)
    counts = net.parameter_counts()
    counts.update(frozen=counts['total']-counts['trainable'],peak_wset_mib=peak/2**20 if peak else None,
                  weight_bytes=(Path(run['directory'])/'weights.pt').stat().st_size)
    df = pd.DataFrame(rows)
    df.to_csv(OUT/f'{m}_{s}.csv',index=False)
    info = dict(model=m,seed=s,**counts)
    for k in df.filter(regex='_ms$'):
        values = df.loc[~df.warmup,k]
        for name,fn in [('mean',np.mean),('median',np.median),('p95',lambda x:np.percentile(x,95))]:
            info[k+'_'+name] = float(fn(values))
    tmp = OUT/f'{m}_{s}.tmp'
    tmp.write_text(json.dumps(info,indent=2),encoding='utf8')
    tmp.replace(tmp.with_suffix('.json'))
    print(m,s,info['forward_ms_median'],info['total_ms_median'],info['total_ms_p95'],flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    runs = json.loads(Path('configs/p5.lock.json').read_text(encoding='utf8'))['runs']
    for i,r in enumerate(runs):
        path = OUT/f"{r['model']}_{r['seed']}.json"
        if path.exists() and path.with_suffix('.csv').exists():
            continue
        subprocess.run([sys.executable,'-m','scripts.p6_speed',str(i)],check=True)
    import pandas as pd
    speed = pd.DataFrame([json.loads(p.read_text()) for p in sorted(OUT.glob('M*.json'))])
    prior = pd.read_csv('results/summary/p4-v1/runs.csv')
    df = speed.merge(prior[['model','seed','total','trainable','weight_bytes','train_s','val_s','invocation_s',
                            'checkpoint_bytes','max_batch_rss_mib']],validate='one_to_one')
    assert len(df)==15
    df['cache_group'] = df.model.map({'M1':'resnet18','M2':'deit','M3':'deit','M4':'online','M5':'online'})
    times = []
    for group,m in [('resnet18','M1'),('deit','M2')]:
        file = Path(f'results/runs/p4-v1/{m}/42/cache.json')
        cache = json.loads(file.read_text())
        times.append(dict(cache_group=group,source=file.as_posix(),train_extract_s=cache['train']['extract_s'],
                          val_extract_s=cache['val']['extract_s']))
    pd.DataFrame(times).to_csv(OUT/'extraction.csv',index=False)
    df.to_csv(OUT/'efficiency.csv',index=False)
    stats = df.drop(columns=['seed','cache_group']).groupby('model').agg(['mean','std','sum'])
    stats.columns = ['_'.join(pair) for pair in stats.columns]
    stats.to_csv(OUT/'summary.csv')
    print(stats[['train_s_sum','forward_ms_median_mean','total_ms_median_mean','total_ms_p95_mean']].to_string())


if __name__=='__main__':
    if len(sys.argv)>1:
        measure(int(sys.argv[1]))
    else:
        main()
