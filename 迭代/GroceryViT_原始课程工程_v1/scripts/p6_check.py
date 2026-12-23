from pathlib import Path
import csv
import subprocess
import numpy as np
import pandas as pd
from scripts.p5_lock import read, digest, LOCK, ROOT, AUDIT, DATA

OUT = Path('results/p6')
CFG = Path('configs/p6.json')
TEST = ROOT/'test'


def check():
    assert __debug__
    subprocess.run(['git','diff','--exit-code','d1cd34f','--','results/p5','records/p5','configs/p5*','src/models.py','src/selective.py','src/transforms.py','scripts/p5*'],check=True)
    lock = read(LOCK)
    assert digest(LOCK)==Path('records/p5/infer.log').read_text().splitlines()[0].split()[2]
    with open('records/p5/sha256.csv') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows)==268 and all(digest(Path(r['path']))==r['sha256'] for r in rows)
    assert digest(AUDIT/'manifest.csv')==lock['manifest']
    manifest = pd.read_csv(TEST/'manifest.csv')
    ref = pd.read_csv(AUDIT/'manifest.csv').query("split=='test'").reset_index(drop=True)
    pd.testing.assert_frame_equal(manifest,ref)
    assert len(ref)==2485 and ref.sample_id.is_unique
    for r in ref.itertuples():
        assert digest(DATA/r.relative_path)==r.sha256
    runs = lock['runs']
    assert len(runs)==15 and len({(r['model'],r['seed']) for r in runs})==15
    for r in runs:
        assert digest(AUDIT/'labels.json')==r['labels_sha256']
        for f in ('best.pt','weights.pt'):
            assert digest(Path(r['directory'])/f)==r[f+'_sha256']
        tag = f"{r['model']}_{r['seed']}"
        p = pd.read_csv(TEST/(tag+'.csv'))
        assert p.sample_id.equals(ref.sample_id)
        z = np.load(TEST/(tag+'.npy'))
        assert z.shape==(2485,124 if r['model'] in ('M3','M4') else 81) and np.isfinite(z).all()
        assert np.array_equal(z[:,:81].argmax(1),p.raw_f)
        print(tag,'OK',z.shape)
    print('P5 268 hashes, 30 weights/checkpoints, 2485 files, 15 predictions OK',digest(LOCK))
    return lock,ref


if __name__=='__main__':
    check()
