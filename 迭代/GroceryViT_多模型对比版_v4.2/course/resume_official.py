"""Resume the unchanged official protocol from its last durable batch."""
from pathlib import Path
import hashlib,json,sys
home=Path(__file__).resolve().parent
out=home/'official'
receipt=json.loads((out/'receipt.json').read_text())
source=home/'official.py'
assert hashlib.sha256(source.read_bytes()).hexdigest()==receipt['script']
assert not any((out/n).exists() for n in ('complete.json','logits.pt','scores.csv','samples.csv','resume.json'))
checkpoint=max(out.glob('checkpoint-*.pt'),key=lambda p:int(p.stem.split('-')[1]))
batches=int(checkpoint.stem.split('-')[1])+1
last=batches*receipt['batch']
prior=checkpoint.stat().st_mtime-(out/'receipt.json').stat().st_mtime
assert 0<last<receipt['rows'] and 0<prior<86400
script=source.read_text(encoding='utf8').replace("if out.exists():sys.exit('已有记录')","")
start=script.index('out.mkdir()')
end=script.index('start=time.perf_counter()',start)
script=script[:start]+"""restored=s.load(checkpoint)
assert set(restored)=={s.tag(r) for r in records}
for name,blocks in restored.items():
    count=sum(b[0].shape[0] for b in blocks)
    assert count==(len(rows) if name=='DeiT-A42_42' else last)
    assert all(torch.isfinite(t).all() for block in blocks for t in block if t is not None)
logs=restored
s.save(out/'resume.json',dict(checkpoint=checkpoint.name,sha256=s.sha(checkpoint),completed=last,prior_seconds=prior))
print('Verified checkpoint',last,'remaining',len(rows)-last,flush=True)
"""+script[end:]
script=script.replace('s.dataset(e,rows)','s.dataset(e,rows[last:])').replace('enumerate(loader)','enumerate(loader,start=batches)').replace("dict(seconds=time.perf_counter()-start,n=len(rows))","dict(seconds=prior+time.perf_counter()-start,prior_seconds=prior,resumed_seconds=time.perf_counter()-start,n=len(rows))")
exec(compile(script,str(source),'exec'))
