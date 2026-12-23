"""Check all staging files, including rejected downloads. Keep release decisions independent of pool order."""
from audit import *
from collections import defaultdict
def scan():
 refs=history();old={x[2] for x in refs};pool=[];records=[];edges=[]
 for meta in sorted(Path('pool').glob('*.json')):
  r=read(meta);path=meta.with_suffix('.jpg');key=str(r['id'])
  check(r['sha256']==sha(path),key)
  dh,ph=nearest(path,refs);vals=features(path,True)
  records.append(dict(key=key,exact_history=int(r['sha256'] in old),min_d=dh[0],min_p=ph[0],d_ref=dh[1],p_ref=ph[1],flag=int(dh[0]<=6 or ph[0]<=8)))
  for other,prev,h in pool:
   d,p=[min((v[j]^w[j]).bit_count() for v in vals for w in prev) for j in range(2)]
   if d<=6 or p<=8 or h==r['sha256']:edges.append(dict(first=key,second=other,d=d,p=p,exact=int(h==r['sha256'])))
  pool.append((key,vals,r['sha256']))
 save(Path('staging_history.csv'),records);save(Path('staging_pairs.csv'),edges)
 print(len(records),sum(r['exact_history'] for r in records),sum(r['flag'] for r in records),len(edges),sum(r['exact'] for r in edges))
if __name__=='__main__':scan()
