import tempfile,os,sys,time,json,hashlib
from pathlib import Path
from statistics import median
from unittest.mock import patch
tmp=tempfile.TemporaryDirectory()
os.environ['GROCERY_STATE']=tmp.name
from app import *
from fastapi.testclient import TestClient
from audit import save
import numpy as np
def test():
    with TestClient(app,base_url="http://127.0.0.1",headers={'x-lab':'1','x-vision':'1'}) as client:
        verify_web(client)

def verify_web(client):
    health=client.get('/api/v1/health').json()['data']
    assert health['default_model']==config['default'] and health['model']=='已校验'
    assert health['device']=='cpu'
    models=client.get('/api/v1/models').json()['data']
    assert {r['id']:r['recognition'] for r in models if r['recognition']}==config['recognition']
    cases=client.get('/api/cases').json()
    assert len(cases)>=29
    for i in range(len(cases)):assert client.get(f'/api/image/{i}').status_code==200
    for i,entry in enumerate(ev.files):
        assert hashlib.sha256(client.get(f'/api/file/{i}').content).hexdigest()==entry['sha256']
    raw=client.get('/api/image/0').content
    base=engine()
    with patch.object(base,'forward',wraps=base.forward) as forward:
        resp=client.post('/api/predict',params={'models':','.join(config['models'])},content=raw)
        assert forward.call_count==1
    assert resp.status_code==200,resp.text
    preds=resp.json()
    for j in preds:print(j['model'],j['fine'],j['pf'],flush=True)
    for key in ['fine','pf','coarse','pc','level','top','version']:
        assert preds[1][key]==json.loads((home/'cli.log').read_text(encoding='utf-8-sig'))[key]
    assert abs(preds[1]['pf']-float(cases[0]['pred'][2][2]))<1e-6
    import base64
    ticket=client.post('/api/v1/recognize',content=raw).json()['data']
    assert ticket['result']['fine']['score']==preds[0]['pf']
    assert ticket['result']['model']==config['default']
    assert ticket['result']['weights']==preds[0]['version']
    assert ticket['result']['threshold']==config['thresholds']
    legacy=client.post('/api/v1/recognize',params={'model':'SingleAttention+Melon'},content=raw).json()['data']['result']
    assert legacy['threshold']==[0.98,0.4] and ticket['result']['threshold']==[0.98,0.6]
    for model in ['F42','F1','SingleAttention','M1_42','ResNet18']:
        assert client.post('/api/v1/recognize',params={'model':model},content=raw).status_code==404
    for params,body in [({},b'bad'),({'rotation':13},raw),({'crop':'0,0,9999,9999'},raw)]:
        assert client.post('/api/v1/recognize',params=params,content=body).status_code==422
    reference=json.loads((home/'reference.json').read_text(encoding='utf-8'))
    samples=(D/'val.txt').read_text().splitlines()
    for model in config['recognition']:
        ms=[]
        for index in [24,51,191]:
            path=D/samples[index].split(',')[0]
            r=client.post('/api/v1/recognize',params={'model':model},content=path.read_bytes()).json()['data']['result']
            states=['reject','coarse','fine']
            observed=[states.index(r['route']),r['fine']['id'],r['coarse']['id'],r['fine']['score'],r['coarse']['score']]
            assert np.allclose(observed,reference[f'{index}/{model}_42'],rtol=0,atol=1e-5) if model==config['default'] else observed==reference[f'{index}/{model}_42']
            assert r['model']==model and r['device']=='cpu' and r['ms']>0
            ms.append(r['ms'])
        print(f'{model}: 3/3 reference predictions passed, CPU warm median {median(ms):.1f} ms',flush=True)
    record=client.post('/api/v1/records',json={**ticket,'image':base64.b64encode(raw).decode()}).json()['data']
    assert client.get('/api/v1/records').json()['data']['total']==1
    assert client.get('/api/v1/export').status_code==200
    assert client.delete('/api/v1/records/'+record).status_code==200
    assert not client.get('/api/v1/records').json()['data']['total']
    for model in ['M1_42','M4_42','M5_44']:
        assert client.get('/api/v1/experiments?model='+model).status_code==200
    for name in ['F42','invalid']:
        assert client.post('/api/predict?models='+name,content=b'bad').status_code==422
    for ds in ['official','web_v2']:
        for confirmed,code in [('false',403),('true',409)]:
            assert client.post('/api/jobs?dataset='+ds+'&model=F42&confirm='+confirmed).status_code==code
    url='/api/jobs?dataset=errors29&model=DeiT-A42'
    job=client.post(url).json()
    assert client.post(url).status_code==409
    client.delete('/api/jobs/'+job['id'])
    def wait():
        while True:
            d=client.get('/api/jobs').json()
            if d['state'] not in ('运行中','取消中'):return d
            time.sleep(.25)
    assert wait()['state']=='已取消'
    client.post(url)
    d=wait()
    print(d,flush=True)
    assert d['state']=='完成' and d['correct']+d['wrong']==29
    if not (home/'resources.csv').exists():
        save(home/'resources.csv',[{k:v for k,v in p.items() if k in ['model','seed','params','bytes','version']} for p in preds])
    print('PASS default and quick models, one shared forward, history, invalid requests, dev batch,',
          len(ev.files),'evidence files and',len(cases),'cases')
if __name__=='__main__':
    try:test()
    finally:
        site.state.store.engine.dispose()
        tmp.cleanup()

