import sys,json,os,time,uuid
from pathlib import Path
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'shared'))
if __name__=='__main__' and len(sys.argv)>1:
    file=Path(sys.argv[1]).resolve()
from freeze import verify
verify(home)
from predict import *
config=s.read(home/'registry.json')
if __name__=='__main__' and len(sys.argv)>1:
    model=sys.argv[2] if len(sys.argv)>2 else config['default']
    if model not in config['models']:sys.exit('未注册的课设模型：'+model)
    print(json.dumps(run(file.read_bytes(),model)[0],ensure_ascii=False))
    sys.exit()
from portal import create
app,site,ev=create(home,config)
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('GROCERY_PORT','8795')))



