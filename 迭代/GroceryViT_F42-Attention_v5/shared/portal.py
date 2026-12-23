from predict import *
from fastapi import FastAPI,Request
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from contextlib import asynccontextmanager

from tasks import Jobs
from evidence import Evidence

def create(home,config):
    @asynccontextmanager
    async def lifespan(_):
        async with site.router.lifespan_context(site):
            yield

    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
    data=Path(os.environ.get('GROCERY_STATE',home/'local-attention'))
    data.mkdir(parents=True,exist_ok=True)

    jobs=Jobs(data)
    ev=Evidence(home/'evidence')
    jobs.cases=ev.cases
    @app.middleware('http')
    async def local_only(req:Request,call_next):
        if not req.url.path.startswith('/api/v1/') and req.method!='GET' and req.headers.get('x-lab')!='1':
            return Response(status_code=403)
        res=await call_next(req)
        res.headers['X-Content-Type-Options']='nosniff'
        res.headers['Cache-Control']='no-store'
        res.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
        return res
    @app.get('/api/formal')
    def formal():
        values=[]
        for name in ['official','web_v2']:
            rec=home/name/'complete.json'
            if not rec.is_file():continue
            info=s.read(rec)
            values.append(dict(dataset=name,seconds=info['seconds'],samples=info.get('n',170),sha256=s.sha(rec)))
        return values
    @app.get('/api/decisions')
    def decisions():return s.read(home/'decisions.json')
    @app.get('/api/config')
    def registry():
        return dict(**config,labels=labels,files=ev.files)
    def valid(name):
        if name not in config['models']:raise HTTPException(422,'未注册模型')
    @app.post('/api/predict')
    async def predict(request:Request,models:str):
        names=list(dict.fromkeys(models.split(',')))
        for n in names:valid(n)
        raw=bytearray()
        async for b in request.stream():
            raw.extend(b)
            if len(raw)>12582912:raise HTTPException(413,'图片超过 12 MiB')
        results=await run_in_threadpool(run_many,bytes(raw),names)
        for result,_,_ in results:
            service.check_version(result['model'],result['version'])
        return [result for result,_,_ in results]
    @app.get('/api/file/{i}')
    def raw(i:int):return ev.file(i)
    @app.get('/api/table/{i}')
    def rows_for_plot(i:int):
        path=Path(ev.file(i).path)
        if path.suffix=='.csv':return s.rows(path)
        obj=s.read(path)
        def flatten(d,prefix=''):
            row={}
            for k,val in d.items():
                if isinstance(val,dict):row.update(flatten(val,prefix+k+'_'))
                elif not isinstance(val,list):row[prefix+k]=val
            return row
        return [dict(model=ev.files[i]['title'],mode=k,**flatten(d)) for k,d in obj.items() if isinstance(d,dict)]
    @app.get('/api/cases')
    def cases():return ev.cases
    @app.get('/api/image/{i}')
    def image(i:int):return ev.image(i)
    @app.post('/api/jobs')
    def start(model:str,dataset:str,confirm:bool=False):
        valid(model)
        return jobs.start(model,dataset,confirm)
    @app.get('/api/jobs')
    def status():return jobs.status()
    @app.delete('/api/jobs/{key}')
    def cancel(key:str):return jobs.cancel(key)
    app.mount('/art',StaticFiles(directory=ROOT/'site/frontend/dist/art'))
    @app.get('/lab/{file}')
    def lab_file(file:str):
        if file not in ('mount.js','style.css'):raise HTTPException(404)
        return FileResponse(ROOT/'web'/file,media_type='text/javascript' if file.endswith('.js') else 'text/css')
    sys.path.insert(0,str(ROOT/'site'))
    sys.path.extend([str(ROOT/'offline'),str(ROOT.parent/'.venv/Lib/site-packages')])
    from model_registry import service
    service.configure(config,s.rows(ROOT/'resources.csv'))
    from backend.app import app_for
    site=app_for(data/'vision')
    app.mount('/',site)
    return app,site,ev


