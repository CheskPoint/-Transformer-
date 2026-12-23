from predict import *
from uuid import uuid4
class Jobs:
    def __init__(self,data):
        self.data=data
        self.mutex=threading.RLock()
        self.job={}
    def status(self):
        with self.mutex:return self.job.copy()
    def start(self,model,dataset,confirm):
        if dataset in ('official','web_v2'):
            if not confirm:raise HTTPException(403,'正式测试需要确认')
            raise HTTPException(409,'正式批次已封存，禁止重跑，请查看实验中心')
        if dataset not in ('val','errors29'):raise HTTPException(422,'未知集合')
        with self.mutex:
            if self.job.get('state') in ('运行中','取消中'):raise HTTPException(409,'已有任务')
            self.stop=threading.Event()
            self.job=dict(id=uuid4().hex,state='运行中',model=model,dataset=dataset,total=296 if dataset=='val' else 29,done=0,correct=0,wrong=0,seconds=0)
            threading.Thread(target=self.work,daemon=True).start()
            return self.status()
    def cancel(self,key):
        with self.mutex:
            if key!=self.job.get('id') or self.job['state']!='运行中':raise HTTPException(409,'任务已结束')
            self.stop.set()
            self.job.update(state='取消中')
            return self.status()
    def work(self):
        j=self.job
        begin=time.perf_counter()
        try:
            rows=split('val')
            if j['dataset']=='errors29':
                names={Path(r['path']).name for r in self.cases if r['group'].startswith('重复')}
                rows=[r for r in rows if Path(r['file']).name in names]
            if len(rows)!=j['total']:raise ValueError('数量不符')
            ps=[];qs=[];correct=0
            for i,r in enumerate(rows,1):
                if self.stop.is_set():break
                ans,p,q=run(Path(r['file']).read_bytes(),j['model'])
                ps.append(p);qs.append(q)
                correct+=int(p.argmax()==r['y'])
                j.update(correct=correct,wrong=i-correct,done=i,seconds=time.perf_counter()-begin)
            if not self.stop.is_set():
                y=torch.tensor([r['y'] for r in rows])
                j.update(metrics=v.summarize(torch.cat(ps),torch.cat(qs),y,par,*ans['thresholds']),thresholds=ans['thresholds'])
            result='已取消' if self.stop.is_set() else '完成'
        except Exception as ex:
            result='失败'
            j.update(error=str(ex))
        with self.mutex:
            j.update(state=result,seconds=time.perf_counter()-begin)
            try:s.save(self.data/(j['id']+'.json'),j)
            except Exception as ex:j.update(state='失败',error=str(ex))

