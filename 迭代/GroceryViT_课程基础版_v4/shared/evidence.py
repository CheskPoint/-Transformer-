from core import *
from fastapi import HTTPException
from fastapi.responses import FileResponse
class Evidence:
    def __init__(self,folder):
        self.folder=folder
        self.files=s.read(folder/'index.json')
        self.cases=s.read(folder/'cases.json')
    def file(self,i):
        if i<0 or i>=len(self.files):raise HTTPException(404)
        item=self.files[i]
        path=self.folder/item['file']
        if s.sha(path)!=item['sha256']:raise HTTPException(409,'文件摘要发生变化')
        return FileResponse(path,media_type='text/plain',filename=path.name)
    def image(self,i):
        if i<0 or i>=len(self.cases):raise HTTPException(404)
        rel=self.cases[i]['path']
        base=(C/'web_v2') if rel.startswith('pool/') else D
        p=(base/rel).resolve()
        if not p.is_relative_to(base) or not p.is_file():raise HTTPException(404)
        return FileResponse(p)
