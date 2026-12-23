"""Start a local server or open the already running F42-Attention instance."""
import os,sys,json,threading,time,urllib.request,webbrowser,socket
from pathlib import Path
root=Path(__file__).resolve().parent
def check(port):
 url=f'http://127.0.0.1:{port}/'
 try:
  with urllib.request.urlopen(url+'api/v1/health',timeout=2) as response:
   if json.load(response)['data']['default_model']=='F42-Attention':return url
 except (OSError,ValueError,KeyError):pass
def open_ready(port):
 for _ in range(120):
  url=check(port)
  if url:
   webbrowser.open(url+'#/scan')
   return
  time.sleep(1)
if __name__=='__main__':
 for port in (8795,8797,8798):
  if check(port):
   webbrowser.open(f'http://127.0.0.1:{port}/#/scan')
   sys.exit(0)
  with socket.socket() as sock:
   try:sock.bind(('127.0.0.1',port))
   except OSError:continue
  break
 else:sys.exit('网站端口被占用')
 print(f'本机识别网站 http://127.0.0.1:{port}/#/scan')
 sys.path.insert(0,str(root/'course'))
 from app import app
 import uvicorn
 threading.Thread(target=open_ready,args=(port,),daemon=True).start()
 uvicorn.run(app,host='127.0.0.1',port=port)
