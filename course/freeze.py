"""Read-only release integrity check, independent of the research directory."""
import hashlib,json,sys
from pathlib import Path
def verify(home):
    root=home.parent
    manifest=json.loads((home/'snapshot.json').read_text(encoding='utf8'))
    if sys.version_info[:3]!=(3,13,9):raise RuntimeError('锁定版本需要 Python 3.13.9')
    for name,expected in manifest.items():
        path=root/name
        if not path.is_file():raise RuntimeError('缺少课设文件 '+name)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise RuntimeError('课设文件已修改 '+name)
if __name__=='__main__':
    verify(Path(__file__).resolve().parent)
    print('PASS course snapshot')
