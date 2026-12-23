"""Local contact index with direct source links. No prediction fields."""
from verify import rows
from html import escape as e
from pathlib import Path
data=rows("release/manifest.csv")
with Path("review.html").open("x",encoding="utf8") as out:
    out.write("""<!doctype html><html lang=zh><meta charset=utf-8><title>web_v2 图像复核</title>
    <style>body{margin:32px;background:#f5f5ef;color:#133831;font:15px/1.55 system-ui}section{display:grid;grid-template-columns:repeat(auto-fill,minmax(255px,1fr));gap:14px}article{padding:13px;background:white;overflow-wrap:anywhere;border-radius:9px}img{object-fit:contain;width:100%;height:180px}a{color:#087462}small{color:#64756a}nav{position:sticky;top:0;background:#f5f5ef;padding:10px}</style>
    <h1>web_v2 · 200 张网络照片</h1><p>点击图片查看本地文件。作者与授权按来源登记。未运行模型。</p>
    <nav><a href="#regular">常规</a>　<a href="#similar">相似</a>　<a href="#complex">复杂</a>　<a href="#unknown">未知</a>　<a href="#calibration">校准</a></nav>""")
    for scene,title in zip(['regular','similar','complex','unknown','calibration'],['常规','相似','复杂','未知','校准']):
        part=sorted([r for r in data if r['scene']==scene],key=lambda r:r['true_label'])
        out.write(f'<h2 id="{scene}">{title} · {len(part)}</h2><section>')
        for r in part:
            a={k:e(v) for k,v in r.items()}
            out.write("""<article><a href="{path}"><img loading=lazy src="{path}" alt="{true_label}"></a>
            <b>{true_label}</b> · {fine_id}<br><small>{family} / {review} / {key}</small><br>
            <a href="{url}">{source} · {title}</a><br>{author} · <a href="{license_url}">{license}</a>
            <details><summary>核对依据</summary>{evidence}<p>{description}</p>{credit}<br>{attribution}<p>{sha256}</p></details></article>""".format(**a))
        out.write('</section>')
    out.write('</html>')
