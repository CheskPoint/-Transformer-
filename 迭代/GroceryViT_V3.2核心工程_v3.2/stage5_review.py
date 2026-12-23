"""Inspect prior errors from saved reports; no new evaluations."""

import os
from collections import Counter
from html import escape
from pathlib import Path
from urllib.parse import quote

import matplotlib
from PIL import Image, ImageOps

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from stage5 import (
    BASE,
    HEADER,
    HOME,
    ROOT,
    SA,
    csvrows,
    read,
    require,
    rows,
    sha,
)


def main():
    review = HOME / "review"
    review.mkdir(parents=True, exist_ok=False)
    field = HOME / "field"
    field.mkdir(exist_ok=True)
    csvrows(field / "collection.csv", [], HEADER)
    meta = read(BASE / "labels.json")
    manifest = read(BASE / "manifest.json")
    counts = {
        split: Counter(r[0] for r in manifest[split]) for split in ("train", "val")
    }
    labels = []
    for i, name in enumerate(meta["fine_names"]):
        z = meta["parents"][i]
        labels.append(
            {
                "fine_id": meta["fine_ids"][i],
                "true_label": name,
                "coarse_id": meta["coarse_ids"][z],
                "parent": meta["coarse_names"][z],
                "train": counts["train"][i],
                "val": counts["val"][i],
            }
        )
    csvrows(field / "labels.csv", labels)
    bad = [r for r in rows(ROOT / "Report/repeat_errors.csv") if r["errors"] == "3"]
    require(len(bad) == 29, "error list")
    records = {
        (seed, kind): rows(ROOT / str(seed) / kind / "grid/samples.csv")
        for seed in (42, 43, 44)
        for kind in (SA, "Experts-SingleAttention/Melon-1.0")
    }
    fig, axes = plt.subplots(6, 5, figsize=(14, 17), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, bad):
        idx = int(r["index"])
        path = Path(r["path"])
        label = meta["fine_names"].index(r["truth"])
        require(
            [label, meta["parents"][label], sha(path)] == manifest["val"][idx][:3]
            and path.parent.name == r["truth"],
            "source changed",
        )
        r.update(labels[label])
        for seed in (42, 43, 44):
            rec = records[seed, SA][idx]
            expert = records[seed, "Experts-SingleAttention/Melon-1.0"][idx]
            require(
                rec["fine"] == r["seed" + str(seed)] != r["truth"]
                and rec["path"] == expert["path"] == r["path"],
                "misalignment",
            )
            r["prob" + str(seed)] = rec["fine_prob"]
            r["expert" + str(seed)] = expert["fine"]
            r["F42"] = rec["F42"]
        r["same_prediction"] = len({r["seed" + str(s)] for s in (42, 43, 44)}) == 1
        r["label_check"] = "manifest + folder + SHA256"
        with Image.open(path) as im:
            ax.imshow(
                ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (270, 245))
            )
        ax.set_title(f"{idx}   {r['truth']}", fontsize=8)
    fig.savefig(review / "errors29.jpg", dpi=96)
    plt.close(fig)
    csvrows(review / "errors29.csv", bad)
    html = """<!doctype html><meta charset="utf-8"><title>三种子重复错例</title>
<style>body{margin:4%;font:16px/1.6 system-ui;color:#123740}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}article{border:1px solid #bdd0d2;padding:15px;border-radius:12px}img{width:100%;height:225px;object-fit:contain}small{color:#426777}</style>
<h1>SingleAttention 三个种子均错的 29 张验证图</h1><p>点击图片查看原图。细类预测来自历史 Grid 结果。百分数为该错误预测的置信度。目录和清单标签一致，实物品种仍需核查。</p><main>"""
    for r in bad:
        url = quote(Path(os.path.relpath(r["path"], review)).as_posix())
        html += f'<article><a href="{url}"><img src="{url}"></a><h3>#{r["index"]}　{escape(r["truth"])}</h3><small>训练 {r["train"]} 张　验证 {r["val"]} 张</small><br>'
        for seed in ("42", "43", "44"):
            html += (
                f"{seed}　{escape(r['seed' + seed])}　{float(r['prob' + seed]):.1%}<br>"
            )
        html += f"<small>F42　{escape(r['F42'])}</small></article>"
    (review / "index.html").write_text(html + "</main>", encoding="utf-8")
    print(
        "verified",
        len(bad),
        Counter(r["parent"] for r in bad),
        sum(r["same_prediction"] for r in bad),
    )


if __name__ == "__main__":
    main()
