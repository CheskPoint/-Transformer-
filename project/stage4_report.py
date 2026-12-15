"""Aggregate existing dev runs without modifying checkpoints or retraining."""

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path("runs32/Stage4_Formal")
FIELDS = [
    "fine_accuracy",
    "fine_top3",
    "fine_f1_macro_present",
    "fine_f1_macro_all",
    "coarse_accuracy",
    "coarse_top3",
    "coarse_f1_macro_present",
    "coarse_f1_macro_all",
    "multi_accuracy",
    "sibling_errors",
    "cross_parent_errors",
    "Melon",
    "Yoghurt",
    "Other",
    "base_fine_correct_coverage",
    "base_wrong_rate",
    "base_coverage",
    "fine_ece_10",
    "fine_nll",
    "fine_brier",
    "coarse_ece_10",
    "coarse_nll",
    "coarse_brier",
    "fine_risk_293",
    "policy_risk_at_293",
    "train_acc",
    "gap",
    "fit_wall_s",
]
MODES = ["raw", "fixed", "grid"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        out.writeheader()
        out.writerows(rows)


def collect():
    records = []
    resources = []
    for r in table(Path("runs32/Stage4_Check/verified.csv")):
        r["seed"] = int(r["seed"])
        for k in FIELDS:
            r[k] = float(r[k]) if r[k] else None
        records.append(dict(r, stage="P0", model=r["experiment"]))
    for resource in sorted(ROOT.glob("*/*/resources.json")):
        dest = resource.parent
        seed = int(dest.parent.name)
        info = read(resource)
        assert info["backbone_calls"] == 0
        exp = dest.name.startswith("Experts-")
        info.update(
            seed=seed,
            model=dest.name,
            peak_MiB=info["peak_rss_sampled"] / 2**20,
            logical_GiB=info["logical_bytes"] / 2**30,
            read_fraction=info["read_s"] / info["elapsed_s"],
        )
        if not exp:
            history = table(dest / "history.csv")
            assert all(math.isfinite(float(r[k])) for r in history for k in r)
            info.update(
                epochs=len(history),
                max_gradient=max(float(r["grad_max"]) for r in history),
                clip_fraction=st.mean(float(r["clip_fraction"]) for r in history),
                final_train=float(history[-1]["train_acc"]),
                final_val=float(history[-1]["val_acc"]),
            )
        resources.append(info)
        results = (
            sorted(dest.glob("*/results.json")) if exp else [dest / "results.json"]
        )
        assert len(results) == (12 if exp else 1)
        for path in results:
            rows = read(path)
            assert sorted(r["mode"] for r in rows) == sorted(MODES)
            for r in rows:
                model = r["experiment"]
                stage = (
                    "P3"
                    if exp
                    else "P1"
                    if model in ["Mean", "Region2", "Region3"]
                    else "P2"
                )
                if exp:
                    model = info["base"] + " / " + model
                ref = info["base"] or "Linear"
                prefix = "LocalBase" if info["base"] else "Linear"
                delta = {
                    k: r[prefix + "_" + k]
                    for k in (
                        "corrected",
                        "introduced",
                        "net",
                        "mcnemar_p",
                        "delta",
                        "ci_low",
                        "ci_high",
                    )
                }
                records.append(
                    dict(
                        r,
                        stage=stage,
                        model=model,
                        folder=str(path.parent),
                        reference=ref,
                        shared_run_s=info["elapsed_s"],
                        peak_MiB=info["peak_MiB"],
                        **delta,
                    )
                )
    order = [
        "Mean",
        "Region2",
        "Region3",
        "SingleAttention",
        "MultiQuery4",
        "SingleAttention-Sibling",
    ]

    def position(r):
        name = r["model"]
        return order.index(name) if name in order else len(order)

    records.sort(key=lambda r: (-1 if r["stage"] == "P0" else position(r), r["seed"]))
    resources.sort(key=lambda r: (r["seed"], position(r)))
    return records, resources


def stats(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["stage"], r["model"], r["mode"]].append(r)
    result = []
    for (stage, model, mode), group in grouped.items():
        seeds = sorted(r["seed"] for r in group)
        assert len(seeds) == len(set(seeds))
        out = {
            "stage": stage,
            "model": model,
            "mode": mode,
            "seeds": "/".join(map(str, seeds)),
            "n_seeds": len(group),
        }
        for k in FIELDS:
            values = [r[k] for r in group if r[k] is not None]
            if len(values) == len(group):
                out[k] = st.mean(values)
                if len(values) > 1:
                    out[k + "_sd"] = st.stdev(values)
        result.append(out)
    return result


def compare(records):
    bykey = {(r["seed"], r["mode"], r["model"]): r for r in records}
    diffs = []
    paired = []
    for r in records:
        if r["stage"] == "P0":
            continue
        seed, mode, name = r["seed"], r["mode"], r["model"]
        pred = table(Path(r["folder"]) / mode / "samples.csv")
        assert len(pred) == 296
        for ref in dict.fromkeys([r["reference"], "Mean", "Projection-Sibling"]):
            if name == ref:
                continue
            prev = bykey[seed, mode, ref]
            base = table(Path(prev["folder"]) / mode / "samples.csv")
            assert len(base) == len(pred)
            good = bad = 0
            for i, (a, b) in enumerate(zip(base, pred)):
                assert a["path"] == b["path"] and a["truth"] == b["truth"]
                if a["fine"] == b["fine"]:
                    continue
                change = int(b["fine"] == b["truth"]) - int(a["fine"] == a["truth"])
                if not change:
                    continue
                good += int(change > 0)
                bad += int(change < 0)
                diffs.append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "model": name,
                        "reference": ref,
                        "index": i,
                        "delta": change,
                        "truth": a["truth"],
                        "before": a["fine"],
                        "after": b["fine"],
                        "path": b["path"],
                    }
                )
            assert good - bad == round(
                296 * (r["fine_accuracy"] - prev["fine_accuracy"])
            )
            n = good + bad
            p = min(
                1.0, 2 * sum(math.comb(n, i) for i in range(min(good, bad) + 1)) / 2**n
            )
            paired.append(
                {
                    "model": name,
                    "seed": seed,
                    "mode": mode,
                    "reference": ref,
                    "corrected": good,
                    "introduced": bad,
                    "net": good - bad,
                    "mcnemar_p": p,
                    "delta_pp": 100 * (good - bad) / 296,
                    "wrong_delta_pp": 100
                    * (r["base_wrong_rate"] - prev["base_wrong_rate"]),
                }
            )
    return paired, diffs


def curves(out, resources):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for seed in sorted({r["seed"] for r in resources}):
        group = [r for r in resources if r["seed"] == seed]
        lines = []
        for row in group:
            dest = ROOT / str(seed) / row["model"]
            if row["model"].startswith("Experts-"):
                for g in ("Melon", "Yoghurt"):
                    lines.append(
                        (g + " expert", table(dest / (g + "_history.csv")), None)
                    )
            else:
                lines.append(
                    (
                        row["model"],
                        table(dest / "history.csv"),
                        read(dest / "timing.json")["best_epoch"],
                    )
                )
        fig, axes = plt.subplots(
            len(lines),
            3,
            figsize=(12, 2.1 * len(lines)),
            squeeze=False,
            layout="constrained",
        )
        for i, (label, rs, best) in enumerate(lines):
            for j, metric in enumerate(("acc", "loss", "grad")):
                ax = axes[i, j]
                if i == 0:
                    ax.set_title(
                        ["Top-1 (raw)", "Loss", "Gradient norm before clipping"][j],
                        loc="left",
                    )
                x = [int(r["epoch"]) for r in rs]
                names = (
                    ["train_" + metric, "val_" + metric]
                    if j != 2
                    else ["grad_mean", "grad_max", "grad_norm"]
                )
                for color, col in zip(("#107568", "#ce5a30", "#47567e"), names):
                    if col in rs[0]:
                        ax.plot(
                            x,
                            [float(r[col]) for r in rs],
                            color=color,
                            label=col,
                            lw=1.6,
                        )
                if best:
                    ax.axvline(best, color="#606875", ls=":", lw=1)
                if j == 2:
                    ax.set_yscale("log")
                if j == 0:
                    ax.set_ylabel(label)
                if i == len(lines) - 1:
                    ax.set_xlabel("Epoch")
                ax.spines[["right", "top"]].set_visible(False)
                ax.grid(axis="y", alpha=0.2)
                if i == 0:
                    ax.legend(fontsize=8)
        fig.savefig(out / f"curves_{seed}.png", dpi=145)
        plt.close(fig)


def webpage(out, records, summary, resources):
    from html import escape

    columns = [
        ("model", "模型", "s"),
        ("seeds", "种子", "s"),
        ("fine_accuracy", "细 Top-1", "%"),
        ("fine_accuracy_sd", "细 SD", "%"),
        ("fine_f1_macro_present", "细 F1", "%"),
        ("coarse_accuracy", "粗 Top-1", "%"),
        ("coarse_f1_macro_present", "粗 F1", "%"),
        ("multi_accuracy", "多子类", "%"),
        ("sibling_errors", "同父错", "n"),
        ("cross_parent_errors", "跨父错", "n"),
        ("Melon", "甜瓜", "%"),
        ("Yoghurt", "酸奶", "%"),
        ("Other", "其他", "%"),
        ("base_fine_correct_coverage", "FCC", "%"),
        ("base_wrong_rate", "Wrong", "%"),
        ("base_coverage", "覆盖", "%"),
        ("fine_ece_10", "ECE", "%"),
        ("fine_nll", "NLL", "d"),
        ("fine_brier", "Brier", "d"),
        ("fit_wall_s", "拟合 s", "t"),
        ("gap", "泛化差", "%"),
    ]
    text = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GroceryViT · 局部特征实验</title><style>
body{font:15px/1.6 system-ui,sans-serif;color:#142f39;background:#f4f7f7;margin:3vw}
h1{font-size:27px;margin:5px 0}h2{font-size:18px}small,p{color:#486270}
select,a{font:inherit;color:#006d60}select{padding:6px 16px;margin:4px 15px 6px 0;border:1px solid #a0b8bb;border-radius:6px}
.wrap{overflow:auto;max-height:65vh;background:white;border:1px solid #d4e1de}
table{border-spacing:0;white-space:nowrap;font-size:13px;font-variant-numeric:tabular-nums;width:100%}
td,th{padding:9px;text-align:right;border-bottom:1px solid #dce6e5}
td:first-child,th:first-child{position:sticky;left:0;text-align:left;background:#eaf3f0;font-weight:600}
th,th:first-child{position:sticky;top:0;background:#173b48;color:white;z-index:1}
th:first-child{z-index:2}tr:hover td{background:#fff0d2}
a{margin-right:14px}td a{margin:0}
</style><small>GroceryViT V3.2　/　04　·　开发验证集 296 张</small>
<h1>局部特征与层次专家</h1>
<p>同一批验证图片。按种子切换查看配对对照，点击模型名打开逐样本预测。汇总视图报告现有种子的算术平均，SD 为样本标准差；空白 SD 表示仅一个种子。</p>
<select id="mode"><option value="grid">Grid 重校准</option><option value="fixed">固定温度</option><option value="raw">未校准</option></select>
<select id="seed"><option value="avg">按模型汇总</option><option>42</option><option>43</option><option>44</option></select>
<select id="group"><option value="all">全部结果</option><option value="heads">分类头与池化</option><option value="P3">仅专家</option></select>
<div class="wrap"><table><thead><tr>"""
    text += (
        "".join("<th>" + col + "</th>" for _, col, _ in columns)
        + "</tr></thead><tbody>"
    )
    for r in summary + records:
        seed = r.get("seed", "avg")
        text += f'<tr data-m="{r["mode"]}" data-s="{seed}" data-g="{r["stage"]}">'
        for k, _, fmt in columns:
            x = r.get(k, seed if k == "seeds" else None)
            if x is None:
                v = "—"
            elif fmt == "s":
                v = escape(str(x))
            elif fmt == "%":
                v = f"{100 * x:.2f}%"
            elif fmt == "d":
                v = f"{x:.4f}"
            elif fmt == "t":
                v = f"{x:.2f}"
            else:
                v = f"{x:.2f}".rstrip("0").rstrip(".")
            if k == "model" and seed != "avg":
                import os

                link = Path(
                    os.path.relpath(Path(r["folder"]) / r["mode"] / "samples.csv", out)
                ).as_posix()
                v = f'<a href="{escape(link)}">{v}</a>'
            text += "<td>" + v + "</td>"
        text += "</tr>"
    text += """</tbody></table></div>
<p>Macro-F1 按验证集出现类。FCC 和错误输出率均以全部样本为分母。ECE、NLL、Brier 为细类。拟合秒数只计训练；专家的不同融合系数共用权重和拟合时间。泛化差为相应温度下的训练与验证准确率之差。</p>
<h2>明细与诊断</h2>"""
    for file, title in [
        ("all.csv", "逐种子指标"),
        ("stats.csv", "均值与标准差"),
        ("paired.csv", "配对比较"),
        ("changes.csv", "纠错与新增错误"),
        ("resources.csv", "运行资源"),
        ("paired_bootstrap.csv", "按图片配对区间"),
        ("repeat_errors.csv", "三种子错例"),
    ]:
        text += f'<a href="{file}">{title}</a>'
    for seed in sorted({r["seed"] for r in resources}):
        text += f'<a href="curves_{seed}.png">曲线 {seed}</a>'
    text += """<script>
const [mode,seed,group]=document.querySelectorAll("select");
function display(){document.querySelectorAll("tbody tr").forEach(tr=>{
 const {m,s,g}=tr.dataset;
 tr.hidden=m!==mode.value||s!==seed.value||(group.value==="heads"&&g==="P3")||(group.value==="P3"&&g!=="P3")
})}
document.querySelectorAll("select").forEach(e=>e.onchange=display);display()
</script></html>"""
    (out / "index.html").write_text(text, encoding="utf-8")


def repeats(records):
    import numpy as np

    groups = defaultdict(dict)
    for row in records:
        if row["mode"] == "grid":
            groups[row["model"]][row["seed"]] = (
                Path(row["folder"]) / "grid" / "samples.csv"
            )
    samples = []
    contrasts = []
    rng = np.random.default_rng(2026)
    draw = rng.integers(0, 296, size=(10000, 296))
    for model, files in groups.items():
        if len(files) != 3 or model in ("Mean", "Projection-Sibling"):
            continue
        if not model.startswith("SingleAttention"):
            continue
        ref = "SingleAttention" if " / " in model else "Mean"
        for reference in [ref, "Projection-Sibling"]:
            delta = []
            for seed in (42, 43, 44):
                a = table(groups[reference][seed])
                b = table(files[seed])
                assert [x["path"] for x in a] == [x["path"] for x in b]
                delta.append(
                    [
                        int(x["truth"] == x["fine"]) - int(y["truth"] == y["fine"])
                        for x, y in zip(b, a)
                    ]
                )
            mat = np.array(delta)
            effect = mat.mean(0) * 100
            low, high = np.quantile(effect[draw].mean(1), [0.025, 0.975])
            contrasts.append(
                {
                    "model": model,
                    "reference": reference,
                    "mean_pp": effect.mean(),
                    "boot_low_pp": low,
                    "boot_high_pp": high,
                    "always_corrected": int((mat == 1).all(0).sum()),
                    "always_introduced": int((mat == -1).all(0).sum()),
                }
            )
        if model == "SingleAttention":
            data = [table(files[seed]) for seed in (42, 43, 44)]
            for i, rows in enumerate(zip(*data)):
                samples.append(
                    {
                        "index": i,
                        "path": rows[0]["path"],
                        "truth": rows[0]["truth"],
                        "seed42": rows[0]["fine"],
                        "seed43": rows[1]["fine"],
                        "seed44": rows[2]["fine"],
                        "errors": sum(x["fine"] != x["truth"] for x in rows),
                    }
                )
    return samples, contrasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    records, resources = collect()
    summary = stats(records)
    pairs, diffs = compare(records)
    samples, contrasts = repeats(records)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [
        ("all", records),
        ("stats", summary),
        ("resources", resources),
        ("paired", pairs),
        ("changes", diffs),
        ("repeat_errors", samples),
        ("paired_bootstrap", contrasts),
    ]:
        write(out / (name + ".csv"), rows)
    curves(out, resources)
    webpage(out, records, summary, resources)
    print(len(records), "rows", len(pairs), "comparisons", len(diffs), "changes")


if __name__ == "__main__":
    main()
