"""Normalize archived JSON/CSV only. No model calls."""

import csv, json, statistics, hashlib
from pathlib import Path
from collections import Counter, defaultdict

V3 = Path("../../GroceryViT_V3")
CORE = Path("..")
runs = CORE / "runs32"
ROOT = runs / "Stage4_Formal"
out = Path("tables")
sources = {}


def read(path):
    data = path.read_bytes()
    sources[str(path)] = hashlib.sha256(data).hexdigest()
    return (
        json.loads(data.decode("utf-8-sig"))
        if path.suffix == ".json"
        else list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    )


def write(file, rows):
    with (out / file).open("x", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        wr.writeheader()
        wr.writerows(rows)


def metrics(m, par):
    d = {}
    for k in ("fine", "coarse"):
        a = m[k]
        matrix = a["confusion"]
        y = [j for j, r in enumerate(matrix) if sum(r)]
        d[k + "_accuracy"] = a["accuracy"]
        d[k + "_top3"] = a.get("top3")
        d[k + "_precision_present"] = statistics.mean(
            matrix[i][i] / max(1, sum(r[i] for r in matrix)) for i in y
        )
        d[k + "_recall_present"] = statistics.mean(
            matrix[i][i] / sum(matrix[i]) for i in y
        )
        d[k + "_f1_present"] = a["f1_macro_present"]
        d[k + "_f1_all"] = a["f1_macro_all"]
        for fld in ["ece_10", "nll", "brier"]:
            d[k + "_" + fld] = m[k + "_calibration"][fld]
    d["same_parent_errors"] = sum(
        v
        for j, r in enumerate(m["fine"]["confusion"])
        for k, v in enumerate(r)
        if j != k and par[j] == par[k]
    )
    return d


def policy(a):
    return dict(
        tf=a["tf"],
        tc=a["tc"],
        fcc=a.get(
            "fine_correct_coverage",
            round((a.get("fine_acc") or 0) * a["fine_n"]) / a["n"],
        ),
        coverage=a["coverage"],
        wrong_rate=a["wrong_rate"],
        policy_risk=a["selective_error"],
    )


def main():
    meta = read(runs / "Stage1_01/V32-Base/labels.json")
    par = meta["parents"]
    data = []
    web = []
    log = []
    cross = []
    for name, folder in [
        ("V2-DeiT", Path("../../GroceryViT_Retrain/runs/hier42")),
        ("DeiT-A42", V3 / "runs/GLH-DeiT-Tiny-A42"),
        ("F42", V3 / "runs/GLH-DINOv2-F42"),
        ("F1-Control", V3 / "runs/GLH-DINOv2-F1-Control-42"),
        ("F1", V3 / "runs/GLH-DINOv2-F1-42"),
    ]:
        labels = read(folder / "labels.json")
        assert labels["fine_names"] == meta["fine_names"] and labels["parents"] == par
        hist = read(folder / "history.csv")
        lock = read(folder / "locked.json")
        m = read(folder / "val_metrics.json")
        temp = (
            lock["temperatures"]
            if "temperatures" in lock
            else [lock["fine_temperature"], lock["coarse_temperature"]]
        )
        log.append(
            dict(
                model=name,
                epochs=len(hist),
                train_seconds=sum(float(r["seconds"]) for r in hist),
                last_train=hist[-1]["train_accuracy"],
                last_val=hist[-1]["val_fine_accuracy"],
                best_raw_val=max(float(r["val_fine_accuracy"]) for r in hist),
                val_cpu_ms_median=m.get("performance", {}).get("ms_median"),
                params=m.get("performance", {}).get("parameters"),
            )
        )
        for mode in ("raw", "calibrated"):
            assert m[mode]["fine"]["support"] == 296
            data.append(
                dict(
                    model=name,
                    seed=42,
                    split="val",
                    mode=mode,
                    n=296,
                    temp_fine=temp[0] if mode != "raw" else 1,
                    temp_coarse=temp[1] if mode != "raw" else 1,
                    **metrics(m[mode], par),
                    **(policy(lock["validation_stats"]) if mode != "raw" else {}),
                    source=str(folder),
                )
            )
        w = V3 / "web_v1/results" / folder.name / "web_test"
        if w.exists():
            a = read(w / "metrics.json")
            pred = read(w / "predictions.csv")
            for mode in ("raw", "calibrated"):
                web.append(
                    dict(
                        model=name,
                        seed=42,
                        split="web_v1",
                        mode=mode,
                        n=len(pred),
                        temp_fine=temp[0] if mode != "raw" else 1,
                        temp_coarse=temp[1] if mode != "raw" else 1,
                        **metrics(a[mode], par),
                        **(policy(a["selective"]) if mode != "raw" else {}),
                        source=str(w),
                    )
                )
            high = Counter()
            for r in pred:
                typ = r["state"]
                if typ not in ("fine", "coarse"):
                    continue
                if (
                    r["true_" + typ] != r["result"]
                    and float(r[typ + "_confidence"]) >= 0.9
                ):
                    high[r["true_fine"]] += 1
            cross.append(
                dict(
                    model=name, high_wrong=sum(high.values()), by_class=json.dumps(high)
                )
            )
    s2 = []
    for r in read(runs / "Stage2_01/summary.csv"):
        f = runs / "Stage2_01" / r["experiment"] / "metrics.json"
        if not f.exists():
            continue
        m = read(f)["classification"]
        s2.append(
            dict(
                model=r["experiment"],
                seed=42,
                split="val",
                n=296,
                temp_fine=r["fine_temperature"],
                temp_coarse=r["coarse_temperature"],
                tf=r["fine_threshold"],
                tc=r["coarse_threshold"],
                fcc=r["fcc"],
                coverage=r["coverage"],
                wrong_rate=r["wrong_rate"],
                policy_risk=r["risk"],
                fine_corrected=r["fine_corrected"],
                fine_lost=r["fine_lost"],
                **metrics(m, par),
                source=str(f),
            )
        )
    heads = []
    group = defaultdict(list)
    for r in read(ROOT / "Report/all.csv"):
        if r["model"] not in (
            "Linear",
            "Cosine",
            "Sibling",
            "Projection",
            "Projection-Sibling",
            "Mean",
            "Region2",
            "Region3",
            "SingleAttention",
            "MultiQuery4",
            "SingleAttention-Sibling",
            "SingleAttention / Melon-1.0",
        ):
            continue
        path = CORE / Path(r["folder"]) / r["mode"]
        m = read(path / "metrics.json")
        a = dict(
            model=r["model"],
            seed=r["seed"],
            mode=r["mode"],
            split="val",
            n=296,
            temp_fine=r["fine_temperature"],
            temp_coarse=r["coarse_temperature"],
            tf=r["base_tf"],
            tc=r["base_tc"],
            fcc=float(r["base_fine_correct_coverage"]),
            coverage=float(r["base_coverage"]),
            wrong_rate=float(r["base_wrong_rate"]),
            policy_risk=float(r["base_selective_error"]),
            high_fine_errors=m["high_confidence_errors"],
            **metrics(m, par),
            source=str(path),
        )
        samples = read(path / "samples.csv")
        a["high_output_errors"] = sum(
            int(
                (
                    s["state"] == "2"
                    and s["truth"] != s["fine"]
                    and float(s["fine_prob"]) >= 0.9
                )
                or (
                    s["state"] == "1"
                    and meta["coarse_names"][par[meta["fine_names"].index(s["truth"])]]
                    != s["coarse"]
                    and float(s["coarse_prob"]) >= 0.9
                )
            )
            for s in samples
        )
        heads.append(a)
        group[r["model"], r["mode"]].append(a)
    avg = []
    for (name, mode), g in group.items():
        avg.append(
            dict(
                model=name,
                mode=mode,
                seeds="/".join(r["seed"] for r in g),
                **{
                    k: statistics.mean(r[k] for r in g)
                    for k, v in g[0].items()
                    if type(v) in (float, int)
                },
            )
        )
    out.mkdir(exist_ok=False)
    for file, r in [
        ("val_legacy", data),
        ("web_v1", web),
        ("web_v1_high", cross),
        ("timing", log),
        ("retrieval", s2),
        ("heads", heads),
        ("head_means", avg),
        ("source_hashes", [dict(file=k, sha256=v) for k, v in sources.items()]),
    ]:
        write(file + ".csv", r)


if __name__ == "__main__":
    main()
