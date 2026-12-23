"""Validate all paired runs, then aggregate best-checkpoint validation predictions."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.io_utils import sha256_file, write_csv, write_json


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def metrics(folder, samples, parents, dual):
    pred = rows(folder/"predictions.csv")
    assert [r["sample_id"] for r in pred] == [r["sample_id"] for r in samples]
    logits = np.array([json.loads(r["logits"]) for r in pred])
    assert logits.shape == (len(samples), 124 if dual else 81) and np.isfinite(logits).all()
    fine = softmax(logits[:, :81], axis=1)
    coarse = softmax(logits[:, 81:], axis=1) if dual else fine @ np.eye(43)[parents]
    np.testing.assert_allclose(coarse, [json.loads(r["coarse_probs"]) for r in pred], atol=1e-6)
    reported = read(folder/"metrics.json")
    matrices, stats = {}, {}
    for level, probs in (("fine", fine), ("coarse", coarse)):
        y = np.array([int(r[level+"_idx"]) for r in samples])
        p = probs.argmax(1)
        np.testing.assert_array_equal(y, [int(r["true_"+level[0]]) for r in pred])
        np.testing.assert_array_equal(p, [int(r["pred_"+level[0]]) for r in pred])
        pr, re, f1, _ = precision_recall_fscore_support(y, p, labels=np.unique(y), average="macro", zero_division=0)
        cm = confusion_matrix(y, p, labels=np.arange(probs.shape[1]))
        np.testing.assert_array_equal(cm, np.loadtxt(folder/(level+"_confusion.csv"), delimiter=","))
        matrices[level] = cm
        for key, score in zip(("accuracy","macro_precision","macro_recall","macro_f1"),
                              (accuracy_score(y,p), pr, re, f1)):
            np.testing.assert_allclose(score, reported[level][key], atol=1e-12)
            stats[level+"_"+key] = float(score)
    stats["consistency"] = float(np.mean(parents[fine.argmax(1)] == coarse.argmax(1)))
    assert abs(stats["consistency"] * len(samples) - reported["consistent"]) < 1e-8
    return stats, matrices, logits[:, :81]


def summarize(root, output):
    assert __debug__
    plan = read(root/"plan.json")
    cfg = plan["config"]
    assert cfg["status"] == "formal_p4" and cfg["epochs"] == 20
    samples = rows(root/"val.csv")
    assert len(samples) == 296 and len(rows(root/"train.csv")) == 2640
    for split, digest in plan["samples"].items():
        assert sha256_file(root/(split+".csv")) == digest
    labels = Path("results/audit/official-v2/labels.json")
    assert sha256_file(labels) == plan["labels"]
    parents = np.array(read(labels)["fine_to_coarse"])
    results, aggregate, curves, matrices, orders, m2, cache = [], [], {}, {}, {}, {}, {}
    for name in cfg["full"]["models"]:
        curves[name], matrices[name] = [], {}
        group = []
        for seed in cfg["seeds"]:
            folder = root/name/str(seed)
            done = read(folder/"complete.json")
            assert done["identity"] == dict(plan, model=name, config=dict(cfg, seed=seed))
            assert all(sha256_file(folder/k) == h for k,h in done["hashes"].items())
            hist = rows(folder/"epoch_log.csv")
            assert [int(r["epoch"]) for r in hist] == list(range(1,21))
            for r in hist:
                assert int(r["train_batches"]) == 165 and int(r["val_batches"]) == 19
                assert float(r["head_lr"]) == .001
                assert float(r["backbone_lr"]) == (1e-5 if name in cfg["online_only"] else 0)
                assert all(np.isfinite(float(v)) for k,v in r.items() if k != "order_sha256")
            ids = [r["order_sha256"] for r in hist]
            assert orders.setdefault(seed, ids) == ids and len(set(ids)) == 20
            winner = max(hist, key=lambda r: float(r["val_accuracy"]))
            assert done["best_epoch"] == int(winner["epoch"])
            if name == "M5":
                assert read(folder/"initial.json") == read(root/"M4"/str(seed)/"initial.json")
            if name not in cfg["online_only"]:
                for split, record in read(folder/"cache.json").items():
                    k = record["metadata"]["backbone"]+"_"+split
                    assert cache.setdefault(k,record)["file"] == record["file"]
                    assert (root/"cache"/record["file"]).stat().st_size == record["bytes"]
            else:
                assert not (folder/"cache.json").exists()
                changes = read(folder/"updates.json")["updated_max_abs"]
                assert sum(k.startswith("backbone.") and v>0 for k,v in changes.items()) == 14
            stats, cm, logits = metrics(folder, samples, parents, name in ("M3","M4"))
            if name == "M2":
                m2[seed] = logits
            if name == "M3":
                np.testing.assert_array_equal(logits, m2[seed])
            for level, counts in cm.items():
                matrices[name][level] = matrices[name].get(level, 0) + counts
            assert stats["fine_accuracy"] == float(winner["val_accuracy"])
            curves[name].append(hist)
            item = dict(model=name, seed=seed, best_epoch=done["best_epoch"], **stats,
                        train_s=sum(float(r["train_seconds"]) for r in hist),
                        val_s=sum(float(r["val_seconds"]) for r in hist),
                        invocation_s=done["invocation_s"],
                        max_batch_rss_mib=max(float(r[s+"_sampled_rss"]) for r in hist for s in ("train","val"))/2**20,
                        weight_bytes=(folder/"weights.pt").stat().st_size,
                        checkpoint_bytes=(folder/"best.pt").stat().st_size, **done["counts"])
            group.append(item)
            results.append(item)
            print(name, seed, "verified", item["best_epoch"], stats["fine_accuracy"], stats["coarse_accuracy"])
        summary = dict(model=name, n=len(group))
        for k in group[0]:
            if k in ("model","seed"):
                continue
            values = [r[k] for r in group]
            summary[k+"_mean"] = mean(values)
            summary[k+"_sd"] = stdev(values)
        aggregate.append(summary)
    assert len(results) == 15 and len(cache) == 4
    output.mkdir(exist_ok=False, parents=True)
    for filename, table in (("runs",results), ("comparison",aggregate)):
        write_csv(output/(filename+".csv"), table[0].keys(), table)
    write_json(output/"cache.json", cache)
    paired = []
    for a,b in zip(results[9:12],results[12:]):
        assert a["model"] == "M4" and b["model"] == "M5" and a["seed"] == b["seed"]
        paired.append(dict(seed=a["seed"], **{k:a[k]-b[k] for k in stats}))
    write_csv(output/"M4_minus_M5.csv", paired[0].keys(), paired)
    for name, levels in matrices.items():
        for level, matrix in levels.items():
            np.savetxt(output/f"{name}_{level}_sum.csv", matrix, delimiter=",", fmt="%d")
    from scripts.p4_plots import plot
    plot(output, aggregate, curves, matrices, cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.run, args.output)
