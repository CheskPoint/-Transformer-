"""Independent checks on saved predictions and a linear P4 cost estimate."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import sklearn
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def review(folder, manifest, parents, nc):
    metrics = read(folder / "metrics.json")
    rows = table(folder / "predictions.csv")
    assert len(rows) == len(manifest)
    for row, sample in zip(rows, manifest):
        assert row["sample_id"] == sample["sample_id"]
        assert (row["true_f"], row["true_c"]) == (sample["fine_idx"], sample["coarse_idx"])
        logits = json.loads(row["logits"])
        fine = softmax(logits[:len(parents)])
        coarse = (np.bincount(parents, weights=fine, minlength=nc) if len(logits) == len(parents)
                  else softmax(logits[len(parents):]))
        np.testing.assert_allclose(coarse, json.loads(row["coarse_probs"]), atol=1e-6)
        assert fine.argmax() == int(row["pred_f"]) and coarse.argmax() == int(row["pred_c"])
        assert row["consistent"] == str(parents[fine.argmax()] == coarse.argmax())
    assert metrics["consistent"] == sum(r["consistent"] == "True" for r in rows)
    for level, n in (("fine", len(parents)), ("coarse", nc)):
        y = [int(r["true_"+level[0]]) for r in rows]
        p = [int(r["pred_"+level[0]]) for r in rows]
        pr, re, f1, _ = precision_recall_fscore_support(y, p, labels=np.unique(y), average="macro", zero_division=0)
        m = metrics[level]
        np.testing.assert_allclose([accuracy_score(y,p), pr, re, f1],
                                   [m["accuracy"], m["macro_precision"], m["macro_recall"], m["macro_f1"]], atol=1e-12)
        cm = confusion_matrix(y, p, labels=np.arange(n))
        np.testing.assert_array_equal(cm, np.loadtxt(folder / (level+"_confusion.csv"), delimiter=","))
        print(level, accuracy_score(y,p), pr, re, f1, "zero predicted supported classes",
              sum((cm.sum(0)==0) & (cm.sum(1)>0)))
    print("consistent", metrics["consistent"], "/", len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    labels = read(Path("results/audit/official-v2/labels.json"))
    print("sklearn", sklearn.__version__, read(root / "complete.json"))
    scale = {"train": 2640/len(table(root/"train.csv")), "val": 296/len(table(root/"val.csv"))}
    costs, setup = {}, 0
    for name, info in read(root/"summary.json").items():
        folder = root / name / str(read(root/"identity.json")["config"]["seed"])
        print(name)
        review(folder, table(root/"val.csv"), labels["fine_to_coarse"], len(labels["coarse_classes"]))
        resume = read(folder/"resume.json")
        print("weights, checkpoint, reload", resume["weights_bytes"], resume["checkpoint_bytes"],
              resume["reload_logits_max_abs"])
        if name in ("M1", "M2"):
            cache = info["cache"]
            elapsed = sum(cache[s]["extract_s"] for s in scale)
            estimate = sum(cache[s]["extract_s"] * scale[s] for s in scale)
            setup += estimate
            print("extract", elapsed, "img/s", 222/elapsed, "bytes", sum(cache[s]["bytes"] for s in scale),
                  "estimated full extract s", estimate)
        for mode in ("online", "cached"):
            if mode not in info:
                continue
            base = folder if mode == "online" else folder/"cached"
            times = [float(r["seconds"]) for r in table(base/"train_batches.csv")]
            costs[name] = 20 * sum(info[mode][s]["seconds"] * scale[s] for s in scale)
            print(mode, "batch median", median(times), "estimated 20 epochs s", costs[name],
                  "max diff", info.get("max_cache_logit_delta"))
    frozen = sum(costs[k] for k in ("M1", "M2", "M3"))
    print("Estimated seconds: minimum, 4 single, 5 single, 4 triple, 5 triple",
          setup + frozen, setup + sum(costs.values()), setup + sum(costs.values()) + costs["M4"],
          setup + 3*sum(costs.values()), setup + 3*(sum(costs.values()) + costs["M4"]))


if __name__ == "__main__":
    main()
