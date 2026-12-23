"""Frozen fifth-stage candidates. No training, official evaluation, or test-time fitting."""

import argparse
import csv
import json
import platform
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import PIL
import timm
import torch
import torchvision
from PIL import Image

from main import locked_model, read
from src.config import digest
from src.data import Images, sha, transform
from src.eval import stats
from src.local_pool import LocalHead, fuse_experts
from src.model import aggregate, decide, joint_log
from src.policy import report
from src.stage3_eval import csvrows
from stage2 import BASE, F42, HASH, require
from stage4_report import ROOT

HOME = Path("runs32/Stage5")
LOCK = HOME / "candidates.json"
SEEDS = (42, 43, 44)
SA = "SingleAttention"
EX = SA + "+Melon"
GRID = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0]
TF, TC = 0.98, 0.4
HEADER = [
    "path",
    "fine_id",
    "split",
    "source",
    "entity",
    "batch",
    "true_label",
    "verified",
    "view",
    "store",
    "notes",
]
SPLITS = ("calibration", "extra_test", "unknown_test")
MODES = {"raw": [1.0, 1.0], "fixed": [2.0, 1.0]}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def build_lock():
    model, ck, original = locked_model(F42, "cpu")
    meta = ck["meta"]
    cfg = ck["config"]
    require(
        original["checkpoint_sha256"] == HASH
        and meta == read(BASE / "labels.json") == read(F42 / "labels.json"),
        "F42/label mismatch",
    )
    require(
        original["temperatures"] == MODES["fixed"]
        and [original["fine_threshold"], original["coarse_threshold"]] == [TF, TC],
        "baseline policy",
    )
    require(
        cfg["tta"] == "single_view" and cfg["pool"] == "mean" and cfg["mode"] == "hier",
        "F42 input",
    )
    cache = read(Path("runs32/Stage4_full/key.json"))
    key = digest(cache)
    require(
        key == read(Path("runs32/Stage4_Acceptance/strict/acceptance.json"))["key"]
        and cache["half"]
        and cache["weight"] == HASH
        and cache["manifest"] == digest(read(BASE / "manifest.json")) == ck["manifest"],
        "provenance",
    )
    require(
        cache["prefix"] == model.prefix
        and cache["dim"] == model.dim
        and cache["aspect"] == "resize",
        "layout",
    )
    files = {
        str(F42 / name): sha(F42 / name)
        for name in ("best.pt", "config.json", "locked.json", "labels.json")
    }
    candidates = [
        {
            "model": "F42",
            "seed": 42,
            "weight": str(F42 / "best.pt"),
            "temperatures": dict(MODES, dev_grid=original["temperatures"]),
        }
    ]
    for seed in SEEDS:
        base = ROOT / str(seed) / SA
        folder = base.parent / ("Experts-" + SA)
        conf = read(base / "config.json")
        require(
            conf["spec"] == cfg["spec"]
            and conf["aspect"] == "resize"
            and conf["seed"] == seed
            and conf["local_pool"] == "single"
            and not conf["sibling"]
            and not conf["unfreeze"],
            "input mismatch",
        )
        expert = read(folder / "experts.json")
        require(
            expert["seed"] == seed
            and Path(expert["base"]).resolve() == base.resolve()
            and 1.0 in expert["alphas"],
            "expert provenance",
        )
        for name, d in [(SA, base), (EX, folder / "Melon-1.0")]:
            lock = read(d / "locked.json")
            require(
                lock["config"] == digest(conf)
                and lock["head"] == sha(base / "best_head.pt")
                and lock["cache"] == key,
                "head mismatch",
            )
            temps = {}
            for mode, item in lock["rules"].items():
                policy = item["rules"]["base"]
                if mode != "raw":
                    require([policy["tf"], policy["tc"]] == [TF, TC], "threshold drift")
                temps["dev_grid" if mode == "grid" else mode] = item["temperature"]
            require(
                temps == dict(MODES, dev_grid=[3.0, 1.0] if name == SA else [2.0, 1.0]),
                "temperature drift",
            )
            item = {
                "model": name,
                "seed": seed,
                "historical_raw_policy": lock["rules"]["raw"]["rules"]["base"],
                "weight": str(base / "best_head.pt"),
                "config": str(base / "config.json"),
                "temperatures": temps,
            }
            for path in (
                base / "best_head.pt",
                base / "config.json",
                d / "locked.json",
            ):
                files[str(path)] = sha(path)
            if name == EX:
                item.update(
                    expert=str(folder / "Melon.pt"),
                    alpha=1.0,
                    parent=meta["coarse_names"].index("Melon"),
                )
                for path in (folder / "Melon.pt", folder / "experts.json"):
                    files[str(path)] = sha(path)
            candidates.append(item)
    for path in [
        Path("stage5.py"),
        BASE / "manifest.json",
        Path("../GroceryViT_V3/web_v1/web.csv"),
        Path("main.py"),
        Path("stage2.py"),
        Path("stage4_report.py"),
        *sorted(Path("src").glob("*.py")),
    ]:
        files[str(path)] = sha(path)
    return {
        "schema": 1,
        "files": files,
        "labels": meta,
        "labels_digest": digest(meta),
        "spec": cfg["spec"],
        "aspect": "resize",
        "orientation": "EXIF transpose",
        "color": "RGB",
        "prefix": model.prefix,
        "dim": model.dim,
        "grid": cache["grid"],
        "patch_store": "float16",
        "cls_mean": "float32",
        "cache": key,
        "thresholds": [TF, TC],
        "target_fine_grid": GRID,
        "coarse_temperature": 1.0,
        "threads": 4,
        "batch": 1,
        "versions": {
            "torch": str(torch.__version__),
            "timm": timm.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "python": platform.python_version(),
        },
        "candidates": candidates,
    }


def verify_lock():
    locked = read(LOCK)
    require(
        sha(LOCK) == LOCK.with_suffix(".sha256").read_text().strip(),
        "candidate lock modified",
    )
    for file, h in locked["files"].items():
        require(sha(Path(file)) == h, "artifact changed: " + file)
    require(
        locked["versions"]
        == {
            "torch": str(torch.__version__),
            "timm": timm.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "python": platform.python_version(),
        },
        "runtime change",
    )
    return locked


class Batch:
    def __init__(self, d):
        self.key = {"dim": d}

    def get(self, idx, key):
        return self.values[key].index_select(0, idx)


class Engine:
    def __init__(self, lock):
        self.lock = lock
        self.model = locked_model(F42, "cpu")[0].requires_grad_(False).eval()
        self.par = self.model.parents
        self.batch = Batch(lock["dim"])
        self.heads = {}
        self.experts = {}
        for r in lock["candidates"]:
            seed = r["seed"]
            if r["model"] == SA:
                head = LocalHead(self.par, read(Path(r["config"])), self.batch)
                head.load_state_dict(load(r["weight"]))
                self.heads[seed] = head.requires_grad_(False).eval()
            elif r["model"] == EX:
                layer = torch.nn.Linear(
                    2 * lock["dim"], int((self.par == r["parent"]).sum())
                )
                layer.load_state_dict(load(r["expert"]))
                self.experts[seed] = layer.requires_grad_(False).eval()

    def forward(self, x):
        tokens = self.model.backbone.forward_features(x)
        patch = tokens[:, self.lock["prefix"] :].float()
        require(
            patch.shape[1] == self.lock["grid"][0] * self.lock["grid"][1]
            and torch.isfinite(tokens).all(),
            "patches",
        )
        cls = tokens[:, 0].float()
        h = self.model.embedding(torch.cat([cls, patch.mean(1)], 1))
        self.batch.values = {
            "cls": cls,
            "patches": patch.half(),
            "padding": torch.zeros(patch.shape[:2], dtype=torch.bool),
        }
        return h, self.model.coarse(h)

    def logits(self, h, c, r):
        if r["model"] == "F42":
            return self.model.fine(h), c, None
        head = self.heads[r["seed"]]
        z = head.embedding(torch.arange(len(h)))
        return head.fine(z), c, self.experts[r["seed"]](z) if "expert" in r else None


def probs(logits, par, r, t):
    f, c, e = logits
    lp = joint_log(f.double(), c.double(), par, *t)
    if e is not None:
        routed = {r["parent"]: (torch.ones(len(f), dtype=torch.bool), e)}
        lp = fuse_experts(lp, c.double(), par, t, routed, r["alpha"])
    return lp.exp(), (c.double() / t[1]).softmax(1)


def tag(r):
    return f"{r['model']}_{r['seed']}"


def validate_data(path, lock):
    meta = lock["labels"]
    data = rows(path)
    require(bool(data), "empty field manifest")
    manifest = read(BASE / "manifest.json")
    blocked = {row[2] for split in ("train", "val", "test") for row in manifest[split]}
    blocked.update(
        x["sha256"].lower() for x in rows(Path("../GroceryViT_V3/web_v1/web.csv"))
    )
    groups = {}
    for receipt in (HOME / "partitions").glob("*.json"):
        for key, split in read(receipt).items():
            require(groups.setdefault(key, split) == split, "previous split conflict")
    seen = set()
    for row in data:
        require(
            set(HEADER) <= row.keys() and all(isinstance(row[k], str) for k in HEADER),
            "invalid CSV header or row",
        )
        row.update({k: row[k].strip() for k in HEADER})
        split = row["split"]
        file = (path.parent / row["path"]).resolve()
        require(
            split in SPLITS and row["source"] and row["verified"] == "1",
            "split, provenance or verification",
        )
        require(
            file.is_relative_to(path.parent.resolve()) and file.is_file(),
            "file must be inside collection",
        )
        require(
            not any(
                v in (str(file) + " " + row["source"]).casefold()
                for v in ("web_v1", "grocerystoredataset", "official")
            ),
            "historical source",
        )
        for field in ("entity", "batch"):
            value = row[field].casefold()
            require(
                value and groups.setdefault(digest([field, value]), split) == split,
                "missing or leaking " + field,
            )
        if split == "unknown_test":
            require(
                not row["fine_id"]
                and row["true_label"]
                and row["true_label"].casefold()
                not in {n.casefold() for n in meta["fine_names"]},
                "unknown label",
            )
            y = -1
        else:
            y = meta["fine_ids"].index(int(row["fine_id"]))
            require(row["true_label"] == meta["fine_names"][y], "label mismatch")
        h = sha(file)
        require(groups.setdefault(h, split) == split, "previously assigned image")
        require(h not in blocked and h not in seen, "duplicate or historical image")
        seen.add(h)
        with Image.open(file) as im:
            im.verify()
        row.update(file=str(file), hash=h, y=y)
    return data


def dataset(engine, data):
    return Images(
        [(r["file"], r["y"], -1) for r in data], transform(spec=engine.lock["spec"])
    )


def stack(items):
    return tuple(torch.cat(col) if col[0] is not None else None for col in zip(*items))


@torch.inference_mode()
def calibrate(engine, cal):
    require(
        cal and all(r["split"] == "calibration" and r["y"] >= 0 for r in cal),
        "calibration only",
    )
    output = defaultdict(list)
    y = torch.tensor([r["y"] for r in cal])
    for x, *_ in dataset(engine, cal):
        h, c = engine.forward(x[None])
        for r in engine.lock["candidates"]:
            output[tag(r)].append(engine.logits(h, c, r))
    target = {}
    for r in engine.lock["candidates"]:
        logits = stack(output[tag(r)])

        def objective(t, logits=logits, r=r):
            p, _ = probs(logits, engine.par, r, [t, 1.0])
            return -p[torch.arange(len(y)), y].log().mean().item()

        target[tag(r)] = [min(GRID, key=objective), 1.0]
    return target


def summary(p, q, y, par):
    state, fi, _ci, *_ = decide(p, q, par, TF, TC)
    if (y < 0).all():
        return {
            "n": len(y),
            "false_accept": float(state.ne(0).double().mean()),
            "unknown_reject": float(state.eq(0).double().mean()),
            "unknown_fine": int(state.eq(2).sum()),
            "unknown_coarse": int(state.eq(1).sum()),
        }
    require((y >= 0).all(), "mixed labels")
    z = par[y]
    metrics = report({"y": y, "z": z, "options": {"parent_map": par.tolist()}}, (p, q))
    vals = stats(p, q, y, z, par, TF, TC)
    result = {
        k: vals[k]
        for k in (
            "n",
            "fine_n",
            "coarse_n",
            "reject_n",
            "fine_correct_coverage",
            "coverage",
            "wrong_rate",
            "selective_error",
        )
    }
    for level in ("fine", "coarse"):
        for field in (
            "accuracy",
            "top3",
            "f1_macro_present",
            "f1_macro_all",
            "covered_classes",
        ):
            result[level + "_" + field] = metrics[level][field]
        for field in ("ece_10", "nll", "brier"):
            result[level + "_" + field] = metrics[level + "_calibration"][field]
    for field in ("sibling_errors", "cross_parent_errors", "multi_accuracy"):
        result[field] = metrics[field]
    # Same coarse gate, identical accepted samples. Fine risk uses confidence ranking.
    accepted = state.ne(0)
    k = int(accepted.sum())
    idx = p.max(1).values.argsort(descending=True, stable=True)[:k]
    result["fine_risk_at_common_coverage"] = (
        float((fi[idx] != y[idx]).double().mean()) if k else None
    )
    result["policy_risk_at_common_coverage"] = vals["selective_error"]
    return result


def averages(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["split"], row["model"], row["mode"]].append(row)
    means = []
    for (split, model, mode), group in grouped.items():
        result = {
            "split": split,
            "model": model,
            "mode": mode,
            "seeds": "/".join(str(r["seed"]) for r in group),
        }
        for k in group[0]:
            if k in ("model", "seed", "split", "mode"):
                continue
            values = [r[k] for r in group]
            if all(isinstance(v, (float, int)) for v in values):
                result[k] = statistics.mean(values)
                if len(values) > 1:
                    result[k + "_sd"] = statistics.stdev(values)
        means.append(result)
    return means


@torch.inference_mode()
def evaluate(engine, data, target):
    # Single-image latency includes decode, transform, backbone, heads and fixed decision.
    candidates = engine.lock["candidates"]
    ds = dataset(engine, data)
    logs = defaultdict(list)
    times = defaultdict(list)
    for i in range(len(data)):
        offset = i % len(candidates)
        for r in candidates[offset:] + candidates[:offset]:
            started = perf_counter()
            x = ds[i][0][None]
            h, c = engine.forward(x)
            logits = engine.logits(h, c, r)
            p, q = probs(logits, engine.par, r, MODES["fixed"])
            decide(p, q, engine.par, TF, TC)
            times[tag(r)].append((perf_counter() - started) * 1000)
            logs[tag(r)].append(logits)
    scores = []
    predictions = []
    y = torch.tensor([r["y"] for r in data])
    reference = None
    for r in candidates:
        modes = r["temperatures"].copy()
        if target:
            modes["target"] = target[tag(r)]
        ms = times[tag(r)]
        logits = stack(logs[tag(r)])
        for mode, t in modes.items():
            p, q = probs(logits, engine.par, r, t)
            require(torch.isfinite(p).all(), "invalid predictions")
            torch.testing.assert_close(
                aggregate(p, engine.par, q.size(1)), q, rtol=1e-10, atol=1e-10
            )
            state, fi, ci, pf, pc = decide(p, q, engine.par, TF, TC)
            if reference is None:
                reference = (q, state != 0)
            torch.testing.assert_close(q, reference[0], rtol=1e-10, atol=1e-10)
            require(torch.equal(state != 0, reference[1]), "coverage changed")
            meta = {
                "split": data[0]["split"],
                "model": r["model"],
                "seed": r["seed"],
                "mode": mode,
            }
            scores.append(
                dict(
                    meta,
                    fine_temp=t[0],
                    coarse_temp=t[1],
                    cpu_fixed_mean_ms=statistics.mean(ms),
                    cpu_fixed_median_ms=statistics.median(ms),
                    cpu_fixed_p95_ms=float(torch.tensor(ms).quantile(0.95)),
                    **summary(p, q, y, engine.par),
                )
            )
            for i, row in enumerate(data):
                predictions.append(
                    dict(
                        meta,
                        sha256=row["hash"],
                        truth=row["true_label"],
                        state=int(state[i]),
                        fine=engine.lock["labels"]["fine_names"][fi[i]],
                        coarse=engine.lock["labels"]["coarse_names"][ci[i]],
                        fine_conf=float(pf[i]),
                        coarse_conf=float(pc[i]),
                        cpu_fixed_ms=ms[i],
                    )
                )
    return scores, predictions


def freeze(path, data, lock, out):
    require(not out.exists(), "use a new run folder")
    require(any(r["split"] != "calibration" for r in data), "no holdout")
    cal = [r for r in data if r["split"] == "calibration"]
    assignment = {}
    for row in data:
        for key in (
            row["hash"],
            digest(["entity", row["entity"].casefold()]),
            digest(["batch", row["batch"].casefold()]),
        ):
            assignment[key] = row["split"]
    receipt = HOME / "partitions" / (digest(assignment) + ".json")
    if not receipt.exists():
        save(receipt, assignment)
    target = calibrate(Engine(lock), cal) if cal else {}
    require(validate_data(path, lock) == data, "collection changed during freeze")
    plan = {
        "candidates": sha(LOCK),
        "manifest": sha(path),
        "data": digest(data),
        "target": target,
        "thresholds": [TF, TC],
        "counts": dict(Counter(r["split"] for r in data)),
    }
    save(out / "protocol.json", plan)
    save(out / "protocol_hash.json", sha(out / "protocol.json"))
    print(plan)


def protocol(path, data, out):
    file = out / "protocol.json"
    require(sha(file) == read(out / "protocol_hash.json"), "protocol changed")
    plan = read(file)
    require(
        (plan["candidates"], plan["manifest"], plan["data"])
        == (sha(LOCK), sha(path), digest(data)),
        "locked data changed",
    )
    return plan


def test_field(path, data, lock, out):
    plan = protocol(path, data, out)
    require(not (out / "metrics.csv").exists(), "test already complete")
    engine = Engine(lock)
    scores = []
    predictions = []
    for split in ("extra_test", "unknown_test"):
        selected = [r for r in data if r["split"] == split]
        if not selected:
            continue
        a, b = evaluate(engine, selected, plan["target"])
        scores.extend(a)
        predictions.extend(b)
    require(
        digest(validate_data(path, lock)) == plan["data"],
        "collection changed during evaluation",
    )
    csvrows(out / "predictions.csv", predictions)
    avg = averages(scores)
    for name, rr in [("means", avg), ("metrics", scores)]:
        csvrows(
            out / (name + ".csv"), rr, list(dict.fromkeys(k for r in rr for k in r))
        )
    print(out / "means.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lock", "check", "audit", "freeze", "test"])
    parser.add_argument("--csv", type=Path, default=HOME / "field" / "collection.csv")
    parser.add_argument("--out", type=Path, default=HOME / "field_run")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "lock":
        lock = build_lock()
        Engine(lock)
        save(LOCK, lock)
        with LOCK.with_suffix(".sha256").open("x") as f:
            f.write(sha(LOCK))
        return
    lock = verify_lock()
    if args.action == "check":
        require(build_lock() == lock, "definition drift")
        Engine(lock)
        print("Verified", len(lock["candidates"]), "weight sets", sha(LOCK))
        return
    data = validate_data(args.csv, lock)
    print(Counter(r["split"] for r in data))
    if args.action == "freeze":
        freeze(args.csv, data, lock, args.out)
    if args.action == "test":
        test_field(args.csv, data, lock, args.out)


if __name__ == "__main__":
    main()
