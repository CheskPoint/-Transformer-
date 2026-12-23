"""Verify the course bundle and replay the frozen evaluations into a new directory."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
COURSE = ROOT / "course"
sys.path[:0] = [str(COURSE), str(ROOT / "shared")]

def verify_files():
    from freeze import verify

    verify(COURSE)
    manifest = json.loads((ROOT / "SHA256.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        with (ROOT / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"文件校验失败：{name}")
    print(f"PASS {len(manifest)} 份补充交付文件")


def evidence(name):
    index = json.loads((COURSE / "evidence/index.json").read_text(encoding="utf-8"))
    path = COURSE / "evidence" / next(row["file"] for row in index if row["source"] == name)
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def compare_rows(actual, expected, keys, fields):
    def index(rows):
        return {tuple(str(row[key]) for key in keys): row for row in rows}

    previous = index(expected)
    current = index(actual)
    if len(current) != len(actual) or current.keys() - previous.keys():
        raise ValueError("样本或模型索引不符")
    for key, row in current.items():
        for field in fields:
            left, right = row[field], previous[key][field]
            if left in (None, "") and right in (None, ""):
                continue
            if isinstance(left, (float, int)) or field.endswith("_conf"):
                match = isclose(float(left), float(right), abs_tol=1e-7, rel_tol=1e-6)
            else:
                match = left == right
            if not match:
                raise ValueError(f"{key} {field}: {left} != {right}")


def check_network_protocol(v):
    lock, data, current = v.preflight()
    recorded = v.s.read(COURSE / "web_v2/receipt.json")["protocol"]
    original = v.s.LOCK.with_name("source-candidates.json")
    candidate_key = str(v.s.LOCK)
    if current["files"][candidate_key] != v.s.sha(v.s.LOCK):
        raise ValueError("部署候选清单校验失败")
    current["files"][candidate_key] = v.s.sha(original)
    if current != recorded or recorded != v.s.read(v.SEAL):
        raise ValueError("网络留出协议与封存凭据不一致")
    return lock, data


def replay_network(out, smoke):
    from core import v

    lock, data = check_network_protocol(v)
    if smoke:
        data = [
            row
            for split in ("known_test", "unknown_test")
            for row in sorted((r for r in data if r["split"] == split), key=lambda r: r["sha256"])[:3]
        ]

    original_stats = v.s.stats

    def compatible(p, q, y, *args, **kwargs):
        if len(args) == 3:
            parents, tf, tc = args
            return original_stats(p, q, y, parents[y], parents, tf, tc, **kwargs)
        return original_stats(p, q, y, *args, **kwargs)

    v.s.stats = compatible
    try:
        v.evaluate(lock, data, out)
    finally:
        v.s.stats = original_stats
    samples = v.s.rows(out / "samples.csv")
    fields = ("truth", "fine", "coarse", "state", "fine_conf", "coarse_conf")
    compare_rows(samples, evidence("web_v2/samples.csv"), ("key", "split", "model", "seed", "mode"), fields)
    print(f"PASS web_v2 {len(samples)} 条预测与封存结果一致")


def official_logits(out, mode):
    from core import A, lock, metric, par, s, split, torch, v
    import numpy as np

    rows = split("test")
    recorded = s.load(ROOT / "inputs/official-logits.pt")
    if mode == "official-scores":
        logits = {name: s.stack(parts) for name, parts in recorded.items()}
    else:
        if mode == "official-smoke":
            rows = rows[:8]
        count = len(rows)
        engine = s.Engine(lock)
        f1 = s.locked_model(v.LEGACY["F1"], "cpu")[0].eval()
        blocks = defaultdict(list)
        loader = torch.utils.data.DataLoader(s.dataset(engine, rows), batch_size=4)
        with torch.inference_mode():
            for batch, (images, *_) in enumerate(loader, 1):
                fine_features, coarse_logits = engine.forward(images)
                for record in lock["candidates"]:
                    blocks[s.tag(record)].append(engine.logits(fine_features, coarse_logits, record))
                blocks["F1_42"].append((*f1(images), None))
                if batch % 25 == 0:
                    print(f"已推理 {batch * 4}/{count} 张", flush=True)
        logits = {name: s.stack(parts) for name, parts in blocks.items()}
        for name, parts in logits.items():
            for actual, before in zip(parts, s.stack(recorded[name]), strict=True):
                if actual is not None:
                    torch.testing.assert_close(actual, before[:count], atol=2e-4, rtol=1e-4)
        logits["DeiT-A42_42"] = tuple(t[:count] if t is not None else None for t in s.stack(recorded["DeiT-A42_42"]))

    y = torch.tensor([row["y"] for row in rows])
    records = lock["candidates"] + [dict(model=name, seed=42) for name in v.LEGACY]
    scores = []
    for record in records:
        p, q = s.probs(logits[s.tag(record)], par, record, s.MODES["fixed"])
        scores.append(dict(model=record["model"], seed=record["seed"], split="official", mode="fixed", **metric(p, q, y)))
    v.save(out / "scores.csv", scores)
    v.save(out / "means.csv", s.averages(scores))
    if mode == "official-smoke":
        print(f"PASS 官方 {len(rows)} 张图片的前向输出与封存 logits 一致")
        return
    fields = tuple(k for k in scores[0] if k not in ("model", "seed", "split", "mode"))
    compare_rows(scores, evidence("official/scores.csv"), ("model", "seed", "mode"), fields)
    base = A / "GroceryViT/results/p5/test"
    legacy = s.rows(base / "manifest.csv")
    if [[int(row["fine_idx"]), int(row["coarse_idx"]), row["sha256"]] for row in legacy] != s.read(s.BASE / "manifest.json")["test"]:
        raise ValueError("ResNet18 官方测试清单不一致")
    baselines = []
    for seed in (42, 43, 44):
        with np.load(base / f"M1_{seed}.npz", allow_pickle=False) as arrays:
            p, q = (torch.from_numpy(arrays["raw_" + name]) for name in ("fine", "coarse"))
        torch.testing.assert_close(s.aggregate(p, par, q.size(1)), q)
        baselines.append(dict(model="ResNet18", seed=seed, split="official", mode="raw+sum", **metric(p, q, y)))
    compare_rows(baselines, evidence("resnet.csv"), ("model", "seed", "mode"), fields)
    v.save(out / "resnet.csv", baselines)
    print(f"PASS 官方 {len(rows)} 张 × 9 组锁定结果，另有 3 组 ResNet18 历史概率")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "verify-public", "official-scores", "official-images", "official-smoke", "web", "web-smoke"))
    parser.add_argument("--out", type=Path, help="当前不存在的输出目录")
    args = parser.parse_args()
    if args.mode in ("verify", "verify-public"):
        verify_files()
        from core import split, v

        print("PASS 官方数据", {name: len(split(name)) for name in ("train", "val", "test")}, flush=True)
        if args.mode == "verify-public":
            print("公开文件与官方数据已验证。网络原图复核需要另行提供获准使用的 web_v2 图片。")
            return
        _, network = check_network_protocol(v)
        print(f"PASS web_v2 封存清单及 {len(network)} 张图")
        return
    verify_files()
    out = (args.out or ROOT / "reproduced" / args.mode).resolve()
    out.mkdir(parents=True)
    if args.mode.startswith("official"):
        official_logits(out, args.mode)
    else:
        replay_network(out, args.mode == "web-smoke")
    print(out)


if __name__ == "__main__":
    main()

