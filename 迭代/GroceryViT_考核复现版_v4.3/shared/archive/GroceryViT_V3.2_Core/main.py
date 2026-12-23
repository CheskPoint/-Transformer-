import argparse
import csv
import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.config import config, digest
from src.data import dump, read_data, sha
from src.policy import decision, fuse, infer, report, selective
from src.train import load_checkpoint, manifest, train, validation_loader


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def locked_model(run, device):
    lock = read(run / "locked.json")
    if sha(run / "best.pt") != lock["checkpoint_sha256"]:
        raise ValueError("权重与锁定配置不一致")
    model, ck = load_checkpoint(run / "best.pt", device)
    cfg = ck["config"]
    if (
        read(run / "config.json") != cfg
        or digest(cfg) != lock["config_sha256"]
        or lock["policy"] != cfg["tta"]
    ):
        raise ValueError("推理配置不匹配，请重新校准")
    if cfg.get("v32"):
        from src.inference import needs_bank

        if (
            read(run / "labels.json") != ck["meta"]
            or digest(read(run / "manifest.json")) != ck["manifest"]
        ):
            raise ValueError("metadata mismatch")
        if needs_bank(cfg):
            from src.retrieval import Bank

            if sha(run / "bank.pt") != lock.get("bank_sha256"):
                raise ValueError("bank mismatch")
            model.bank = Bank(
                **torch.load(run / "bank.pt", map_location="cpu", weights_only=True)
            )
    return model, ck, lock


def run_policy(model, ck, lock, rows, device, batch):
    cfg = {**ck["config"], "batch": batch}
    loader = validation_loader(rows, cfg)
    with tqdm(loader, desc="Evaluating", unit="batch", disable=len(rows) == 1) as bar:
        out = infer(model, bar, device, cfg)
    values = fuse(out, model, lock["temperatures"])
    args = (model.parents.cpu(), lock["fine_threshold"], lock["coarse_threshold"], cfg)
    st, fi, ci, pf, pc = decision(values, *args)
    meta = ck["meta"]
    records = []
    for i, path in enumerate(out["paths"]):
        fn = meta["fine_names"][fi[i]]
        cn = meta["coarse_names"][ci[i]]
        records.append(
            {
                "path": path,
                "state": ["reject", "coarse", "fine"][st[i]],
                "result": ["不确定", cn, fn][st[i]],
                "fine_candidate": fn,
                "coarse_candidate": cn,
                "fine_parent": meta["coarse_names"][args[0][fi[i]]],
                "fine_confidence": float(pf[i]),
                "coarse_confidence": float(pc[i]),
                "forwards": int(out["counts"][i]),
            }
        )
        if hasattr(model, "bank"):
            ev = values[4]
            records[-1].update(
                neighbors=[
                    dict(
                        path=model.bank.paths[j],
                        fine=meta["fine_names"][model.bank.y[j]],
                        distance=float(d),
                    )
                    for j, d in zip(ev["indices"][i], ev["distances"][i])
                ],
                **{
                    k: float(ev[k][i])
                    for k in (
                        "nearest",
                        "kth",
                        "mean_distance",
                        "prototype",
                        "predicted",
                        "proto_margin",
                    )
                },
            )
    return out, values, records, args


def evaluate(a, device):
    dest = a.run / a.split
    if dest.exists():
        raise FileExistsError(f"评价目录已存在，请先检查并备份：{dest}")
    print("正在加载模型并审计数据，完成后将显示评价进度。", flush=True)
    model, ck, lock = locked_model(a.run, device)
    meta, rows = read_data(a.data, a.extra, audit=True)
    if ck["config"].get("v32"):
        from src.train import check_data

        check_data(ck["config"], rows, a.extra)
    saved = read(a.run / "manifest.json")
    current = manifest(rows, a.extra)
    if digest(saved) != ck["manifest"] or meta != ck["meta"]:
        raise ValueError("标签或清单不匹配")
    for k, hashes in saved["metadata_by_split"].items():
        if hashes != current["metadata_by_split"].get(k):
            raise ValueError("实拍元数据改变 " + k)
    for k in rows:
        if (saved.get(k) or k in ("train", "val", "test", "extra_train")) and digest(
            saved[k]
        ) != digest(current[k]):
            raise ValueError("数据版本或划分发生变化 " + k)
    split = a.split
    if not rows[split]:
        raise ValueError("集合为空 " + split)
    out, values, records, args = run_policy(
        model, ck, lock, rows[split], device, a.batch
    )
    if split.startswith("unknown_"):
        result = {
            "n": len(records),
            "false_accept_rate": sum(r["state"] != "reject" for r in records)
            / len(records),
        }
    else:
        for r, (_, i, j) in zip(records, rows[split]):
            r.update(
                true_fine=meta["fine_names"][i], true_coarse=meta["coarse_names"][j]
            )
        result = {
            "raw": report(out, fuse(out, model, [1.0, 1.0])),
            "calibrated": report(out, values),
            "selective": selective(values, out, *args),
        }
    if ck["config"].get("v32"):
        from src.diagnostics import tta_delta
        from src.retrieval import ood_metrics

        if not split.startswith("unknown_"):
            result["tta_delta"] = tta_delta(out, values, lock["temperatures"], *args)

        accepted = torch.tensor([r["state"] != "reject" for r in records])
        if split.startswith("unknown_"):
            pair = "extra_val" if split == "unknown_val" else "extra_test"
            ref = a.run / pair / "predictions.pt"
            known = (
                torch.load(ref, weights_only=True, map_location="cpu")
                if ref.exists()
                else {}
            )
            if known.get("model_lock") != digest(lock):
                known = {}
            result["ood"] = ood_metrics(
                known.get("ood_score"),
                values[4].get("prototype"),
                known.get("accepted"),
                accepted,
            )
        else:
            result["ood"] = ood_metrics(accepted=accepted)
        out.update(
            accepted=accepted,
            model_lock=digest(lock),
            ood_score=values[4].get("prototype"),
        )
    dest.mkdir(exist_ok=False)
    dump(dest / "metrics.json", dict(**result, performance=out["performance"]))
    dump(dest / "manifest.json", current[split])
    if a.extra:
        (dest / "extra.csv").write_bytes(Path(a.extra).read_bytes())
    torch.save(
        dict(**out, fine_probs=values[0], coarse_probs=values[1]),
        dest / "predictions.pt",
    )
    with (dest / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(dest / "metrics.json")


def recalibrate(a, device):
    from src.features import save_pt
    from src.train import calibrate

    _, ck, _ = locked_model(a.run, device)
    meta, rows = read_data(a.data, a.extra, audit=True)
    files = manifest(rows, a.extra)
    if ck["manifest"] != digest(files) or meta != ck["meta"]:
        saved = read(a.run / "manifest.json")
        if (
            not a.config
            or digest(saved) != ck["manifest"]
            or meta != ck["meta"]
            or any(
                saved.get(k) != files.get(k)
                for k in ("train", "val", "test", "extra_train")
            )
        ):
            raise ValueError("校准数据不匹配")
    cfg = ck["config"].copy()
    for k in (
        "tta",
        "calibration",
        "trigger",
        "tta_flip",
        "min_support",
        "target",
        "wilson_floor",
        "error_cost",
        "margin",
        "entropy",
        "agreement",
    ):
        v = getattr(a, k, None)
        if v is not None:
            cfg[k] = v
    if (
        not all(
            0 <= cfg[k] <= 1
            for k in ("trigger", "target", "wilson_floor", "margin", "agreement")
        )
        or cfg["min_support"] < 1
        or min(cfg["entropy"], cfg["error_cost"]) < 0
    ):
        raise ValueError("校准参数错误")
    if a.config:
        if any(
            getattr(a, k, None) is not None
            for k in (
                "tta",
                "calibration",
                "trigger",
                "tta_flip",
                "min_support",
                "target",
                "wilson_floor",
                "error_cost",
                "margin",
                "entropy",
                "agreement",
            )
        ):
            raise ValueError("edit policy JSON only")
        cfg = config(a.config)
        source = ck["config"]
        from src.options import DEFAULTS

        if not cfg.get("v32") or cfg["final_pending"] or cfg["folds"]:
            raise ValueError("V32 policy configuration required")
        for k in (
            "arch",
            "mode",
            "pool",
            "projection",
            "spec",
            "source",
            "fine_head",
            "coarse_head",
            "bottleneck",
            "normalize",
            "aspect",
            "rank",
            "queries",
            "heads",
            "position",
            "scale",
            "centers",
            "residual",
            "lora_blocks",
            "lora_alpha",
            "dynamic",
            "unfreeze",
            "domain",
        ):
            if cfg[k] != source.get(k, DEFAULTS.get(k, False)):
                raise ValueError("incompatible model " + k)
        ck["parent_checkpoint_sha256"] = sha(a.run / "best.pt")
        ck["manifest"] = digest(files)
    if cfg.get("v32"):
        from src.options import validate
        from src.train import check_data

        if not a.config and a.target is not None:
            cfg.update(fine_target=a.target, coarse_target=a.target)
        validate(cfg)
        check_data(cfg, rows, a.extra)
        if cfg["folds"]:
            raise ValueError("crossfit requires train")
    ck["config"] = cfg
    a.out.mkdir(parents=True, exist_ok=False)
    save_pt(ck, a.out / "best.pt")
    dump(a.out / "config.json", cfg)
    dump(a.out / "manifest.json", files)
    dump(a.out / "labels.json", meta)
    if a.extra:
        (a.out / "extra.csv").write_bytes(Path(a.extra).read_bytes())
    calibrate(a.out, validation_loader(rows["val"], cfg), device, rows, files)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    subs = p.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "train", "evaluate", "predict", "calibrate"):
        s = subs.add_parser(name)
        if name != "predict":
            s.add_argument("--data", required=True)
            s.add_argument("--extra")
        if name in ("evaluate", "predict", "calibrate"):
            s.add_argument("--run", type=Path, required=True)
        if name == "calibrate":
            s.add_argument("--out", type=Path, required=True)
            s.add_argument(
                "--config", type=Path, help="V32 策略配置，仅可复用同结构、同预处理权重"
            )
            s.add_argument(
                "--tta", choices=["single_view", "fixed_tta", "adaptive_tta"]
            )
            s.add_argument("--calibration", choices=["raw", "grid", "nll"])
            s.add_argument(
                "--tta-flip", action=argparse.BooleanOptionalAction, default=None
            )
            s.add_argument("--min-support", type=int)
            for k in (
                "trigger",
                "target",
                "wilson-floor",
                "error-cost",
                "margin",
                "entropy",
                "agreement",
            ):
                s.add_argument("--" + k, type=float)
        if name == "predict":
            s.add_argument("--image", required=True)
            s.add_argument(
                "--attention-map",
                type=Path,
                help="保存多查询最后一个视图的注意力图 PNG",
            )
        if name == "evaluate":
            s.add_argument("--batch", type=int, default=8)
            s.add_argument(
                "--split",
                choices=[
                    "test",
                    "extra_val",
                    "extra_test",
                    "unknown_val",
                    "unknown_test",
                ],
                required=True,
            )
        if name == "train":
            s.add_argument("--config", type=Path)
            s.add_argument("--out", type=Path, required=True)
            s.add_argument("--resume", action="store_true")
            s.add_argument(
                "--no-augment", dest="augment", action="store_const", const="none"
            )
            for k in ("arch", "mode", "pool", "weights", "tta", "calibration"):
                s.add_argument("--" + k)
            for k in ("epochs", "batch", "seed", "patience", "unfreeze", "warmup"):
                s.add_argument("--" + k, type=int)
            for k in ("lr", "head-lr", "weight-decay", "mixup", "smooth", "dropout"):
                s.add_argument("--" + k, type=float)
            for k in ("scratch", "allow-download", "hard", "cache", "progressive"):
                s.add_argument("--" + k, action="store_true", default=None)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if a.device == "auto"
        else a.device
    )
    if a.cmd == "audit":
        m, r = read_data(a.data, a.extra, audit=True)
        print(
            json.dumps(
                {
                    "fine": len(m["fine_ids"]),
                    "coarse": len(m["coarse_ids"]),
                    "splits": {k: len(v) for k, v in r.items()},
                }
            )
        )
    elif a.cmd == "train":
        overrides = {
            k: v
            for k, v in vars(a).items()
            if k
            not in (
                "threads",
                "device",
                "cmd",
                "data",
                "extra",
                "out",
                "config",
                "resume",
            )
            and v is not None
        }
        if a.resume and not a.config and not overrides:
            cfg = read(a.out / "config.json")
        else:
            cfg = config(
                a.config or Path(__file__).parent / "configs/V3-A.json", **overrides
            )
        train(a.data, a.extra, a.out, cfg, device, a.resume)
    elif a.cmd == "calibrate":
        recalibrate(a, device)
    elif a.cmd == "evaluate":
        evaluate(a, device)
    else:
        model, ck, lock = locked_model(a.run, device)
        out, _, records, _ = run_policy(model, ck, lock, [(a.image, -1, -1)], device, 1)
        if a.attention_map:
            if not hasattr(model, "multi") or a.attention_map.exists():
                raise ValueError("new path and multi pool required")
            model.multi.visualize(a.attention_map)
        print(
            json.dumps(
                dict(
                    **records[0],
                    performance=out["performance"],
                    validation_target_met=lock["validation_target_met"],
                    notice="仅限已知商品，低置信度拒识不代表未知类别识别",
                ),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
