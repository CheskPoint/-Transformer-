import csv
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from .config import build, digest
from .data import Images, dump, read_data, sha, transform
from .eval import collect, metrics
from .features import Cached, save_pt
from .model import aggregate, probabilities
from .policy import fit, fuse, infer, report, search


def manifest(rows, extra):
    metadata = {}
    if extra:
        with Path(extra).open(encoding="utf-8-sig", newline="") as file:
            for r in csv.DictReader(file):
                split = r["split"].strip()
                if split in ("train", "val", "test"):
                    split = "extra_" + split
                metadata.setdefault(split, []).append(
                    digest({k: v for k, v in r.items() if k != "path"})
                )
    return {
        "metadata_by_split": metadata,
        **{k: [(i, j, sha(p)) for p, i, j in v] for k, v in rows.items()},
        "extra_metadata": sha(extra) if extra else None,
    }


def rng_state():
    name, keys, pos, has, v = np.random.get_state()
    return {
        "py": random.getstate(),
        "np": [name, keys.tolist(), pos, has, v],
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore(state):
    random.setstate(state["py"])
    np.random.set_state(tuple(state["np"]))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def mixup(x, y, parents, nc, alpha):
    frac = float(np.random.beta(alpha, alpha))
    order = torch.randperm(len(x), device=x.device)
    t = torch.nn.functional.one_hot(y, len(parents)).float()
    t = frac * t + (1 - frac) * t[order]
    return frac * x + (1 - frac) * x[order], t, aggregate(t, parents, nc)


def depth(cfg, epoch):
    if cfg["progressive"]:
        return sum(epoch >= s for s in cfg["stages"])
    return cfg["unfreeze"]


def optimizer(model, cfg):
    # Include future blocks from the start. AdamW skips parameters without gradients.
    model.set_depth(cfg["unfreeze"])
    head = [p for k, p in model.named_parameters() if not k.startswith("backbone.")]
    trunk = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": head, "lr": cfg["head_lr"]}]
    if trunk:
        groups.append({"params": trunk, "lr": cfg["lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    warm = cfg["warmup"]

    def multiplier(i):
        if i < warm:
            return (i + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (i - warm) / (cfg["epochs"] - warm)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, multiplier)


def difficulty(labels, losses, truth, pred, nf, cap):
    counts = torch.bincount(labels, minlength=nf).clamp_min(1)
    support = torch.bincount(truth, minlength=nf)
    errors = torch.bincount(truth[truth != pred], minlength=nf)
    confusion = errors / support.clamp_min(1)
    freq = (counts.float().mean() / counts[labels]).sqrt()
    weights = (
        freq
        * (1 + confusion[labels])
        * (0.5 + 0.5 * losses / losses.mean().clamp_min(1e-8))
    )
    return weights.clamp(0.25, cap), confusion


def train_epoch(model, ds, opt, device, cfg, epoch, weights):
    model.set_depth(depth(cfg, epoch))
    model.train()
    sampler = WeightedRandomSampler(weights, len(ds)) if cfg["hard"] else None
    dl = DataLoader(
        ds, batch_size=cfg["batch"], sampler=sampler, shuffle=sampler is None
    )
    base = ds.dataset if isinstance(ds, Cached) else ds
    index = {p: i for i, (p, _, _) in enumerate(base.rows)}
    sums = torch.zeros(len(ds))
    draws = torch.zeros(len(ds))
    hits = 0
    bar = tqdm(dl, desc=f"Epoch {epoch}/{cfg['epochs']}")
    for x, y, z, paths in bar:
        x, y, z = x.to(device), y.to(device), z.to(device)
        if cfg["mixup"]:
            x, y, z = mixup(x, y, model.parents, model.nc, cfg["mixup"])
        opt.zero_grad(set_to_none=True)
        f, c = model.classify(x) if cfg["cache"] else model(x)
        losses = model.loss(f, c, y, z, "none")
        loss = losses.mean()
        if not torch.isfinite(loss):
            raise RuntimeError("非有限损失")
        loss.backward()
        if cfg["clip"]:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["clip"], error_if_nonfinite=True
            )
        opt.step()
        with torch.no_grad():
            pred = model.probs(f, c)[0].argmax(1)
            hits += float(
                (pred == y).sum() if y.ndim == 1 else y.gather(1, pred[:, None]).sum()
            )
        ids = torch.tensor([index[p] for p in paths])
        sums.index_add_(0, ids, losses.detach().cpu())
        draws.index_add_(0, ids, torch.ones(len(ids)))
        bar.set_postfix(
            loss=float(loss.detach()),
            lr=opt.param_groups[0]["lr"],
            backbone_lr=opt.param_groups[-1]["lr"] if model.unfreeze else 0,
        )
    return sums, draws, hits / len(ds)


def validation_loader(rows, cfg):
    return DataLoader(
        Images(rows, transform(spec=cfg["spec"])), batch_size=cfg["batch"]
    )


def load_checkpoint(path, device):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model = build(ck["meta"], ck["config"])
    model.load_state_dict(ck["model"])
    model.set_depth(depth(ck["config"], ck["epoch"]))
    return model.to(device).eval(), ck


def calibrate(run, va, device):
    model, ck = load_checkpoint(run / "best.pt", device)
    cfg = ck["config"]
    out = infer(model, va, device, cfg)
    temps = fit(out, model, cfg["calibration"])
    values = fuse(out, model, temps)
    chosen, ok, table = search(values, out, model.parents.cpu(), cfg)
    dump(run / "threshold_search.json", table)
    dump(
        run / "val_metrics.json",
        {
            "raw": report(out, fuse(out, model, [1.0, 1.0])),
            "calibrated": report(out, values),
            "selective": chosen,
            "best_epoch": ck["epoch"],
            "performance": out["performance"],
        },
    )
    save_pt(out, run / "val_logits.pt")
    dump(
        run / "locked.json",
        {
            "checkpoint_sha256": sha(run / "best.pt"),
            "config_sha256": digest(cfg),
            "temperatures": temps,
            "fine_threshold": chosen["tf"],
            "coarse_threshold": chosen["tc"],
            "validation_target_met": ok,
            "validation_stats": chosen,
            "calibration_split": "official val",
            "policy": cfg["tta"],
        },
    )
    print("验证集校准完成", chosen, flush=True)


def train(data, extra, run, cfg, device, resume=False):
    run = Path(run)
    if resume:
        ck = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
        if ck["config"] != cfg:
            raise ValueError("恢复配置不匹配")
    elif run.exists():
        raise FileExistsError(run)
    meta, rows = read_data(data, extra, audit=True)
    files = manifest(rows, extra)
    if resume and (ck["manifest"] != digest(files) or ck["meta"] != meta):
        raise ValueError("恢复数据不匹配")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build(meta, cfg, not resume).to(device)
    if resume:
        model.load_state_dict(ck["model"])
    opt, schedule = optimizer(model, cfg)
    if not resume:
        run.mkdir(parents=True)
        dump(run / "config.json", cfg)
        dump(run / "labels.json", meta)
        dump(run / "manifest.json", files)
        dump(run / "counts.json", {k: len(v) for k, v in rows.items()})
        dump(
            run / "environment.json",
            {
                "torch": str(torch.__version__),
                "python": platform.python_version(),
                "device": str(device),
                "threads": torch.get_num_threads(),
                "prefix": model.prefix,
                "dim": model.dim,
                "features": model.fine.in_features,
            },
        )
        if extra:
            (run / "extra.csv").write_bytes(Path(extra).read_bytes())
    tr = rows["train"] + rows["extra_train"]
    labels = torch.tensor([i for _, i, _ in tr])
    ds = Images(tr, transform(True, cfg["augment"], cfg["spec"], cfg["flip"]))
    if cfg["cache"]:
        ds = Cached(
            ds,
            model,
            run.parent / "feature_cache",
            cfg,
            files["train"] + files["extra_train"],
        )
    va = validation_loader(rows["val"], cfg)
    best = -1.0
    stale = 0
    history = []
    weights = torch.ones(len(ds))
    last_losses = weights.clone()
    if resume:
        opt.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["scheduler"])
        best, stale, history, weights, last_losses = [
            ck[k] for k in ("best", "stale", "history", "weights", "last_losses")
        ]
        restore(ck["rng"])
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        if cfg["patience"] and stale >= cfg["patience"]:
            break
        start = time.perf_counter()
        sums, draws, acc = train_epoch(model, ds, opt, device, cfg, epoch, weights)
        f, c, y, z, _, loss = collect(model, va, device)

        p, q = probabilities(f, c, model.parents.cpu(), model.nc, model.mode)
        pred = p.argmax(1)
        score = float((pred == y).float().mean())
        if cfg["hard"]:
            last_losses = torch.where(draws > 0, sums / draws.clamp_min(1), last_losses)
            nf = len(meta["fine_ids"])
            next_weights, confusion = difficulty(
                labels, last_losses, y, pred, nf, cfg["cap"]
            )
            dump(
                run / f"sampling_{epoch}.json",
                {
                    "sample_weights": weights.tolist(),
                    "sample_draws": draws.tolist(),
                    "class_draws": torch.bincount(
                        labels, weights=draws, minlength=nf
                    ).tolist(),
                    "last_seen_losses": last_losses.tolist(),
                    "val_class_error": confusion.tolist(),
                    "val_confusion": torch.bincount(y * nf + pred, minlength=nf * nf)
                    .reshape(nf, nf)
                    .tolist(),
                },
            )
            weights = next_weights

        record = {
            "epoch": epoch,
            "train_loss": float(sums.mean()),
            "train_accuracy": acc,
            "val_loss": loss,
            "val_fine_accuracy": score,
            "val_coarse_accuracy": float((q.argmax(1) == z).float().mean()),
            "val_macro_f1": metrics(y, p, p.size(1))["f1_macro_present"],
            "seconds": time.perf_counter() - start,
            "head_lr": opt.param_groups[0]["lr"],
            "backbone_lr": opt.param_groups[-1]["lr"] if model.unfreeze else 0,
            "depth": model.unfreeze,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        schedule.step()
        improved = score > best
        stale = 0 if improved else stale + 1
        best = max(score, best)
        ck = {
            "model": model.state_dict(),
            "meta": meta,
            "config": cfg,
            "epoch": epoch,
            "manifest": digest(files),
            "optimizer": opt.state_dict(),
            "scheduler": schedule.state_dict(),
            "rng": rng_state(),
            "best": best,
            "stale": stale,
            "history": history,
            "weights": weights,
            "last_losses": last_losses,
        }
        if improved:
            save_pt(ck, run / "best.pt")
        save_pt(ck, run / "last.pt")
        with (run / "history.csv").open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=record.keys())
            writer.writeheader()
            writer.writerows(history)
    calibrate(run, va, device)
