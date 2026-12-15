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

from .adapters import EMA, adapter_state
from .config import build, digest
from .data import Images, dump, read_data, sha, transform
from .diagnostics import matched, tta_delta
from .eval import collect, metrics
from .features import Cached, Packed, cache_key, save_pt
from .inference import build_bank, needs_bank
from .losses import cutmix, training_loss
from .model import aggregate, probabilities
from .policy import fit, fuse, infer, report, search
from .risk import bootstrap, frontier
from .views import Views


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
        **{
            k: [(i, j, sha(p)) for p, i, j in v]
            for k, v in rows.items()
            if v or k not in ("unknown_val", "calibration")
        },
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
    return scheduled_adamw(groups, cfg)


def scheduled_adamw(groups, cfg):
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    warm = cfg["warmup"]

    def multiplier(i):
        if i < warm:
            return (i + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (i - warm) / (cfg["epochs"] - warm)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, multiplier)


def difficulty(labels, losses, nf, cap):
    counts = torch.bincount(labels, minlength=nf).clamp_min(1)
    freq = (counts.float().mean() / counts[labels]).sqrt()
    weights = freq * (0.5 + 0.5 * losses / losses.mean().clamp_min(1e-8))
    return weights.clamp(0.25, cap)


def train_epoch(model, ds, opt, device, cfg, epoch, weights, ema=None):
    model.set_depth(depth(cfg, epoch))
    model.train()
    sampler = (
        WeightedRandomSampler(weights, len(ds))
        if cfg["hard"] or cfg.get("balanced")
        else None
    )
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
        if cfg.get("mix") in ("image", "manifold", "cutmix"):
            fn = cutmix if cfg["mix"] == "cutmix" else mixup
            x, y, z = fn(x, y, model.parents, model.nc, cfg["mix_alpha"])
        if cfg["mixup"]:
            x, y, z = mixup(x, y, model.parents, model.nc, cfg["mixup"])
        opt.zero_grad(set_to_none=True)
        if cfg.get("v32"):
            h = model.embedding(x if cfg["cache"] else model.extract(x))
            features = model.dropout(h)
            f, c = model.fine(features), model.coarse(features)
            loss, losses = training_loss(model, h, f, c, y, z, cfg)
        else:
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
        if ema:
            ema.update(model)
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
            backbone_lr=opt.param_groups[-1]["lr"]
            if model.unfreeze or cfg.get("rank")
            else 0,
        )
    return sums, draws, hits / len(ds)


def dataset32(rows, model, run, cfg, files, training, report_name=None):
    ds = Views(rows, cfg, training)
    if (
        cfg["cache"]
        or not training
        and not (cfg["unfreeze"] or cfg["rank"] or cfg["progressive"])
    ):
        if not training:
            cfg = dict(cfg, views=1)
        legacy = (
            Path(cfg["migrate"]) / cache_key(model, dict(cfg, v32=False), files)
            if cfg["migrate"]
            else None
        )
        ds = Packed(ds, model, run.parent / "cache32", cfg, files, legacy)
        dump(
            run
            / (
                report_name
                or ("training_cache.json" if training else "validation_cache.json")
            ),
            ds.report,
        )
    return ds


def validation_loader(rows, cfg):
    if cfg.get("v32"):
        return DataLoader(Views(rows, cfg), batch_size=cfg["batch"])
    return DataLoader(
        Images(rows, transform(spec=cfg["spec"])), batch_size=cfg["batch"]
    )


def load_checkpoint(path, device):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model = build(ck["meta"], ck["config"])
    model.load_state_dict(ck["model"])
    model.set_depth(depth(ck["config"], ck["epoch"]))
    return model.to(device).eval(), ck


def calibrate(run, va, device, rows=None, files=None, oof=None):
    model, ck = load_checkpoint(run / "best.pt", device)
    cfg = ck["config"]
    bank_hash = None
    if cfg.get("v32"):
        if needs_bank(cfg):
            build_bank(model, rows, files, cfg, run, device)
            bank_hash = sha(run / "bank.pt")
        if not oof:
            split = cfg["cal_split"]
            if split == "val" and getattr(getattr(va, "dataset", None), "parts", None):
                pass
            else:
                va = DataLoader(
                    dataset32(rows[split], model, run, cfg, files[split], False),
                    batch_size=cfg["batch"],
                )
    out = oof if oof is not None else infer(model, va, device, cfg)
    temps = fit(out, model, cfg["calibration"])
    values = fuse(out, model, temps)
    chosen, ok, table = search(values, out, model.parents.cpu(), cfg)
    dump(run / "threshold_search.json", table)
    if cfg.get("v32"):
        dump(run / "pareto.json", frontier(table))
        dump(run / "operating_points.json", matched(table))
        dump(
            run / "tta_delta.json",
            tta_delta(
                out, values, temps, model.parents.cpu(), chosen["tf"], chosen["tc"], cfg
            ),
        )
        if cfg["bootstrap"]:
            dump(
                run / "bootstrap.json", bootstrap(values, out, model.parents.cpu(), cfg)
            )
        if cfg["rank"]:
            save_pt(adapter_state(model), run / "adapter.pt")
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
            "calibration_split": "train_oof"
            if oof
            else cfg.get("cal_split", "official val"),
            "bank_sha256": bank_hash,
            "logits_sha256": sha(run / "val_logits.pt"),
            "model_bytes": sum(
                t.numel() * t.element_size() for t in model.state_dict().values()
            ),
            "policy": cfg["tta"],
        },
    )
    print("验证集校准完成", chosen, flush=True)


def train(data, extra, run, cfg, device, resume=False):
    run = Path(run)
    if cfg.get("v32") and not (
        cfg["weights"] or cfg["scratch"] or cfg.get("init_run") or cfg["allow_download"]
    ):
        local = Path("../shared/archive/GroceryViT_V3/weights") / (cfg["source"] + ".safetensors")
        if local.is_file():
            cfg = dict(cfg, weights=str(local), weights_sha=sha(local))
    if resume:
        ck = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
        if ck["config"] != cfg:
            raise ValueError("恢复配置不匹配")
    elif run.exists():
        raise FileExistsError(run)
    if resume and (run / "locked.json").exists() and not cfg.get("v32"):
        raise ValueError("已锁定的历史实验不可续写")
    if cfg.get("final_pending"):
        raise ValueError("Final pending validation")
    meta, rows = read_data(data, extra, audit=True)
    if cfg.get("v32"):
        check_data(cfg, rows, extra)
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
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
            },
        )
        if extra:
            (run / "extra.csv").write_bytes(Path(extra).read_bytes())
    tr = rows["train"] + rows["extra_train"]
    labels = torch.tensor([i for _, i, _ in tr])
    ds = Images(tr, transform(True, cfg["augment"], cfg["spec"], cfg["flip"]))
    if cfg.get("v32"):
        ds = dataset32(tr, model, run, cfg, files["train"] + files["extra_train"], True)
    elif cfg["cache"]:
        ds = Cached(
            ds,
            model,
            run.parent / "feature_cache",
            cfg,
            files["train"] + files["extra_train"],
        )
    va = validation_loader(rows["val"], cfg)
    ema = EMA(model, cfg["ema"]) if cfg.get("ema") else None
    ema_best = -1.0
    if cfg.get("v32"):
        va = DataLoader(
            dataset32(rows["val"], model, run, cfg, files["val"], False),
            batch_size=cfg["batch"],
        )
    best = -1.0
    stale = 0
    history = []
    weights = torch.ones(len(ds))
    last_losses = weights.clone()
    multiplier = torch.ones(len(ds))
    if cfg.get("oof_run"):
        source = Path(cfg["oof_run"])
        lock = json.loads((source / "locked.json").read_text(encoding="utf8"))
        raw = source / "val_logits.pt"
        if (
            lock["calibration_split"] != "train_oof"
            or sha(raw) != lock["logits_sha256"]
        ):
            raise ValueError("OOF lock mismatch")
        out = torch.load(raw, map_location="cpu", weights_only=True)
        if out["training_digest"] != digest(files["train"]) or not torch.equal(
            out["y"], labels
        ):
            raise ValueError("OOF manifest")
        predicted = probabilities(
            out["f"], out["c"], model.parents.cpu(), model.nc, "hier"
        )[0].argmax(1)
        multiplier = 1 + (predicted != labels).float()
        weights = multiplier.clamp_max(cfg["cap"])
    if cfg.get("balanced"):
        weights = 1 / torch.bincount(labels)[labels].float()
    if resume:
        opt.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["scheduler"])
        best, stale, history, weights, last_losses = [
            ck[k] for k in ("best", "stale", "history", "weights", "last_losses")
        ]
        if ema:
            ema.model.load_state_dict(ck["ema"])
            ema_best = ck["ema_best"]
        restore(ck["rng"])
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        if cfg["patience"] and stale >= cfg["patience"]:
            break
        start = time.perf_counter()
        sums, draws, acc = train_epoch(
            model, ds, opt, device, cfg, epoch, weights, *([ema] if ema else [])
        )
        elapsed = time.perf_counter() - start
        f, c, y, z, _, loss = collect(model, va, device)
        ema_score = None
        if ema:
            ef, ec, *_ = collect(ema.model, va, device)
            ema_score = float(
                (
                    probabilities(ef, ec, model.parents.cpu(), model.nc, model.mode)[
                        0
                    ].argmax(1)
                    == y
                )
                .float()
                .mean()
            )

        p, q = probabilities(f, c, model.parents.cpu(), model.nc, model.mode)
        pred = p.argmax(1)
        score = float((pred == y).float().mean())
        if cfg["hard"]:
            last_losses = torch.where(draws > 0, sums / draws.clamp_min(1), last_losses)
            nf = len(meta["fine_ids"])
            next_weights = (
                difficulty(labels, last_losses, nf, cfg["cap"]) * multiplier
            ).clamp_max(cfg["cap"])
            dump(
                run / f"sampling_{epoch}.json",
                {
                    "sample_weights": weights.tolist(),
                    "sample_draws": draws.tolist(),
                    "class_draws": torch.bincount(
                        labels, weights=draws, minlength=nf
                    ).tolist(),
                    "last_seen_losses": last_losses.tolist(),
                    "source": "train frequency + last train loss",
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
            "ema_val_accuracy": ema_score,
            "train_seconds": elapsed,
            "validation_seconds": time.perf_counter() - start - elapsed,
            "seconds": time.perf_counter() - start,
            "head_lr": opt.param_groups[0]["lr"],
            "backbone_lr": opt.param_groups[-1]["lr"]
            if model.unfreeze or cfg.get("rank")
            else 0,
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
        if ema:
            if ema_score > ema_best:
                ema_best = ema_score
                sub = run / "ema"
                sub.mkdir(exist_ok=True)
                for name, value in [
                    ("config", cfg),
                    ("labels", meta),
                    ("manifest", files),
                ]:
                    dump(sub / (name + ".json"), value)
                save_pt(
                    dict(ck, model=ema.model.state_dict(), variant="ema"),
                    sub / "best.pt",
                )
            ck.update(ema=ema.model.state_dict(), ema_best=ema_best)
        if improved:
            save_pt(ck, run / "best.pt")
        save_pt(ck, run / "last.pt")
        with (run / "history.csv").open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=record.keys())
            writer.writeheader()
            writer.writerows(history)
    oof = crossfit(ds, meta, cfg, device, files["train"]) if cfg.get("folds") else None
    calibrate(run, va, device, rows, files, oof)
    if ema:
        calibrate(run / "ema", va, device, rows, files)


def check_data(cfg, rows, extra):
    if not rows[cfg["cal_split"]]:
        raise ValueError("empty calibration split")
    if bool(rows["extra_train"]) != cfg["domain"]:
        raise ValueError("extra_train requires Domain and vice versa")
    if extra:
        with Path(extra).open(encoding="utf-8-sig", newline="") as file:
            for r in csv.DictReader(file):
                if not r.get("license", "").strip() or r.get(
                    "verified", ""
                ).strip().lower() not in ("yes", "true", "1"):
                    raise ValueError("license/verified required")


def crossfit(ds, meta, cfg, device, manifest):
    """Out-of-fold head logits. No fitted heads or validation-selected epochs reused."""
    from sklearn.model_selection import StratifiedGroupKFold
    from torch.utils.data import Subset

    y = torch.tensor([r[1] for r in ds.rows])
    z = torch.tensor([r[2] for r in ds.rows])
    f = torch.zeros(len(ds), len(meta["parents"]))
    c = torch.zeros(len(ds), len(meta["coarse_ids"]))
    splitter = StratifiedGroupKFold(
        cfg["folds"], shuffle=True, random_state=cfg["seed"]
    )
    assignments = torch.zeros(len(ds), dtype=torch.long)
    for fold, (tr, va) in enumerate(
        splitter.split(np.arange(len(ds)), y, [a[-1] for a in manifest])
    ):
        if len(y[tr].unique()) != f.size(1):
            raise ValueError("fold missing class")
        torch.manual_seed(cfg["seed"] + fold)
        model = build(meta, cfg).to(device)
        opt, sch = optimizer(model, cfg)
        subset = Subset(ds, tr)
        subset.rows = [ds.rows[i] for i in tr]
        for epoch in range(1, cfg["epochs"] + 1):
            train_epoch(model, subset, opt, device, cfg, epoch, None)
            sch.step()
        valid = Subset(ds, va)
        valid.parts = True
        f[va], c[va], *_ = collect(
            model, DataLoader(valid, batch_size=cfg["batch"]), device
        )
        assignments[va] = fold
    return dict(
        f=f,
        c=c,
        y=y,
        z=z,
        counts=torch.ones_like(y),
        options=dict(cfg, parent_map=meta["parents"]),
        fold=assignments,
        training_digest=digest(manifest),
        performance=None,
        paths=[p for p, *_ in ds.rows],
    )

