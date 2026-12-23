from pathlib import Path
from time import perf_counter

import torch

import stage3 as s
from main import locked_model

from .features import backbone_hash
from .local_pool import LocalHead, route, train_expert
from .model import aggregate, joint_log
from .spatial import Shards, listed
from .stage3_eval import csvrows, paired

CONFIG = Path("configs/stage4")
GROUPS = ("Melon", "Yoghurt")


def inputs(ctx, cache):
    key = cache.key
    expected = []
    datasets = []
    for split in ("train", "val"):
        _, c, y = ctx[split]
        datasets.append((torch.arange(len(y)) + len(expected), c, y))
        expected.extend([[split, i] for i in range(len(y))])
    for k, v in {
        "schema": 1,
        "indices": expected,
        "aspect": "resize",
        "dim": ctx["model"].dim,
        "prefix": ctx["model"].prefix,
        "weight": s.HASH,
        "manifest": ctx["prov"]["manifest"],
        "train_key": ctx["prov"]["train_cache"],
        "val_key": ctx["prov"]["val_cache"],
    }.items():
        s.require(key[k] == v, "cache mismatch " + k)
    return datasets


@torch.no_grad()
def refreshed_source(ctx, cache, run, train, val):
    model, checkpoint, lock = locked_model(run, "cpu")
    cfg = checkpoint["config"]
    s.require(
        checkpoint["meta"] == ctx["meta"]
        and checkpoint["manifest"] == ctx["prov"]["manifest"]
        and cfg["pool"] == "mean"
        and cfg["mode"] == "hier"
        and cfg["spec"] == ctx["base"]["options"]["spec"]
        and cfg["unfreeze"] == 0
        and backbone_hash(model) == backbone_hash(ctx["model"]),
        "F42 run does not match the frozen spatial cache",
    )
    model.requires_grad_(False).eval()
    tr, va = [
        (idx, model.coarse(model.embedding(cache.get(idx, "mean"))), y)
        for idx, _, y in (train, val)
    ]
    val_fine = model.fine(model.embedding(cache.get(va[0], "mean")))
    ctx = dict(
        ctx,
        model=model,
        base=dict(ctx["base"], f=val_fine),
        fixed=lock["temperatures"],
        thresholds=[lock["fine_threshold"], lock["coarse_threshold"]],
    )
    return ctx, tr, va, lock["checkpoint_sha256"]


def local(ctx, a):
    start = perf_counter()
    cache = ctx.get("shared_cache") or Shards(a.cache)
    tr, va = inputs(ctx, cache)
    source = None
    if getattr(a, "f42_run", None) is not None:
        ctx, tr, va, source = refreshed_source(ctx, cache, a.f42_run, tr, va)
    par = ctx["model"].parents
    torch.manual_seed(a.seed)
    dest = a.out
    is_expert = a.action == "experts"
    if is_expert:
        if not a.base:
            raise ValueError("--base required")
        lock = s.read(a.base / "locked.json")
        cfg = s.read(a.base / "config.json")
        s.require(
            lock["cache"] == s.digest(cache.key)
            and lock["config"] == s.digest(cfg)
            and lock["head"] == s.sha(a.base / "best_head.pt")
            and cfg["seed"] == a.seed
            and cfg.get("f42_checkpoint_sha256") == source,
            "base mismatch",
        )
    else:
        spec = s.read(CONFIG / f"S4-{a.variant}.json")
        s.require(
            set(spec)
            == {
                "local_pool",
                "batch",
                "dropout",
                "smooth",
                "weight_decay",
                "local_mix",
                "sibling",
            },
            "variant",
        )
        cfg = dict(s.settings("Projection", a.seed), **spec)
        for key in ("epochs", "head_lr", "patience"):
            if (value := getattr(a, key, None)) is not None:
                cfg[key] = value
        if not 0 <= cfg["warmup"] < cfg["epochs"]:
            raise ValueError("warmup must be shorter than training")
        if source is not None:
            cfg["f42_checkpoint_sha256"] = source
    head = LocalHead(par, cfg, cache)
    info = {
        "cache_bytes": sum(p.stat().st_size for p in a.cache.glob("*.pt")),
        "backbone_calls": 0,
        "trainable": sum(p.numel() for p in head.parameters()),
    }
    info["total_parameters"] = ctx["prov"]["frozen_parameters"] + info["trainable"]
    if is_expert:
        head.load_state_dict(s.load(a.base / "best_head.pt"))
        head.eval().requires_grad_(False)
    else:
        t = perf_counter()
        history, epoch = s.fit_head(head, tr, va, cfg)
        info.update(
            fit_wall_s=perf_counter() - t, best_epoch=epoch, epochs=len(history)
        )
        csvrows(dest / "history.csv", history)
        s.render_training(dest, history)
        s.save_pt(head.state_dict(), dest / "best_head.pt")
        s.dump(dest / "config.json", cfg)
    with torch.no_grad():
        t = perf_counter()
        z = head.embedding(va[0])
        f = head.fine(z)
        info["val_inference_s"] = perf_counter() - t
        train_z = head.embedding(tr[0])
        train_logits = (head.fine(train_z), *tr[1:])
    s.require(
        all(not p.requires_grad and p.grad is None for p in ctx["model"].parameters()),
        "frozen",
    )
    out = {
        "f": f,
        "c": va[1],
        "y": va[2],
        "z": par[va[2]],
        "ref_f": ctx["base"]["f"],
        "paths": ctx["base"]["paths"],
        "counts": torch.ones_like(va[2]),
        "options": dict(cfg, parent_map=par.tolist()),
        "evidence": {},
    }
    refs = {} if source else {"Linear": Path(f"runs32/Stage3_{a.seed}/S3-Linear")}
    if a.base:
        refs["LocalBase"] = a.base

    def report(folder, name, details, expert=None):
        rows, rules = s.evaluate(
            folder,
            ctx["meta"],
            dict(out, local_experts=expert) if expert else out,
            ctx["fixed"],
            ctx["thresholds"],
            s.config("configs/V32-Utility2.json"),
            None if expert else train_logits,
            refs,
        )
        for r in rows:
            pred = s.load(folder / r["mode"] / "predictions.pt")
            r.update(group_scores(pred["p"], va[2], ctx["meta"]))
        s.store_rows(folder, name, a.seed, rows, details)
        s.dump(
            folder / "locked.json",
            {
                "cache": s.digest(cache.key),
                "config": s.digest(cfg),
                "head": s.sha((a.base if is_expert else dest) / "best_head.pt"),
                "rules": rules,
            },
        )

    if not is_expert:
        report(dest, a.variant, info)
    else:
        spec = s.read(CONFIG / "S4-Experts.json")
        if (value := getattr(a, "epochs", None)) is not None:
            spec["epochs"] = value
        if (value := getattr(a, "head_lr", None)) is not None:
            spec["lr"] = value
        routes = [
            ("Melon", GROUPS[:1], None),
            ("Yoghurt", GROUPS[1:], None),
            ("Both", GROUPS, None),
            ("Uncertain", GROUPS, spec["gap"]),
        ]
        groups = GROUPS
        if getattr(a, "melon_only", False):
            groups = GROUPS[:1]
            routes = routes[:1]
            spec["alphas"] = [1.0]
        ids = {g: ctx["meta"]["coarse_names"].index(g) for g in groups}
        models = {}
        times = {}
        for g, j in ids.items():
            t = perf_counter()
            models[j] = train_expert(train_z, tr[2], par, j, spec)
            times[j] = perf_counter() - t
            csvrows(dest / (g + "_history.csv"), models[j].history)
            s.save_pt(models[j].state_dict(), dest / (g + ".pt"))
        if getattr(a, "melon_only", False):
            spec["weights_sha256"] = {g: s.sha(dest / (g + ".pt")) for g in groups}
        s.dump(
            dest / "experts.json",
            dict(spec, base=str(a.base.resolve()), seed=a.seed, fit_s=times),
        )
        for label, names, gap in routes:
            active = {ids[g]: models[ids[g]] for g in names}
            t = perf_counter()
            routed = route(z, f, par, active, gap)
            route_time = perf_counter() - t
            s.save_pt(
                {"routed": routed, "gap": gap},
                dest / (label + "_route.pt"),
            )
            n = sum(p.numel() for m in active.values() for p in m.parameters())
            detail = dict(
                info,
                trainable=n,
                total_parameters=info["total_parameters"] + n,
                route_s=route_time,
                expert_rows=sum(int(v[0].sum()) for v in routed.values()),
                fit_wall_s=sum(times[j] for j in active),
            )
            for alpha in spec["alphas"]:
                name = f"{label}-{alpha}"
                folder = dest / name
                folder.mkdir()
                report(folder, name, detail, {"routed": routed, "alpha": alpha})
        rows = [r for path in dest.glob("*/results.json") for r in s.read(path)]
        csvrows(dest / "summary.csv", rows)
    s.dump(dest / "timing.json", dict(wall_s=perf_counter() - start, **info))


def group_scores(p, y, meta):
    z = torch.tensor(meta["parents"])[y]
    hit = p.argmax(1) == y
    masks = {g: z == meta["coarse_names"].index(g) for g in GROUPS}
    masks["Other"] = ~(masks["Melon"] | masks["Yoghurt"])
    return {g: float(hit[m].double().mean()) for g, m in masks.items()}


def audit(ctx, data, manifest, dest):
    from PIL import Image, ImageDraw, ImageOps

    meta = ctx["meta"]
    rows = []
    board = Image.new("RGB", (8 * 132, 10 * 148), "white")
    draw = ImageDraw.Draw(board)
    groups = {}
    for split in ("train", "val"):
        for i, (path, y, z) in enumerate(listed(data, meta, manifest, split)):
            parent = meta["coarse_names"][z]
            if parent not in GROUPS:
                continue
            label = meta["fine_names"][y]
            if Path(path).parent.name != label or s.sha(path) != manifest[split][i][2]:
                raise ValueError(path)
            with Image.open(path) as im:
                w, h = im.size
                rows.append(
                    {
                        "split": split,
                        "index": i,
                        "label": label,
                        "parent": parent,
                        "w": w,
                        "h": h,
                        "stretch": max(w / h, h / w),
                        "path": path,
                    }
                )
                g = groups.setdefault(label, {"train": 0, "val": 0, "row": len(groups)})
                j = g[split]
                g[split] += 1
                if j < (2 if split == "train" else 6):
                    x = (j + (2 if split == "val" else 0)) * 132
                    top = g["row"] * 148
                    board.paste(ImageOps.contain(im, (130, 126)), (x, top))
                    draw.text(
                        (x, top + 127),
                        f"{meta['fine_ids'][y]} {split} {i}",
                        fill="black",
                    )
    board.save(dest / "review.jpg", quality=93)
    csvrows(dest / "images.csv", rows)
    s.dump(dest / "counts.json", groups)


@torch.no_grad()
def verify(ctx, dest):
    from stage4_low import plans

    root = Path("runs32/Stage4_Low")
    x, c, y = ctx["val"]
    par = ctx["model"].parents
    rows = []
    for seed in (42, 43, 44):
        refs = {}
        for name in (
            "Linear",
            "Cosine",
            "Sibling",
            "Projection",
            "Projection-Sibling",
            "ArcFace",
        ):
            d = Path(f"runs32/Stage3_{seed}") / ("S3-" + name)
            if not d.exists():
                d = root / str(seed) / ("S4-" + name)
            h, cfg, lock = s.restore(ctx, d)
            s.require(
                cfg
                == (plans(seed)[name] if name == "ArcFace" else s.settings(name, seed)),
                "config",
            )
            f = h(x).double()
            for r in s.read(d / "results.json"):
                mode = r["mode"]
                t = lock["rules"][mode]["temperature"]
                p = joint_log(f, c.double(), par, *t).exp()
                pred = s.load(d / mode / "predictions.pt")
                q = (c.double() / t[1]).softmax(1)
                for u, v in [
                    (pred["p"], p),
                    (pred["q"], q),
                    (aggregate(p, par, q.size(1)), q),
                    (pred["y"], y),
                ]:
                    torch.testing.assert_close(u, v, atol=1e-10, rtol=1e-10)
                s.require(
                    abs(float((p.argmax(1) == y).double().mean()) - r["fine_accuracy"])
                    < 1e-9,
                    "accuracy",
                )
                refs[name, mode] = p.argmax(1)
                ref = (
                    "Sibling"
                    if name == "Projection-Sibling"
                    else "Cosine"
                    if name in ("Projection", "ArcFace")
                    else "Linear"
                )
                rows.append(
                    dict(
                        r,
                        folder=str(d),
                        **group_scores(p, y, ctx["meta"]),
                        reference=ref,
                        **paired(refs[ref, mode], p.argmax(1), y),
                    )
                )
    s.require(len(rows) == 54, "missing results")
    csvrows(
        dest / "verified.csv", rows, list(dict.fromkeys(k for r in rows for k in r))
    )
    print("Replayed", len(rows), "validation results")


def run(ctx, a, data, manifest):
    a.out.mkdir(parents=True, exist_ok=False)
    if a.action == "verify":
        return verify(ctx, a.out)
    if a.action == "audit":
        return audit(ctx, data, manifest, a.out)
    local(ctx, a)
