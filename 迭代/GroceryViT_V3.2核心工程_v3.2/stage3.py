"""Frozen F42 experiments. Check and summary never train. Only explicit train fits heads."""

import argparse
import csv
from pathlib import Path
from time import perf_counter as now

import torch

from src.config import config, digest
from src.data import dump, sha
from src.features import save_pt
from src.retrieval import Bank
from src.stage3 import NAMES, FineBranch, fit_head, norm_stats, settings
from src.stage3_eval import csvrows, evaluate, render_training
from src.views import Views
from stage2 import BASE, HASH, inputs, load, read, require


@torch.no_grad()
def prepare():
    start = now()
    model, meta, base, val, args, old, bc, prov = inputs()
    model.requires_grad_(False).eval()
    require(
        bc["spec"] == settings("Linear")["spec"] and model.dim * 2 == 768, "F42 input"
    )
    train = (args["x"], model.coarse(args["x"]), args["y"])
    valid = (val, base["c"], base["y"])
    require(torch.equal(model.parents, torch.tensor(meta["parents"])), "label mismatch")
    require(torch.isfinite(val).all() and val.shape == (296, 768), "val cache")
    prov.update(
        preparation_s=now() - start,
        train_norm=norm_stats(args["x"]),
        val_norm=norm_stats(val),
        embedding_bytes=sum(h.numel() * h.element_size() for h in [args["x"], val]),
        frozen_parameters=sum(p.numel() for p in model.parameters())
        - sum(p.numel() for p in model.fine.parameters()),
    )
    return dict(
        model=model,
        meta=meta,
        train=train,
        val=valid,
        args=args,
        base=base,
        prov=prov,
        fixed=old["temperatures"],
        thresholds=[old["fine_threshold"], old["coarse_threshold"]],
    )


def variant_configs(names, seed):
    configs = {n: settings(n, seed) for n in NAMES if n in names}
    common = [
        {
            k: v
            for k, v in c.items()
            if k not in ("fine_head", "sibling", "bottleneck", "dropout")
        }
        for c in configs.values()
    ]
    require(all(c == common[0] for c in common), "different training budgets")
    return configs


def out_data(head, h, c, y, paths, ref_f, cfg, bank=None):
    start = now()
    z = head.embedding(h)
    f = head.fine(z)
    ev = {}
    if bank is not None:
        ev = bank.query(z, 10, cfg["vote"], cfg["knn_temp"])
        ev.update(bank.conditional(z, 10, cfg["vote"], cfg["knn_temp"]))
    elapsed = now() - start
    out = dict(
        f=f,
        c=c,
        y=y,
        z=head.parents[y],
        ref_f=ref_f,
        paths=paths,
        counts=torch.ones_like(y),
        evidence=ev,
        options=dict(cfg, parent_map=head.parents.tolist()),
    )
    return out, elapsed


def store_rows(folder, name, seed, rows, info):
    rows = [dict(experiment=name, seed=seed, **info, **r) for r in rows]
    dump(folder / "results.json", rows)
    csvrows(folder / "results.csv", rows)


@torch.no_grad()
def dev_eval(ctx, folder, name, cfg, head, info, comparators, bank=None):
    x, c, y = ctx["val"]
    base = ctx["base"]
    out, elapsed = out_data(head, x, c, y, base["paths"], base["f"], cfg, bank)
    info.update(
        train_cache_read_s=ctx["prov"].get("train_load_s"),
        val_cache_read_s=ctx["prov"].get("val_load_s"),
    )
    info.update(val_inference_s=elapsed, ms_per_sample=1000 * elapsed / len(y))
    tr, tc, ty = ctx["train"]
    logits = (head(tr), tc, ty) if bank is None else None
    rows, rules = evaluate(
        folder,
        ctx["meta"],
        out,
        ctx["fixed"],
        ctx["thresholds"],
        config("configs/V32-Utility2.json"),
        logits,
        comparators,
    )
    store_rows(folder, name, cfg["seed"], rows, info)
    return rules


def summary(root):
    rows = []
    for file in sorted(root.glob("S[34]-*/results.json")):
        rows.extend(read(file))
    require(bool(rows), "no completed experiments")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    dest = root / "summary.csv"
    if not dest.exists():
        csvrows(dest, rows, keys)
        dump(root / "summary.json", rows)
    elif read(root / "summary.json") != rows:
        raise ValueError("summary changed, refusing overwrite")
    print(dest)
    for r in rows:
        print(
            r["experiment"],
            r["mode"],
            "fine",
            round(r["fine_accuracy"], 5),
            "siblings",
            r["sibling_errors"],
            "net vs F42",
            r["F42_net"],
        )


def train_all(ctx,root,configs,controls=None):
    root.mkdir(parents=True, exist_ok=False)
    dump(root / "source.json", ctx["prov"])
    par = ctx["model"].parents
    for name, cfg in configs.items():
        print("Training fine branch only:", name, flush=True)
        folder=root/(("S3-" if controls is None else "S4-")+name)
        folder.mkdir()
        head = FineBranch(par, cfg, ctx["train"][0].size(1))
        before = norm_stats(head.fine.weight)
        start = now()
        rows, epoch = fit_head(head, ctx["train"], ctx["val"], cfg)
        elapsed = now() - start
        require(
            all(
                p.grad is None and not p.requires_grad
                for p in ctx["model"].parameters()
            ),
            "frozen path",
        )
        csvrows(folder / "history.csv", rows)
        render_training(folder, rows)
        params = sum(p.numel() for p in head.parameters() if p.requires_grad)
        with torch.no_grad():
            norms = dict(
                initial_weights=before,
                best_weights=norm_stats(head.fine.weight),
                before_l2=norm_stats(head.project(ctx["val"][0])),
                embedding=norm_stats(head.embedding(ctx["val"][0])),
            )
        dump(folder / "norms.json", norms)
        info = dict(
            best_epoch=epoch,
            epochs=len(rows),
            trainable=params,
            total_parameters=ctx["prov"]["frozen_parameters"] + params,
            fit_wall_s=elapsed,
            train_s=sum(r["train_s"] for r in rows),
            val_s=sum(r["val_s"] for r in rows),
            train_eval_s=sum(r["train_eval_s"] for r in rows),
        )
        save_pt(head.state_dict(), folder / "best_head.pt")
        dump(folder / "config.json", cfg)
        available=dict(controls or {})
        for key in configs:
            location=root/(("S3-" if controls is None else "S4-")+key)
            if (location/"results.json").exists():available[key]=location
        comparisons={k:v for k,v in available.items() if k=="Linear" or k=="Cosine" and name in ("Sibling","Projection","ArcFace") or name=="Projection-Sibling" and k in ("Projection","Sibling")}
        rules = dev_eval(ctx, folder, name, cfg, head, info, comparisons)
        dump(
            folder / "locked.json",
            dict(
                f42=HASH,
                manifest=ctx["prov"]["manifest"],
                config=digest(cfg),
                head=sha(folder / "best_head.pt"),
                rules=rules,
                name=name,
            ),
        )
    summary(root)


def restore(ctx, folder):
    lock = read(folder / "locked.json")
    cfg = read(folder / "config.json")
    require(
        lock["f42"] == HASH
        and lock["manifest"] == ctx["prov"]["manifest"]
        and digest(cfg) == lock["config"]
        and sha(folder / "best_head.pt") == lock["head"],
        "head or source mismatch",
    )
    head = FineBranch(ctx["model"].parents, cfg, ctx["train"][0].size(1))
    head.load_state_dict(load(folder / "best_head.pt"))
    return head.eval(), cfg, lock


@torch.no_grad()
def projected_bank(ctx, head):
    args = ctx["args"]
    require(set(args["splits"]) == {"train"}, "train only")
    return Bank(**dict(args, x=head.embedding(args["x"])))


@torch.no_grad()
def compare(ctx, source, root):
    head, cfg, lock = restore(ctx, source)
    cfg = dict(cfg, branch="hier_fusion", k=10, alpha=0.2, parent_top=0)
    root.mkdir(parents=True, exist_ok=False)
    start = now()
    bank = projected_bank(ctx, head)
    build = now() - start
    target = root / "S3-HierFusion-K10"
    target.mkdir()
    dump(root / "source.json", ctx["prov"])
    dump(target / "config.json", cfg)
    rules = dev_eval(
        ctx,
        target,
        lock["name"] + "+HierFusion-K10",
        cfg,
        head,
        dict(bank_s=build),
        {"Head": source},
        bank,
    )
    dump(
        target / "locked.json",
        dict(
            head=lock["head"],
            config=digest(cfg),
            f42=HASH,
            manifest=lock["manifest"],
            rules=rules,
        ),
    )
    rows = read(source / "results.json") + read(target / "results.json")
    csvrows(
        root / "comparison.csv", rows, list(dict.fromkeys(k for r in rows for k in r))
    )
    dump(root / "comparison.json", rows)


def external_rows(file, split, meta, seen):
    groups = {}
    rows = []
    with file.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            s = r["split"].strip()
            require(
                s in ("extra_val", "extra_test")
                and all(r[k].strip() for k in ("source", "entity", "batch", "license"))
                and r["verified"].strip().lower() in ("yes", "true", "1"),
                "unverified or unsupported extra row",
            )
            for field in ("batch", "entity"):
                key = (field, r[field].strip().casefold())
                require(
                    groups.setdefault(key, s) == s, "entity or batch crosses splits"
                )
            p = (file.parent / r["path"]).resolve()
            h = sha(p)
            require(h not in seen, "duplicate file or official overlap")
            seen.add(h)
            j = meta["fine_ids"].index(int(r["fine_id"]))
            if s == split:
                rows.append((str(p), j, meta["parents"][j]))
    require(bool(rows), "No verified photographs for requested split")
    return rows


@torch.no_grad()
def external(ctx, source, root, file, split):
    head, cfg, lock = restore(ctx, source)
    manifest = read(BASE / "manifest.json")
    seen = {r[2] for s in ("train", "val", "test") for r in manifest[s]}
    rows = external_rows(file, split, ctx["meta"], seen)
    root.mkdir(parents=True, exist_ok=False)
    model = ctx["model"]
    ds = Views(rows, cfg)
    start = now()
    h = torch.cat(
        [
            model.embedding(model.extract(x))
            for x, *_ in torch.utils.data.DataLoader(ds, batch_size=4)
        ]
    )
    extract = now() - start
    out, elapsed = out_data(
        head,
        h,
        model.coarse(h),
        torch.tensor([r[1] for r in rows]),
        [r[0] for r in rows],
        model.fine(h),
        cfg,
    )
    results, _ = evaluate(
        root,
        ctx["meta"],
        out,
        ctx["fixed"],
        ctx["thresholds"],
        None,
        locks=lock["rules"],
    )
    store_rows(
        root,
        lock["name"],
        cfg["seed"],
        results,
        dict(split=split, extract_s=extract, val_inference_s=elapsed),
    )
    dump(
        root / "source.json",
        dict(
            csv_sha=sha(file), lock=lock, split=split, images=[sha(p) for p, *_ in rows]
        ),
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    sub = a.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    for action in ("train", "summary", "compare", "external"):
        s = sub.add_parser(action)
        s.add_argument("--out", type=Path, required=True)
        if action == "train":
            s.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
            s.add_argument("--models", nargs="+", choices=NAMES, default=list(NAMES))
        if action in ("compare", "external"):
            s.add_argument("--source", required=True, type=Path)
        if action == "external":
            s.add_argument("--extra", type=Path, required=True)
            s.add_argument(
                "--split", choices=["extra_val", "extra_test"], required=True
            )
            s.add_argument(
                "--extract-extra",
                action="store_true",
                required=True,
                help="Allow frozen DINOv2 forward ONLY for new external photos",
            )
    args = a.parse_args()
    torch.set_num_threads(4)
    if args.action == "summary":
        return summary(args.out)
    if args.action != "check":
        require(not args.out.exists(), "output exists")
    names = ["Linear", *args.models] if args.action == "train" else NAMES
    configs = variant_configs(dict.fromkeys(names), getattr(args, "seed", 42))
    try:
        ctx = prepare()
    except Exception as e:
        raise RuntimeError(
            "F42/cache preflight failed. No backbone fallback: " + str(e)
        ) from e
    if args.action == "check":
        print(ctx["prov"])
        for name, cfg in configs.items():
            head = FineBranch(ctx["model"].parents, cfg)
            print(name, sum(p.numel() for p in head.parameters()))
        return
    if args.action == "train":
        train_all(ctx, args.out, configs)
    elif args.action == "compare":
        compare(ctx, args.source, args.out)
    else:
        external(ctx, args.source, args.out, args.extra, args.split)


if __name__ == "__main__":
    main()
