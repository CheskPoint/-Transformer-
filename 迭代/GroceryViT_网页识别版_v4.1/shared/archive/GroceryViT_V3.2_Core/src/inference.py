import time

import torch

from .retrieval import Bank
from .risk import gap_entropy
from .views import extra_views


def needs_bank(cfg):
    return (
        cfg["branch"] != "classifier_only"
        or cfg["ood"]
        or cfg["conflict"] != "ignore"
        or set(cfg["triggers"]) & {"distance", "conflict"}
    )


def trigger(p, q, par, ev, cfg):
    margin, entropy = gap_entropy(p)
    checks = {
        "confidence": min(p.max(), q.max()) < cfg["trigger"],
        "margin": margin < cfg["trigger_margin"],
        "entropy": entropy > cfg["trigger_entropy"],
        "hierarchy": par[p.argmax()] != q.argmax(),
    }
    if ev:
        checks.update(
            distance=ev["prototype"] > cfg["trigger_distance"],
            conflict=p.argmax() != ev["vote"].argmax(),
        )
    return any(bool(checks[k]) for k in cfg["triggers"])


@torch.no_grad()
def infer32(model, loader, device, cfg):
    model.eval()
    fs, cs, ys, zs, paths, counts, times, evidence = [], [], [], [], [], [], [], []
    par = model.parents.cpu()

    cached = bool(getattr(getattr(loader, "dataset", None), "parts", None))

    def forward(x, packed=False):
        batch = x[None].to(device)
        h = model.embedding(batch if packed else model.extract(batch))
        return model.fine(h).cpu(), model.coarse(h).cpu(), h.cpu()

    for batch, y, z, names in loader:
        ys.append(y)
        zs.append(z)
        paths.extend(names)
        for image, path in zip(batch, names):
            start = time.perf_counter()
            f, c, h = forward(image, cached)
            p, q = model.probs(f.to(device), c.to(device))
            p, q = p.cpu(), q.cpu()
            ev = {}
            if needs_bank(cfg):
                ev = model.bank.query(h, cfg["k"], cfg["vote"], cfg["knn_temp"])
                if cfg["branch"] in ("hier_knn", "hier_fusion"):
                    ev.update(
                        model.bank.conditional(
                            h,
                            cfg["k"],
                            cfg["vote"],
                            cfg["knn_temp"],
                            q,
                            cfg["parent_top"],
                        )
                    )
                if cfg["proto_weight"]:
                    from .model import aggregate

                    w = cfg["proto_weight"]
                    ev["knn_vote"] = ev["vote"]
                    ev["vote"] = (1 - w) * ev["vote"] + w * ev["proto"]
                    ev["coarse_vote"] = aggregate(ev["vote"], par, model.nc)
                evidence.append(ev)
            fs.append(f)
            cs.append(c)
            n = 1
            if (
                cfg["tta"] == "fixed_tta"
                or cfg["tta"] == "adaptive_tta"
                and trigger(p, q, par, ev, cfg)
            ):
                for x in extra_views(path, cfg, int(p.argmax())):
                    u, v, _ = forward(x)
                    fs.append(u)
                    cs.append(v)
                    n += 1
            counts.append(n)
            times.append(1000 * (time.perf_counter() - start))
    ms = torch.tensor(times)
    import psutil

    info = psutil.Process().memory_info()
    perf = dict(
        cached_first_view=cached,
        actual_backbone_calls=sum(counts) - (len(counts) if cached else 0),
        trigger_rate=sum(i > 1 for i in counts) / len(counts),
        forwards=sum(counts),
        average_forwards=sum(counts) / len(counts),
        ms_median=float(ms.median() if len(ms) == 1 else ms.quantile(0.5)),
        ms_p95=float(ms.quantile(0.95)),
        total_ms=sum(times),
        rss_bytes=info.rss,
        peak_rss=getattr(info, "peak_wset", None),
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    return dict(
        f=torch.cat(fs),
        c=torch.cat(cs),
        y=torch.cat(ys),
        z=torch.cat(zs),
        counts=torch.tensor(counts),
        paths=paths,
        performance=perf,
        options=dict(cfg, parent_map=par.tolist()),
        evidence={k: torch.cat([a[k] for a in evidence]) for k in evidence[0]}
        if evidence
        else {},
    )


def first_view(out):
    i = out["counts"].cumsum(0) - out["counts"]
    return dict(out, f=out["f"][i], c=out["c"][i], counts=torch.ones_like(i))


@torch.no_grad()
def build_bank(model, rows, files, cfg, root, device):
    from torch.utils.data import DataLoader

    from .features import Packed, save_pt
    from .train import dataset32

    tr = rows["train"] + rows["extra_train"]
    data = dataset32(
        tr,
        model,
        root,
        dict(cfg, views=1),
        files["train"] + files["extra_train"],
        False,
        "bank_cache.json",
    )
    feats = []
    model.eval()
    for x, *_ in DataLoader(data, batch_size=cfg["batch"]):
        x = x.to(device)
        feats.append(
            model.embedding(x if isinstance(data, Packed) else model.extract(x)).cpu()
        )
    args = dict(
        x=torch.cat(feats),
        y=torch.tensor([i for _, i, _ in tr]),
        parents=model.parents.cpu(),
        paths=[p for p, *_ in tr],
        hashes=[h for _, _, h in files["train"] + files["extra_train"]],
        splits=["train"] * len(rows["train"])
        + ["extra_train"] * len(rows["extra_train"]),
        k=cfg["prototypes"],
    )
    model.bank = Bank(**args)
    save_pt(args, root / "bank.pt")
