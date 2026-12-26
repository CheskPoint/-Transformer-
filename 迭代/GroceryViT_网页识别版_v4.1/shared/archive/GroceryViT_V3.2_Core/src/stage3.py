"""Stage 3 operates only on the frozen F42 embedding after its learned LayerNorm."""

import copy
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .config import config
from .losses import Cosine, training_loss
from .model import Grocery, joint_log
from .pooling import Projection
from .train import scheduled_adamw

NAMES = ("Linear", "Cosine", "Sibling", "Projection", "Projection-Sibling")
ROOT = Path(__file__).resolve().parents[1] / "configs"


def settings(name, seed=42):
    if name not in NAMES or seed not in (42, 43, 44):
        raise ValueError("S3 variant/seed")
    c = json.loads(
        (ROOT / "stage3" / f"S3-{name}.json").read_text(encoding="utf-8-sig")
    )
    if c.pop("stage3_fine_only") is not True:
        raise ValueError("fine branch only")
    allowed = {
        "fine_head",
        "sibling",
        "sibling_margin",
        "scale",
        "bottleneck",
        "dropout",
        "aux",
        "batch",
        "epochs",
        "patience",
        "warmup",
        "clip",
        "head_lr",
        "weight_decay",
        "seed",
    }
    if set(c) != allowed:
        raise ValueError("Invalid S3 fields " + str(set(c) ^ allowed))
    if c["seed"] != 42:
        raise ValueError("Use the seed option for repeat runs")
    c["seed"] = seed
    cfg = config(ROOT / "V32-Base.json", **c)
    validate(cfg, name)
    return cfg


def validate(c, name):
    projected = name.startswith("Projection")
    if (
        c["fine_head"] != ("linear" if name == "Linear" else "cosine")
        or c["bottleneck"] != (256 if projected else 0)
        or c["dropout"] != (0.1 if projected else 0)
        or c["sibling"] != (0.25 if name.endswith("Sibling") else 0)
        or c["sibling_margin"] != 0.2
        or c["scale"] != 32
        or c["aux"] != 0.5
        or c["mix"] != "none"
        or c["mixup"]
        or c["supcon"]
        or c["rank"]
        or c["ema"]
        or c["unfreeze"]
        or c["pool"] != "mean"
        or not c["cache"]
        or c["views"] != 1
        or c["branch"] != "classifier_only"
        or c["tta"] != "single_view"
        or c["calibration"] != "grid"
        or c["coarse_head"] != "linear"
        or c["mode"] != "hier"
        or c["smooth"]
        or c["projection"]
        or c["size"] != 518
        or c["aspect"] != "resize"
        or c["singleton"]
        or c["utility"]
    ):
        raise ValueError("Unsupported stage 3 combination")


class FineBranch(nn.Module):
    # No shared module references or trainable parameters on the coarse path.
    mode = "hier"
    legacy_floor = False
    smooth = 0.0
    loss = Grocery.loss

    def __init__(self, par, cfg, d=768):
        super().__init__()
        self.register_buffer("parents", par.clone())
        self.aux = cfg["aux"]
        self.projected = bool(cfg["bottleneck"])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["seed"])
            weights = torch.randn(len(par), d) * 0.02
            self.fine = (
                nn.Linear(d, len(par))
                if cfg["fine_head"] == "linear"
                else Cosine(d,len(par),cfg['scale'],cfg['centers'] if cfg['fine_head']=='arc' else 1)
            )
            with torch.no_grad():
                if cfg["fine_head"]=="arc":
                    self.fine.weight[:,0].copy_(weights)
                else:self.fine.weight.copy_(weights.view_as(self.fine.weight))
                if isinstance(self.fine, nn.Linear):
                    self.fine.bias.zero_()
            self.project = nn.Identity()
            if self.projected:
                self.project = Projection(d, cfg["bottleneck"], cfg["dropout"], True)
                nn.init.normal_(self.project.net[-1].weight, std=1e-4)
                nn.init.zeros_(self.project.net[-1].bias)

    def embedding(self, h):
        z = self.project(h.detach())
        return F.normalize(z) if self.projected else z

    def forward(self, h):
        return self.fine(self.embedding(h))


def norm_stats(x):
    a = x.detach().norm(dim=-1).flatten()
    return dict(
        mean=float(a.mean()),
        std=float(a.std(unbiased=False)),
        min=float(a.min()),
        max=float(a.max()),
    )


@torch.no_grad()
def score(head, data):
    h, c, y = data
    head.eval()
    f = head(h)
    accuracy = float((joint_log(f, c, head.parents).argmax(1) == y).float().mean())
    return accuracy, float(head.loss(f, c, y, head.parents[y]))


def fit_head(head, train, val, cfg):
    h, coarse, y = train
    if any(x.requires_grad for x in (h, coarse, *val[:2])):
        raise ValueError("cached tensors must be detached")
    opt, sch = scheduled_adamw(
        [{"params": head.parameters(), "lr": cfg["head_lr"]}], cfg
    )
    gen = torch.Generator().manual_seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    best = -1
    rows = []
    for epoch in range(1, cfg["epochs"] + 1):
        head.train()
        start = perf_counter()
        total = 0.0
        gradients = []
        for idx in torch.randperm(len(y), generator=gen).split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            z = head.embedding(h[idx])
            if cfg.get("local_mix", 0):
                from .local_pool import mix_loss
                loss = mix_loss(head, z, coarse[idx], y[idx], cfg["local_mix"])
            else:
                f = head.fine(z)
                loss, _ = training_loss(
                    head, z, f, coarse[idx], y[idx], head.parents[y[idx]], cfg
                )
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                head.parameters(), cfg["clip"], error_if_nonfinite=True
            )
            gradients.append(float(norm))
            opt.step()
            total += float(loss.detach()) * len(idx)
        t = perf_counter()
        tr, train_loss = score(head, train)
        v = perf_counter()
        va, val_loss = score(head, val)
        end = perf_counter()
        rows.append(
            dict(
                epoch=epoch,
                lr=opt.param_groups[0]["lr"],
                objective=total / len(y),
                train_loss=train_loss,
                val_loss=val_loss,
                train_acc=tr,
                val_acc=va,
                gap=tr - va,
                train_s=t - start,
                train_eval_s=v - t,
                val_s=end - v,
                weight_norm=norm_stats(head.fine.weight)["mean"],
            )
        )
        if "local_pool" in cfg:
            rows[-1].update(grad_mean=sum(gradients)/len(gradients),
                            grad_max=max(gradients),
                            clip_fraction=sum(g>cfg["clip"] for g in gradients)/len(gradients))
            print(f"{epoch} train={tr:.4f} val={va:.4f} peak_grad={max(gradients):.3f} {end-start:.2f}s",flush=True)
        if va > best:
            best = va
            best_epoch = epoch
            state = copy.deepcopy(head.state_dict())
        sch.step()
        if cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
            break
    head.load_state_dict(state)
    head.eval()
    return rows, best_epoch
