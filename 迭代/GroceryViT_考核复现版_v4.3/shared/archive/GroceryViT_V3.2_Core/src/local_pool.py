"""Stage 4. Index tensors address immutable train-then-val shards."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .pooling import MultiQueryAttentionPool
from .stage3 import FineBranch


class LocalHead(FineBranch):
    def __init__(self, parents, cfg, cache):
        d = cache.key["dim"]
        super().__init__(parents, cfg, 2 * d)
        self.cache = cache
        self.kind = cfg["local_pool"]
        self.smooth = cfg["smooth"]
        self.chunk = cfg["batch"]
        self.norm = nn.LayerNorm(2 * d)
        if self.kind in ("region2", "region3"):
            width = d * int(self.kind[-1]) ** 2
            self.reduce = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(), nn.Linear(256, d)
            )
        elif self.kind == "single":
            self.attention = nn.Linear(d, 1, bias=False)
        elif self.kind == "mq4":
            self.multi = MultiQueryAttentionPool(d, 4)
        elif self.kind != "mean":
            raise ValueError(self.kind)

    def pool_batch(self, idx):
        get = self.cache.get
        if self.kind == "mean":
            return get(idx, "mean")
        cls = get(idx, "cls")
        if self.kind.startswith("region"):
            local = self.reduce(get(idx, self.kind)[:, cls.size(1) :])
        else:
            patches = get(idx, "patches").float()
            mask = get(idx, "padding")
            if mask.all(1).any():
                raise ValueError("all padding")
            if self.kind == "single":
                weights = (
                    self.attention(patches).squeeze(-1).masked_fill(mask, -torch.inf)
                )
                local = (weights.softmax(1).unsqueeze(-1) * patches).sum(1)
            else:
                local = self.multi(patches, mask)
        return torch.cat([cls, local], 1)

    def embedding(self, idx):
        return torch.cat(
            [
                F.normalize(self.project(self.norm(self.pool_batch(b))))
                for b in idx.split(self.chunk)
            ]
        )


def mix_loss(head, z, c, y, beta):
    perm = torch.randperm(len(y))
    lam = torch.distributions.Beta(beta, beta).sample()
    target = F.one_hot(y, len(head.parents)).float()
    target = lam * target + (1 - lam) * target[perm]
    return head.loss(head.fine(lam * z + (1 - lam) * z[perm]), c, target, None)


def train_expert(z, y, par, parent, config):
    children = torch.where(par == parent)[0]
    rows = par[y] == parent
    labels = torch.searchsorted(children, y[rows])
    if labels.unique().numel() != len(children):
        raise ValueError("missing train class")
    x = z[rows].detach()
    model = nn.Linear(z.size(1), len(children))
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["decay"]
    )
    model.history = []
    for epoch in range(config["epochs"]):
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        model.history.append(dict(epoch=epoch+1,train_loss=float(loss.detach()),
                                  train_acc=float((logits.argmax(1)==labels).float().mean()),grad_norm=float(norm)))
        opt.step()
    return model.eval().requires_grad_(False)


@torch.no_grad()
def route(z, f, par, models, gap=None):
    # Decide once on uncalibrated within-family scores. No ground truth or hard parent.
    result = {}
    for parent, expert in models.items():
        probs = f[:, par == parent].softmax(1)
        top = probs.topk(2, 1).values
        use = (
            torch.ones(len(f), dtype=torch.bool)
            if gap is None
            else top[:, 0] - top[:, 1] <= gap
        )
        result[parent] = (use, expert(z[use]))
    return result


def fuse_experts(lp, c, par, t, routed, alpha):
    if alpha not in (0.25, 0.5, 1.0):
        raise ValueError("alpha")
    q = (c / t[1]).log_softmax(1)
    out = lp.clone()
    for parent, (use, scores) in routed.items():
        cols = torch.where(par == parent)[0]
        ids = torch.where(use)[0][:, None]
        expert = q[use, parent, None] + (scores.double() / t[0]).log_softmax(1)
        out[ids, cols] = (
            expert
            if alpha == 1
            else torch.logaddexp(
                lp[ids, cols] + math.log1p(-alpha), expert + math.log(alpha)
            )
        )
    return out
