import torch
from torch import nn
from torch.nn import functional as F

from .model import aggregate


class Cosine(nn.Module):
    def __init__(self, d, n, scale=32, k=1):
        super().__init__()
        self.in_features = d
        self.scale = scale
        self.weight = nn.Parameter(torch.randn(n, k, d) * 0.02)

    def forward(self, x):
        return self.scale * (
            F.normalize(x) @ F.normalize(self.weight, dim=-1).flatten(0, 1).T
        ).view(len(x), *self.weight.shape[:2]).amax(2)


def arc(logits, y, scale, margin):
    pos = (logits.gather(1, y[:, None]) / scale).clamp(-1 + 1e-6, 1 - 1e-6)
    angle = pos.acos() + margin
    return logits.scatter(1, y[:, None], angle.clamp_max(torch.pi).cos() * scale)


def sibling(cos, y, par, m):
    mask = (par[None, :] == par[y, None]).scatter(1, y[:, None], False)
    valid = mask.any(1)
    neg = cos.masked_fill(~mask, -2.0).amax(1)
    return (
        (m + neg - cos.gather(1, y[:, None]).flatten()).relu() * valid
    ).sum() / valid.sum().clamp_min(1)


def contrast(h, y, par, temp=0.1, hard=2.0):
    h = F.normalize(h)
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
    same = y[:, None] == y
    positive = same & ~eye
    valid = positive.any(1)
    if not valid.any():
        return h.sum() * 0
    difficult = (par[y, None] == par[y]) & ~same
    a = h @ h.T / temp
    den = (
        (a + torch.where(difficult, hard, 1.0).log())
        .masked_fill(eye, -torch.inf)
        .logsumexp(1)
    )
    return (den - (a * positive).sum(1) / positive.sum(1).clamp_min(1))[valid].mean()


def cutmix(x, y, par, nc, alpha):
    b, _, h, w = x.shape
    perm = torch.randperm(b, device=x.device)
    frac = min(0.25, float(torch.distributions.Beta(alpha, alpha).sample())) ** 0.5
    i, j = int(torch.randint(h, ())), int(torch.randint(w, ()))
    a, c = max(0, i - int(h * frac / 2)), min(h, i + int(h * frac / 2))
    l, r = max(0, j - int(w * frac / 2)), min(w, j + int(w * frac / 2))
    result = x.clone()
    result[:, :, a:c, l:r] = x[perm, :, a:c, l:r]
    frac = (c - a) * (r - l) / (h * w)
    t = F.one_hot(y, len(par)).float()
    t = t * (1 - frac) + t[perm] * frac
    return result, t, aggregate(t, par, nc)


def training_loss(model, h, f, c, y, z, cfg):
    raw = f
    if cfg["fine_head"] == "arc":
        f = arc(f, y, cfg["scale"], cfg["angle"])
    losses = model.loss(f, c, y, z, "none")
    loss = losses.mean()
    if cfg["sibling"]:
        loss = loss + cfg["sibling"] * sibling(
            raw / cfg["scale"], y, model.parents, cfg["sibling_margin"]
        )
    if cfg["supcon"]:
        loss = loss + cfg["supcon"] * contrast(h, y, model.parents)
    if cfg["diversity"]:
        loss = loss + cfg["diversity"] * model.multi.diversity()
    return loss, losses
