import torch
from torch import nn
from torch.nn import functional as F


class MHSA(nn.Module):
    def __init__(self, d=192, heads=3):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.dk = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, n, 3, self.h, self.dk)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = (q @ k.transpose(-2, -1) / self.dk**0.5).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(b, n, d)), a


def aggregate(p, parents, nc):
    return p.new_zeros((len(p), nc)).scatter_add(1, parents.expand(len(p), -1), p)


MODELS = {
    "deit": "deit_tiny_patch16_224.fb_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
    "dinov2": "vit_small_patch14_dinov2.lvd142m",
}


def joint_log(f, c, parents, tf=1.0, tc=1.0):
    # Subtract each family's maximum before computing its normalizer.
    x = f / tf
    index = parents.expand_as(x)
    peak = torch.full_like(c, -torch.inf).scatter_reduce(1, index, x, "amax")
    x = x - peak.gather(1, index)
    sums = aggregate(x.exp(), parents, c.shape[1])
    return x + (F.log_softmax(c / tc, 1) - sums.log()).gather(1, index)


def probabilities(f, c, parents, nc, mode, tf=1.0, tc=1.0):
    if mode == "hier":
        return joint_log(f, c, parents, tf, tc).exp(), (c / tc).softmax(1)
    p = (f / tf).softmax(1)
    return p, aggregate(p, parents, nc) if c is None else (c / tc).softmax(1)


class Grocery(nn.Module):
    def __init__(
        self,
        arch,
        mode,
        parents,
        nc,
        unfreeze=2,
        pretrained=True,
        pool="cls",
        projection=0,
        dropout=0.0,
        smooth=0.0,
        aux=0.5,
        weights=None,
        legacy_floor=False,
        options=None,
    ):
        super().__init__()
        self.options = options or {}
        self.mode, self.arch, self.nc = mode, arch, nc
        self.legacy_floor = legacy_floor
        self.pool, self.smooth, self.aux = pool, smooth, aux
        if set(parents) != set(range(nc)):
            raise ValueError("父类映射不完整")
        self.register_buffer("parents", torch.tensor(parents, dtype=torch.long))
        if arch == "resnet":
            from torchvision.models import ResNet18_Weights, resnet18

            if pool != "cls" or weights:
                raise ValueError("旧 ResNet 仅支持 cls 和默认权重")
            self.backbone = resnet18(
                weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
            d = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            self.prefix = 0
        else:
            import timm

            kwargs = (
                {
                    "pretrained_cfg_overlay": {
                        "file": str(weights),
                        "hf_hub_id": None,
                        "url": None,
                    }
                }
                if weights
                else {}
            )
            if self.options.get("dynamic"):
                kwargs["dynamic_img_size"] = True
            self.backbone = timm.create_model(
                MODELS[arch], pretrained=pretrained, num_classes=0, **kwargs
            )
            d = self.backbone.num_features
            self.prefix = self.backbone.num_prefix_tokens
            if not self.prefix or self.backbone.cls_token is None:
                raise ValueError("缺少 CLS")
        self.dim = d
        self.attention = nn.Linear(d, 1, bias=False) if pool == "attention" else None
        width = d if pool == "cls" else d * 2
        self.norm = nn.Identity() if pool == "cls" else nn.LayerNorm(width)
        self.reduce = nn.Linear(width, projection) if projection else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.fine = nn.Linear(projection or width, len(parents))
        self.coarse = (
            nn.Linear(projection or width, nc)
            if mode not in ("single", "flat")
            else None
        )
        if options:
            from .losses import Cosine
            from .pooling import MultiQueryAttentionPool, Projection

            if pool == "multi":
                self.multi = MultiQueryAttentionPool(
                    d, options["queries"], options["heads"], options["position"]
                )
            if options["bottleneck"]:
                self.norm = nn.Identity()
                self.reduce = Projection(
                    width, options["bottleneck"], dropout, options["residual"]
                )
            for key, n in (("fine", len(parents)), ("coarse", nc)):
                kind = options[key + "_head"]
                if kind != "linear":
                    setattr(
                        self,
                        key,
                        Cosine(
                            projection or width,
                            n,
                            options["scale"],
                            options["centers"] if kind == "arc" else 1,
                        ),
                    )
        if self.options.get("rank"):
            from .adapters import attach

            attach(self, options)
        self.set_depth(unfreeze)

    def set_depth(self, n):
        blocks = (
            [getattr(self.backbone, "layer" + str(i)) for i in range(1, 5)]
            if self.arch == "resnet"
            else list(self.backbone.blocks)
        )
        if not 0 <= n <= len(blocks):
            raise ValueError("解冻层数越界")
        self.unfreeze = n
        self.open_layers = blocks[-n:] if n else []
        if n and self.arch != "resnet":
            self.open_layers.append(self.backbone.norm)
        self.backbone.requires_grad_(False)
        for layer in self.open_layers:
            layer.requires_grad_(True)
        if self.options.get("rank"):
            from .adapters import LowRank

            for m in self.backbone.modules():
                if isinstance(m, LowRank):
                    m.up.requires_grad_()
                    m.down.requires_grad_()
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if mode:
            if self.options.get("rank"):
                from .adapters import LowRank

                for m in self.backbone.modules():
                    if isinstance(m, LowRank):
                        m.drop.train()
            for layer in self.open_layers:
                layer.train()
        return self

    def extract(self, x):
        if self.arch == "resnet":
            return self.backbone(x)
        tokens = self.backbone.forward_features(x[:, :3])
        mask = None
        if x.size(1) == 4:
            mask = (
                F.max_pool2d(x[:, 3:], self.backbone.patch_embed.patch_size).flatten(1)
                == 0
            )
        if tokens.ndim != 3 or tokens.shape[1] <= self.prefix:
            raise ValueError("无有效 patch")
        if self.pool in ("attention", "multi"):
            if mask is not None:
                return torch.cat(
                    [tokens, F.pad(mask, (self.prefix, 0)).unsqueeze(-1).to(tokens)], 2
                )
            return tokens
        if self.pool == "cls":
            return tokens[:, 0]
        patches = tokens[:, self.prefix :]
        local = (
            patches.mean(1)
            if mask is None
            else (patches * (~mask[:, :, None])).sum(1)
            / (~mask).sum(1, keepdim=True).clamp_min(1)
        )
        return torch.cat([tokens[:, 0], local], 1)

    def embedding(self, h):
        if self.pool in ("attention", "multi"):
            mask = h[:, self.prefix :, -1].bool() if h.size(2) > self.dim else None
            h = h[:, :, : self.dim]
            patches = h[:, self.prefix :]
            if self.pool == "multi":
                local = self.multi(patches, mask)
            else:
                logits = self.attention(patches)
                if mask is not None:
                    logits = logits.masked_fill(mask[:, :, None], -torch.inf)
                local = (logits.softmax(1) * patches).sum(1)
            h = torch.cat([h[:, 0], local], 1)
        h = self.reduce(self.norm(h))
        return F.normalize(h) if self.options.get("normalize") else h

    def classify(self, h):
        h = self.dropout(self.embedding(h))
        return self.fine(h), self.coarse(h) if self.coarse is not None else None

    def forward(self, x):
        return self.classify(self.extract(x))

    def loss(self, f, c, y, z, reduction="mean"):
        if self.mode == "hier":
            lp = joint_log(f, c, self.parents)
            if self.legacy_floor:
                lp = lp.exp().clamp_min(1e-12).log()
            main = (
                -(lp * y).sum(1) if y.ndim == 2 else F.nll_loss(lp, y, reduction="none")
            )
            value = main + self.aux * F.cross_entropy(
                f, y, label_smoothing=self.smooth, reduction="none"
            )
        else:
            value = F.cross_entropy(f, y, reduction="none")
            if c is not None:
                value = value + self.aux * F.cross_entropy(
                    c, z, label_smoothing=self.smooth, reduction="none"
                )
        return value if reduction == "none" else value.mean()

    def probs(self, f, c, tf=1.0, tc=1.0):
        return probabilities(f, c, self.parents, self.nc, self.mode, tf, tc)


def decide(p, q, parents, tf, tc):
    # coarse first; fine candidate must agree with global top fine and coarse parent
    pf, fi = p.max(1)
    pc, ci = q.max(1)
    fine = (pf >= tf) & (pc >= tc) & (parents[fi] == ci)
    coarse = (pc >= tc) & ~fine
    state = torch.zeros_like(fi)
    state[coarse] = 1
    state[fine] = 2
    return state, fi, ci, pf, pc
