import copy

import torch
from torch import nn


class LowRank(nn.Module):
    def __init__(self, base, r, alpha, drop):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("timm attention must use Linear")
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, r, bias=False)
        self.up = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.mult = alpha / r
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.base(x) + self.up(self.down(self.drop(x))) * self.mult

    @torch.no_grad()
    def merged(self):
        layer = copy.deepcopy(self.base)
        layer.weight.add_(self.up.weight @ self.down.weight, alpha=self.mult)
        return layer


def attach(model, cfg):
    blocks = model.backbone.blocks
    if cfg["lora_blocks"] > len(blocks):
        raise ValueError("LoRA depth")
    for b in blocks[-cfg["lora_blocks"] :]:
        for key in ("qkv", "proj"):
            setattr(
                b.attn,
                key,
                LowRank(
                    getattr(b.attn, key),
                    cfg["rank"],
                    cfg["lora_alpha"],
                    cfg["lora_drop"],
                ),
            )


def merge(model):
    model.eval()
    for b in model.backbone.blocks:
        for key in ("qkv", "proj"):
            layer = getattr(b.attn, key)
            if isinstance(layer, LowRank):
                setattr(b.attn, key, layer.merged())
    return model


def adapter_state(model):
    return {
        k: v
        for k, v in model.state_dict().items()
        if not k.startswith("backbone.") or ".down." in k or ".up." in k
    }


def load_adapter(model, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state.keys() != adapter_state(model).keys() or not any(
        ".down." in k for k in state
    ):
        raise ValueError("adapter mismatch")
    model.load_state_dict(state, strict=False)


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        src = dict(model.named_parameters())
        for k, p in self.model.named_parameters():
            if src[k].requires_grad:
                p.lerp_(src[k], 1 - self.decay)
        for a, b in zip(self.model.buffers(), model.buffers()):
            a.copy_(b)
