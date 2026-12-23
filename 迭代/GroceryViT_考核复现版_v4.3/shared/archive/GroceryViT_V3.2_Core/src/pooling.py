import torch
from torch import nn
from torch.nn import functional as F


class MultiQueryAttentionPool(nn.Module):
    def __init__(self, d, m=4, heads=4, position=False):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, m, d) * 0.02)
        self.layer = nn.MultiheadAttention(d, heads, batch_first=True)
        self.pos = nn.Linear(2, d) if position else None
        self.merge = nn.Linear(m * d, d)

    def forward(self, x, mask=None):
        if mask is not None and mask.all(1).any():
            raise ValueError("all padding")
        keys = x
        if self.pos is not None:
            n = int(x.shape[1] ** 0.5)
            if n * n != x.shape[1]:
                raise ValueError("square grid required")
            v = torch.linspace(-1, 1, n, device=x.device)
            keys = x + self.pos(
                torch.stack(torch.meshgrid(v, v, indexing="ij"), -1).reshape(-1, 2)
            )
        local, self.maps = self.layer(
            self.queries.expand(len(x), -1, -1), keys, x, key_padding_mask=mask
        )
        return self.merge(local.flatten(1))

    def diversity(self):
        a = F.normalize(self.maps, dim=-1)
        eye = torch.eye(a.size(1), device=a.device)
        return (a @ a.transpose(1, 2) - eye).square().mean()

    def visualize(self, path):
        from PIL import Image

        a = self.maps[0].detach().cpu()
        n = int(a.size(1) ** 0.5)
        img = (a / a.amax(1, keepdim=True).clamp_min(1e-12) * 255).byte().reshape(-1, n)
        Image.fromarray(img.numpy()).resize((224, 224 * len(a))).save(path)


class Projection(nn.Module):
    def __init__(self, d, width, drop, residual):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, width),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(width, d),
        )
        self.skip = residual

    def forward(self, x):
        return self.net(x) + (x if self.skip else 0)
