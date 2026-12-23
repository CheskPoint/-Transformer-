import torch
from torch import nn


class ManualMHSA(nn.Module):
    """Independent self-attention implementation for the P2 teaching tests."""

    def __init__(self, embed_dim: int = 192, num_heads: int = 3):
        super().__init__()
        if embed_dim < 1 or num_heads < 1 or embed_dim % num_heads:
            raise ValueError("embed_dim must be positive and divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, _ = x.shape
        # [B, N, 3D] -> three tensors of shape [B, H, N, D/H].
        packed = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = torch.softmax(scores, dim=-1)  # Normalize over the N keys for each query.
        mixed = torch.matmul(weights, v).transpose(1, 2).reshape(batch, tokens, self.embed_dim)
        return self.out_proj(mixed), weights
