import pytest
import torch
from torch import nn

from src.attention import ManualMHSA


@pytest.mark.parametrize(("tokens", "embed_dim"), [(5, 12), (197, 192)])
def test_mhsa_matches_torch_and_backpropagates(tokens, embed_dim):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    batch, heads = 2, 3
    manual = ManualMHSA(embed_dim, heads).eval()
    reference = nn.MultiheadAttention(embed_dim, heads, dropout=0, batch_first=True).eval()
    with torch.no_grad():
        reference.in_proj_weight.copy_(manual.qkv.weight)
        reference.in_proj_bias.copy_(manual.qkv.bias)
        reference.out_proj.load_state_dict(manual.out_proj.state_dict())

    x = torch.randn(batch, tokens, embed_dim, dtype=torch.float32, requires_grad=True)
    actual, weights = manual(x)
    with torch.no_grad():
        expected, ref_weights = reference(x, x, x, need_weights=True, average_attn_weights=False)
    assert actual.shape == (batch, tokens, embed_dim)
    assert weights.shape == (batch, heads, tokens, tokens)
    assert torch.isfinite(actual).all() and torch.isfinite(weights).all()
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones((batch, heads, tokens)), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-5, atol=1e-5)
    actual.square().mean().backward()
    for tensor in (x, *manual.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert torch.count_nonzero(tensor.grad) > 0
    output_diff = (actual.detach() - expected).abs().max().item()
    weight_diff = (weights.detach() - ref_weights).abs().max().item()
    print(f"MHSA shape={tuple(x.shape)} max_output_diff={output_diff:.9g} max_attention_diff={weight_diff:.9g} "
          "rtol=atol=1e-5")


def test_mhsa_rejects_nondivisible_heads():
    with pytest.raises(ValueError, match="divisible"):
        ManualMHSA(14, 3)
