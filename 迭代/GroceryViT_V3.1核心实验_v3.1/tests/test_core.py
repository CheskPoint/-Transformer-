import torch

from src.model import MHSA, Grocery, aggregate, decide, probabilities


def test_hierarchy():
    torch.manual_seed(0)
    par = torch.tensor([0, 0, 1, 2, 2])
    f = torch.randn(7, 5, requires_grad=True)
    c = torch.randn(7, 3, requires_grad=True)
    p, q = probabilities(f, c, par, 3, "hier", 1.4, 0.8)
    torch.testing.assert_close(p.sum(1), torch.ones(7))
    torch.testing.assert_close(aggregate(p, par, 3), q)
    (-p[:, 0].log().mean()).backward()
    assert f.grad is not None and c.grad is not None


def test_decision():
    par = torch.tensor([0, 0, 1])
    p = torch.tensor([[0.8, 0.1, 0.1], [0.5, 0.1, 0.4], [0.4, 0.3, 0.3]])
    q = torch.tensor([[0.9, 0.1], [0.3, 0.7], [0.6, 0.4]])
    state, *_ = decide(p, q, par, 0.7, 0.7)
    assert state.tolist() == [2, 1, 0]


def test_mhsa():
    m = MHSA(12, 3)
    ref = torch.nn.MultiheadAttention(12, 3, batch_first=True, dropout=0)
    with torch.no_grad():
        ref.in_proj_weight.copy_(m.qkv.weight)
        ref.in_proj_bias.copy_(m.qkv.bias)
        ref.out_proj.weight.copy_(m.proj.weight)
        ref.out_proj.bias.copy_(m.proj.bias)
    x = torch.randn(2, 5, 12, requires_grad=True)
    y, a = m(x)
    r, b = ref(x, x, x, average_attn_weights=False)
    torch.testing.assert_close(y, r, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(a, b)
    y.sum().backward()
    assert x.grad is not None


def test_model_cpu():
    m = Grocery("resnet", "hier", [0, 0, 1], 2, 1, False)
    m.train()
    f, c = m(torch.randn(2, 3, 64, 64))
    loss = m.loss(f, c, torch.tensor([0, 2]), torch.tensor([0, 1]))
    loss.backward()
    assert m.fine.weight.grad is not None
    assert m.backbone.conv1.weight.grad is None
    assert m.backbone.layer4[0].conv1.weight.grad is not None
