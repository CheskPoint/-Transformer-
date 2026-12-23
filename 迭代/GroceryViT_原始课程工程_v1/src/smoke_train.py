"""Instrumented CPU smoke epoch. Timings include loader, checks and AdamW."""
from time import perf_counter

import psutil
import torch
from torch.nn import functional as F

from .hierarchy import class_probabilities
from .losses import classification_loss
from .smoke_data import loader


def optimizer(model, cfg):
    groups = model.optim_groups(cfg["head_lr"], cfg["backbone_lr"])
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def step(model, batch, parents, nc, cfg, opt):
    y, z = batch["fine_idx"], batch["coarse_idx"]
    assert torch.equal(parents[y], z)
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    if "features" in batch:
        assert model.model_id not in ("M4", "M5")
        h = batch["features"]
    else:
        assert batch["image"].shape == (len(y), 3, 224, 224)
        h = model.extract_features(batch["image"])
    assert h.shape == (len(y), model.feature_dim)
    out = model.classify_features(h)
    assert out.fine_logits.shape == (len(y), len(parents))
    dual = model.model_id in ("M3", "M4")
    assert (out.coarse_logits is not None) == dual
    loss, parts = classification_loss(out, y, z, cfg["lambda_coarse"])
    assert torch.isfinite(loss)
    ref = F.nll_loss(out.fine_logits.detach().log_softmax(1), y)
    if dual:
        assert out.coarse_logits.shape == (len(y), nc)
        ref += cfg["lambda_coarse"] * F.nll_loss(out.coarse_logits.detach().log_softmax(1), z)
    torch.testing.assert_close(loss.detach(), ref)
    if opt is None:
        assert not torch.is_grad_enabled() and not loss.requires_grad
        assert not any(m.training for m in model.modules())
    else:
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, name
            else:
                assert p.grad is None, name
        opt.step()
    with torch.no_grad():
        fine, coarse = class_probabilities(out, parents, nc)
        logits = [out.fine_logits.detach()]
        if dual:
            logits.append(out.coarse_logits.detach())
        return (y, z, fine, coarse, torch.cat(logits, 1)), dict(
            n=len(y), loss=loss.item(), correct=int((fine.argmax(1) == y).sum()),
            **{k: v.item() for k, v in parts.items()})


def epoch(model, dataset, labels, cfg, opt=None):
    train = opt is not None
    model.train(train)
    if train:
        assert not model.backbone.training
        assert all(m.training for m in model.unfrozen_modules())
    parents = torch.tensor(labels["fine_to_coarse"])
    nc = len(labels["coarse_classes"])
    process = psutil.Process()
    rows, outputs, ids = [], [], []
    start = tick = perf_counter()
    with torch.set_grad_enabled(train):
        for b in loader(dataset, cfg):
            output, row = step(model, b, parents, nc, cfg, opt)
            outputs.append(output)
            ids.extend(b["sample_id"])
            rows.append(dict(batch=len(rows)+1, rss=process.memory_info().rss, **row))
            now = perf_counter()
            rows[-1]["seconds"] = now - tick
            tick = now
    stats = dict(seconds=perf_counter() - start, batches=len(rows), sampled_rss=max(r["rss"] for r in rows),
                 loss=sum(r["loss"] * r["n"] for r in rows) / len(dataset),
                 accuracy=sum(r["correct"] for r in rows) / len(dataset))
    return stats, rows, ids, tuple(torch.cat(x) for x in zip(*outputs))


def check_parameters(model, initial, opt, steps):
    changed = {}
    active = {k for k, p in model.named_parameters() if p.requires_grad}
    for name, value in model.state_dict().items():
        if name in active:
            delta = (value - initial[name]).abs().max().item()
            assert torch.isfinite(value).all() and delta > 0, name
            changed[name] = delta
        else:
            assert torch.equal(value, initial[name]), name
    assert len(opt.state) == len(active) and all(int(s["step"]) == steps for s in opt.state.values())
    return dict(updated_max_abs=changed, unchanged=len(initial)-len(active), steps=steps)
