"""Evaluate newly fitted local heads on the untouched official test split."""

from time import perf_counter
from types import SimpleNamespace

import torch
from tqdm import tqdm

import stage3 as s
from main import locked_model

from .eval import metrics
from .local_pool import LocalHead, fuse_experts, route
from .model import joint_log
from .spatial import listed, pack
from .views import Views


@torch.inference_mode()
def predict_batch(model, head, batch, key, expert=None, parent=None):
    tokens = model.backbone.forward_features(batch)
    packed = pack(tokens, key["prefix"], key["grid"], half=key["half"])
    head.cache = SimpleNamespace(get=lambda idx, name: packed[name][idx])
    z = head.embedding(torch.arange(len(batch)))
    f = head.fine(z)
    c = model.coarse(model.embedding(packed["mean"])).double()
    lp = joint_log(f.double(), c, model.parents)
    fine = {"SingleAttention": lp.exp()}
    if expert is not None:
        routed = route(z, f, model.parents, {parent: expert})
        fine["SingleAttention+Melon"] = fuse_experts(lp, c, model.parents, (1, 1), routed, 1.0).exp()
    return fine, c.softmax(1)


@torch.inference_mode()
def official_test(args, data):
    model, ck, base_lock = locked_model(args.f42_run, "cpu")
    cfg = s.read(args.base / "config.json")
    lock = s.read(args.base / "locked.json")
    key = s.read(args.cache / "key.json")
    weight = args.base / "best_head.pt"
    manifest = s.read(args.f42_run / "manifest.json")
    s.require(
        lock["head"] == s.sha(weight)
        and lock["config"] == s.digest(cfg)
        and lock["cache"] == s.digest(key)
        and cfg["f42_checkpoint_sha256"] == base_lock["checkpoint_sha256"]
        and ck["manifest"] == s.digest(manifest) == key["manifest"],
        "local head, F42, or dataset seal does not match",
    )
    parents, meta = model.parents, ck["meta"]
    head = LocalHead(parents, cfg, SimpleNamespace(key=key)).eval()
    head.load_state_dict(s.load(weight))
    expert = None
    parent = None
    if args.expert:
        spec = s.read(args.expert / "experts.json")
        expert_lock = s.read(args.expert / "Melon-1.0" / "locked.json")
        s.require(
            spec["base"] == str(args.base.resolve())
            and expert_lock["head"] == lock["head"]
            and expert_lock["config"] == lock["config"]
            and expert_lock["cache"] == lock["cache"]
            and spec["weights_sha256"]["Melon"] == s.sha(args.expert / "Melon.pt"),
            "Melon expert was fitted against a different local head",
        )
        parent = meta["coarse_names"].index("Melon")
        expert = torch.nn.Linear(2 * key["dim"], int((parents == parent).sum())).eval()
        expert.load_state_dict(s.load(args.expert / "Melon.pt"))

    rows = listed(data, meta, manifest, "test")
    s.require(len(rows) == 2485, "official test count")
    s.require(all(s.sha(path) == expected[2] for (path, _, _), expected in zip(rows, manifest["test"])),
              "official test image changed")
    opts = dict(s.read(s.BASE / "config.json"), aspect=key["aspect"])
    loader = torch.utils.data.DataLoader(Views(rows, opts), batch_size=4)
    fine = {"SingleAttention": []}
    if expert is not None:
        fine["SingleAttention+Melon"] = []
    coarse = []
    start = perf_counter()
    for batch, *_ in tqdm(loader, desc="Official local-model test"):
        p, q = predict_batch(model, head, batch, key, expert, parent)
        for name, prob in p.items():
            fine[name].append(prob)
        coarse.append(q)
    elapsed = perf_counter() - start
    y, z = (torch.tensor(values) for values in zip(*(row[1:] for row in rows)))
    q = torch.cat(coarse)
    for name, pieces in fine.items():
        p = torch.cat(pieces)
        dest = args.out / name
        dest.mkdir(parents=True, exist_ok=False)
        count = sum(parameter.numel() for parameter in model.parameters())
        count += sum(parameter.numel() for parameter in head.parameters())
        count -= sum(parameter.numel() for parameter in model.fine.parameters())
        if name.endswith("+Melon"):
            count += sum(parameter.numel() for parameter in expert.parameters())
        s.csvrows(dest / "predictions.csv", [
            dict(path=path, true_fine=meta["fine_names"][actual],
                 fine_candidate=meta["fine_names"][pred], fine_confidence=float(p[i, pred]))
            for i, ((path, actual, _), pred) in enumerate(zip(rows, p.argmax(1).tolist()))
        ])
        s.dump(dest / "metrics.json", dict(
            raw=dict(fine=metrics(y, p, p.size(1)), coarse=metrics(z, q, q.size(1))),
            performance=dict(parameters=count, seconds_shared=elapsed),
            n=len(rows),
        ))
