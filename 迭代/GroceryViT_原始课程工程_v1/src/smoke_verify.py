import random

import numpy as np
import torch

from .checkpoint import restore_checkpoint, save_checkpoint
from .io_utils import write_csv, write_json
from .metrics import classification_metrics
from .smoke_data import loader
from .smoke_train import optimizer, step


def evaluate(directory, ds, output):
    y, z, fine, coarse, logits = output
    parents = torch.tensor(ds.labels["fine_to_coarse"])
    f, c = fine.argmax(1), coarse.argmax(1)
    consistent = parents[f] == c
    metrics = {"consistent": int(consistent.sum()), "n": len(y)}
    for level, truth, pred, n in (("fine", y, f, fine.size(1)), ("coarse", z, c, coarse.size(1))):
        metrics[level], matrix = classification_metrics(truth.numpy(), pred.numpy(), n)
        np.savetxt(directory / (level + "_confusion.csv"), matrix, fmt="%d", delimiter=",")
    rows = []
    for i, r in enumerate(ds.records):
        a, b = int(f[i]), int(c[i])
        rows.append(dict(sample_id=r["sample_id"], path=r["relative_path"], true_f=int(y[i]), true_c=int(z[i]),
                         pred_f=a, pred_c=b, parent=int(parents[a]), consistent=bool(consistent[i]),
                         fine=ds.labels["fine_classes"][a]["fine_name"],
                         coarse=ds.labels["coarse_classes"][b]["coarse_name"],
                         fine_score=float(fine[i,a]), coarse_score=float(coarse[i,b]),
                         error="correct_fine" if a == y[i] else "same_parent" if parents[a] == z[i] else "cross_parent",
                         logits=logits[i].tolist(), coarse_probs=coarse[i].tolist()))
    write_csv(directory / "predictions.csv", rows[0].keys(), rows)
    write_json(directory / "metrics.json", metrics)
    return rows


def equal_state(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal_state(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            equal_state(left, right)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


def rng_state():
    name, keys, pos, flag, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, flag, cached),
                torch=torch.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def continue_one(model, opt, ds, cfg, epoch):
    model.train()
    order = list(range(len(ds)))
    random.shuffle(order)
    subset = torch.utils.data.Subset(ds, order[:cfg["batch_size"]])
    batch = next(iter(loader(subset, cfg)))
    _, row = step(model, batch, torch.tensor(ds.labels["fine_to_coarse"]),
                  len(ds.labels["coarse_classes"]), cfg, opt)
    return dict(epoch=epoch+1, ids=batch["sample_id"], **row)


def verify_resume(directory, model, opt, identity, train, val, stats, outputs, rows):
    cfg = identity["config"]
    path = directory / "epoch1.pt"
    progress = dict(epoch=1, best_epoch=1, best_val_accuracy=stats["val"]["accuracy"],
                    steps=stats["train"]["batches"], rng=rng_state())
    save_checkpoint(path, model, identity=identity, progress=progress, optimizer=opt)
    torch.save(model.state_dict(), directory / "weights.pt")
    reference = continue_one(model, opt, train, cfg, 1)
    restored, saved = restore_checkpoint(path, train.labels, expected_identity=identity, device=torch.device("cpu"))
    resumed = optimizer(restored, cfg)
    resumed.load_state_dict(saved["optimizer"])
    equal_state(saved["progress"], progress)
    equal_state(restored.state_dict(), torch.load(directory / "weights.pt", weights_only=True))
    equal_state(resumed.state_dict(), saved["optimizer"])
    restored.eval()
    differences = {}
    with torch.no_grad():
        for n in (1, cfg["batch_size"]):
            b = next(iter(loader(val, dict(cfg, batch_size=n))))
            pred = restored(b["image"])
            logits = pred.fine_logits
            if pred.coarse_logits is not None:
                logits = torch.cat([logits, pred.coarse_logits], 1)
            ref = outputs[-1][:len(logits)]
            torch.testing.assert_close(logits, ref, atol=1e-5, rtol=1e-5)
            differences[str(n)] = (logits-ref).abs().max().item()
            if n == 1:
                write_json(directory / "single.json", dict(sample_id=b["sample_id"][0], path=b["relative_path"][0],
                           logits=logits[0].tolist(), pred_f=int(logits[0,:len(train.labels["fine_classes"])].argmax()),
                           batch_reference=rows[0]))
    restore_rng(saved["progress"]["rng"])
    equal_state(rng_state(), progress["rng"])
    actual = continue_one(restored, resumed, train, cfg, saved["progress"]["epoch"])
    assert reference == actual
    equal_state(model.state_dict(), restored.state_dict())
    equal_state(opt.state_dict(), resumed.state_dict())
    assert all(s["step"].item() == progress["steps"]+1 for s in resumed.state.values())
    write_json(directory / "resume.json", dict(epoch=1, best=progress["best_val_accuracy"], steps=progress["steps"],
               resumed_batch=actual, exact_model_optimizer_rng=True, reload_logits_max_abs=differences,
               checkpoint_bytes=path.stat().st_size, weights_bytes=(directory / "weights.pt").stat().st_size))
