"""Compatibility probes use real official val rows only, never as independent evidence."""

import shutil
from pathlib import Path

import pytest
import torch

import stage5 as s


@pytest.fixture(scope="module")
def engine():
    torch.set_num_threads(4)
    return s.Engine(s.verify_lock())


def dev(index):
    example = s.rows(s.ROOT / "Report/repeat_errors.csv")[index]
    y, _z, h = s.read(s.BASE / "manifest.json")["val"][index]
    assert s.sha(Path(example["path"])) == h
    return {
        "split": "val",
        "y": y,
        "hash": h,
        "true_label": example["truth"],
        "file": example["path"],
    }


@torch.inference_mode()
def test_original_predictions(engine):
    baseline = s.load(s.BASE / "val_logits.pt")
    errors = []
    for i in (51, 69, 191):
        x = s.dataset(engine, [dev(i)])[0][0][None]
        h, c = engine.forward(x)
        q0 = None
        for spec in engine.lock["candidates"]:
            logits = engine.logits(h, c, spec)
            for mode, t in spec["temperatures"].items():
                p, q = s.probs(logits, engine.par, spec, t)
                if q0 is None:
                    q0 = q
                assert torch.equal(q, q0)
                if spec["model"] == "F42":
                    expected = s.joint_log(
                        baseline["f"][i : i + 1].double(),
                        baseline["c"][i : i + 1].double(),
                        engine.par,
                        *t,
                    ).exp()
                else:
                    folder = (
                        s.ROOT
                        / str(spec["seed"])
                        / (
                            "Experts-SingleAttention/Melon-1.0"
                            if "expert" in spec
                            else s.SA
                        )
                    )
                    ref = s.load(
                        folder
                        / ("grid" if mode == "dev_grid" else mode)
                        / "predictions.pt"
                    )
                    expected = ref["p"][i : i + 1]
                torch.testing.assert_close(p, expected, rtol=1e-4, atol=2e-5)
                errors.append(float((p - expected).abs().max()))
    print("probability checks", len(errors), "max abs", max(errors))


def test_cpu_metrics(engine):
    # Exercise separate CPU timing and reporting on one real frame. Discard outputs.
    result, preds = s.evaluate(engine, [dev(58)], {})
    assert len(result) == len(preds) == 21 and len(s.averages(result)) == 9
    assert all(row["cpu_fixed_mean_ms"] > 0 for row in result)
    assert len({row["coverage"] for row in result}) == 1
    assert all(row["fine_correct_coverage"] <= row["coverage"] for row in result)


def test_no_holdout_fit(engine):
    with pytest.raises(ValueError, match="calibration only"):
        s.calibrate(engine, [dev(51)])


def test_temperature_search_function(engine):
    # Unit probe, no target fit persisted. Source remains official validation.
    r = dev(52)
    temps = s.calibrate(engine, [dict(r, split="calibration")])
    assert len(temps) == 7 and all(t[0] in s.GRID and t[1] == 1 for t in temps.values())


def test_reject_historical_copy(tmp_path, engine):
    r = dev(51)
    source = Path(r["file"])
    shutil.copyfile(source, tmp_path / source.name)
    row = dict.fromkeys(s.HEADER, "")
    row.update(
        path=source.name,
        fine_id="11",
        true_label=r["true_label"],
        split="extra_test",
        entity=source.stem,
        batch=source.parent.name,
        verified="1",
        source="val",
    )
    f = tmp_path / "manifest.csv"
    s.csvrows(f, [row])
    with pytest.raises(ValueError, match="historical image"):
        s.validate_data(f, engine.lock)


def test_refuse_empty_data(tmp_path, engine):
    f = tmp_path / "header.csv"
    s.csvrows(f, [], s.HEADER)
    with pytest.raises(ValueError, match="empty"):
        s.validate_data(f, engine.lock)


def test_tampering(tmp_path, monkeypatch):
    lock = tmp_path / "candidates.json"
    shutil.copyfile(s.LOCK, lock)
    shutil.copyfile(s.LOCK.with_suffix(".sha256"), lock.with_suffix(".sha256"))
    monkeypatch.setattr(s, "LOCK", lock)
    with lock.open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="modified"):
        s.verify_lock()


@pytest.mark.parametrize("field", ["entity", "batch"])
def test_previous_partition_conflict(engine, tmp_path, monkeypatch, field):
    r = dev(51)
    source = Path(r["file"])
    shutil.copyfile(source, tmp_path / source.name)
    monkeypatch.setattr(s, "HOME", tmp_path)
    row = dict.fromkeys(s.HEADER, "")
    row.update(
        path=source.name,
        fine_id="11",
        true_label=r["true_label"],
        split="extra_test",
        entity=source.stem,
        batch=source.parent.name,
        verified="1",
        source="val",
    )
    key = s.digest([field, row[field].casefold()])
    s.save(tmp_path / "partitions" / "guard.json", {key: "calibration"})
    s.csvrows(tmp_path / "manifest.csv", [row])
    with pytest.raises(ValueError, match="leaking " + field):
        s.validate_data(tmp_path / "manifest.csv", engine.lock)


def test_protocol_edit(tmp_path):
    manifest = s.HOME / "field" / "collection.csv"
    s.save(
        tmp_path / "protocol.json",
        {
            "manifest": s.sha(manifest),
            "data": s.digest([]),
            "candidates": s.sha(s.LOCK),
        },
    )
    s.save(tmp_path / "protocol_hash.json", s.sha(tmp_path / "protocol.json"))
    s.protocol(manifest, [], tmp_path)
    with (tmp_path / "protocol.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="protocol changed"):
        s.protocol(manifest, [], tmp_path)
