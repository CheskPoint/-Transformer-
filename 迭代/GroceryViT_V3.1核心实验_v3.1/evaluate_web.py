"""Read-only evaluation of three locked models on the fixed public image subset."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from main import read, locked_model, run_policy, report, selective, fuse, dump, sha, digest

root = Path(__file__).resolve().parent / "web_v1"
index = root / "web.csv"
runs = ["GLH-DINOv2-F42", "GLH-DINOv2-F1-Control-42", "GLH-DINOv2-F1-42"]


def evaluate(name):
    run = root.parent / "runs" / name
    dest = root / "results" / name / "web_test"
    model, ck, lock = locked_model(run, "cpu")
    meta = ck["meta"]
    original = read(run / "manifest.json")
    if digest(original) != ck["manifest"]:
        raise ValueError("Manifest mismatch")
    seen = {r[2] for k in ("train","val","test","extra_train") for r in original[k]}
    rows, samples = [], []
    with index.open(encoding="utf-8-sig", newline="") as file:
        for item in csv.DictReader(file):
            path = root / item["path"]
            h = sha(path)
            i = meta["fine_ids"].index(int(item["fine_id"]))
            j = meta["parents"][i]
            if (h in seen or h != item["sha256"] or item["split"] != "web_test"
                    or meta["fine_names"][i] != item["true_label"]):
                raise ValueError(path)
            seen.add(h)
            rows.append((str(path),i,j))
            samples.append([i,j,h])
    identity = dict(index=sha(index), lock=sha(run/"locked.json"))
    if dest.exists():
        if read(dest/"identity.json") != identity or read(dest/"manifest.json") != samples:
            raise ValueError("Different run or sample set")
        return
    print(name,len(rows),flush=True)
    out, values, records, args = run_policy(model,ck,lock,rows,"cpu",8)
    for rec,(p,i,j) in zip(records,rows):
        rec.update(path=Path(p).relative_to(root).as_posix(),
                   true_fine=meta["fine_names"][i],true_coarse=meta["coarse_names"][j])
    result = dict(raw=report(out,fuse(out,model,[1.,1.])), calibrated=report(out,values),
                  selective=selective(values,out,*args),performance=out["performance"])
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)/"output"
        folder.mkdir()
        dump(folder/"metrics.json",result)
        dump(folder/"manifest.json",samples)
        dump(folder/"identity.json",identity)
        with (folder/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as file:
            w = csv.DictWriter(file,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
        folder.rename(dest)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sha(index) != "8e49b457ea695e806d5ed64b8c480f9403653dc92f09b3268b20c9cfac0872c4":
        raise ValueError("Web v1 index changed")
    for name in runs:
        evaluate(name)
