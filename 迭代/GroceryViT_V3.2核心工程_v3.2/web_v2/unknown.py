"""Optional, separate controlled-background OOD stratum. No model calls."""

import subprocess as sp, os, hashlib, json, datetime, urllib.parse
from pathlib import Path

repo = Path(os.environ["TEMP"]) / "gv32-fruits-meta"


def git(*args):
    return sp.check_output(["git", "-C", str(repo), *args]).decode().strip()


rev = git("rev-parse", "HEAD")
base = "https://github.com/fruits-360/fruits-360-100x100"
assert "CC BY-SA 4.0" in git("show", "HEAD:LICENSE")
names = "Almonds|Apricot|Bean pod|Blackberry|Blueberry|Cactus fruit|Caju seed|Carambola|Cauliflower|Celery|Cherimoya|Cherry|Chestnut|Cocos|Corn|Dates|Fig|Gooseberry|Grape Blue|Guava|Hazelnut|Huckleberry|Kaki|Kohlrabi|Kumquats|Lychee|Mangostan|Mulberry|Nut Pecan|Peanut shell 1x|Pepino|Physalis|Pistachio|Pitahaya Red|Quince|Rambutan|Raspberry|Redcurrant|Salak|Strawberry|Tamarillo|Walnut|Cherry Sour|Grape White|Corn Husk|Cherry Rainier".split(
    "|"
)
files = {}
for name in names:
    folder = "Training/" + name + " 1"
    paths = git("ls-tree", "-r", "--name-only", "HEAD", "--", folder).splitlines()
    if paths:
        files[name] = paths[0]
import requests, time

session = requests.Session()
for i, (name, path) in enumerate(files.items()):
    url = base + "/blob/" + rev + "/" + urllib.parse.quote(path)

    pid = "fruit%03d" % i
    original = (
        "https://raw.githubusercontent.com/fruits-360/fruits-360-100x100/"
        + rev
        + "/"
        + urllib.parse.quote(path)
    )
    if Path("pool/" + pid + ".json").exists():
        continue
    time.sleep(0.5)
    r = session.get(original, timeout=20)
    r.raise_for_status()
    raw = r.content
    assert hashlib.sha1(
        b"blob " + str(len(raw)).encode() + bytes(1) + raw
    ).hexdigest() == git("rev-parse", "HEAD:" + path)
    item = dict(
        id=pid,
        query_no=90,
        suggested=-1,
        query=name,
        title=path,
        url=url,
        original=original,
        download=original,
        author="Mihai Oltean",
        credit=base + "/blob/" + rev + "/LICENSE",
        attribution="Fruits-360, Copyright (c) 2017-, Mihai Oltean",
        description="Controlled background. Unmodified file, git " + rev,
        license="CC BY-SA 4.0",
        license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        sha1_original=hashlib.sha1(raw).hexdigest(),
        sha256=hashlib.sha256(raw).hexdigest(),
        width=100,
        height=100,
        accessed=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    with Path("pool/" + pid + ".jpg").open("xb") as f:
        f.write(raw)
    with Path("pool/" + pid + ".json").open("x") as f:
        json.dump(item, f)
print(len(files), rev)
