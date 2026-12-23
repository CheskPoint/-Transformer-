from pathlib import Path
import csv, requests, hashlib, json, io, time, datetime
from PIL import Image

s = requests.Session()


def rows(segment):
    path = Path("metadata") / Path(segment).name
    if not path.exists():
        r = s.get("https://storage.googleapis.com/openimages/" + segment, timeout=45)
        r.raise_for_status()
        path.write_bytes(r.content)
    return csv.reader(path.open(encoding="utf8"))


labels = dict(rows("v5/class-descriptions-boxable.csv"))
images = {
    r[0]: r for r in rows("2018_04/validation/validation-images-with-rotation.csv")
}
print(next(iter(images.values())))
ids = {
    "Banana": 6,
    "Lemon": 8,
    "Mango": 10,
    "Watermelon": 14,
    "Orange": 16,
    "Pineapple": 23,
    "Pomegranate": 25,
    "Carrot": 62,
    "Cucumber": 63,
    "Zucchini": 80,
    "Asparagus": 59,
    "Grape": -1,
    "Strawberry": -1,
    "Broccoli": -1,
    "Peach": 19,
    "Avocado": 5,
    "Eggplant": 60,
    "Grapefruit": -1,
    "Cabbage": 61,
    "Bell pepper": -2,
    "Garlic": 64,
    "Pear": -2,
    "Kiwi": 7,
    "Papaya": 17,
    "Plum": 24,
}
bb = rows("v5/validation-annotations-bbox.csv")
next(bb)
choices = {}
for row in bb:
    k, _, l, _, x1, x2, y1, y2, *_ = row
    area = (float(x2) - float(x1)) * (float(y2) - float(y1))
    if labels[l] in ids and area > 0.08 and k in images:
        choices[k] = max(choices.get(k, (0, "")), (area, labels[l]))
from collections import Counter

print(Counter(x[1] for x in choices.values()))
if choices:
    print(images[next(iter(choices))])
