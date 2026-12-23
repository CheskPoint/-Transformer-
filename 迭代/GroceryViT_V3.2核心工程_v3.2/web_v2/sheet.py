import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps, ImageFont


def candidates():
    return sorted(
        [json.loads(p.read_text(encoding="utf8")) for p in Path("pool").glob("*.json")],
        key=lambda v: (v["query_no"], v["id"]),
    )


def sheet(a, b, name):
    rows = [r for r in candidates() if a <= r["query_no"] < b]
    if not rows:
        return
    photo = Image.new("RGB", (6 * 157, ((len(rows) + 5) // 6) * 132), "white")
    draw = ImageDraw.Draw(photo)
    for j, r in enumerate(rows):
        x = j % 6 * 157
        y = j // 6 * 132
        im = Image.open("pool/%s.jpg" % r["id"]).convert("RGB")
        photo.paste(ImageOps.contain(im, (155, 110)), (x, y))
        draw.text(
            (x, y + 110),
            str(j) + "  " + str(r["query_no"]) + " " + r["query"][:12],
            fill="black",
        )
        print(j, r["title"][5:61], r["author"][:18])
    photo.save(name + ".jpg", quality=90)
    Path(name + ".json").write_text(json.dumps([r["id"] for r in rows]))


if __name__ == "__main__":
    sheet(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
