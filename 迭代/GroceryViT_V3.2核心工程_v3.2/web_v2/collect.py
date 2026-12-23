"""Fetch candidate Commons renditions with per-file metadata. Never used for inference."""

import hashlib, json, sys, time, re, io
from pathlib import Path
from datetime import datetime, timezone
from bs4 import BeautifulSoup
from PIL import Image
import requests

Q = [
    (12, "Galia melon", 5),
    (11, "Cantaloupe", 14),
    (13, "Honeydew melon", 10),
    (14, "Watermelons", 11),
    (53, "Arla mild yoghurt", 5),
    (57, "Yoggi yoghurt", 5),
    (56, "Valio vanilla yoghurt", 4),
    (1, "Granny Smith apples", 9),
    (0, "Golden Delicious apples", 9),
    (2, "Pink Lady apples", 7),
    (21, "Conference pears", 6),
    (9, "Limes fruit", 9),
    (8, "Lemons", 10),
    (5, "Avocados", 10),
    (6, "Bananas", 10),
    (7, "Kiwifruit", 8),
    (10, "Mangoes", 10),
    (23, "Pineapples", 8),
    (25, "Pomegranates", 8),
    (62, "Carrots", 9),
    (63, "Cucumbers", 9),
    (60, "Eggplants", 8),
    (64, "Garlic bulbs", 7),
    (59, "Asparagus", 8),
    (70, "Orange bell pepper", 6),
    (71, "Red bell peppers", 7),
    (72, "Yellow bell peppers", 7),
    (69, "Green bell peppers", 7),
    (16, "Oranges fruit", 9),
    (27, "Satsuma mandarins", 6),
    (80, "Zucchini", 6),
    (65, "Ginger root", 6),
    (-1, "Strawberries", 9),
    (-1, "Blueberries", 7),
    (-1, "Broccoli", 8),
    (-1, "Cauliflower", 8),
    (-1, "Dragon fruit", 8),
    (-1, "Rambutan", 7),
    (-1, "Cherries fruit", 7),
    (-1, "Radishes", 7),
    (-1, "Grapes market", 8),
    (14, "Watermelon market", 7),
    (6, "Banana market", 7),
    (10, "Mango market", 7),
    (5, "Avocado market", 7),
    (71, "Bell peppers market", 7),
    (63, "Cucumbers market", 7),
    (8, "Lemons market", 7),
    (62, "Carrots market", 7),
]
S = requests.Session()
S.headers["User-Agent"] = (
    "GroceryViTResearch/3.2 (academic dataset audit; local course project) python-requests/2.32"
)


def get(url, **kw):
    for i in range(3):
        time.sleep(0.35)
        r = None
        try:
            r = S.get(url, timeout=18, **kw)
            if r.status_code == 429:
                time.sleep(max(10, int(r.headers.get("Retry-After", 30))))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 2 or (r is not None and r.status_code in (403, 404)):
                raise
            time.sleep(2)
    raise ValueError("rate")


def clean(x):
    if "<" not in x:
        return x.strip()
    return " ".join(BeautifulSoup(str(x), "html.parser").stripped_strings)


def collect(n, idx, term, count):
    md = Path(f"metadata/{n:02}.json")
    if not md.exists():
        p = dict(
            action="query",
            format="json",
            generator="search",
            gsrnamespace=6,
            gsrsearch=f'intitle:"{term}" filetype:bitmap',
            gsrlimit=45,
            prop="imageinfo",
            iiprop="url|extmetadata|size|sha1|timestamp",
            iiurlwidth=800,
        )
        obj = get("https://commons.wikimedia.org/w/api.php", params=p).json()
        if "error" in obj:
            raise ValueError(obj["error"])
        md.write_text(json.dumps(obj), encoding="utf8")
    pages = json.loads(md.read_text(encoding="utf8")).get("query", {}).get("pages", {})
    authors = set()
    got = 0
    for page in sorted(pages.values(), key=lambda p: p["index"]):
        if not page.get("imageinfo"):
            continue
        pid = page["pageid"]
        f = page["imageinfo"][0]
        meta = f["extmetadata"]
        field = lambda k: clean(meta.get(k, {}).get("value", ""))
        license = field("LicenseShortName")
        license_url = field("LicenseUrl")
        author = field("Artist")
        if (
            not author
            or len(author) > 220
            or author in authors
            or "unknown" in author.lower()
        ):
            continue
        if not (
            license.startswith(("CC BY ", "CC BY-SA ", "CC0"))
            and "creativecommons.org/" in license_url
        ):
            continue
        if min(f["width"], f["height"]) < 320 or not f["url"].split("?")[
            0
        ].lower().endswith((".jpg", ".jpeg")):
            continue
        if re.search(
            "plate |illustration|painting|drawing|flower|seedling|cake|soup|juice|jam |smoothie|cocktail|salad|logo|wine|ice cream|leaves|dried|sandwich|growing|festival|bread|pizza|tree |plantation|pie |dish|recipe|postcard|sculpture|cross.section|yogurt cake",
            page["title"],
            re.I,
        ):
            continue
        record = Path(f"pool/{pid}.json")
        dest = record.with_suffix(".jpg")
        if (
            record.exists()
            and json.loads(record.read_text(encoding="utf8"))["query_no"] != n
        ):
            continue
        if not record.exists():
            try:
                url = f.get("thumburl", f["url"])
                raw = get(url).content
                img = Image.open(io.BytesIO(raw))
                img.load()
                if min(img.size) < 210:
                    continue
                dest.write_bytes(raw)
                item = dict(
                    id=pid,
                    query_no=n,
                    suggested=idx,
                    query=term,
                    title=page["title"],
                    url=f["descriptionurl"],
                    original=f["url"],
                    download=url,
                    author=author,
                    credit=field("Credit")[:600],
                    attribution=field("Attribution"),
                    description=field("ImageDescription")[:700],
                    license=license,
                    license_url=license_url,
                    sha1_original=f["sha1"],
                    sha256=hashlib.sha256(raw).hexdigest(),
                    width=img.width,
                    height=img.height,
                    accessed=datetime.now(timezone.utc).isoformat(),
                )
                record.write_text(json.dumps(item, ensure_ascii=False), encoding="utf8")
            except Exception as exc:
                print("failed", pid, str(exc)[:80])
                continue
        authors.add(author)
        got += 1
        if got >= count:
            break
    print(n, term, len(pages), got, flush=True)


if __name__ == "__main__":
    for d in ("metadata", "pool"):
        Path(d).mkdir(exist_ok=True)
    for n, (idx, term, count) in enumerate(Q):
        if sys.argv[1:] and n < int(sys.argv[1]):
            continue
        try:
            collect(n, idx, term, count)
        except Exception as e:
            print(n, "error", str(e)[:110], flush=True)
