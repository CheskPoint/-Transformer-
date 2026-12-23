from oi import *

counts = Counter()
seen = set()
for k, (area, name) in sorted(choices.items(), key=lambda a: -a[1][0]):
    if (
        name not in ("Grape", "Strawberry", "Broccoli")
        or name in ("Pear", "Grapefruit")
        or counts[name] >= (15 if name == "Bell pepper" else 16)
        or area < 0.08
    ):
        continue
    _, _, url, web, lic, prof, author, title, _, md5, _, rotation = images[k]
    if (
        not author
        or prof in seen
        or lic != "https://creativecommons.org/licenses/by/2.0/"
    ):
        continue
    key = "oi" + k
    dest = Path("pool/" + key + ".jpg")
    if dest.with_suffix(".json").exists():
        counts[name] += 1
        seen.add(prof)
        continue
    src = "https://open-images-dataset.s3.amazonaws.com/validation/" + k + ".jpg"
    try:
        time.sleep(0.3)
        r = s.get(src, timeout=15)
        if r.status_code in (403, 429):
            print(r.status_code)
            break
        r.raise_for_status()
        raw = r.content
        im = Image.open(io.BytesIO(raw))
        im.load()
        if min(im.size) < 200:
            continue
        record = dict(
            id=key,
            query_no=100 + list(ids).index(name),
            suggested=ids[name],
            query=name,
            title=title,
            url=web,
            original=url,
            download=src,
            author=author,
            credit=prof,
            attribution=author + " / Flickr via Open Images",
            description="Open Images validation human bbox "
            + name
            + " area "
            + str(area)
            + " original MD5 "
            + md5,
            license="CC BY 2.0",
            license_url=lic,
            sha1_original="md5:" + md5,
            sha256=hashlib.sha256(raw).hexdigest(),
            width=im.width,
            height=im.height,
            accessed=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
        dest.write_bytes(raw)
        dest.with_suffix(".json").write_text(json.dumps(record), encoding="utf8")
        counts[name] += 1
        seen.add(prof)
        print(key, name)
    except Exception as e:
        print(str(e)[:80])
print(counts)
