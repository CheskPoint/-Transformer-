import base64, csv, zipfile
from io import BytesIO
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from backend.app import app_for
from model_registry import service as ml
from scripts.vision_art import main as verify_art

API = "/api/v1"
DATA = ml.BASE.parent / "GroceryStoreDataset-master/dataset"


def example(model="M4_43", route="fine"):
    with (ml.BASE / f"results/p5/test/{model}.csv").open() as f:
        r = next(row for row in csv.DictReader(f) if row["S4_type"] == route)
    return (DATA / r["path"]).read_bytes(), r


def client(root):
    return TestClient(
        app_for(root), base_url="http://127.0.0.1", headers={"x-vision": "1"}
    )


def ticket(c):
    raw, _ = example()
    response = c.post(API + "/recognize", content=raw)
    assert response.status_code == 200, response.text
    return dict(response.json()["data"], image=base64.b64encode(raw).decode())


def test_catalog_matches():
    verify_art(True)
    assert len(ml.runs) == 15
    assert ml.default == "M4_43"


@pytest.mark.parametrize(
    "name,route",
    [
        ("M4_43", "reject"),
        ("M4_43", "coarse"),
        ("M4_43", "fine"),
        ("M5_42", "fine"),
        ("M1_42", "coarse"),
        ("M2_43", "coarse"),
        ("M3_44", "fine"),
    ],
)
def test_reference(name, route):
    raw, row = example(name, route)
    p = ml.infer(raw, name, 0, None)
    assert p["route"] == route
    assert p["mapping"] == ml.sha256_file(ml.LABEL)
    assert p["preprocess"] == ml.plan["preprocess"]
    assert not ml.load(name).training
    for level, k in [("fine", "f"), ("coarse", "c")]:
        assert p[level]["id"] == int(row["scaled_" + k])
        assert p[level]["score"] == pytest.approx(float(row["scaled_p" + k]), abs=2e-5)
    assert (p["coarse"]["logit"] is None) == (name[:2] not in ("M3", "M4"))


def test_failure_and_limits(tmp_path, monkeypatch):
    with client(tmp_path) as c:
        for bad, code in [(b"<svg/>", 422), (b"", 413), (b"x" * (ml.LIMIT + 1), 413)]:
            assert c.post(API + "/recognize", content=bad).status_code == code
        assert c.post(API + "/recognize?rotation=3", content=b"x").status_code == 422
        assert c.post(API + "/recognize?model=none", content=b"x").status_code == 404
        assert c.get(API + "/health", headers={"host": "other"}).status_code == 403
        assert (
            c.get(
                API + "/settings", headers={"origin": "https://example.org"}
            ).status_code
            == 403
        )
        assert c.delete(API + "/records").status_code == 422
        with ml.mutex:
            assert c.post(API + "/recognize", content=b"x").status_code == 429
        name = "M5_44"
        ml.load.cache_clear()
        monkeypatch.setitem(ml.runs[name], "directory", str(tmp_path))
        assert (
            c.post(API + "/recognize?model=" + name, content=example()[0]).status_code
            == 503
        )


def test_storage_and_restart(tmp_path):
    with client(tmp_path) as c:
        t = ticket(c)
        assert not list((tmp_path / "images").iterdir())
        assert c.get(API + "/records").json()["data"]["total"] == 0
        assert (
            c.post(
                API + "/records",
                json={**t, "result": {**t["result"], "route": "reject"}},
            ).status_code
            == 409
        )
        assert c.post(API + "/records", json=t).status_code == 201
        assert c.post(API + "/records", json=t).status_code == 409
        rid = t["result"]["id"]
        assert c.patch(API + "/records/" + rid, json={"note": "一份苹果"}).is_success
        assert c.post(
            API + "/records/" + rid + "/corrections", json={"product": 0}
        ).is_success
        assert c.post(API + "/favorites", json={"record": rid}).is_success
        assert c.post(API + "/favorites", json={"product": 0}).is_success
        t2 = ticket(c)
        assert c.post(API + "/records", json=t2).is_success
        assert len(list((tmp_path / "images").glob("*.bin"))) == 1
        cfg = c.get(API + "/settings").json()["data"]["value"]
        assert c.patch(
            API + "/settings", json=dict(cfg, font=24, images=False)
        ).is_success
        assert c.post(API + "/records", json=ticket(c)).is_success
        first = c.get(API + "/records?limit=1").json()["data"]
        assert first["total"] == 3 and first["items"][0]["asset"] is None
        assert (
            c.get(API + "/records?page=2&limit=1").json()["data"]["items"][0]["id"]
            == t2["result"]["id"]
        )
    with client(tmp_path) as c:
        assert c.get(API + "/settings").json()["data"]["value"]["font"] == 24
        assert c.get(API + "/records?old=true").json()["data"]["items"][0]["id"] == rid
        data = c.get(API + "/records?q=苹果&category=0&starred=true").json()["data"]
        assert data["total"] == 1 and data["items"][0]["correction"] == 0
        assert c.get(API + "/records?day=1900-01-01").json()["data"]["total"] == 0
        assert len(c.get(API + "/favorites").json()["data"]) == 2
        assert c.get(API + "/export?fmt=csv").content.startswith(b"\xef\xbb\xbf")
        assert c.delete(API + "/records/" + rid).json()["data"] == 1
        assert len(c.get(API + "/favorites").json()["data"]) == 1
        assert len(list((tmp_path / "images").glob("*.bin"))) == 1
        c.post(API + "/remove", json={"ids": [t2["result"]["id"]]})
        assert not list((tmp_path / "images").iterdir())
        assert c.get(API + "/records/" + rid).status_code == 404


def test_private(tmp_path):
    with client(tmp_path) as c:
        before = ticket(c)
        cfg = c.get(API + "/settings").json()["data"]["value"]
        res = c.patch(API + "/settings", json=dict(cfg, privacy=True, autoSave=True))
        assert not res.json()["data"]["autoSave"]
        assert not ticket(c)["signature"]
        assert c.post(API + "/records", json=before).status_code == 403
        assert not list((tmp_path / "images").iterdir())
        assert c.get(API + "/records").json()["data"]["total"] == 0


def test_backup_rollback(tmp_path):
    with client(tmp_path) as c:
        t = ticket(c)
        rid = t["result"]["id"]
        c.post(API + "/records", json=t)
        archive = c.post(API + "/backup").content
        c.patch(API + "/records/" + rid, json={"note": "新版"})
        bad = BytesIO(archive)
        with zipfile.ZipFile(bad, "a") as z:
            z.writestr("../outside", "no")
        for data in (bad.getvalue(), b"bad"):
            assert c.post(API + "/restore", content=data).status_code == 422
        with patch.object(c.app.state.store, "image", side_effect=OSError):
            assert c.post(API + "/restore", content=archive).status_code == 422
        assert c.get(API + "/records/" + rid).json()["data"]["note"] == "新版"
        assert c.post(API + "/restore", content=archive).is_success
        assert c.get(API + "/records/" + rid).json()["data"]["note"] == ""
        assert c.get(API + "/images/" + t["result"]["sha"]).content == example()[0]
        assert len(list((tmp_path / "exports").glob("before-*.zip"))) == 2
        assert not (tmp_path / "outside").exists()


def test_contrast():
    def luma(rgb):
        channels = [int(rgb[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        return sum(
            k * (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
            for k, v in zip([0.2126, 0.7152, 0.0722], channels)
        )

    for text, bg in [
        (t, b)
        for t in ("e9ecdf", "afbba9", "bbd39f", "e1b87d")
        for b in ("191d19", "242b23")
    ] + [("bbd39f", "1a2418")]:
        assert (luma(text) + 0.05) / (luma(bg) + 0.05) >= 4.5
