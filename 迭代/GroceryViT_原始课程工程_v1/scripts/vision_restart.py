"""Run seed then verify against an isolated service on 8877, restarting between the two."""

import json, sys, base64
import urllib.request
from scripts.vision_browser import BASE, SAMPLE


def main():
    root = BASE / "storage" / "restart-check-01"
    service = json.loads((root / "service.json").read_text())
    assert service["url"] == "http://127.0.0.1:8877"
    expected = root / "expected.json"

    def api(path, method="GET", data=None):
        binary = isinstance(data, bytes)
        req = urllib.request.Request(
            service["url"] + "/api/v1/" + path,
            method=method,
            headers={
                "X-Vision": "1",
                "Content-Type": "image/jpeg" if binary else "application/json",
            },
            data=data if binary or data is None else json.dumps(data).encode(),
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            return (
                response.read()
                if path.startswith("images/")
                else json.load(response)["data"]
            )

    def exercise():
        if sys.argv[1] == "seed":
            assert not expected.exists()
            p = api("settings")["value"]
            api("settings", "PATCH", dict(p, font=22, reduce=True, autoSave=True))
            raw = SAMPLE.read_bytes()
            result = api("recognize", "POST", raw)
            rid = api(
                "records", "POST", dict(result, image=base64.b64encode(raw).decode())
            )
            api("favorites", "POST", dict(record=rid))
            api("records/" + rid, "PATCH", dict(note="跨进程复核"))
            expected.write_text(
                json.dumps(dict(pid=service["pid"], result=result["result"]))
            )
            print("Saved test data in process", service["pid"])
        else:
            before = json.loads(expected.read_text())
            assert before["pid"] != service["pid"]
            rid = before["result"]["id"]
            item = api("records/" + rid)
            assert item["note"] == "跨进程复核" and item["result"] == before["result"]
            assert api("images/" + item["asset"]) == SAMPLE.read_bytes()
            assert api("favorites")[0]["record"] == rid
            new = api("settings")["value"]
            assert new["font"] == 22 and new["autoSave"] and new["reduce"]
            print(
                "PASS after restart, process",
                service["pid"],
                "original image, prediction, note, favorite and settings identical",
            )

    exercise()


if __name__ == "__main__":
    main()
