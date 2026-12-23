"""Playwright acceptance. Refuse to mutate anything outside a dedicated test instance."""

from pathlib import Path
import os, sys, json, csv, subprocess, time, tempfile, urllib.request
from playwright.sync_api import sync_playwright, expect

BASE = Path(__file__).resolve().parents[1]
SHOTS = BASE / "docs/screens"
SAMPLE = (
    BASE.parent
    / "GroceryStoreDataset-master/dataset"
    / next(
        v["path"]
        for v in csv.DictReader((BASE / "results/p5/test/M4_43.csv").open())
        if v["S4_type"] == "fine"
    )
)
URL = "http://127.0.0.1:8876"


def run(root):
    root = root.resolve()
    assert root.parent == BASE / "storage" and root.name.startswith("e2e-")
    info = json.loads((root / "service.json").read_text())
    assert info["url"] == URL
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            channel="chrome", args=["--use-fake-device-for-media-stream"]
        )
        ctx = b.new_context(
            viewport={"width": 1440, "height": 960},
            accept_downloads=True,
            permissions=[],
        )
        ctx.add_init_script(path=BASE / "frontend/node_modules/axe-core/axe.min.js")
        page = ctx.new_page()
        audits = {}
        page.set_default_timeout(8000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )
        page.on("dialog", lambda d: d.accept())

        def btn(name):
            return page.get_by_role("button", name=name, exact=True)

        def goto(path):
            page.goto(URL + "/#/" + path)
            page.locator("main h1").first.wait_for()
            page.wait_for_timeout(400)

        def snap(name):
            page.wait_for_timeout(400)
            page.evaluate(
                "Promise.all(Array.from(document.images).map(i=>i.decode().catch(()=>{})))"
            )
            if page.locator(".toast").count():
                page.locator(".toast").wait_for(state="hidden")
            page.screenshot(path=SHOTS / (name + ".png"))
            assert page.evaluate(
                "document.documentElement.scrollWidth<=innerWidth+1"
            ), name
            issues = page.evaluate(
                """async()=> (await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}})).violations.map(v=>[v.id,v.nodes.map(n=>n.target)])"""
            )
            audits[name] = issues
            print("screen", name, "axe:", str(issues)[:160], flush=True)

        goto("")
        snap("home")
        goto("atlas")
        page.get_by_placeholder("输入中文或英文名").fill("Golden delicious")
        expect(page.locator(".atlas article")).to_have_count(1)
        page.locator(".atlas article a").first.click()
        btn("收藏商品").click()
        expect(btn("取消收藏")).to_be_visible()
        btn("取消收藏").click()
        expect(btn("收藏商品")).to_be_visible()
        goto("scan")
        btn("打开摄像头").click()
        expect(page.locator(".warning")).to_be_visible()
        page.locator("input[type=file]").set_input_files(str(SAMPLE))
        btn("开始识别").click()
        expect(btn("保存记录")).to_be_visible(timeout=30000)
        snap("result")
        btn("保存记录").click()
        page.get_by_text("已保存 · 查看记录", exact=False).click()
        expect(page.get_by_label("备注")).to_be_visible()
        page.reload()
        page.get_by_label("备注").fill("本机测试记录")
        btn("保存备注").click()
        expect(page.get_by_text("备注已保存")).to_be_visible()
        goto("journal")
        page.get_by_placeholder("商品、模型或备注").fill("本机测试记录")
        expect(page.locator(".entry")).to_have_count(1)
        page.locator(".entry a").click()
        btn("收藏记录").click()
        expect(btn("取消收藏")).to_be_visible()
        page.get_by_label("实际商品").select_option(index=2)
        btn("提交纠错").click()
        expect(page.get_by_text("已纠正为", exact=False)).to_be_visible()
        goto("stars")
        expect(page.locator(".entry")).to_have_count(1)
        goto("journal")
        with page.expect_download() as event:
            page.get_by_text("导出 JSON").click()
        saved = json.loads(event.value.path().read_text(encoding="utf8"))
        assert (
            len(saved) == 1
            and saved[0]["note"] == "本机测试记录"
            and saved[0]["correction"] == 1
        )
        sha = saved[0]["asset"]
        assert (root / "images" / (sha + ".bin")).read_bytes() == SAMPLE.read_bytes()
        goto("settings")
        with page.expect_download() as event:
            btn("备份 ZIP").click()
        backup = root / "test.zip"
        event.value.save_as(backup)
        btn("清空历史").click()
        expect(page.get_by_text("历史已清空")).to_be_visible()
        assert not (root / "images" / (sha + ".bin")).exists()
        page.locator("input[type=file]").set_input_files(str(backup))
        expect(page.get_by_text("已恢复。", exact=False)).to_be_visible()
        assert (root / "images" / (sha + ".bin")).read_bytes() == SAMPLE.read_bytes()
        goto("journal")
        page.locator(".entry a").click()
        expect(page.get_by_label("备注")).to_have_value("本机测试记录")
        page.get_by_text("重新识别").click()
        btn("保存记录").click()
        expect(page.get_by_text("已保存 · 查看记录", exact=False)).to_be_visible()
        goto("journal")
        expect(page.locator(".entry")).to_have_count(2)
        snap("journal")
        for item in page.locator(".entry input").all():
            item.check()
        page.get_by_text("删除选中 (2)").click()
        expect(page.locator(".entry")).to_have_count(0)
        goto("scan")
        data = page.evaluate_handle("""async () => {
         const blob=await (await fetch('/art/fine4.svg')).blob()
         const dt=new DataTransfer()
         dt.items.add(new File([blob],'bad.svg',{type:'image/svg+xml'}))
         return dt}""")
        page.locator(".frame").dispatch_event("drop", {"dataTransfer": data})
        expect(page.locator(".warning")).to_be_visible()
        import base64

        data = page.evaluate_handle(
            """b=>{const dt=new DataTransfer();dt.items.add(new File([Uint8Array.from(atob(b),c=>c.charCodeAt(0))],'sample.jpg',{type:'image/jpeg'}));return dt}""",
            base64.b64encode(SAMPLE.read_bytes()).decode(),
        )
        page.locator(".frame").dispatch_event("drop", {"dataTransfer": data})
        btn("旋转").click()
        btn("手动裁剪").click()
        page.get_by_label("宽", exact=True).fill("180")
        btn("应用裁剪").click()
        btn("开始识别").click()
        expect(btn("保存记录")).to_be_visible()
        btn("清除").click()
        ctx.grant_permissions(["camera"], origin=URL)
        btn("打开摄像头").click()
        expect(page.locator("video")).to_be_visible()
        for _ in range(100):
            if page.locator("video").evaluate("v=>v.videoWidth>0"):
                break
            page.wait_for_timeout(100)
        btn("拍照").click()
        expect(btn("开始识别")).to_be_visible()
        btn("清除").click()
        goto("settings")
        page.get_by_label("高对比度").check()
        page.get_by_label("隐私模式").check()
        btn("保存设置").click()
        expect(page.get_by_text("设置已保存")).to_be_visible()
        page.reload()
        expect(page.get_by_label("隐私模式")).to_be_checked()
        expect(page.locator("body")).to_have_class("high")
        goto("easy")
        page.locator("input[type=file]").set_input_files(str(SAMPLE))
        page.get_by_role("button", name="开始识别").focus()
        page.keyboard.press("Enter")
        expect(page.locator(".answer")).to_be_visible()
        expect(btn("保存记录")).to_have_count(0)
        assert not list((root / "images").glob("*"))
        goto("settings")
        page.get_by_label("高对比度").uncheck()
        page.get_by_label("隐私模式").uncheck()
        btn("保存设置").click()
        expect(page.get_by_text("设置已保存")).to_be_visible()
        page.get_by_label("保存方式").select_option(label="识别后自动保存")
        page.get_by_label("保留原图", exact=False).uncheck()
        page.get_by_label("字体大小", exact=False).fill("28")
        btn("保存设置").click()
        expect(page.get_by_text("设置已保存")).to_be_visible()
        page.set_viewport_size({"width": 360, "height": 800})
        goto("easy")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        page.locator("input[type=file]").set_input_files(str(SAMPLE))
        btn("开始识别").click()
        page.get_by_text("已保存 · 查看记录", exact=False).click()
        expect(page.get_by_text("仅保存了结果", exact=False)).to_be_visible()
        btn("删除记录").click()
        expect(page.locator("main h1")).to_have_text("识别足迹")
        goto("settings")
        page.get_by_label("保存方式").select_option(label="手动保存")
        page.get_by_label("保留原图", exact=False).check()
        page.get_by_label("字体大小", exact=False).fill("18")
        btn("保存设置").click()
        expect(page.get_by_text("设置已保存")).to_be_visible()
        page.set_viewport_size({"width": 1440, "height": 960})
        for mobile in [False, True]:
            if mobile:
                page.set_viewport_size({"width": 390, "height": 844})
            for path in [
                "",
                "atlas",
                "atlas/5",
                "scan",
                "stars",
                "easy",
                "study",
                "settings",
            ]:
                goto(path)
                if path == "study":
                    expect(page.locator("table")).to_be_visible()
                    btn("混淆矩阵").click()
                    page.get_by_label("实验模型与种子").select_option(label="M4_42")
                    expect(page.locator("figure").first).to_be_visible()
                    for tab in [
                        "训练与验证",
                        "损失",
                        "分级识别",
                        "校准",
                        "环境扰动",
                        "测试对比",
                    ]:
                        btn(tab).click()
                    with page.expect_download() as png:
                        btn("导出图表 PNG").click()
                    assert png.value.path().read_bytes().startswith(b"\x89PNG")
                    with page.expect_download() as js:
                        btn("下载实验 JSON").click()
                    assert (
                        json.loads(js.value.path().read_text(encoding="utf8"))["key"]
                        == "M4_42"
                    )
                snap(("mobile-" if mobile else "") + (path or "home").replace("/", "-"))
        (BASE / "docs/tests/axe.json").write_text(json.dumps(audits, indent=2))
        assert not any(audits.values()), audits
        assert not errors, errors
        print(
            "PASS Chrome",
            b.version,
            "desktop + mobile, upload/drop, camera fixture and denial, saved/restore, privacy, navigation, no console errors",
        )
        b.close()


def main():
    root = Path(tempfile.mkdtemp(prefix="e2e-", dir=BASE / "storage"))
    env = dict(os.environ, VISION_STORAGE=str(root), VISION_PORT="8876")
    cmd = [sys.executable, "start_app.py"]
    proc = subprocess.Popen(cmd + ["--no-browser"], env=env, cwd=BASE)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("test startup failed")
            try:
                with urllib.request.urlopen(URL + "/api/v1/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.5)
        run(root)
    finally:
        if (root / "service.json").exists():
            subprocess.run(cmd + ["stop"], env=env, cwd=BASE, check=True)
        proc.wait(timeout=30)


if __name__ == "__main__":
    main()
