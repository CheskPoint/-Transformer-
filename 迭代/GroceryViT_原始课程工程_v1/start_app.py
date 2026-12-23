"""Grocery Vision local launcher. Run with the project interpreter."""

from pathlib import Path
import json, os, secrets, socket, sys, threading, time, urllib.request, webbrowser, subprocess

BASE = Path(__file__).resolve().parent
os.chdir(BASE)
root = Path(os.environ.get("VISION_STORAGE", BASE / "storage")).resolve()
port = int(os.environ.get("VISION_PORT", "8795"))
url = f"http://127.0.0.1:{port}"
pid = root / "service.json"


def request(path, token=None):
    req = urllib.request.Request(
        url + "/api/v1/" + path,
        method="POST" if token else "GET",
        headers={"X-Vision": "1", "X-Stop": token or ""},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=3
    ) as res:
        return json.load(res)["data"]


def main():
    if "stop" in sys.argv:
        if not pid.exists():
            print("No local service registered.")
            return
        info = json.loads(pid.read_text())
        if info["url"] != url or request("health")["app"] != "GroceryVision":
            raise SystemExit("Service identity mismatch")
        request("stop", info["token"])
        for _ in range(100):
            if not pid.exists():
                print("Stopped.")
                return
            time.sleep(0.1)
        raise SystemExit("Waiting for shutdown. No process was forcibly killed.")
    if "check" in sys.argv:
        from scripts.vision_art import main as verify
        from model_registry import service as ml
        from backend.store import Store

        verify(True)
        for k, r in ml.runs.items():
            if (
                ml.sha256_file(BASE / r["directory"] / "weights.pt")
                != r["weights.pt_sha256"]
            ):
                raise SystemExit("Weight mismatch " + k)
        store = Store(root)
        with store.transaction() as db:
            store.check(db)
        ml.load(ml.default)
        if not (BASE / "frontend/dist/index.html").exists():
            raise SystemExit("Run npm ci and npm run build in frontend")
        print(
            "Database, 15 weight files, default model and frontend OK",
            ml.default,
            ml.device,
        )
        return
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            if (
                pid.exists()
                and json.loads(pid.read_text())["url"] == url
                and request("health")["app"] == "GroceryVision"
            ):
                print("Already running:", url)
                if "--no-browser" not in sys.argv:
                    webbrowser.open(url)
                return
            raise SystemExit(f"Port {port} is occupied. No process stopped.")
        if not (BASE / "frontend/dist/index.html").exists():
            import shutil

            npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
            if not npm:
                raise SystemExit("Install Node.js to build the frontend")
            for cmd in [["ci"], ["run", "build"]]:
                subprocess.run([npm, *cmd], cwd=BASE / "frontend", check=True)
        import uvicorn
        from backend.app import app_for

        token = secrets.token_hex(32)

        def stop():
            server.should_exit = True

        server = uvicorn.Server(
            uvicorn.Config(
                app_for(root, (token, stop)),
                host="127.0.0.1",
                port=port,
                access_log=False,
                log_level="warning",
                limit_concurrency=32,
                timeout_keep_alive=5,
            )
        )
        pid.write_text(json.dumps(dict(token=token, url=url, pid=os.getpid())))

        def ready():
            for _ in range(600):
                if server.started:
                    try:
                        state = request("health")
                        print("Grocery Vision", url, state, flush=True)
                        if "--no-browser" not in sys.argv:
                            webbrowser.open(url)
                        return
                    except OSError:
                        pass
                time.sleep(0.25)
            server.should_exit = True

        threading.Thread(target=ready, daemon=True).start()
        try:
            server.run(sockets=[sock])
        finally:
            if pid.exists() and json.loads(pid.read_text())["token"] == token:
                pid.unlink()


if __name__ == "__main__":
    main()
