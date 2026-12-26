import hashlib, hmac, json, re, secrets, threading, zipfile
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
from io import BytesIO
from alembic import command
from alembic.config import Config
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import create_engine, event, select, delete
from sqlalchemy.dialects.sqlite import insert
from backend.schema import (
    business,
    assets,
    records,
    categories,
    products,
    models,
    experiments,
    settings,
)
from model_registry.service import BASE, read, runs, default, decode


class Prefs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    font: int = Field(18, ge=16, le=28)
    contrast: bool = False
    reduce: bool = False
    speech: bool = True
    rate: float = Field(1, ge=0.5, le=2)
    voice: str = Field("", max_length=300)
    autoSpeak: bool = False
    autoSave: bool = False
    images: bool = True
    privacy: bool = False
    model: str = default


def now():
    return datetime.now(timezone.utc).isoformat()


def rows(db, table):
    return [dict(r) for r in db.execute(select(table)).mappings()]


def prefs(db):
    return db.scalar(select(settings.c.value))


def canonical(v):
    # JSON round trips through browser Number turn 1.0 into 1.
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: canonical(x) for k, x in v.items()}
    if isinstance(v, list):
        return [canonical(x) for x in v]
    return v


def stamp(secret, obj):
    return hmac.new(
        secret,
        json.dumps(
            canonical(obj), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
        "sha256",
    ).hexdigest()


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.images = self.root / "images"
        self.exports = self.root / "exports"
        for d in (self.images, self.exports):
            d.mkdir(parents=True, exist_ok=True)
        secret = self.root / "backup.key"
        if not secret.exists():
            secret.write_bytes(secrets.token_bytes(32))
        self.secret = secret.read_bytes()
        self.lock = threading.RLock()
        self.engine = create_engine(
            "sqlite:///" + (self.root / "vision.db").as_posix(),
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(self.engine, "connect")
        def setup(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA secure_delete=ON")

        with self.engine.begin() as db:
            cfg = Config()
            cfg.set_main_option("script_location", str(BASE / "backend/migrations"))
            cfg.attributes["connection"] = db
            command.upgrade(cfg, "head")
            catalog = read(BASE / "model_registry/catalog.json")
            for table in (categories, products):
                db.execute(insert(table).on_conflict_do_nothing(), catalog[table.name])
            for name, r in runs.items():
                db.execute(
                    insert(models)
                    .values(
                        id=name, weight=r["weights.pt_sha256"], epoch=r["best_epoch"]
                    )
                    .on_conflict_do_nothing()
                )
                db.execute(
                    insert(experiments)
                    .values(id=name, model=name, source=r["directory"])
                    .on_conflict_do_nothing()
                )
            db.execute(
                insert(settings)
                .values(id=1, value=Prefs().model_dump())
                .on_conflict_do_nothing()
            )
            self.check(db)
            self.gc(db)

    def check(self, db):
        if (
            db.exec_driver_sql("PRAGMA integrity_check").scalar() != "ok"
            or db.exec_driver_sql("PRAGMA foreign_key_check").first()
        ):
            raise ValueError("SQLite integrity error")
        for a in rows(db, assets):
            path = self.file(a["id"])
            if (
                not self.file(a["id"], True).exists()
                or path.name != a["path"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != a["id"]
            ):
                raise ValueError("asset integrity error")

    @contextmanager
    def transaction(self):
        with self.lock:
            try:
                with self.engine.begin() as db:
                    yield db
            finally:
                with self.engine.begin() as db:
                    self.gc(db)

    def file(self, key, thumb=False):
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise HTTPException(400, "无效图片标识")
        return self.images / (key + (".thumb.jpg" if thumb else ".bin"))

    def gc(self, db):
        used = set(
            db.scalars(select(records.c.asset).where(records.c.asset.is_not(None)))
        )
        for key in db.scalars(select(assets.c.id)).all():
            if key not in used:
                db.execute(delete(assets).where(assets.c.id == key))
        for path in self.images.iterdir():
            if (
                re.fullmatch(r"[a-f0-9]{64}\.(bin|thumb\.jpg)", path.name)
                and path.name[:64] not in used
            ):
                path.unlink(missing_ok=True)

    def image(self, raw):
        key = hashlib.sha256(raw).hexdigest()
        im, fmt = decode(raw)
        path = self.file(key)
        info = dict(
            id=key, width=im.width, height=im.height, format=fmt, path=path.name
        )
        if not path.exists():
            path.write_bytes(raw)
        im.thumbnail((420, 420))
        im.save(self.file(key, True), "JPEG", quality=86)
        return info

    def backup(self, db):
        self.check(db)
        data = {t.name: rows(db, t) for t in business}
        payload = {"version": 1, "tables": data}
        manifest = json.dumps(
            dict(payload, mac=stamp(self.secret, payload)), ensure_ascii=False
        ).encode()
        if (
            len(data[assets.name]) > 10000
            or len(manifest) > 32 * 1024**2
            or len(manifest)
            + sum(self.file(a["id"]).stat().st_size for a in data[assets.name])
            > 240 * 1024**2
        ):
            raise HTTPException(413, "超过本地完整备份容量，请先导出并整理记录")
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("data.json", manifest)
            for a in data[assets.name]:
                z.write(self.file(a["id"]), a["path"])
        return buf.getvalue()

    def restore(self, db, raw):
        try:
            with zipfile.ZipFile(BytesIO(raw)) as z:
                entries = z.infolist()
                if (
                    len(entries) > 10001
                    or sum(i.file_size for i in entries) > 240 * 1024**2
                    or any(i.compress_type != 0 or i.flag_bits & 1 for i in entries)
                ):
                    raise ValueError()
                if z.getinfo("data.json").file_size > 32 * 1024**2:
                    raise ValueError()
                data = json.loads(z.read("data.json"))
                mac = data.pop("mac")
                if data["version"] != 1 or not hmac.compare_digest(
                    mac, stamp(self.secret, data)
                ):
                    raise ValueError()
                tables = data["tables"]
                Prefs.model_validate(tables["settings"][0]["value"])
                expected = ["data.json"] + [
                    self.file(a["id"]).name for a in tables[assets.name]
                ]
                if sorted(z.namelist()) != sorted(expected):
                    raise ValueError()
                for a in tables[assets.name]:
                    if (
                        a["path"] != self.file(a["id"]).name
                        or hashlib.sha256(z.read(a["path"])).hexdigest() != a["id"]
                    ):
                        raise ValueError()
                safe = self.exports / ("before-" + secrets.token_hex(8) + ".zip")
                safe.write_bytes(self.backup(db))
                for t in reversed(business):
                    db.execute(delete(t))
                for a in tables[assets.name]:
                    if self.image(z.read(a["path"])) != a:
                        raise ValueError()
                for t in business:
                    if tables[t.name]:
                        db.execute(insert(t), tables[t.name])
                self.check(db)
                return safe.name
        except Exception as e:
            raise HTTPException(
                422, "恢复失败，已保留原数据。请使用本机生成的完整备份。"
            ) from e
