import re, csv, json, uuid, base64, hmac, secrets, time, asyncio
from io import StringIO
from datetime import date
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Query, Response, APIRouter, Depends
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarError
from pydantic import BaseModel, Field
from sqlalchemy import select, delete, update, func, or_, insert
from sqlalchemy.exc import IntegrityError
from backend.schema import (
    assets,
    records,
    categories,
    products,
    settings,
    predictions,
    favorites,
    corrections,
)
from backend.store import Store, Prefs, prefs, rows, now, stamp
from backend.research import report
from model_registry import service as ml


class Save(BaseModel):
    result: dict
    signature: str
    image: str | None = None


class Note(BaseModel):
    note: str = Field(max_length=1000)


class Correction(BaseModel):
    product: int = Field(ge=0, le=80)


class Star(BaseModel):
    product: int | None = Field(None, ge=0, le=80)
    record: str | None = None


class Remove(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)


def error(status, msg):
    return JSONResponse({"error": {"code": status, "message": msg}}, status_code=status)


def ok(value=True):
    return {"data": value}


def app_for(root, stop=None):
    store = Store(root)
    secret = secrets.token_bytes(32)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await run_in_threadpool(ml.warm_default)
            yield
        finally:
            store.engine.dispose()

    app = FastAPI(
        title="识物 Grocery Vision",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.state.store = store
    api = APIRouter(prefix="/api/v1")

    @app.middleware("http")
    async def local(req, call_next):
        host = req.headers.get("host", "")
        if (
            not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", host)
            or req.headers.get("origin", "http://" + host) != "http://" + host
        ):
            return error(403, "仅限本机同源请求")
        if req.method not in ("GET", "HEAD"):
            if req.headers.get("x-vision") != "1":
                return error(403, "需要本机应用请求")
            n = req.headers.get("content-length", "0" if req.method == "DELETE" else "")
            limit = {"recognize": 12, "restore": 256, "records": 17}.get(
                req.url.path.split("/")[-1], 1
            )
            if (
                not n.isdigit()
                or int(n) > limit * 1024**2
                or "transfer-encoding" in req.headers
            ):
                return error(413, "请求过大或长度无效")
        res = await call_next(req)
        res.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'",
            }
        )
        return res

    @app.exception_handler(StarError)
    async def failure(req, e):
        return error(e.status_code, e.detail)

    @app.exception_handler(RequestValidationError)
    async def bad(req, e):
        return error(422, "参数不符合要求")

    @app.exception_handler(ValueError)
    async def invalid(req, e):
        return error(422, "数据格式错误")

    @app.exception_handler(IntegrityError)
    async def duplicate(req, e):
        return error(409, "记录重复或关联对象不存在")

    @app.exception_handler(Exception)
    async def unexpected(req, e):
        return error(500, "本地服务处理失败，请检查存储或模型状态")

    @api.get("/health")
    def health():
        return ok(
            dict(
                app="GroceryVision",
                version="1.0.0",
                model=ml.status.get(ml.default),
                default_model=ml.default,
                device=ml.device,
            )
        )

    @api.post("/stop", include_in_schema=False)
    def shutdown(req: Request):
        if not stop or not hmac.compare_digest(req.headers.get("x-stop", ""), stop[0]):
            raise HTTPException(403, "无停止权限")
        stop[1]()
        return ok()

    @api.get("/models")
    def registry():
        return ok(
            [
                dict(
                    id=k,
                    epoch=r["best_epoch"],
                    dual=k!="ResNet18",
                    weight=r["weights.pt_sha256"],
                    status=ml.status.get(k, "待加载"),
                    recognition=ml.recognition.get(k),
                )
                for k, r in ml.runs.items()
            ]
        )

    @api.get("/experiments")
    def experiments(model: str = "M4_42"):
        if model not in ml.history:
            raise HTTPException(404, "模型不存在")
        return ok(report(model))

    @api.get("/cases/{name}")
    def sample(name: str):
        if not re.fullmatch(
            r"(0[1-9]|10)_(Clean|Brightness-(Low|High)|Blur-(Light|Strong)|Occlusion-(Light|Strong))\.png",
            name,
        ):
            raise HTTPException(404, "案例不存在")
        path = ml.V2 / "results/p6/cases" / name
        if not path.is_file():
            raise HTTPException(404, "案例不存在")
        return FileResponse(path)

    @api.get("/categories")
    def groups():
        with store.transaction() as db:
            return ok(rows(db, categories))

    @api.get("/products")
    def catalog():
        with store.transaction() as db:
            return ok(rows(db, products))

    @api.get("/products/{idx}")
    def product(idx: int):
        with store.transaction() as db:
            r = (
                db.execute(select(products).where(products.c.id == idx))
                .mappings()
                .first()
            )
            if not r:
                raise HTTPException(404, "商品不存在")
            return ok(dict(r))

    @api.get("/settings")
    def config():
        with store.transaction() as db:
            return ok(
                dict(
                    value=recognition_prefs(db),
                    size=sum(
                        p.stat().st_size
                        for folder in (store.root, store.images, store.exports)
                        for p in folder.iterdir()
                        if p.is_file()
                    ),
                    count=db.scalar(select(func.count()).select_from(records)),
                )
            )

    @api.patch("/settings")
    def configure(p: Prefs):
        if p.model not in ml.recognition:
            raise HTTPException(422, "请选择可用于日常识别的模型")
        if p.privacy:
            p.autoSave = False
        with store.transaction() as db:
            db.execute(update(settings).values(value=p.model_dump()))
        return ok(p.model_dump())

    busy = asyncio.Lock()

    def recognition_prefs(db):
        saved = prefs(db)
        if saved.get("model") not in ml.recognition:
            return {**saved, "model": ml.default}
        return saved

    @api.post(
        "/recognize",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    mime: {"schema": {"type": "string", "format": "binary"}}
                    for mime in ("image/jpeg", "image/png", "image/webp")
                },
            }
        },
    )
    async def recognize(
        req: Request, model: str = ml.default, rotation: int = 0, crop: str = ""
    ):
        if (
            rotation not in (0, 90, 180, 270)
            or crop
            and not re.fullmatch(r"\d{1,4}(,\d{1,4}){3}", crop)
        ):
            raise HTTPException(422, "旋转或裁剪参数无效")
        if busy.locked():
            raise HTTPException(429, "正在处理另一张照片")
        async with busy:
            try:
                raw = await asyncio.wait_for(req.body(), 15)
                result = await asyncio.wait_for(
                    run_in_threadpool(
                        ml.infer,
                        raw,
                        model,
                        rotation,
                        list(map(int, crop.split(","))) if crop else None,
                    ),
                    60,
                )
            except TimeoutError:
                raise HTTPException(504, "识别超时")
        with store.transaction() as db:
            privacy = prefs(db)["privacy"]
        result.update(id=uuid.uuid4().hex, created=now(), issued=int(time.time()))
        return ok(
            dict(result=result, signature="" if privacy else stamp(secret, result))
        )

    @api.post("/records", status_code=201)
    def save(payload: Save):
        r = payload.result
        if (
            not re.fullmatch("[a-f0-9]{64}", payload.signature)
            or not hmac.compare_digest(stamp(secret, r), payload.signature)
            or time.time() - r["issued"] > 3600
        ):
            raise HTTPException(409, "结果已失效，请重新识别")
        with store.transaction() as db:
            p = prefs(db)
            if p["privacy"]:
                raise HTTPException(403, "隐私模式不保存结果")
            if db.scalar(select(records.c.id).where(records.c.id == r["id"])):
                raise HTTPException(409, "该结果已保存")
            asset = None
            if p["images"] and payload.image:
                try:
                    raw = base64.b64decode(payload.image, validate=True)
                except ValueError:
                    raise HTTPException(422, "原图编码错误")
                if ml.hashlib.sha256(raw).hexdigest() != r["sha"]:
                    raise HTTPException(422, "原图不匹配")
                asset = r["sha"]
                if not db.scalar(select(assets.c.id).where(assets.c.id == asset)):
                    db.execute(insert(assets).values(**store.image(raw)))
            db.execute(
                insert(records).values(
                    id=r["id"],
                    model=r["model"],
                    created=r["created"],
                    asset=asset,
                    fine=r["fine"]["id"],
                    coarse=r["coarse"]["id"],
                    result=r,
                    note="",
                )
            )
            db.execute(
                insert(predictions),
                [
                    dict(record=r["id"], product=c["id"], score=c["score"])
                    for c in r["candidates"]
                ],
            )
        return ok(r["id"])

    def query(
        q: str = Query("", max_length=100),
        category: int | None = None,
        product: int | None = None,
        day: date | None = None,
        offset: int = Query(0, ge=-840, le=840),
        old: bool = False,
        starred: bool = False,
    ):
        c = records.c
        stmt = select(
            records,
            select(corrections.c.product)
            .where(corrections.c.record == c.id)
            .order_by(corrections.c.id.desc())
            .limit(1)
            .scalar_subquery()
            .label("correction"),
        )
        if starred:
            stmt = stmt.where(c.id.in_(select(favorites.c.record)))
        if category is not None:
            stmt = stmt.where(c.coarse == category)
        if product is not None:
            stmt = stmt.where(c.fine == product)
        if day:
            stmt = stmt.where(
                func.date(c.created, f"{-offset} minutes") == day.isoformat()
            )
        if q:

            def matches(t):
                return select(t.c.id).where(
                    or_(
                        t.c.name.icontains(q, autoescape=True),
                        t.c.en.icontains(q, autoescape=True),
                    )
                )

            stmt = stmt.where(
                or_(
                    c.note.icontains(q, autoescape=True),
                    c.fine.in_(matches(products)),
                    c.coarse.in_(matches(categories)),
                    c.model.icontains(q),
                )
            )
        return stmt.order_by(c.created if old else c.created.desc())

    @api.get("/records")
    def history(
        stmt=Depends(query),
        page: int = Query(1, ge=1, le=100000),
        limit: int = Query(12, ge=1, le=100),
    ):
        with store.transaction() as db:
            return ok(
                dict(
                    total=db.scalar(select(func.count()).select_from(stmt.subquery())),
                    items=[
                        dict(x)
                        for x in db.execute(
                            stmt.offset((page - 1) * limit).limit(limit)
                        ).mappings()
                    ],
                )
            )

    @api.get("/records/{rid}")
    def detail(rid: str):
        with store.transaction() as db:
            r = (
                db.execute(query(q="", offset=0).where(records.c.id == rid))
                .mappings()
                .first()
            )
            if not r:
                raise HTTPException(404, "记录不存在")
            return ok(dict(r))

    @api.get("/images/{key}")
    def image(key: str, thumb: bool = False):
        with store.transaction() as db:
            fmt = db.scalar(select(assets.c.format).where(assets.c.id == key))
            if not fmt:
                raise HTTPException(404, "未保留图片")
            return Response(
                store.file(key, thumb).read_bytes(),
                media_type="image/jpeg" if thumb else "image/" + fmt.lower(),
            )

    def remove(stmt):
        with store.transaction() as db:
            return ok(db.execute(stmt).rowcount)

    @api.delete("/records/{rid}")
    def erase(rid: str):
        return remove(delete(records).where(records.c.id == rid))

    @api.post("/remove")
    def batch(p: Remove):
        return remove(delete(records).where(records.c.id.in_(p.ids)))

    @api.delete("/records")
    def clear(confirm: bool = False):
        if not confirm:
            raise HTTPException(422, "请确认清空")
        return remove(delete(records))

    @api.patch("/records/{rid}")
    def note(rid: str, p: Note):
        with store.transaction() as db:
            if not db.execute(
                update(records).where(records.c.id == rid).values(note=p.note)
            ).rowcount:
                raise HTTPException(404, "记录不存在")
        return ok()

    @api.post("/records/{rid}/corrections")
    def correct(rid: str, p: Correction):
        with store.transaction() as db:
            db.execute(
                insert(corrections).values(record=rid, product=p.product, created=now())
            )
        return ok()

    @api.get("/favorites")
    def stars():
        with store.transaction() as db:
            return ok(rows(db, favorites))

    @api.post("/favorites")
    def add(p: Star):
        if (p.product is None) == (p.record is None):
            raise HTTPException(422, "请选择一个收藏对象")
        with store.transaction() as db:
            db.execute(insert(favorites).values(**p.model_dump()))
        return ok()

    @api.delete("/favorites/{idx}")
    def unstar(idx: int):
        return remove(delete(favorites).where(favorites.c.id == idx))

    @api.get("/export")
    def export(stmt=Depends(query), fmt: str = Query("json", pattern="^(json|csv)$")):
        with store.transaction() as db:
            data = [dict(r) for r in db.execute(stmt).mappings()]
        body = json.dumps(data, ensure_ascii=False)
        if fmt == "csv":
            buf = StringIO()
            writer = csv.writer(buf)
            writer.writerow(
                [
                    "id",
                    "created",
                    "model",
                    "route",
                    "fine",
                    "coarse",
                    "score_f",
                    "score_c",
                    "ms",
                    "correction",
                    "note",
                ]
            )
            for d in data:
                r = d["result"]
                writer.writerow(
                    [
                        d["id"],
                        d["created"],
                        d["model"],
                        r["route"],
                        d["fine"],
                        d["coarse"],
                        r["fine"]["score"],
                        r["coarse"]["score"],
                        r["ms"],
                        d["correction"],
                        "'" + d["note"],
                    ]
                )
            body = "\ufeff" + buf.getvalue()
        return Response(
            body,
            media_type="text/csv" if fmt == "csv" else "application/json",
            headers={"Content-Disposition": "attachment; filename=vision." + fmt},
        )

    @api.post("/backup")
    def backup():
        with store.transaction() as db:
            return Response(store.backup(db), media_type="application/zip")

    restoring = asyncio.Lock()

    @api.post(
        "/restore",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/zip": {
                        "schema": {"type": "string", "format": "binary"}
                    }
                },
            }
        },
    )
    async def restore(req: Request):
        if restoring.locked():
            raise HTTPException(429, "已有恢复任务")
        async with restoring:
            try:
                raw = await asyncio.wait_for(req.body(), 60)
            except TimeoutError:
                raise HTTPException(408, "上传超时")

            def apply():
                with store.transaction() as db:
                    return store.restore(db, raw)

            return ok(await run_in_threadpool(apply))

    app.include_router(api)
    dist = ml.BASE / "frontend/dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True))
    return app
