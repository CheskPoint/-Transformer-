import sqlalchemy as s

meta = s.MetaData()


def pk(t=s.Integer):
    return s.Column("id", t, primary_key=True)


def fk(name, to, nullable=False):
    return s.Column(
        name, s.ForeignKey(to, ondelete="CASCADE"), nullable=nullable, index=True
    )


def col(name, t=s.String):
    return s.Column(name, t, nullable=False)


categories = s.Table("categories", meta, pk(), col("name"), col("en"))
products = s.Table(
    "products", meta, pk(), fk("parent", "categories.id"), col("name"), col("en")
)
models = s.Table(
    "model_versions", meta, pk(s.String), col("weight"), col("epoch", s.Integer)
)
experiments = s.Table(
    "experiment_runs",
    meta,
    pk(s.String),
    fk("model", "model_versions.id"),
    col("source"),
)
assets = s.Table(
    "image_assets",
    meta,
    pk(s.String),
    col("width", s.Integer),
    col("height", s.Integer),
    col("format"),
    col("path"),
)
records = s.Table(
    "recognition_records",
    meta,
    pk(s.String),
    s.Column("created", s.String, index=True, nullable=False),
    fk("model", "model_versions.id"),
    fk("fine", "products.id"),
    fk("coarse", "categories.id"),
    s.Column("asset", s.ForeignKey("image_assets.id"), index=True),
    col("result", s.JSON),
    col("note"),
)
predictions = s.Table(
    "predictions",
    meta,
    pk(),
    fk("record", "recognition_records.id"),
    fk("product", "products.id"),
    col("score", s.Float),
    s.UniqueConstraint("record", "product"),
)
favorites = s.Table(
    "favorites",
    meta,
    pk(),
    fk("product", "products.id", True),
    fk("record", "recognition_records.id", True),
    s.CheckConstraint("(product IS NULL) != (record IS NULL)"),
    s.UniqueConstraint("product"),
    s.UniqueConstraint("record"),
)
corrections = s.Table(
    "corrections",
    meta,
    pk(),
    fk("record", "recognition_records.id"),
    fk("product", "products.id"),
    col("created"),
)
settings = s.Table("settings", meta, pk(), col("value", s.JSON))
business = [assets, records, predictions, favorites, corrections, settings]
