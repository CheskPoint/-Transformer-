from alembic import op
from backend.schema import meta

revision = "001"
down_revision = None


def upgrade():
    meta.create_all(op.get_bind())


def downgrade():
    meta.drop_all(op.get_bind())
