"""Allow point-in-time backfills of teacher targets and v3 entity categories."""

import sqlalchemy as sa
from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None

_TABLE = "annotation_entities"
_KINDS = "'ticker', 'index', 'fx', 'rate', 'commodity', 'sector', 'country'"
_HORIZONS = "'intraday', 'days', 'weeks', 'months', 'long'"


def _checks(*, v3: bool) -> None:
    for name in ("kind", "expected_horizon", "entity_identity"):
        op.drop_constraint(op.f(f"ck_{_TABLE}_{name}"), _TABLE, type_="check")
    kinds = _KINDS + (", 'bloc', 'macro'" if v3 else "")
    horizons = _HORIZONS + (", 'unspecified'" if v3 else "")
    identity = "target_id, unresolved_text" + (", canonical_id" if v3 else "")
    op.create_check_constraint("kind", _TABLE, f"kind IN ({kinds})")
    op.create_check_constraint("expected_horizon", _TABLE, f"expected_horizon IN ({horizons})")
    op.create_check_constraint("entity_identity", _TABLE, f"num_nonnulls({identity}) >= 1")


def upgrade() -> None:
    op.add_column(_TABLE, sa.Column("canonical_id", sa.Text(), nullable=True))
    _checks(v3=True)
    op.execute("""
        CREATE FUNCTION mi_annotation_target_backfill() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP = 'UPDATE' AND OLD.target_id IS NULL AND NEW.target_id IS NOT NULL
             AND (to_jsonb(OLD) - 'target_id') = (to_jsonb(NEW) - 'target_id') THEN
            RETURN NEW;
          END IF;
          RAISE EXCEPTION '% is append-only: % is not allowed', TG_TABLE_NAME, TG_OP
            USING ERRCODE = 'restrict_violation';
        END
        $$;
        DROP TRIGGER annotation_entities_append_only ON annotation_entities;
        CREATE TRIGGER annotation_entities_append_only
          BEFORE UPDATE OR DELETE ON annotation_entities
          FOR EACH ROW EXECUTE FUNCTION mi_annotation_target_backfill();
        """)


def downgrade() -> None:
    _checks(v3=False)
    op.drop_column(_TABLE, "canonical_id")
    op.execute("""
        DROP TRIGGER annotation_entities_append_only ON annotation_entities;
        DROP FUNCTION mi_annotation_target_backfill();
        CREATE TRIGGER annotation_entities_append_only
          BEFORE UPDATE OR DELETE ON annotation_entities
          FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation();
        """)
