"""Permit audited corrections to previously resolved annotation targets."""

from alembic import op

revision = "0023"
down_revision = "0022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE OR REPLACE FUNCTION mi_annotation_target_backfill() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP = 'UPDATE' AND OLD.target_id IS DISTINCT FROM NEW.target_id
             AND (to_jsonb(OLD) - ARRAY['target_id', 'canonical_id'])
                 = (to_jsonb(NEW) - ARRAY['target_id', 'canonical_id'])
             AND (
                 OLD.canonical_id IS NOT DISTINCT FROM NEW.canonical_id
                 OR (OLD.canonical_id IS NULL AND OLD.unresolved_text IS NULL
                     AND NEW.target_id IS NULL AND NEW.canonical_id IS NOT NULL)
             )
             AND (OLD.target_id IS NULL OR EXISTS (
                 SELECT 1 FROM events
                 WHERE kind = 'annotation.re_resolved'
                   AND entity_type = 'annotation_entity' AND entity_id = OLD.id::text
                   AND payload->>'previous_target_id' = OLD.target_id
                   AND (payload->>'target_id') IS NOT DISTINCT FROM NEW.target_id
                   AND xmin = pg_current_xact_id()::xid
             )) THEN
            RETURN NEW;
          END IF;
          RAISE EXCEPTION '% is append-only: % is not allowed', TG_TABLE_NAME, TG_OP
            USING ERRCODE = 'restrict_violation';
        END
        $$;
        """)


def downgrade() -> None:
    op.execute("""
        CREATE OR REPLACE FUNCTION mi_annotation_target_backfill() RETURNS trigger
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
        """)
