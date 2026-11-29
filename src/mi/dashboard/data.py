"""Read-only dashboard queries and deterministic presentation data assembly."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, text

from mi.core.guard import check_data_root
from mi.core.settings import Settings, get_settings
from mi.db.engine import make_engine
from mi.health.model import HealthReport
from mi.health.queries import collect_health
from mi.scoring.policy import DEFAULT_POLICY_VERSION

DIMENSIONS = (
    "person",
    "institution",
    "topic",
    "region",
    "person_topic_region",
    "institution_topic_region",
)


def assemble_leaderboard(
    rows: Iterable[Mapping[str, Any]],
    *,
    person: str | None = None,
    institution: str | None = None,
    topic: str | None = None,
    region: str | None = None,
) -> list[dict[str, Any]]:
    """Filter materialized leaderboard cells while preserving score and rank intervals."""
    filters = {"person": person, "institution": institution, "topic": topic, "region": region}
    result = []
    for source in rows:
        row = dict(source)
        if row.get("stratum", "all") != "all":
            continue
        if any(
            value is not None
            and str(row.get(key, "")) != value
            and str(row.get(f"{key}_name", "")) != value
            and not (key in {"person", "institution"} and str(row.get("forecaster", "")) == value)
            for key, value in filters.items()
        ):
            continue
        row["rank_interval"] = (
            (row.get("rank_lo"), row.get("rank_hi"))
            if row.get("rank_lo") is not None and row.get("rank_hi") is not None
            else None
        )
        result.append(row)
    return sorted(
        result,
        key=lambda row: (
            row.get("rank") is None,
            row.get("rank") if row.get("rank") is not None else 0,
            str(row.get("forecaster", "")),
        ),
    )


def assemble_forecaster_page(
    forecasts: Iterable[Mapping[str, Any]], forecaster_id: str
) -> list[dict[str, Any]]:
    """Return one forecaster's calls without exposing source document text or quotes."""
    return [dict(row) for row in forecasts if str(row.get("forecaster_id", "")) == forecaster_id]


def assemble_target_history(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep calls and their resolved actuals together, excluding any document text fields."""
    allowed = {
        "forecast_id",
        "forecaster",
        "target_id",
        "forecast_type",
        "direction",
        "value_level",
        "value_low",
        "value_high",
        "probability",
        "value_unit",
        "made_at",
        "horizon_end",
        "outcome",
        "outcome_value",
        "evaluated_at",
        "horizon_mult",
        "soft_horizon_months",
    }
    return [{key: value for key, value in row.items() if key in allowed} for row in rows]


class DashboardData:
    """Fetch dashboard records in transactions explicitly marked read-only."""

    def __init__(self, engine: Engine, settings: Settings):
        self.engine = engine
        self.settings = settings

    def _query(self, statement: str, params: Mapping[str, Any] | None = None):
        check_data_root(self.settings)
        with self.engine.begin() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            return [dict(row) for row in conn.execute(text(statement), params or {}).mappings()]

    def leaderboard(self, metric: str = "direction", policy_version: str = DEFAULT_POLICY_VERSION):
        records = self._query(
            """SELECT c.dimension,
                      c.data,
                      p.name AS person_name,
                      i.name AS institution_name
               FROM leaderboard_cells c
               LEFT JOIN people p ON p.id::text = c.data->>'person'
               LEFT JOIN institutions i ON i.id::text = c.data->>'institution'
               WHERE c.metric=:metric AND c.policy_version=:policy_version AND c.stratum='all'
               ORDER BY c.dimension, (c.data->>'rank')::numeric NULLS LAST""",
            {"metric": metric, "policy_version": policy_version},
        )
        flattened = []
        for record in records:
            data = dict(record["data"])
            data["dimension"] = record["dimension"]
            person_name = record.get("person_name")
            institution_name = record.get("institution_name")
            if person_name:
                data["person_name"] = person_name
            if institution_name:
                data["institution_name"] = institution_name
            name = (
                person_name
                or institution_name
                or data.get("forecaster")
                or data.get("person")
                or data.get("institution")
                or data.get("topic")
                or data.get("region")
                or ""
            )
            data["forecaster"] = name
            flattened.append(data)
        return flattened

    def leaderboard_metrics(self):
        return [
            row["metric"]
            for row in self._query(
                """SELECT DISTINCT metric FROM leaderboard_cells
                   WHERE policy_version=:policy_version ORDER BY metric""",
                {"policy_version": DEFAULT_POLICY_VERSION},
            )
        ]

    def forecasters(self):
        return self._query(
            """SELECT DISTINCT CASE WHEN f.person_id IS NOT NULL THEN 'person:'||f.person_id::text
                         WHEN f.institution_id IS NOT NULL THEN 'institution:'||f.institution_id::text
                         ELSE 'text:'||f.forecaster_text END AS forecaster_id,
                       coalesce(p.name, i.name, f.forecaster_text) AS forecaster
               FROM forecasts f LEFT JOIN people p ON p.id=f.person_id
               LEFT JOIN institutions i ON i.id=f.institution_id
               WHERE NOT f.retrospective ORDER BY forecaster"""
        )

    def forecasts(self, *, forecaster_id: str | None = None, target_id: str | None = None):
        return self._query(
            """SELECT f.id::text AS forecast_id,
                       CASE WHEN f.person_id IS NOT NULL THEN 'person:'||f.person_id::text
                            WHEN f.institution_id IS NOT NULL THEN 'institution:'||f.institution_id::text
                            ELSE 'text:'||f.forecaster_text END AS forecaster_id,
                       coalesce(p.name, i.name, f.forecaster_text) AS forecaster,
                       f.target_id, f.forecast_type::text AS forecast_type, f.direction,
                       f.value_level, f.value_low, f.value_high, f.probability, f.value_unit,
                       f.made_at, f.horizon_end
               FROM forecasts f LEFT JOIN people p ON p.id=f.person_id
               LEFT JOIN institutions i ON i.id=f.institution_id
               WHERE NOT f.retrospective AND f.made_at <= now()
                 AND (f.superseded_at IS NULL OR f.superseded_at > now())
                 AND (CAST(:forecaster_id AS text) IS NULL OR
                      (CASE WHEN f.person_id IS NOT NULL THEN 'person:'||f.person_id::text
                            WHEN f.institution_id IS NOT NULL THEN 'institution:'||f.institution_id::text
                            ELSE 'text:'||f.forecaster_text END)=:forecaster_id)
                 AND (CAST(:target_id AS text) IS NULL OR f.target_id=:target_id)
               ORDER BY f.made_at DESC, f.id""",
            {"forecaster_id": forecaster_id, "target_id": target_id},
        )

    def targets(self, limit: int = 500) -> list[str]:
        rows = self._query(
            """SELECT DISTINCT f.target_id
               FROM forecasts f
               WHERE f.target_id IS NOT NULL
                 AND NOT f.retrospective
                 AND f.made_at <= now()
                 AND (f.superseded_at IS NULL OR f.superseded_at > now())
               ORDER BY f.target_id
               LIMIT :limit""",
            {"limit": limit},
        )
        return [str(row["target_id"]) for row in rows]

    def target_history(self, target_id: str):
        return self._query(
            """SELECT f.id::text AS forecast_id, coalesce(p.name, i.name, f.forecaster_text) AS forecaster,
                       f.target_id, f.forecast_type::text AS forecast_type, f.direction,
                       f.value_level, f.value_low, f.value_high, f.probability, f.value_unit,
                       f.made_at, f.horizon_end, r.outcome, r.outcome_value, r.evaluated_at,
                       r.horizon_mult, r.soft_horizon_months
               FROM forecasts f LEFT JOIN people p ON p.id=f.person_id
               LEFT JOIN institutions i ON i.id=f.institution_id
               LEFT JOIN LATERAL (SELECT outcome, outcome_value, evaluated_at,
                                         horizon_mult, soft_horizon_months
                                  FROM resolutions WHERE forecast_id=f.id
                                  ORDER BY (horizon_mult=1) DESC NULLS LAST,
                                           evaluated_at DESC NULLS LAST LIMIT 1) r ON true
               WHERE f.target_id=:target_id AND NOT f.retrospective
                 AND f.made_at <= now()
               ORDER BY f.made_at, f.id""",
            {"target_id": target_id},
        )

    def health(self) -> HealthReport:
        check_data_root(self.settings)
        return collect_health(self.engine)

    def _artifact(self, relpath: str) -> str | None:
        from mi.llm.sandbox import read_private

        return read_private(check_data_root(self.settings), relpath)

    def model_reports(self) -> dict:
        from mi.dashboard.reports import (
            GRADING_PATH,
            QUALITY_PATH,
            model_sections,
            predictive_report,
        )
        from mi.llm.sandbox import SandboxError

        check_data_root(self.settings)
        try:
            predictive = predictive_report(self._artifact(GRADING_PATH))
        except (ValueError, KeyError, TypeError, AttributeError, OSError, SandboxError):
            predictive = None
        try:
            quality = self._artifact(QUALITY_PATH)
            if quality is None or not quality.startswith("# Annotation model bake-off\n"):
                quality = None
        except (ValueError, OSError, SandboxError):
            quality = None
        return {
            "predictive": predictive,
            "quality": quality,
            "sections": model_sections(predictive, quality),
        }

    def sessions(self, *, now: datetime | None = None) -> dict:
        from mi.collectors.sessions import AUTH_COOKIES
        from mi.dashboard.reports import SESSION_PATH, session_rows
        from mi.llm.sandbox import SandboxError

        check_data_root(self.settings)
        try:
            rows, note = session_rows(self._artifact(SESSION_PATH), now or datetime.now(UTC))
        except (ValueError, KeyError, TypeError, OSError, SandboxError):
            rows = [{"source": s, "ok": None, "status": "unavailable"} for s in AUTH_COOKIES]
            note = "Session health unavailable. Run the existing daily session probe."
        return {"rows": rows, "note": note}

    def coverage(self) -> dict:
        from sqlalchemy import select

        from mi.collectors.coverage import coverage_by_dimension, coverage_rows
        from mi.db.models import Source

        check_data_root(self.settings)
        with self.engine.begin() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            # The collector reader accepts a SQLAlchemy bind; reuse its coverage/yield
            # semantics inside our explicitly read-only transaction.
            coverage = coverage_rows(conn)
            kinds = dict(conn.execute(select(Source.slug, Source.source_type)).all())
        rows = [
            {**asdict(row), "source_type": kinds[row.slug], "yield_ratio": row.yield_ratio}
            for row in coverage
        ]
        sections = [{"title": "Per-source coverage", "rows": rows}]
        for dimension in ("region", "asset", "type"):
            sections.append(
                {
                    "title": f"Coverage by {dimension}",
                    "rows": [
                        {dimension: tag, **values}
                        for tag, values in coverage_by_dimension(coverage, dimension).items()
                    ],
                }
            )
        return {"rows": rows, "sections": sections}

    def annotation_progress(self, *, now: datetime | None = None) -> list[dict]:
        from mi.annotation.panel import PanelConfigLoader
        from mi.annotation.prompts import CURRENT_ANNOTATION_CONTRACT, done_identities
        from mi.annotation.store import SeatConfig as StorageSeat

        # Count successful cells under the active contract and accepted legacy contracts.
        identities = done_identities(CURRENT_ANNOTATION_CONTRACT)

        check_data_root(self.settings)
        panel = PanelConfigLoader(self.settings).load()
        seats = sorted(panel.seats.values(), key=lambda s: s.name)
        revisions = [
            StorageSeat(s.name, s.provider, s.cli_mode, s.model, s.effort, "unprobed").seat_revision
            for s in seats
        ]
        records = self._query(
            """WITH eligible AS (
                   SELECT id, content_version FROM documents
                   WHERE clean_text IS NOT NULL AND clean_text != '' AND available_at <= :now
               ), cohorts AS (
                   SELECT * FROM unnest(CAST(:seats AS text[]), CAST(:revisions AS text[]))
                   AS c(seat, seat_revision)
               )
               SELECT c.seat, c.seat_revision,
                      (SELECT count(*) FROM eligible) AS eligible,
                      count(DISTINCT a.document_id) FILTER (WHERE a.ok) AS completed,
                      count(*) FILTER (WHERE NOT a.ok) AS failed_attempts,
                      max(a.created_at) AS last_attempt_at
               FROM cohorts c LEFT JOIN (
                   SELECT a.* FROM annotations a JOIN eligible d
                   ON d.id=a.document_id AND d.content_version=a.content_version
                   JOIN unnest(CAST(:templates AS text[]), CAST(:schemas AS text[]))
                     AS i(template_sha, schema_version)
                     ON i.template_sha=a.template_sha AND i.schema_version=a.schema_version
                   WHERE a.created_at <= :now
               ) a ON a.seat_revision=c.seat_revision
               GROUP BY c.seat, c.seat_revision ORDER BY c.seat""",
            {
                "seats": [s.name for s in seats],
                "revisions": revisions,
                "templates": [sha for sha, _ in identities],
                "schemas": [version for _, version in identities],
                "now": now or datetime.now(UTC),
            },
        )
        for row in records:
            cfg = panel.seat(row["seat"])
            row.update(
                provider=cfg.provider,
                model=cfg.model,
                mode=cfg.mode,
                template_sha=CURRENT_ANNOTATION_CONTRACT.template_sha,
                schema_version=CURRENT_ANNOTATION_CONTRACT.schema_version,
                counted_identities=[list(identity) for identity in identities],
                remaining=row["eligible"] - row["completed"],
                completion_ratio=row["completed"] / row["eligible"] if row["eligible"] else None,
            )
        return records

    def quota(self, *, now: datetime | None = None) -> dict:
        from mi.annotation.accounting import STATE_FILE, AccountingState, QuotaIdentity
        from mi.annotation.gate import evaluate_seat_decision
        from mi.annotation.panel import PanelConfigLoader, check_kill_switch
        from mi.llm.quota import read_quota_snapshot

        check_data_root(self.settings)
        moment = now or datetime.now(UTC)
        panel = PanelConfigLoader(self.settings).load()
        snapshot = read_quota_snapshot(self.settings.quota_status_path)
        # Read directly: the gate's coordinator would acquire/create an accounting lock.
        state = AccountingState.parse(self._artifact(STATE_FILE))
        kill = check_kill_switch(settings=self.settings, panel=panel)
        rows = []
        for cfg in sorted(panel.seats.values(), key=lambda s: s.name):
            identity = QuotaIdentity.from_snapshot(cfg, snapshot)
            decision = evaluate_seat_decision(
                cfg,
                panel,
                snapshot,
                now=moment,
                kill_switch=kill,
                weekly_used_docs=state.weekly_used(cfg.name, identity),
                pool_share_used=state.pool_share_used(identity),
            )
            availability = snapshot.evaluate_pool(
                cfg.quota_pool,
                now=moment,
                max_age=timedelta(minutes=panel.max_snapshot_age_minutes),
                reservation=panel.reservation_for(cfg.quota_pool),
                seat_reserve_pct=cfg.reserve_pct,
            )
            rows.append(
                {
                    **asdict(decision),
                    "quota_reason": availability.reason,
                    "quota_as_of": availability.as_of.isoformat() if availability.as_of else None,
                }
            )
        return {
            "rows": rows,
            "note": "Read-only Q2c status. Availability is not approval to run; ask seats require CLI approval.",
        }


def from_environment() -> tuple[DashboardData, str]:
    """Create the DB reader and load the same private bearer token used by the API."""
    from mi.api.security import load_token

    settings = get_settings()
    token = load_token(settings)
    engine = make_engine(settings.require_pg_dsn())
    return DashboardData(engine, settings), token
