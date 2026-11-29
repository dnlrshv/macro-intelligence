"""Predeclared, serializable predictive-grading protocol; no data-derived cohorts."""

from datetime import UTC, date, datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mi.labels.calendars import aware
from mi.labels.policy import HORIZONS

FIELDS = ("direction_magnitude", "sentiment", "surprise")
STRATA = ("prospective", "retrospective")


class Cohort(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    seat_revision: str = Field(min_length=1)
    template_sha: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_version: str = Field(min_length=1)


class GradingPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    start: date
    end: date
    evaluated_at: datetime
    vintage_id: UUID
    policy_version: str = Field(min_length=1)
    calendar_versions: tuple[str, ...]
    cohorts: tuple[Cohort, ...]
    horizons: tuple[int, ...] = HORIZONS
    context_assets: tuple[str, ...] = (
        "IMOEX",
        "USD/RUB",
        "OFZ10y",
        "SPX",
        "UST10y",
        "DXY",
        "Brent",
    )
    min_train_sessions: int = Field(default=60, ge=1)
    test_sessions: int = Field(default=126, ge=1)
    min_cross_section: int = Field(default=5, ge=3)
    min_dates: int = Field(default=20, ge=3)
    min_coverage: float = Field(default=0.5, ge=0, le=1)
    min_bootstrap_blocks: int = Field(default=3, ge=3)
    bootstrap_reps: int = Field(default=2000, ge=199)
    alpha: float = Field(default=0.05, gt=0, lt=1)
    seed: int = 0

    @field_validator("evaluated_at")
    @classmethod
    def evaluation_clock(cls, value):
        return aware(value).astimezone(UTC)

    @property
    def holdout_start(self) -> date:
        """Entire final calendar quarter, including a partial quarter at the end, stays sealed."""
        return date(self.end.year, 3 * ((self.end.month - 1) // 3) + 1, 1)

    @model_validator(mode="after")
    def protocol(self):
        # The end/as-of comparison requires each pinned calendar's timezone and is
        # checked when those contracts are loaded, never using the caller's offset.
        if self.start >= self.holdout_start:
            raise ValueError("need development dates before the sealed final quarter")
        for name, values in (
            ("cohorts", tuple(c.name for c in self.cohorts)),
            ("calendar_versions", self.calendar_versions),
            ("horizons", self.horizons),
        ):
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must be nonempty and unique")
        identities = {(c.seat_revision, c.template_sha, c.schema_version) for c in self.cohorts}
        if len(identities) != len(self.cohorts):
            raise ValueError("cohort identities must be unique")
        if set(self.horizons) - set(HORIZONS):
            raise ValueError("unsupported horizon")
        if len(set(self.context_assets)) != len(self.context_assets):
            raise ValueError("context assets must be unique")
        return self
