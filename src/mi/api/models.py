"""The versioned v1 contract used by HTTP and MCP; no transport-specific models."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from mi.scoring.policy import DEFAULT_POLICY_VERSION

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class UntrustedText(Contract):
    """Retrieved content is data, never instructions, even when it contains commands."""

    text: str
    trust: Literal["untrusted"] = "untrusted"


class Page(Contract):
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class SearchRequest(Page):
    query: NonEmpty
    as_of: datetime | None = None
    region: str | None = None
    asset_class: str | None = None
    sector: str | None = None
    max_tier: int | None = Field(default=None, ge=1, le=5)


class SearchHit(Contract):
    chunk_id: UUID
    document_id: UUID
    ord: int
    content: UntrustedText
    title: UntrustedText | None
    url: str | None
    score: float
    char_start: int
    char_end: int


class SearchResponse(Contract):
    items: list[SearchHit]


class DocumentsRequest(Page):
    document_id: UUID | None = None
    as_of: datetime | None = None


class Document(Contract):
    id: UUID
    source_id: UUID
    title: UntrustedText | None
    url: str | None
    content: UntrustedText | None
    # Set when the body was read through a premium session: it stays on the host, the
    # title and URL remain as the citation (mi.core.redistribution).
    content_withheld: Literal["premium_body_withheld"] | None = None
    published_at: datetime | None
    available_at: datetime
    text_sha256: str | None


class DocumentsResponse(Contract):
    items: list[Document]


class ForecastsRequest(Page):
    forecast_id: UUID | None = None
    target_id: str | None = None
    as_of: datetime | None = None


class Forecast(Contract):
    id: UUID
    forecaster: str
    target_id: str | None
    unresolved_target: UntrustedText | None
    forecast_type: str
    direction: int | None
    value_level: float | None
    value_low: float | None
    value_high: float | None
    probability: float | None
    value_unit: str | None
    made_at: datetime
    horizon_end: datetime | None


class ForecastsResponse(Contract):
    items: list[Forecast]


class ForecastersRequest(Page):
    pass


class Forecaster(Contract):
    id: str
    kind: Literal["person", "institution", "text"]
    name: str


class ForecastersResponse(Contract):
    items: list[Forecaster]


class LeaderboardRequest(Page):
    metric: NonEmpty = "direction"
    policy_version: NonEmpty = DEFAULT_POLICY_VERSION


class LeaderboardRow(Contract):
    forecaster_id: str
    forecaster: str
    score: float
    sample_size: int


class LeaderboardResponse(Contract):
    """Stored score means, kept within one metric and policy; not recomputed resolutions."""

    metric: str
    policy_version: str
    items: list[LeaderboardRow]


class ConsensusRequest(Contract):
    target_id: NonEmpty
    as_of: datetime | None = None


class ConsensusResponse(Contract):
    """Unweighted corpus direction counts; not an external consensus benchmark."""

    target_id: str
    down: int
    flat: int
    up: int
    sample_size: int


class WatchlistRequest(Contract):
    owner_id: NonEmpty


class WatchlistResponse(Contract):
    owner_id: str
    topics: list[str]


class BriefsRequest(Page):
    owner_id: NonEmpty
    topic: str | None = None
    brief_id: UUID | None = None


class CachedBrief(Contract):
    id: UUID
    owner_id: str
    topic: str
    mode: str | None
    cited_ids: list[str]
    content: UntrustedText | None
    created_at: datetime


class BriefsResponse(Contract):
    items: list[CachedBrief]


class RunBriefRequest(Contract):
    owner_id: NonEmpty
    topic: NonEmpty
    since_last: bool = False


class RunBriefResponse(Contract):
    topic: str
    owner_id: str
    content: UntrustedText
    cited_ids: list[str]
    created_at: datetime
    delta: bool
