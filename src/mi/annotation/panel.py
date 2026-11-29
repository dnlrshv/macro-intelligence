"""Annotation panel configuration (`etc/annotation_panel.yaml`), hot reload, and kill switch."""

from __future__ import annotations

import errno
import hashlib
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import yaml

from mi.annotation.selection import SelectionPolicy, SelectionPolicyError
from mi.core.guard import DataRootError, check_data_root
from mi.core.settings import Settings
from mi.llm.billing import BillingIdentityError, billing_account, check_shared_keys
from mi.llm.delivery import (  # noqa: F401  (re-exported: the panel's delivery contract)
    BATCH_PROVIDERS,
    DELIVERIES,
    UnsupportedDelivery,
    check_seat_delivery,
)
from mi.llm.endpoints import validate_base_url
from mi.llm.quota import (
    DEFAULT_BUCKET_RESERVATIONS,
    GOOGLE_CLAUDE_GPT_GROUP,
    GOOGLE_GEMINI_GROUP,
    BucketReservation,
    BuildLaneConfig,
    QuotaPoolSpec,
    lookup_bucket_reservation,
    merge_bucket_reservations,
    resolve_quota_pool,
)
from mi.llm.sandbox import SandboxError, private_dir, read_private, write_private
from mi.llm.types import LLMError, NotConfigured

SeatMode = Literal["off", "manual", "ask", "auto"]
TriggerKind = Literal["schedule", "auto", "manual", "approved"]

SEAT_MODES: tuple[SeatMode, ...] = ("off", "manual", "ask", "auto")
VALID_EFFORTS = frozenset({"low", "medium", "high", "max"})
CLI_MODES: tuple[str, ...] = ("cli", "api")
# ``delivery`` (``mi.llm.delivery``): ``sync`` calls, or provider Batch APIs (``batch``, Q9d)
# for paid API seats of a provider with a batch adapter; anything else is refused at load.
# Source selectors: every document, the tier-1 set (``mi.annotation.sources``), or explicit slugs.
SOURCE_SELECTORS: tuple[str, ...] = ("all", "tier1")
# Q11a: a seat annotates (``annotation``) or decides worth-annotating (``triage``). An annotation
# seat with ``triage: required`` (the default for paid API seats) takes only documents a triage
# seat marked worth annotating, plus the audit sample (``mi.annotation.selection``). A paid API
# annotation can bypass the gate only through an explicit matched trial,
# never on ``auto``.
SEAT_TASKS: tuple[str, ...] = ("annotation", "triage")
TRIAGE_MODES: tuple[str, ...] = ("required", "off")
# A paid API seat is always capped: an unconfigured weekly USD cap defaults to this (Q9b).
DEFAULT_API_WEEKLY_USD_CAP = 25.0
DEFAULT_MAX_OUTPUT_TOKENS = 16000
_SLUG_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*")

PANEL_CONFIG_RELPATH = "etc/annotation_panel.yaml"
KILL_SWITCH_ENV = "MI_ANNOTATION_KILL_SWITCH"
DEFAULT_KILL_SWITCH_RELPATH = "etc/ANNOTATION_KILL_SWITCH"
FALLBACK_KILL_SWITCH_RELPATHS: tuple[str, ...] = (
    "etc/ANNOTATION_KILL_SWITCH",
    "etc/annotation.kill",
    "ANNOTATION_KILL_SWITCH",
    "STOP_ANNOTATION",
)


class PanelConfigError(LLMError, ValueError):
    """The annotation panel configuration is malformed or violates policy."""


def canonical_seat_name(name: Any) -> str:
    """The one spelling of a seat name: surrounding whitespace removed, exactly as the storage
    seat revision spells it (``mi.annotation.store.SeatConfig.seat_revision``). Configuration
    lookups, quota and USD accounting, the cost ledger, the call log and stored annotations all
    use it, so a padded name in the YAML cannot split one seat's weekly counts in two."""
    return str(name).strip()


@dataclass(frozen=True)
class SeatConfig:
    """Configuration for a single seat in the multi-model annotation panel."""

    name: str
    provider: str
    model: str
    mode: SeatMode = "off"
    cli_mode: str = "cli"
    effort: str = "high"
    weekly_cap: int = 500
    reserve_pct: float = 0.0
    ask_min_unused_pct: float = 25.0
    ask_reset_within_hours: float = 48.0
    batch_size: int = 10
    priority: int = 0
    active_window: str | None = None
    bucket: str | None = None
    # Q9b paid API seats (cli_mode="api"); CLI seats keep the defaults.
    delivery: str = "sync"
    sources: str | tuple[str, ...] = "all"
    weekly_usd_cap: float | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    account: str | None = None
    # Generic OpenAI-compatible endpoints (openai_compat): server URL and the key file under
    # <MI_DATA_ROOT>/secrets/; structured_output None = the provider's default.
    base_url: str | None = None
    key_file: str | None = None
    structured_output: bool | None = None
    # Q11a selection. task: annotation | triage. triage: required | off (None = required for a
    # paid API annotation seat, off otherwise; off on a paid API annotation seat is refused with
    # mode auto, owner amendment A). overlap: also take, outside the seat's source
    # selector, the gold/overlap-sample documents its model family completes a cross-family
    # pair on, and gold documents its family lacks (mi.annotation.selection).
    task: str = "annotation"
    triage: str | bool | None = None  # a YAML boolean (off/on) is normalized to a string
    overlap: bool = False

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise PanelConfigError("seat name must be non-empty")
        object.__setattr__(self, "name", canonical_seat_name(self.name))
        if not self.provider or not str(self.provider).strip():
            raise PanelConfigError(f"seat {self.name!r}: provider must be non-empty")
        if not self.model or not str(self.model).strip():
            raise PanelConfigError(f"seat {self.name!r}: model must be non-empty")
        if self.mode not in SEAT_MODES:
            raise PanelConfigError(
                f"seat {self.name!r}: mode must be one of {SEAT_MODES}, got {self.mode!r}"
            )
        if self.model.strip().lower().startswith("gpt-oss") and self.mode == "auto":
            raise PanelConfigError(
                f"seat {self.name!r}: gpt-oss seats may not be set to 'auto' per docs/05"
            )
        if self.effort not in VALID_EFFORTS:
            raise PanelConfigError(
                f"seat {self.name!r}: effort must be one of {sorted(VALID_EFFORTS)}, "
                f"got {self.effort!r}"
            )
        if isinstance(self.weekly_cap, bool) or not isinstance(self.weekly_cap, int):
            raise PanelConfigError(f"seat {self.name!r}: weekly_cap must be an integer")
        if self.weekly_cap < 0:
            raise PanelConfigError(f"seat {self.name!r}: weekly_cap must be >= 0")

        for fname in ("reserve_pct", "ask_min_unused_pct"):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, int | float) or not math.isfinite(val):
                raise PanelConfigError(f"seat {self.name!r}: {fname} must be a finite number")
            if not 0.0 <= float(val) <= 100.0:
                raise PanelConfigError(
                    f"seat {self.name!r}: {fname} must be between 0 and 100, got {val}"
                )
            object.__setattr__(self, fname, float(val))

        hrs = self.ask_reset_within_hours
        if isinstance(hrs, bool) or not isinstance(hrs, int | float) or not math.isfinite(hrs):
            raise PanelConfigError(
                f"seat {self.name!r}: ask_reset_within_hours must be a finite number"
            )
        if float(hrs) <= 0.0:
            raise PanelConfigError(
                f"seat {self.name!r}: ask_reset_within_hours must be > 0, got {hrs}"
            )
        object.__setattr__(self, "ask_reset_within_hours", float(hrs))

        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or not 1 <= self.batch_size <= 15
        ):
            raise PanelConfigError(
                f"seat {self.name!r}: batch_size must be an integer in 1..15, got {self.batch_size}"
            )
        if self.active_window is not None and not re.fullmatch(
            r"(?:[01]\d|2[0-3]):[0-5]\d-(?:[01]\d|2[0-3]):[0-5]\d", self.active_window
        ):
            raise PanelConfigError("active_window must be HH:MM-HH:MM in UTC")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise PanelConfigError(f"seat {self.name!r}: priority must be an integer")
        self._validate_api_fields()
        self._validate_selection_fields()

    def _validate_selection_fields(self) -> None:
        if self.task not in SEAT_TASKS:
            raise PanelConfigError(
                f"seat {self.name!r}: task must be one of {SEAT_TASKS}, got {self.task!r}"
            )
        triage = self.triage
        if isinstance(triage, bool):
            # YAML reads an unquoted ``off``/``on`` as a boolean.
            triage = "required" if triage else "off"
            object.__setattr__(self, "triage", triage)
        if triage is None:
            triage = "required" if self.is_api and self.task == "annotation" else "off"
            object.__setattr__(self, "triage", triage)
        if triage not in TRIAGE_MODES:
            raise PanelConfigError(
                f"seat {self.name!r}: triage must be one of {TRIAGE_MODES}, got {triage!r}"
            )
        if self.is_api and self.task == "annotation" and triage == "off" and self.mode == "auto":
            # Keep older invalid configs fail-closed. Matched trials have their own entry point.
            raise PanelConfigError(
                f"seat {self.name!r}: a paid API annotation seat on 'mode: auto' requires "
                "triage. Use 'mi annotate trial' for an explicit matched trial."
            )
        if not isinstance(self.overlap, bool):
            raise PanelConfigError(f"seat {self.name!r}: overlap must be true or false")
        if self.task == "triage" and (triage != "off" or self.overlap):
            raise PanelConfigError(
                f"seat {self.name!r}: a triage seat takes neither 'triage: required' nor "
                "'overlap: true'"
            )
        if self.task == "triage" and self.delivery != "sync":
            # Provider Batch APIs (Q9d) deliver annotation requests only; a triage seat calls
            # synchronously, so 'delivery: batch' is refused rather than silently run as sync.
            raise PanelConfigError(
                f"seat {self.name!r}: a triage seat takes 'delivery: sync' only (provider "
                "Batch APIs deliver annotation requests)"
            )

    @property
    def is_triage(self) -> bool:
        """A worth-annotating triage seat (Q11a), not an annotation seat."""
        return self.task == "triage"

    @property
    def requires_triage(self) -> bool:
        return self.task == "annotation" and (self.is_api or self.triage == "required")

    def _validate_api_fields(self) -> None:
        if self.cli_mode not in CLI_MODES:
            raise PanelConfigError(
                f"seat {self.name!r}: cli_mode must be one of {CLI_MODES}, got {self.cli_mode!r}"
            )
        api = self.cli_mode == "api"
        try:
            check_seat_delivery(
                self.delivery, f"seat {self.name!r}", api=api, provider=self.provider
            )
        except UnsupportedDelivery as exc:
            raise PanelConfigError(str(exc)) from None
        object.__setattr__(self, "sources", _normalize_sources(self.name, self.sources))

        cap = self.weekly_usd_cap
        if cap is None:
            if api:  # a paid seat is never uncapped
                object.__setattr__(self, "weekly_usd_cap", DEFAULT_API_WEEKLY_USD_CAP)
        else:
            if not api:
                raise PanelConfigError(
                    f"seat {self.name!r}: weekly_usd_cap only applies to cli_mode 'api' seats"
                )
            if isinstance(cap, bool) or not isinstance(cap, int | float) or not math.isfinite(cap):
                raise PanelConfigError(
                    f"seat {self.name!r}: weekly_usd_cap must be a finite number"
                )
            if cap < 0:
                raise PanelConfigError(f"seat {self.name!r}: weekly_usd_cap must be >= 0")
            object.__setattr__(self, "weekly_usd_cap", float(cap))

        tokens = self.max_output_tokens
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
            raise PanelConfigError(
                f"seat {self.name!r}: max_output_tokens must be an integer > 0, got {tokens!r}"
            )
        if self.account is not None:
            if not api:
                raise PanelConfigError(
                    f"seat {self.name!r}: account only applies to cli_mode 'api' seats"
                )
            if not isinstance(self.account, str) or not _SLUG_RE.fullmatch(self.account):
                raise PanelConfigError(
                    f"seat {self.name!r}: account must be a lowercase budget account name"
                )
        for key in ("base_url", "key_file", "structured_output"):
            if getattr(self, key) is not None and not api:
                raise PanelConfigError(
                    f"seat {self.name!r}: {key} only applies to cli_mode 'api' seats"
                )
        if self.base_url is not None:
            object.__setattr__(self, "base_url", _validate_base_url(self.name, self.base_url))
        if self.key_file is not None:
            _validate_key_file(self.name, self.key_file)
        if self.structured_output is not None and not isinstance(self.structured_output, bool):
            raise PanelConfigError(f"seat {self.name!r}: structured_output must be true or false")
        if api and (provider := api_provider_class(self.provider)) is not None:
            # A first-party provider is one billing identity (mi.llm.billing): an alternate
            # account label, endpoint or a shared-key alias is refused here.
            try:
                billing_account(provider, self.billing_options, f"seat {self.name!r}")
            except BillingIdentityError as exc:
                raise PanelConfigError(str(exc)) from None

    @property
    def billing_options(self) -> dict[str, Any]:
        """The route options that decide an API seat's billing identity (``mi.llm.billing``)."""
        return {
            key: getattr(self, key)
            for key in ("account", "base_url", "key_file")
            if getattr(self, key) is not None
        }

    @property
    def is_api(self) -> bool:
        """A paid HTTP API seat behind the USD money guard (Q9b)."""
        return self.cli_mode == "api"

    @property
    def quota_pool(self) -> QuotaPoolSpec:
        return resolve_quota_pool(self.provider, self.model, self.bucket)


def api_provider_class(provider: str) -> Any:
    """The paid API provider class named ``provider`` (``mi.llm.providers``), else None."""
    from mi.llm.providers import REGISTRY, APIProvider

    cls = REGISTRY.get(provider)
    return cls if isinstance(cls, type) and issubclass(cls, APIProvider) else None


def _validate_base_url(seat: str, value: Any) -> str:
    try:
        return validate_base_url(value)
    except ValueError as exc:
        raise PanelConfigError(f"seat {seat!r}: {exc}") from None


def _validate_key_file(seat: str, value: Any) -> None:
    from mi.llm.secrets import key_relpath  # the provider's own key-file name rule

    try:
        if not isinstance(value, str):
            raise NotConfigured("not a string")
        key_relpath(value)
    except NotConfigured as exc:
        raise PanelConfigError(
            f"seat {seat!r}: key_file must be a bare file name under secrets/, got {value!r}"
        ) from exc


def _normalize_sources(seat: str, value: Any) -> str | tuple[str, ...]:
    if isinstance(value, str):
        if value in SOURCE_SELECTORS:
            return value
        raise PanelConfigError(
            f"seat {seat!r}: sources must be 'all', 'tier1' or a list of source slugs, "
            f"got {value!r}"
        )
    if isinstance(value, list | tuple):
        slugs = tuple(value)
        if not slugs:
            raise PanelConfigError(f"seat {seat!r}: sources list must not be empty")
        for slug in slugs:
            if not isinstance(slug, str) or not slug.strip():
                raise PanelConfigError(f"seat {seat!r}: sources entries must be source slugs")
        return tuple(dict.fromkeys(slug.strip() for slug in slugs))
    raise PanelConfigError(
        f"seat {seat!r}: sources must be 'all', 'tier1' or a list of source slugs"
    )


# Initial roster from docs/05 Layer 2. Every seat defaults to mode="off".
INITIAL_ROSTER: Mapping[str, SeatConfig] = MappingProxyType(
    {
        "claude-opus-5-5": SeatConfig(
            name="claude-opus-5-5",
            provider="agy",
            model="claude-opus-5-5",
            mode="off",
            effort="high",
            weekly_cap=500,
            reserve_pct=0.0,
            bucket=GOOGLE_CLAUDE_GPT_GROUP,
        ),
        "claude-sonnet-5-5": SeatConfig(
            name="claude-sonnet-5-5",
            provider="agy",
            model="claude-sonnet-5-5",
            mode="off",
            effort="high",
            weekly_cap=500,
            reserve_pct=0.0,
            bucket=GOOGLE_CLAUDE_GPT_GROUP,
        ),
        "gemini-3.8-flash": SeatConfig(
            name="gemini-3.8-flash",
            provider="agy",
            model="gemini-3.8-flash",
            mode="off",
            effort="high",
            weekly_cap=500,
            reserve_pct=10.0,
            ask_min_unused_pct=25.0,
            ask_reset_within_hours=48.0,
            bucket=GOOGLE_GEMINI_GROUP,
        ),
        "gemini-4-argon": SeatConfig(
            name="gemini-4-argon",
            provider="agy",
            model="gemini-4-argon",
            mode="off",
            effort="high",
            weekly_cap=300,
            reserve_pct=15.0,
            ask_min_unused_pct=30.0,
            ask_reset_within_hours=36.0,
            bucket=GOOGLE_GEMINI_GROUP,
        ),
        "gemini-4-carbon": SeatConfig(
            name="gemini-4-carbon",
            provider="agy",
            model="gemini-4-carbon",
            mode="off",
            effort="high",
            weekly_cap=400,
            reserve_pct=10.0,
            ask_min_unused_pct=25.0,
            ask_reset_within_hours=48.0,
            bucket=GOOGLE_GEMINI_GROUP,
        ),
        "gpt-6-luna": SeatConfig(
            name="gpt-6-luna",
            provider="codex",
            model="gpt-6-luna",
            mode="off",
            effort="high",
            weekly_cap=500,
            reserve_pct=10.0,
            ask_min_unused_pct=25.0,
            ask_reset_within_hours=48.0,
        ),
        "gpt-6.1-sol": SeatConfig(
            name="gpt-6.1-sol",
            provider="codex",
            model="gpt-6.1-sol",
            mode="off",
            effort="high",
            weekly_cap=300,
            reserve_pct=15.0,
            ask_min_unused_pct=30.0,
            ask_reset_within_hours=36.0,
        ),
        "qwen3.8-max": SeatConfig(
            name="qwen3.8-max",
            provider="baba",
            model="qwen3.8-max",
            mode="off",
            effort="high",
            weekly_cap=500,
            reserve_pct=10.0,
            ask_min_unused_pct=25.0,
            ask_reset_within_hours=48.0,
        ),
        "gpt-oss-120b": SeatConfig(
            name="gpt-oss-120b",
            provider="agy",
            model="gpt-oss-120b",
            mode="off",
            effort="high",
            weekly_cap=500,
            reserve_pct=0.0,
            bucket=GOOGLE_CLAUDE_GPT_GROUP,
        ),
        # Subscription CLIs not yet seated above (Q9b): Claude Code and Qwen Code.
        "claude-cli-sonnet": SeatConfig(
            name="claude-cli-sonnet",
            provider="claude",
            model="sonnet",
            mode="off",
            effort="high",
            weekly_cap=500,
        ),
        "qwen-cli-coder": SeatConfig(
            name="qwen-cli-coder",
            provider="qwen",
            model="coder-model",
            mode="off",
            effort="high",
            weekly_cap=500,
        ),
        # Paid API seats (Q9b): nothing spends money until the owner enables a seat.
        "bulk-gpt-6.1-terra": SeatConfig(
            name="bulk-gpt-6.1-terra",
            provider="openai",
            model="gpt-6.1-terra",
            mode="off",
            cli_mode="api",
            # Q11a: medium under-annotated in the 2026-11-24 trial (house views encoded as
            # nothing or neutral); NOT FIT as configured, re-trial at high before enabling.
            effort="high",
            weekly_cap=2000,
            batch_size=15,
            # Bulk seats default to provider Batch APIs (about 50% cheaper); still mode off.
            delivery="batch",
            sources="all",
            weekly_usd_cap=DEFAULT_API_WEEKLY_USD_CAP,
        ),
        "tier1-gpt-6.2-sol": SeatConfig(
            name="tier1-gpt-6.2-sol",
            provider="openai",
            model="gpt-6.2-sol",
            mode="off",
            cli_mode="api",
            effort="high",
            weekly_cap=500,
            batch_size=10,
            delivery="sync",
            sources="tier1",
            weekly_usd_cap=DEFAULT_API_WEEKLY_USD_CAP,
        ),
        "tier1-claude-sonnet-5-5": SeatConfig(
            name="tier1-claude-sonnet-5-5",
            provider="anthropic",
            model="claude-sonnet-5-5",
            mode="off",
            cli_mode="api",
            effort="high",
            weekly_cap=500,
            batch_size=10,
            delivery="sync",
            sources="tier1",
            weekly_usd_cap=DEFAULT_API_WEEKLY_USD_CAP,
            # Q11a: the only non-OpenAI paid annotation seat, so the overlap sample (10% of
            # documents plus gold) gets a second family next to the OpenAI bulk seat.
            overlap=True,
        ),
        # Q11a triage seats: cheap worth-annotating decisions (bounded lead excerpt) for every
        # document a paid annotation seat may take. Haiku is the default; Luna the alternative.
        "triage-claude-haiku-5-5": SeatConfig(
            name="triage-claude-haiku-5-5",
            provider="anthropic",
            model="claude-haiku-5-5",
            mode="off",
            cli_mode="api",
            task="triage",
            effort="low",
            weekly_cap=20000,
            batch_size=15,
            delivery="sync",
            sources="all",
            weekly_usd_cap=DEFAULT_API_WEEKLY_USD_CAP,
            max_output_tokens=8000,
        ),
        "triage-gpt-6-luna": SeatConfig(
            name="triage-gpt-6-luna",
            provider="openai",
            model="gpt-6-luna",
            mode="off",
            cli_mode="api",
            task="triage",
            effort="low",
            weekly_cap=20000,
            batch_size=15,
            delivery="sync",
            sources="all",
            weekly_usd_cap=DEFAULT_API_WEEKLY_USD_CAP,
            max_output_tokens=8000,
        ),
    }
)


def _validate_relpath(relpath: str, field_name: str) -> str:
    cleaned = relpath.strip()
    if not cleaned:
        raise PanelConfigError(f"{field_name} must be non-empty")
    p = Path(cleaned)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        raise PanelConfigError(
            f"{field_name} must be a normalized relative path under MI_DATA_ROOT, got {relpath!r}"
        )
    return p.as_posix()


def _seat_name_collision(first: str, second: str) -> str:
    return (
        f"seat names {first!r} and {second!r} are the same seat "
        f"{canonical_seat_name(second)!r} (surrounding whitespace is not part of a seat name); "
        "configure it once"
    )


def _parse_seat(name: str, raw: Mapping[str, Any], defaults: Mapping[str, Any]) -> SeatConfig:
    if not isinstance(raw, Mapping):
        raise PanelConfigError(f"seat {name!r}: expected mapping, got {type(raw).__name__}")
    allowed = {
        "name",
        "seat",
        "id",
        "provider",
        "model",
        "mode",
        "run_mode",
        "cli_mode",
        "effort",
        "weekly_cap",
        "weekly_cap_docs",
        "weekly_budget",
        "weekly_call_budget",
        "reserve_pct",
        "reserve",
        "ask_min_unused_pct",
        "min_unused_pct",
        "ask_reset_within_hours",
        "reset_within_hours",
        "ask",
        "batch_size",
        "docs_per_batch",
        "priority",
        "active_window",
        "bucket",
        "quota_bucket",
        "delivery",
        "sources",
        "weekly_usd_cap",
        "max_output_tokens",
        "account",
        "base_url",
        "key_file",
        "structured_output",
        "task",
        "triage",
        "overlap",
    }
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise PanelConfigError(f"seat {name!r}: unknown keys {sorted(unknown)}")

    base = INITIAL_ROSTER.get(name)
    merged = {**defaults, **raw}

    provider = merged.get("provider", base.provider if base else None)
    model = merged.get("model", base.model if base else name)
    if not provider:
        raise PanelConfigError(f"seat {name!r}: missing required 'provider'")

    # Mode always defaults to "off" unless explicitly specified.
    mode_val = raw.get("mode", raw.get("run_mode", defaults.get("mode", "off")))

    weekly_cap = merged.get(
        "weekly_cap",
        merged.get(
            "weekly_cap_docs",
            merged.get(
                "weekly_budget",
                merged.get("weekly_call_budget", base.weekly_cap if base else 500),
            ),
        ),
    )
    reserve_pct = merged.get(
        "reserve_pct", merged.get("reserve", base.reserve_pct if base else 0.0)
    )

    ask_block = merged.get("ask")
    if ask_block is not None and not isinstance(ask_block, Mapping):
        raise PanelConfigError(f"seat {name!r}: 'ask' must be a mapping")
    ask_map = dict(ask_block) if isinstance(ask_block, Mapping) else {}
    unknown_ask = set(ask_map.keys()) - {
        "min_unused_pct",
        "ask_min_unused_pct",
        "reset_within_hours",
        "ask_reset_within_hours",
    }
    if unknown_ask:
        raise PanelConfigError(f"seat {name!r}.ask: unknown keys {sorted(unknown_ask)}")

    ask_min_unused = raw.get(
        "ask_min_unused_pct",
        raw.get(
            "min_unused_pct",
            ask_map.get(
                "min_unused_pct",
                ask_map.get(
                    "ask_min_unused_pct",
                    defaults.get(
                        "ask_min_unused_pct",
                        base.ask_min_unused_pct if base else 25.0,
                    ),
                ),
            ),
        ),
    )
    ask_reset_hours = raw.get(
        "ask_reset_within_hours",
        raw.get(
            "reset_within_hours",
            ask_map.get(
                "reset_within_hours",
                ask_map.get(
                    "ask_reset_within_hours",
                    defaults.get(
                        "ask_reset_within_hours",
                        base.ask_reset_within_hours if base else 48.0,
                    ),
                ),
            ),
        ),
    )

    batch_size = merged.get(
        "batch_size", merged.get("docs_per_batch", base.batch_size if base else 10)
    )
    effort = merged.get("effort", base.effort if base else "high")
    cli_mode = merged.get("cli_mode", base.cli_mode if base else "cli")
    priority = merged.get("priority", base.priority if base else 0)
    active_window = merged.get("active_window", base.active_window if base else None)
    bucket = merged.get("bucket", merged.get("quota_bucket", base.bucket if base else None))
    # Q9b API fields. A roster seat whose provider/mode is overridden must not inherit
    # API-only settings it can no longer use, so base values apply only to the same mode.
    same_mode = base is not None and base.cli_mode == str(cli_mode)
    # A roster seat moved to another provider does not inherit its Batch API delivery.
    delivery = merged.get(
        "delivery",
        base.delivery if same_mode and base and base.provider == str(provider) else "sync",
    )
    sources = merged.get("sources", base.sources if base else "all")
    weekly_usd_cap = merged.get(
        "weekly_usd_cap", base.weekly_usd_cap if same_mode and base else None
    )
    max_output_tokens = merged.get(
        "max_output_tokens", base.max_output_tokens if base else DEFAULT_MAX_OUTPUT_TOKENS
    )
    account = merged.get("account", base.account if same_mode and base else None)
    base_url = merged.get("base_url", base.base_url if same_mode and base else None)
    key_file = merged.get("key_file", base.key_file if same_mode and base else None)
    structured_output = merged.get(
        "structured_output", base.structured_output if same_mode and base else None
    )
    if isinstance(sources, list):
        sources = tuple(sources)
    task = merged.get("task", base.task if base else "annotation")
    # A changed mode or task re-derives the triage default (required for paid annotation).
    same_role = same_mode and base is not None and base.task == str(task)
    triage = merged.get("triage", base.triage if same_role and base else None)
    overlap = merged.get("overlap", base.overlap if same_role and base else False)

    return SeatConfig(
        name=name,
        provider=str(provider),
        model=str(model),
        mode=mode_val,
        cli_mode=str(cli_mode),
        effort=str(effort),
        weekly_cap=weekly_cap,
        reserve_pct=reserve_pct,
        ask_min_unused_pct=ask_min_unused,
        ask_reset_within_hours=ask_reset_hours,
        batch_size=batch_size,
        priority=priority,
        active_window=str(active_window) if active_window is not None else None,
        bucket=str(bucket) if bucket is not None else None,
        delivery=str(delivery),
        sources=sources,
        weekly_usd_cap=weekly_usd_cap,
        max_output_tokens=max_output_tokens,
        account=account,
        base_url=base_url,
        key_file=key_file,
        structured_output=structured_output,
        task=str(task),
        # A YAML boolean (unquoted off/on) is mapped by SeatConfig.
        triage=triage if triage is None or isinstance(triage, bool) else str(triage),
        overlap=overlap,
    )


@dataclass(frozen=True)
class PanelConfig:
    """Validated representation of ``etc/annotation_panel.yaml``."""

    seats: Mapping[str, SeatConfig] = field(default_factory=lambda: dict(INITIAL_ROSTER))
    reservations: Mapping[str, BucketReservation] = field(
        default_factory=lambda: dict(DEFAULT_BUCKET_RESERVATIONS)
    )
    build_lanes: BuildLaneConfig = field(default_factory=BuildLaneConfig)
    kill_switch_relpath: str = DEFAULT_KILL_SWITCH_RELPATH
    max_snapshot_age_minutes: float = 30.0
    # Q11a: pre-filter, audit and overlap sampling, triage excerpt length.
    selection: SelectionPolicy = field(default_factory=SelectionPolicy)

    def __post_init__(self) -> None:
        seats: dict[str, SeatConfig] = {}
        spelled: dict[str, str] = {}
        for key, cfg in dict(self.seats).items():
            name = canonical_seat_name(key)
            if name in seats:
                raise PanelConfigError(_seat_name_collision(spelled[name], key))
            seats[name], spelled[name] = cfg, key
        object.__setattr__(self, "seats", MappingProxyType(seats))
        try:  # API seats sharing a key file share one billing identity (mi.llm.billing)
            check_shared_keys(
                (provider, cfg.billing_options, f"seat {name!r}")
                for name, cfg in seats.items()
                if cfg.is_api and (provider := api_provider_class(cfg.provider)) is not None
            )
        except BillingIdentityError as exc:
            raise PanelConfigError(str(exc)) from None
        object.__setattr__(self, "reservations", MappingProxyType(dict(self.reservations)))
        rel = _validate_relpath(self.kill_switch_relpath, "kill_switch_relpath")
        object.__setattr__(self, "kill_switch_relpath", rel)
        age = self.max_snapshot_age_minutes
        if (
            isinstance(age, bool)
            or not isinstance(age, int | float)
            or not math.isfinite(age)
            or float(age) <= 0.0
            or float(age) > 30.0
        ):
            raise PanelConfigError(
                "max_snapshot_age_minutes must be a positive finite number <= 30"
            )
        object.__setattr__(self, "max_snapshot_age_minutes", float(age))

    def seat(self, name: str) -> SeatConfig:
        """Return the ``SeatConfig`` for ``name`` (any spelling of its canonical name);
        unconfigured seats default to ``off``."""
        key = canonical_seat_name(name)
        if key in self.seats:
            return self.seats[key]
        if key in INITIAL_ROSTER:
            return INITIAL_ROSTER[key]
        raise KeyError(f"unknown annotation seat {name!r}")

    def reservation_for(self, pool: QuotaPoolSpec) -> BucketReservation:
        return lookup_bucket_reservation(pool, self.reservations)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> PanelConfig:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise PanelConfigError("annotation_panel.yaml root must be a YAML mapping")
        allowed_top = {
            "version",
            "defaults",
            "seats",
            "reservations",
            "bucket_reservations",
            "build_lanes",
            "kill_switch_file",
            "kill_switch_path",
            "max_snapshot_age_minutes",
            "selection",
        }
        unknown_top = set(data.keys()) - allowed_top
        if unknown_top:
            raise PanelConfigError(
                f"unknown top-level keys in annotation_panel.yaml: {sorted(unknown_top)}"
            )

        defaults = data.get("defaults") or {}
        if not isinstance(defaults, Mapping):
            raise PanelConfigError("'defaults' in annotation_panel.yaml must be a mapping")

        # Start with every initial roster seat set to mode="off".
        seats: dict[str, SeatConfig] = dict(INITIAL_ROSTER)
        configured: dict[str, str] = {}  # canonical name -> the name as written

        def configure(written: Any, raw: Any) -> None:
            name = canonical_seat_name(written)
            if name in configured:  # e.g. "x" and "x " would be two configs of one seat
                raise PanelConfigError(_seat_name_collision(configured[name], str(written)))
            configured[name] = str(written)
            seats[name] = _parse_seat(name, raw, defaults)

        raw_seats = data.get("seats")
        if raw_seats is not None:
            if isinstance(raw_seats, Mapping):
                for s_name, s_val in raw_seats.items():
                    configure(s_name, s_val)
            elif isinstance(raw_seats, list):
                for idx, item in enumerate(raw_seats):
                    if not isinstance(item, Mapping):
                        raise PanelConfigError(f"seats[{idx}] must be a mapping")
                    s_name = item.get("name") or item.get("seat") or item.get("id")
                    if not s_name or not str(s_name).strip():
                        raise PanelConfigError(f"seats[{idx}] is missing 'name'")
                    configure(s_name, item)
            else:
                raise PanelConfigError("'seats' must be a mapping or list of mappings")

        reservations: dict[str, BucketReservation] = dict(DEFAULT_BUCKET_RESERVATIONS)
        raw_res = data.get("reservations", data.get("bucket_reservations"))
        if raw_res is not None:
            if not isinstance(raw_res, Mapping):
                raise PanelConfigError("'reservations' must be a mapping of bucket -> shares")
            parsed_res: dict[str, BucketReservation] = {}
            for b_name, b_val in raw_res.items():
                try:
                    parsed_res[str(b_name)] = BucketReservation.from_mapping(b_val)
                except ValueError as exc:
                    raise PanelConfigError(f"reservations.{b_name}: {exc}") from exc
            reservations = merge_bucket_reservations(parsed_res)

        try:
            build_lanes = BuildLaneConfig.from_mapping(data.get("build_lanes"))
        except ValueError as exc:
            raise PanelConfigError(str(exc)) from exc

        kill_rel = data.get(
            "kill_switch_file",
            data.get("kill_switch_path", DEFAULT_KILL_SWITCH_RELPATH),
        )
        max_age = data.get("max_snapshot_age_minutes", 30.0)
        try:
            selection = SelectionPolicy.from_mapping(data.get("selection"))
        except (SelectionPolicyError, TypeError) as exc:
            raise PanelConfigError(str(exc)) from exc
        return cls(
            seats=seats,
            reservations=reservations,
            build_lanes=build_lanes,
            kill_switch_relpath=str(kill_rel),
            max_snapshot_age_minutes=max_age,
            selection=selection,
        )

    @classmethod
    def from_yaml(cls, text: str) -> PanelConfig:
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise PanelConfigError(f"invalid YAML in annotation_panel.yaml: {exc}") from exc
        return cls.from_mapping(loaded)


def recommended_starting_panel_config() -> PanelConfig:
    """Return the starting roster modes from ``docs/05-news-dataset-and-grading.md``:
    - ``auto`` only for ``agy`` ``claude-opus-5-5`` and ``claude-sonnet-5-5``
    - ``ask`` for Gemini, Codex, and Qwen
    - ``off`` for everything else (including ``gpt-oss-120b`` and every Q9b CLI/API seat:
      nothing spends money until the owner enables a seat)
    """
    seats: dict[str, SeatConfig] = {}
    for name, base in INITIAL_ROSTER.items():
        if name in ("claude-opus-5-5", "claude-sonnet-5-5"):
            mode: SeatMode = "auto"
        elif name in (
            "gemini-3.8-flash",
            "gemini-4-argon",
            "gemini-4-carbon",
            "gpt-6-luna",
            "gpt-6.1-sol",
            "qwen3.8-max",
        ):
            mode = "ask"
        else:
            mode = "off"
        seats[name] = replace(base, mode=mode, batch_size=15)
    return PanelConfig(seats=seats)


def panel_config_path(settings: Settings | None = None) -> Path:
    """Return ``<MI_DATA_ROOT>/etc/annotation_panel.yaml`` after checking the data-root guard."""
    root = check_data_root(settings or Settings())
    return root / PANEL_CONFIG_RELPATH


def load_panel_config(settings: Settings | None = None) -> PanelConfig:
    """Read ``<MI_DATA_ROOT>/etc/annotation_panel.yaml``; return all-off default if absent."""
    root = check_data_root(settings or Settings())
    try:
        raw = read_private(root, PANEL_CONFIG_RELPATH)
    except SandboxError as exc:
        raise DataRootError(str(exc)) from exc
    if raw is None:
        return PanelConfig()
    return PanelConfig.from_yaml(raw)


def write_panel_config(
    content: str | Mapping[str, Any],
    *,
    settings: Settings | None = None,
) -> Path:
    """Atomically write ``etc/annotation_panel.yaml`` under the guarded data root."""
    root = check_data_root(settings or Settings())
    text = content if isinstance(content, str) else yaml.safe_dump(dict(content), sort_keys=False)
    # Validate before writing so an invalid config never lands on disk.
    PanelConfig.from_yaml(text)
    try:
        private_dir(root, "etc")
        write_private(root, PANEL_CONFIG_RELPATH, text)
    except SandboxError as exc:
        raise DataRootError(str(exc)) from exc
    return root / PANEL_CONFIG_RELPATH


class PanelConfigLoader:
    """Hot-reloading reader for ``<MI_DATA_ROOT>/etc/annotation_panel.yaml``.

    Re-checks the file on every tick so changes to seat modes, caps, reserves, or thresholds
    take effect on the next tick without redeploying or restarting the worker.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings
        self._cached: PanelConfig | None = None
        self._last_sha: str | None = None
        self._reloads: int = 0

    @property
    def reloads(self) -> int:
        return self._reloads

    def load(self) -> PanelConfig:
        root = check_data_root(self._settings or Settings())
        try:
            raw = read_private(root, PANEL_CONFIG_RELPATH)
        except SandboxError as exc:
            raise DataRootError(str(exc)) from exc

        if raw is None:
            sha = "__absent__"
            if self._cached is None or self._last_sha != sha:
                self._cached = PanelConfig()
                self._last_sha = sha
                self._reloads += 1
            return self._cached

        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if self._cached is None or self._last_sha != sha:
            self._cached = PanelConfig.from_yaml(raw)
            self._last_sha = sha
            self._reloads += 1
        return self._cached


# --- Global kill switch under the guarded data root ----------------------------------------


def _resolve_kill_switch_relpaths(panel: PanelConfig | None = None) -> tuple[str, ...]:
    candidates: list[str] = []
    env_val = os.environ.get(KILL_SWITCH_ENV, "").strip()
    if env_val:
        candidates.append(_validate_relpath(env_val, KILL_SWITCH_ENV))
    if panel is not None:
        candidates.append(panel.kill_switch_relpath)
    for rel in FALLBACK_KILL_SWITCH_RELPATHS:
        if rel not in candidates:
            candidates.append(rel)
    return tuple(candidates)


def _exists_under_root_nofollow(root: Path, relpath: str) -> bool:
    """Return True if ``root/relpath`` exists (including as a symlink), refusing symlinks on
    intermediate directories by failing closed (returning True)."""
    parts = Path(_validate_relpath(relpath, "kill_switch")).parts
    *dirs, leaf = parts
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for d in dirs:
            try:
                next_fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                return False
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EACCES, errno.EPERM):
                    # A symlinked or inaccessible parent directory fails closed (kill active).
                    return True
                raise
            os.close(fd)
            fd = next_fd
        try:
            os.stat(leaf, dir_fd=fd, follow_symlinks=False)
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return True
    finally:
        os.close(fd)


def check_kill_switch(
    *,
    settings: Settings | None = None,
    panel: PanelConfig | None = None,
) -> tuple[bool, Path | None]:
    """Return ``(active, matched_path)`` for the global annotation kill switch under ``MI_DATA_ROOT``."""
    root = check_data_root(settings or Settings())
    for rel in _resolve_kill_switch_relpaths(panel):
        if _exists_under_root_nofollow(root, rel):
            return True, root / rel
    return False, None


def is_kill_switch_active(
    *,
    settings: Settings | None = None,
    panel: PanelConfig | None = None,
) -> bool:
    active, _ = check_kill_switch(settings=settings, panel=panel)
    return active


def engage_kill_switch(
    reason: str = "engaged",
    *,
    settings: Settings | None = None,
    panel: PanelConfig | None = None,
) -> Path:
    """Create the global kill-switch file under ``MI_DATA_ROOT``."""
    root = check_data_root(settings or Settings())
    rel = panel.kill_switch_relpath if panel is not None else DEFAULT_KILL_SWITCH_RELPATH
    env_val = os.environ.get(KILL_SWITCH_ENV, "").strip()
    if env_val:
        rel = _validate_relpath(env_val, KILL_SWITCH_ENV)
    try:
        write_private(root, rel, (reason.strip() or "engaged") + "\n")
    except SandboxError as exc:
        raise DataRootError(str(exc)) from exc
    return root / rel


def _unlink_under_root_nofollow(root: Path, relpath: str) -> None:
    """Unlink ``root/relpath`` using directory descriptors without following symlinks.

    Missing intermediate directories or a missing target entry are ignored; symlinked or
    non-directory intermediate components are refused with :class:`DataRootError`.
    """
    parts = Path(_validate_relpath(relpath, "kill_switch")).parts
    *dirs, leaf = parts
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for d in dirs:
            try:
                next_fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except FileNotFoundError:
                return
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    s_err = SandboxError(f"refusing to follow {d!r}: not a plain file or dir")
                    raise DataRootError(str(s_err)) from s_err
                raise DataRootError(f"cannot traverse {d!r} under {root}: {exc}") from exc
            os.close(fd)
            fd = next_fd
        try:
            os.unlink(leaf, dir_fd=fd)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise DataRootError(f"cannot unlink {relpath!r} under {root}: {exc}") from exc
    finally:
        os.close(fd)


def clear_kill_switch(
    *,
    settings: Settings | None = None,
    panel: PanelConfig | None = None,
) -> None:
    """Remove any active kill-switch files under ``MI_DATA_ROOT`` without following symlinks."""
    root = check_data_root(settings or Settings())
    first_error: DataRootError | None = None
    for rel in _resolve_kill_switch_relpaths(panel):
        try:
            _unlink_under_root_nofollow(root, rel)
        except DataRootError as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error
