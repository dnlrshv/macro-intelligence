"""Per-task YAML routing and failover across providers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from mi.llm.billing import billing_account, check_shared_keys
from mi.llm.delivery import check_delivery
from mi.llm.providers import REGISTRY, APIProvider, Provider
from mi.llm.quota import resolve_quota_pool
from mi.llm.types import (
    AllProvidersFailed,
    Document,
    LLMError,
    LLMResult,
    NotConfigured,
    ProviderUnavailable,
    error_text,
)

ROUTING_ENV = "MI_LLM_ROUTING"
_ENTRY_KEYS = ("provider", "model", "mode")


@dataclass(frozen=True)
class RouteEntry:
    provider: str
    model: str
    mode: str
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A route built in code (or copied with dataclasses.replace) is checked like a parsed
        # one: a batch delivery (panel seats only) never reaches a synchronous provider, and a route
        # that would split a first-party provider's billing identity is refused.
        if "delivery" in self.options:
            check_delivery(self.options["delivery"], f"route {self.label}")
        if (api := self.api_provider) is not None:
            billing_account(api, self.options, f"route {self.label}")

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}/{self.mode}"

    @property
    def api_provider(self) -> type[APIProvider] | None:
        """The paid API provider class of an API route, else None."""
        cls = REGISTRY.get(self.provider)
        if self.mode == "api" and isinstance(cls, type) and issubclass(cls, APIProvider):
            return cls
        return None

    def build(self) -> Provider:
        return REGISTRY[self.provider](self.model, self.mode, **dict(self.options))


def _parse_entry(raw: Any, defaults: Mapping[str, Any], where: str) -> RouteEntry:
    if isinstance(raw, list | tuple):
        if len(raw) != 3:
            raise ValueError(f"{where}: expected [provider, model, mode], got {raw!r}")
        provider, model, mode = (str(x) for x in raw)
        options: dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        missing = [k for k in _ENTRY_KEYS if k not in raw]
        if missing:
            raise ValueError(f"{where}: missing {missing}")
        provider, model, mode = (str(raw[k]) for k in _ENTRY_KEYS)
        options = {k: v for k, v in raw.items() if k not in _ENTRY_KEYS}
    else:
        raise ValueError(f"{where}: entry must be a list or mapping, got {raw!r}")
    if provider not in REGISTRY:
        raise ValueError(f"{where}: unknown provider {provider!r} (known: {sorted(REGISTRY)})")
    if mode not in REGISTRY[provider].modes:
        raise ValueError(f"{where}: {provider} supports modes {REGISTRY[provider].modes}")
    merged = {**defaults, **options}
    if "delivery" in merged:  # synchronous only; provider Batch APIs run via panel seats
        check_delivery(merged["delivery"], where)
    return RouteEntry(provider, model, mode, merged)


@dataclass(frozen=True)
class Routing:
    tasks: Mapping[str, tuple[RouteEntry, ...]]

    def __post_init__(self) -> None:
        # Routes sharing a key file share one billing identity (mi.llm.billing).
        check_shared_keys(
            (api, entry.options, f"task {task!r} route {entry.label}")
            for task, entries in self.tasks.items()
            for entry in entries
            if (api := entry.api_provider) is not None
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Routing:
        if not isinstance(data, Mapping) or not isinstance(data.get("tasks"), Mapping):
            raise ValueError("routing config needs a 'tasks' mapping")
        defaults = dict(data.get("defaults") or {})
        tasks: dict[str, tuple[RouteEntry, ...]] = {}
        for task, entries in data["tasks"].items():
            if not isinstance(entries, list) or not entries:
                raise ValueError(f"task {task!r}: needs a non-empty list of entries")
            tasks[str(task)] = tuple(
                _parse_entry(e, defaults, f"task {task!r} entry {i}") for i, e in enumerate(entries)
            )
        return cls(tasks)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Routing:
        path = path or os.environ.get(ROUTING_ENV)
        if path:
            text = Path(path).read_text(encoding="utf-8")
        else:
            text = resources.files("mi.llm").joinpath("routing.yaml").read_text(encoding="utf-8")
        return cls.from_mapping(yaml.safe_load(text))

    def route(self, task: str) -> tuple[RouteEntry, ...]:
        if task in self.tasks:
            return self.tasks[task]
        if "default" in self.tasks:
            return self.tasks["default"]
        raise KeyError(f"no route for task {task!r} and no 'default' route")

    def providers(self) -> list[RouteEntry]:
        """Distinct (backend, quota pool) groups, each with its first model.

        Backends identify the CLI executable or API base URL/key variable. Quota pools
        also isolate Gemini from Claude/GPT models behind the same agy executable.
        """
        seen: dict[tuple[str, ...], RouteEntry] = {}
        for entries in self.tasks.values():
            for e in entries:
                try:
                    backend = preflight_group(e.build())
                except ValueError:  # invalid entry: keep it so preflight reports it
                    backend = (e.label,)
                seen.setdefault(backend, e)
        return list(seen.values())


def preflight_group(provider: Provider) -> tuple[str, ...]:
    """Do not share a healthy login probe across independently exhausted quota pools."""
    pool = resolve_quota_pool(provider.name, provider.model)
    return (*provider.backend, pool.pool_id)


@dataclass(frozen=True)
class PanelResult:
    entry: RouteEntry
    result: LLMResult | None = None
    error: LLMError | None = None


class Router:
    """Implements `complete(task, prompt, json_schema, documents)` over a task's route."""

    def __init__(self, routing: Routing | None = None) -> None:
        self.routing = routing or Routing.load()
        self._preflight_failures: list[tuple[str, str]] = []

    def preflight(self, task: str) -> Router:
        """Probe this task's route, keeping model-specific failures local to their model.

        The selection is local to one batch: later batches probe fresh, and the original
        router is never mutated. Execution still fails over if auth/quota changes after a probe.
        """
        statuses: dict[tuple[str, ...], str] = {}
        shared: dict[tuple[str, ...], str] = {}
        usable: list[RouteEntry] = []
        failures: list[tuple[str, str]] = []
        for entry in self.routing.route(task):
            try:
                provider = entry.build()
                backend = preflight_group(provider)
                key = (*backend, provider.model)
                if key not in statuses:
                    statuses[key] = shared.get(backend) or provider.probe()
                    # A healthy backend or missing login/executable covers its routes.
                    # Quota and generic errors may be specific to the requested model.
                    if statuses[key] in {"OK", "AUTH_EXPIRED", "NOT_CONFIGURED"}:
                        shared[backend] = statuses[key]
                status = statuses[key]
            except ValueError:
                status = "ERROR"
            if status == "OK":
                usable.append(entry)
            else:
                failures.append((entry.label, f"{status}: preflight"))
        if not usable:
            raise AllProvidersFailed(task, failures)
        selected = Router(Routing({task: tuple(usable)}))
        selected._preflight_failures = failures
        return selected

    def complete(
        self,
        task: str,
        prompt: str,
        json_schema: Mapping[str, Any],
        documents: Sequence[Document | Mapping[str, Any]] | None = None,
    ) -> LLMResult:
        failures = list(self._preflight_failures)
        for entry in self.routing.route(task):
            try:
                return entry.build().complete(task, prompt, json_schema, documents)
            except (ProviderUnavailable, NotConfigured) as exc:
                status = getattr(exc, "status", "NOT_CONFIGURED")
                failures.append((entry.label, f"{status}: {error_text(exc)}"))
        raise AllProvidersFailed(task, failures)

    def panel(self, task: str) -> tuple[tuple[RouteEntry, Router], ...]:
        """Isolated routes for every enabled seat supplied by the panel policy.

        Each seat can select different missing documents and use its own quota gate.
        Failover remains confined to ordinary ``complete`` tasks.
        """
        return tuple(
            (entry, Router(Routing({task: (entry,)}))) for entry in self.routing.route(task)
        )

    def complete_panel(
        self,
        task: str,
        prompt: str,
        json_schema: Mapping[str, Any],
        documents: Sequence[Document | Mapping[str, Any]] | None = None,
    ) -> tuple[PanelResult, ...]:
        """Run every enabled entry, retaining seat-local errors and successes."""
        results = []
        for entry, _router in self.panel(task):
            try:
                result = entry.build().complete(task, prompt, json_schema, documents)
            except LLMError as exc:
                results.append(PanelResult(entry, error=exc))
            else:
                results.append(PanelResult(entry, result=result))
        return tuple(results)
