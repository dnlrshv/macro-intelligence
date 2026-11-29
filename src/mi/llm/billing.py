"""Billing identity of paid API routes (Q9b; owner decision 2026-11-22).

A first-party provider (``anthropic``, ``openai``, ``deepseek``) is one billing identity: every
route of it bills to the provider's own budget account with the provider's own key file,
whatever the seat or model. Its monthly budget and a monthly billing stop (a billing or
insufficient-quota error) therefore cover the entire provider. Configuration that would split a
first-party provider's billing is refused when it is loaded (a panel seat, a routing entry, a
route or provider built in code), before any reservation or request (fail closed):

* an ``account`` other than the provider's own (an alternate account label);
* a ``base_url`` other than the provider's priced endpoint: its prices and its billing stop hold
  there, and another endpoint would need another account (the refusal never echoes the URL,
  which can carry credentials);
* a ``key_file`` other than the provider's own (``default_key_file``): one provider-owned key
  file per provider. A key file of another name has no owner, so a route of another identity
  loaded from another configuration could share it (a shared-key alias no single configuration
  can see);
* a shared-key alias: a route of another identity (the generic ``openai_compat``, or another
  provider) using a first-party provider's key file or calling a first-party endpoint, or two
  routes of a configuration sharing a key file under different accounts.

These checks run again before the key is read.

The generic OpenAI-compatible route (``openai_compat``) keeps its own ``account`` per route, for
local or other compatible servers with their own prices and budgets; it names its endpoint.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from mi.llm.providers.api_base import APIProvider


class BillingIdentityError(ValueError):
    """A route that would split a provider's billing identity. A configuration error, never a
    provider failure: the router does not fail over on it and no call is made."""


def first_party_providers() -> tuple[type[APIProvider], ...]:
    """The first-party API providers: each is one billing identity, its own account."""
    from mi.llm.providers import REGISTRY
    from mi.llm.providers.api_base import APIProvider

    return tuple(
        cls for cls in REGISTRY.values() if issubclass(cls, APIProvider) and cls.first_party
    )


def billing_account(cls: type[APIProvider], options: Mapping[str, Any], where: str) -> str:
    """The budget account a route of provider ``cls`` with ``options`` bills to, or
    :class:`BillingIdentityError` (prefixed with ``where``) for a route that would split a
    first-party provider's billing."""
    account = options.get("account")
    if cls.first_party:
        if account is not None and str(account) != cls.account:
            raise BillingIdentityError(
                f"{where}: account {account!r}: {cls.name} is a first-party provider, billed as "
                f"one account, {cls.account!r}, whose monthly budget and billing stop cover all "
                f"of {cls.name}; alternate account labels are refused"
            )
        key_file = str(options.get("key_file") or cls.default_key_file)
        if key_file != cls.default_key_file:
            raise BillingIdentityError(
                f"{where}: key file {key_file!r}: {cls.name} reads its key from its own key file "
                f"{cls.default_key_file!r} only (one provider-owned key file per provider); a key "
                "file of another name has no owner, and a route of another billing identity could "
                "share it (shared-key alias)"
            )
        base_url = options.get("base_url")
        if base_url is not None and not _same_endpoint(base_url, cls.default_base_url):
            # The URL itself is never echoed: it can carry credentials (userinfo).
            raise BillingIdentityError(
                f"{where}: base_url: {cls.name} is billed at its priced endpoint "
                f"{cls.default_base_url} only; another endpoint would need its own account, and "
                "alternate account labels are refused"
            )
        return cls.account
    account = str(account or cls.account)
    key_file = str(options.get("key_file") or cls.default_key_file)
    host = _host(options.get("base_url") or cls.default_base_url)
    for first in first_party_providers():
        if account == first.account:
            raise BillingIdentityError(
                f"{where}: account {account!r} is the first-party provider {first.name}'s billing "
                f"identity; a {cls.name} route bills to an account of its own"
            )
        if key_file == first.default_key_file:
            raise BillingIdentityError(
                f"{where}: key file {key_file!r} is {first.name}'s credential: a {cls.name} route "
                f"using it would bill {first.name} outside its billing identity (shared-key "
                f"alias); configure provider {first.name!r} instead"
            )
        first_host = _host(first.default_base_url)
        if host and first_host and (host == first_host or host.endswith(f".{first_host}")):
            raise BillingIdentityError(
                f"{where}: base_url host {host!r} is {first.name}'s endpoint, billed by "
                f"{first.name}; configure provider {first.name!r} instead"
            )
    return account


def check_shared_keys(routes: Iterable[tuple[type[APIProvider], Mapping[str, Any], str]]) -> None:
    """Refuse a configuration whose API routes (``(provider class, options, where)``) share a key
    file under different accounts: a shared key is one billing identity."""
    seen: dict[str, tuple[str, str]] = {}
    for cls, options, where in routes:
        account = billing_account(cls, options, where)
        key_file = str(options.get("key_file") or cls.default_key_file)
        first_account, first_where = seen.setdefault(key_file, (account, where))
        if first_account != account:
            raise BillingIdentityError(
                f"{where}: key file {key_file!r} bills to account {account!r} here but to "
                f"{first_account!r} in {first_where}; routes sharing a key file share one billing "
                "identity (shared-key alias)"
            )


def _host(url: Any) -> str | None:
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        host = httpx.URL(url.strip()).host
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    return host.lower().rstrip(".") or None


def _same_endpoint(url: Any, default: str) -> bool:
    if not isinstance(url, str):
        return False
    try:
        given, expected = httpx.URL(url.strip()), httpx.URL(default)
    except (httpx.InvalidURL, TypeError, ValueError):
        return False
    return (
        given.scheme == expected.scheme
        and given.host.lower().rstrip(".") == expected.host.lower().rstrip(".")
        and given.port == expected.port
        and given.path.rstrip("/") == expected.path.rstrip("/")
        and not given.query
        and not given.fragment
        and not given.userinfo
    )
