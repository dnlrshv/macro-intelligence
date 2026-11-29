"""Public destination resolution shared by collector fetch transports."""

from __future__ import annotations

import ipaddress
import socket

import httpx


def resolve_public_addresses(host: str, port: int) -> tuple[str, ...]:
    """Resolve a host and return pinned public addresses, rejecting mixed/private DNS answers."""
    try:
        literal = ipaddress.ip_address(host)
        addresses = {literal}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(result[4][0])
                for result in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            }
        except OSError as exc:
            raise httpx.ConnectError("article hostname could not be resolved safely") from exc
        except ValueError as exc:
            raise ValueError("article hostname could not be resolved safely") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("article destination is not publicly routable")

    nat64_prefixes = (
        ipaddress.ip_network("64:ff9b::/96"),
        ipaddress.ip_network("64:ff9b:1::/48"),
    )
    if any(
        isinstance(address, ipaddress.IPv6Address)
        and any(address in prefix for prefix in nat64_prefixes)
        for address in addresses
    ):
        raise ValueError("NAT64 destinations are not allowed")
    return tuple(sorted(str(address) for address in addresses))
