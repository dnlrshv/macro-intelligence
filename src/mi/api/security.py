"""Fail-closed data-root, token, and private-interface configuration."""

import hmac
import ipaddress
import os
import subprocess

from starlette.responses import JSONResponse

from mi.core.guard import DataRootError, check_data_root
from mi.core.settings import Settings


def load_token(settings: Settings) -> str:
    root = check_data_root(settings)
    token = os.environ.get("MI_API_TOKEN")
    if token is None:
        path = root / "keychain" / "api-token"
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise DataRootError("API keychain file escapes the data root")
        try:
            token = resolved.read_text().strip()
        except OSError as exc:
            raise RuntimeError("Set MI_API_TOKEN or create data-root/keychain/api-token") from exc
    if not token or not token.isascii() or any(c.isspace() for c in token):
        raise RuntimeError("API token must be a nonempty ASCII bearer token without whitespace")
    return token


def bind_host(host: str | None = None, *, allow_wildcard: bool = False) -> str:
    if host is None:
        try:
            proc = subprocess.run(
                ["tailscale", "ip", "-4"], capture_output=True, text=True, check=False, timeout=120
            )
            host = proc.stdout.strip().splitlines()[0] if proc.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, IndexError):
            host = None
        host = host or "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("Bind host must be a loopback or Tailscale IP literal") from exc
    if address.is_unspecified:
        if allow_wildcard:
            return host
        raise ValueError("Wildcard binding requires --allow-wildcard")
    tailnet = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
    if not address.is_loopback and not any(address in network for network in tailnet):
        raise ValueError("Bind host must be a loopback or Tailscale IP")
    return host


class BearerAuth:
    """Authenticate every HTTP request, including discovery, before reading its body."""

    def __init__(self, app, token: str):
        self.app = app
        self.token = token.encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
            parts = headers[0].split() if len(headers) == 1 else []
            candidate = parts[1] if len(parts) == 2 and parts[0].lower() == b"bearer" else b""
            valid = hmac.compare_digest(candidate, self.token)
            if not valid:
                await JSONResponse(
                    {"detail": "Bearer authentication required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )(scope, receive, send)
                return
        await self.app(scope, receive, send)
