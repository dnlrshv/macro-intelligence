"""Per-source TLS trust pins (ported from trading-bot ``tls_trust``).

A source may deliberately trust one named CA bundle for an explicit list of domains. This is not
``verify_tls: false``: certificate verification stays fully on, and a pinned, provenance-documented
root is added to the default public roots for the listed domains only.

* The bundle is ``<MI_DATA_ROOT>/tls_ca/<ca_bundle>.pem``. It is never installed into the host's
  trust store.
* ``fingerprints_sha256`` pins the bundle: the SHA-256 of every certificate in it must match the
  pinned set exactly (an extra certificate widens trust as much as a swapped one), otherwise the
  load fails closed.
* :func:`scoped_transport` dispatches every request by host, so a redirect off a listed domain
  drops back to the default public roots.
* Browser modes use the same transport: Chromium keeps its default trust (it is never given a
  process-wide certificate-error bypass, which would be keyed on the chain rather than the host),
  and each HTTPS request to the listed domains is sent by httpx instead, one hop at a time (see
  :mod:`mi.collectors.browser`).
* ``public_cffi`` follows redirects hop by hop and sends only the HTTPS hops to the listed domains
  through a session trusting the default roots plus the bundle (see :mod:`mi.collectors.cffi`).
"""

from __future__ import annotations

import hashlib
import re
import ssl
from pathlib import Path

import certifi
import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

TLS_CA_DIRNAME = "tls_ca"
BUNDLE_NAME_PATTERN = r"^[a-z0-9][a-z0-9_]*$"
_DOMAIN_RE = re.compile(r"^(\*\.)?([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}$|^localhost$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PEM_BEGIN = "-----BEGIN CERTIFICATE-----"
_PEM_END = "-----END CERTIFICATE-----"


class TlsTrustError(RuntimeError):
    """A pinned CA bundle is missing, unreadable, symlinked, or fails its fingerprint pins."""


def normalize_fingerprint(value: str) -> str:
    """Lowercase a SHA-256 fingerprint and strip colon/space separators."""
    return value.replace(":", "").replace(" ", "").strip().lower()


class TlsTrust(BaseModel):
    """A named CA bundle trusted for an explicit set of domains only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ca_bundle: str = Field(min_length=1, pattern=BUNDLE_NAME_PATTERN)
    domains: tuple[str, ...] = Field(min_length=1)
    fingerprints_sha256: tuple[str, ...] = Field(min_length=1)
    provenance: str = Field(min_length=1)

    @field_validator("domains")
    @classmethod
    def _check_domains(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for domain in value:
            if not _DOMAIN_RE.fullmatch(domain):
                raise ValueError(
                    f"invalid tls_trust domain {domain!r}: expected a lowercase hostname "
                    "optionally prefixed with a single '*.' wildcard label"
                )
        return value

    @field_validator("fingerprints_sha256")
    @classmethod
    def _check_fingerprints(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(normalize_fingerprint(item) for item in value)
        for original, item in zip(value, normalized, strict=True):
            if not _SHA256_HEX_RE.fullmatch(item):
                raise ValueError(f"invalid SHA-256 fingerprint {original!r}: expected 64 hex chars")
        if len(set(normalized)) != len(normalized):
            raise ValueError("duplicate SHA-256 fingerprints in tls_trust.fingerprints_sha256")
        return normalized

    def covers_host(self, host: str) -> bool:
        """True when ``host`` is inside this bundle's explicit domain scope."""
        candidate = host.strip().lower().rstrip(".")
        if not candidate:
            return False
        for domain in self.domains:
            if domain.startswith("*."):
                prefix, separator, suffix = candidate.partition(".")
                if prefix and separator and suffix == domain[2:]:
                    return True
            elif candidate == domain:
                return True
        return False


def bundle_dir(data_root: Path) -> Path:
    return data_root / TLS_CA_DIRNAME


def resolve_bundle_path(ca_bundle: str, directory: Path) -> Path:
    """Resolve a bundle name to a PEM inside ``directory``, fail-closed.

    Rejects a symlink and anything resolving outside the directory, so a config value can never
    point the trust store at an arbitrary file.
    """
    root = directory.resolve()
    candidate = root / f"{ca_bundle}.pem"
    if candidate.is_symlink():
        raise TlsTrustError(f"CA bundle {ca_bundle!r} is a symlink; refusing to load it")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise TlsTrustError(f"CA bundle {ca_bundle!r} resolves outside {root}")
    if not resolved.is_file():
        raise TlsTrustError(f"CA bundle {ca_bundle!r} not found at {candidate}")
    return resolved


def _parse_pem_certificates(text: str, *, path: Path) -> list[bytes]:
    certificates: list[bytes] = []
    cursor = 0
    while (start := text.find(_PEM_BEGIN, cursor)) != -1:
        end = text.find(_PEM_END, start)
        if end == -1:
            raise TlsTrustError(f"CA bundle {path} has an unterminated PEM block")
        block = text[start : end + len(_PEM_END)]
        try:
            certificates.append(ssl.PEM_cert_to_DER_cert(block))
        except ValueError as exc:
            raise TlsTrustError(f"CA bundle {path} contains an undecodable PEM block") from exc
        cursor = end + len(_PEM_END)
    if not certificates:
        raise TlsTrustError(f"CA bundle {path} contains no PEM certificates")
    return certificates


def verified_bundle(trust: TlsTrust, directory: Path) -> tuple[str, list[bytes]]:
    """Read the bundle once and check its pins; returns the re-encoded PEM and the DER certs."""
    path = resolve_bundle_path(trust.ca_bundle, directory)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise TlsTrustError(f"CA bundle {path} is unreadable: {exc}") from exc
    certificates = _parse_pem_certificates(text, path=path)
    actual = {hashlib.sha256(der).hexdigest() for der in certificates}
    expected = set(trust.fingerprints_sha256)
    if actual != expected:
        raise TlsTrustError(
            f"CA bundle {path} does not match its pinned fingerprints "
            f"(expected {sorted(expected)}, found {sorted(actual)})"
        )
    return "".join(ssl.DER_cert_to_PEM_cert(der) for der in certificates), certificates


def build_ssl_context(trust: TlsTrust, directory: Path) -> ssl.SSLContext:
    """A verifying SSL context: the default public roots plus the pinned CA."""
    pem, _ = verified_bundle(trust, directory)
    context = ssl.create_default_context(cafile=certifi.where())
    context.load_verify_locations(cadata=pem)
    return context


class DomainScopedTransport(httpx.BaseTransport):
    """Send HTTPS requests to covered hosts through the extra-CA transport, all else default."""

    def __init__(
        self, trust: TlsTrust, *, scoped: httpx.BaseTransport, default: httpx.BaseTransport
    ) -> None:
        self._trust = trust
        self._scoped = scoped
        self._default = default

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        transport = self._default
        if request.url.scheme == "https" and self._trust.covers_host(request.url.host):
            transport = self._scoped
        return transport.handle_request(request)

    def close(self) -> None:
        try:
            self._scoped.close()
        finally:
            self._default.close()


def scoped_transport(trust: TlsTrust | None, directory: Path) -> httpx.BaseTransport | None:
    """A transport applying the pinned CA to the listed domains only (``None`` without trust)."""
    if trust is None:
        return None
    from mi.collectors.http import ValidatedHTTPTransport

    return DomainScopedTransport(
        trust,
        scoped=ValidatedHTTPTransport(verify=build_ssl_context(trust, directory)),
        default=ValidatedHTTPTransport(verify=True),
    )
