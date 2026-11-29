"""Fixtures for the collector tests: a local HTTP site, a scratch Postgres, a data root.

DB tests need MI_TEST_PG_DSN (any database on a server where the role may CREATE DATABASE); they
run in their own scratch database so they can delete rows freely. Nothing here touches the
network beyond 127.0.0.1.
"""

from __future__ import annotations

import ssl
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from mi.collectors.blobs import BlobStore
from mi.collectors.sources import SourceRef
from mi.collectors.web import CollectResult, WebCollector
from mi.core.settings import Settings, get_settings, normalise_pg_dsn
from mi.db import migrate
from mi.db.engine import make_engine, session_factory
from mi.db.models import LicenseClass, Source
from tests.work_window_clock import host_work_clock  # noqa: F401

from .certs import Authority, make_ca, write_leaf

_LOCAL_SITE_PORTS: set[int] = set()


@pytest.fixture(autouse=True)
def _no_host_memory_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collector tests drive fake browsers: the host's real free memory must not refuse them.
    The memory preflight itself is tested with an injected reader and an explicit floor."""
    monkeypatch.setenv("MI_BROWSER_MIN_FREE_MB", "0")


@pytest.fixture(autouse=True)
def _close_leaked_browser() -> Iterator[None]:
    """Many tests fetch with a client they never close. Production code always closes its
    client; here a leaked one would hold this worker process's single browser claim (see
    mi.collectors.browser_guard) into the next test, so it is closed at teardown."""
    yield
    from mi.collectors.browser_guard import process_browser_owner

    owner = process_browser_owner()
    if owner is not None:
        owner.close_browser()


@dataclass
class Route:
    body: bytes | Callable[[], bytes] = b""
    content_type: str = "text/html; charset=utf-8"
    etag: str | None = None
    last_modified: str | None = None
    status: int = 200
    fail_times: int = 0  # answer 503 this many times before serving
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Req:
    path: str
    headers: dict[str, str]
    at: float
    status: int


class Site:
    """A threaded HTTP server on 127.0.0.1 with scriptable routes and a request log."""

    def __init__(
        self, *, ssl_context: ssl.SSLContext | None = None, host: str = "127.0.0.1"
    ) -> None:
        self.routes: dict[str, Route] = {}
        self.requests: list[Req] = []
        self._lock = threading.Lock()
        site = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                site._serve(self)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        _LOCAL_SITE_PORTS.add(self._server.server_address[1])
        if ssl_context is not None:
            self._server.socket = ssl_context.wrap_socket(self._server.socket, server_side=True)
        scheme = "https" if ssl_context is not None else "http"
        self.base = f"{scheme}://{host}:{self._server.server_address[1]}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        _LOCAL_SITE_PORTS.discard(self._server.server_address[1])

    def url(self, path: str = "/") -> str:
        return self.base + path

    def add(self, path: str, body: bytes | str | Callable[[], bytes] = b"", **kw: Any) -> Route:
        if isinstance(body, str):
            body = body.encode()
        route = Route(body=body, **kw)
        self.routes[path] = route
        return route

    def page(self, path: str, *hrefs: str, title: str = "Page", body: str = "", **kw: Any) -> Route:
        links = "".join(f'<a href="{h}">link {i}</a>\n' for i, h in enumerate(hrefs))
        html = f"<html><head><title>{title}</title></head><body>{body}{links}</body></html>"
        return self.add(path, html, **kw)

    def hits(self, path: str | None = None) -> list[Req]:
        with self._lock:
            return [r for r in self.requests if path is None or r.path == path]

    def paths(self) -> list[str]:
        return [r.path for r in self.hits()]

    def _serve(self, h: BaseHTTPRequestHandler) -> None:
        path = h.path
        headers = {k.lower(): v for k, v in h.headers.items()}
        route = self.routes.get(path.split("#")[0])
        status, payload, out_headers = 404, b"not found", {"Content-Type": "text/plain"}
        if route is not None:
            with self._lock:
                failing = route.fail_times > 0
                if failing:
                    route.fail_times -= 1
            if failing:
                status, payload = 503, b"unavailable"
            elif route.status != 200:  # e.g. a redirect: its headers (Location) still apply
                status, payload = route.status, b""
                out_headers = {"Content-Type": "text/plain", **route.headers}
            else:
                inm, ims = headers.get("if-none-match"), headers.get("if-modified-since")
                not_modified = (route.etag is not None and inm == route.etag) or (
                    route.etag is None
                    and route.last_modified is not None
                    and ims == route.last_modified
                )
                out_headers = {"Content-Type": route.content_type, **route.headers}
                if route.etag:
                    out_headers["ETag"] = route.etag
                if route.last_modified:
                    out_headers["Last-Modified"] = route.last_modified
                if not_modified:
                    status, payload = 304, b""
                else:
                    status = 200
                    payload = route.body() if callable(route.body) else route.body
        with self._lock:
            self.requests.append(Req(path, headers, time.monotonic(), status))
        h.send_response(status)
        for key, value in out_headers.items():
            h.send_header(key, value)
        h.send_header("Content-Length", str(len(payload)) if status != 304 else "0")
        h.end_headers()
        if status != 304:
            h.wfile.write(payload)


def make_pdf(text_line: str, *, title: str | None = None) -> bytes:
    """A minimal one-page PDF (Helvetica) whose extractable text is ``text_line``."""
    escaped = text_line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    if title is not None:
        objects.append(b"<< /Title (%s) /CreationDate (D:20240115100000Z) >>" % title.encode())
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    trailer = b"<< /Size %d /Root 1 0 R" % (len(objects) + 1)
    if title is not None:
        trailer += b" /Info 6 0 R"
    out += b"trailer\n" + trailer + b" >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


@pytest.fixture
def site() -> Iterator[Site]:
    s = Site()
    yield s
    s.close()


@pytest.fixture
def ca() -> Authority:
    return make_ca()


@pytest.fixture
def tls_site(tmp_path: Path, ca: Authority) -> Iterator[Site]:
    """An HTTPS site at https://localhost:<port> whose certificate is signed by ``ca``
    (which no default trust store contains)."""
    certfile, keyfile = write_leaf(ca, tmp_path / "leaf")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile, keyfile)
    s = Site(ssl_context=context, host="localhost")
    s.add("/", "<html><title>secure</title></html>")
    yield s
    s.close()


@pytest.fixture(autouse=True)
def _local_network_only(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    # Permit only registered local fixture servers at the socket boundary. Keep the
    # real transport and its error mapping active for every other destination.
    import httpcore

    import mi.collectors.cffi as cffi_module
    from mi.collectors.http import _PublicSyncBackend

    connect_tcp = _PublicSyncBackend.connect_tcp
    resolve = cffi_module.resolve_public_addresses

    def local_connect(self, host, port, **kwargs):
        if port in _LOCAL_SITE_PORTS and host in {"127.0.0.1", "localhost"}:
            return httpcore.SyncBackend.connect_tcp(self, host, port, **kwargs)
        return connect_tcp(self, host, port, **kwargs)

    def local_resolve(host, port):
        if port in _LOCAL_SITE_PORTS and host in {"127.0.0.1", "localhost"}:
            return ("127.0.0.1",)
        return resolve(host, port)

    monkeypatch.setattr(_PublicSyncBackend, "connect_tcp", local_connect)
    monkeypatch.setattr(cffi_module, "resolve_public_addresses", local_resolve)
    # The collector's integration fixtures intentionally serve on loopback. Keep the
    # production destination guard active for every other address.
    import mi.collectors.rss as rss_module

    validate_destination = rss_module._validate_article_destination

    def allow_test_site(url: str) -> None:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        if parsed.port in _LOCAL_SITE_PORTS and parsed.hostname in {"127.0.0.1", "localhost"}:
            return
        validate_destination(url)

    monkeypatch.setattr(rss_module, "_validate_article_destination", allow_test_site)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data-root"
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    get_settings.cache_clear()
    yield root
    get_settings.cache_clear()


@pytest.fixture
def settings(data_root: Path) -> Settings:
    return Settings(data_root=data_root, allow_any_data_root=True)


@pytest.fixture(params=["withhold", "allow"])
def allow_premium(request, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setenv("MI_PREMIUM_BODIES", request.param)
        get_settings.cache_clear()
        yield request.param == "allow"
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def scratch_dsn() -> Iterator[str]:
    import os

    dsn = os.environ.get("MI_TEST_PG_DSN")
    if not dsn:
        pytest.skip("MI_TEST_PG_DSN is not set")
    url = make_url(normalise_pg_dsn(dsn))
    name = f"{url.database}_collectors_{uuid.uuid4().hex[:8]}"
    admin = make_engine(dsn, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    created = False
    try:
        try:
            with admin.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{name}"'))
            created = True
        finally:
            admin.dispose()
        scratch = url.set(database=name).render_as_string(hide_password=False)
        migrate.upgrade(scratch)
        yield scratch
    finally:
        if created:
            try:
                with admin.connect() as conn:
                    conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            finally:
                admin.dispose()


@pytest.fixture(scope="session")
def _engine(scratch_dsn: str) -> Iterator[Engine]:
    eng = make_engine(scratch_dsn, poolclass=NullPool)
    yield eng
    eng.dispose()


@pytest.fixture
def engine(_engine: Engine) -> Engine:
    """The scratch database, emptied of everything the collectors write."""
    with _engine.begin() as conn:
        for table in (
            "chunks",
            "telegram_channel_state",
            "fetch_state",
            "source_coverage",
            "documents",
            "blobs",
            "events",
            "job_attempts",
            "jobs",
            "sources",
        ):
            if table == "events":
                continue  # append-only
            conn.execute(text(f"DELETE FROM {table}"))
    return _engine


def add_source(
    engine: Engine,
    slug: str,
    url: str | None,
    *,
    config: dict[str, Any] | None = None,
    enabled: bool = True,
    source_type: str = "web",
    license_class: LicenseClass = LicenseClass.PUBLIC,
    region_tags: list[str] | None = None,
    asset_tags: list[str] | None = None,
    type_tags: list[str] | None = None,
) -> SourceRef:
    cfg = {"request_delay_seconds": 0, **(config or {})}
    with session_factory(engine)() as session, session.begin():
        row = Source(
            slug=slug,
            name=slug,
            url=url,
            source_type=source_type,
            license_class=license_class,
            enabled=enabled,
            config=cfg,
            region_tags=region_tags or [],
            asset_tags=asset_tags or [],
            type_tags=type_tags or [],
        )
        session.add(row)
        session.flush()
        return SourceRef.from_row(row)


def visit(engine: Engine, ref: SourceRef, settings: Settings, **kw: Any) -> CollectResult:
    return WebCollector(engine, ref, BlobStore(settings), **kw).run()
