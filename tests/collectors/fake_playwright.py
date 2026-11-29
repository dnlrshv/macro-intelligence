"""A scriptable stand-in for ``playwright.sync_api`` (no browser needed).

``World`` maps URLs to the pages a browser would end up showing (status, rendered HTML, XHR
responses fired during load) and records every launch, context and navigation, so tests can
assert on what the collector asked the browser to do. ``World.factory`` plugs into
``BrowserClient(playwright_factory=...)`` or ``monkeypatch.setattr(browser, "default_playwright")``.

Interception follows Chromium's DevTools ``Fetch`` domain, as a CDP session of the client's own
(``context.new_cdp_session(page)``) sees it:

* every request of the page matching the enabled patterns is paused (``Fetch.requestPaused``,
  with ``frameId``, ``resourceType``, ``networkId``) until the handler continues, fulfils or fails
  it; a redirect, whether from the network or from a fulfilled 3xx, is followed by "Chromium",
  and its next hop is paused again with ``redirectedRequestId`` and the same ``networkId``;
* on a cross-origin redirect Chromium drops ``Authorization`` (Fetch standard), and a CORS
  request that went cross-origin carries ``Origin: null`` from then on;
* CORS requests get the ``Origin`` header the network service adds (cross-origin, or not
  GET/HEAD); a non-simple cross-origin request is preceded by a preflight (``OPTIONS``,
  ``resourceType: Preflight``) and is not sent unless the preflight response grants it; the
  page can read a cross-origin response only if its real headers grant the page's origin;
* a document is committed at the URL of the hop that answered it, never at the first URL;
* ``Set-Cookie`` of a fulfilled response is stored in the context, as Chromium does.

``context.route`` raises: the client must never install a Playwright route (with one, the real
driver answers every CORS preflight itself and adds CORS grants to fulfilled responses).
``World.hop_transport`` stands in for the network of the hops the client sends with httpx;
``World.downloads`` is that network, and also what Chromium itself gets for a request no
``PageSpec`` covers.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

MAIN_FRAME = "main-frame"
_RESOURCE_TYPES = {
    "document": "Document",
    "xhr": "XHR",
    "fetch": "Fetch",
    "image": "Image",
    "script": "Script",
    "stylesheet": "Stylesheet",
}
_SIMPLE_METHODS = {"GET", "HEAD", "POST"}
_SAFELISTED = {"accept", "accept-language", "content-language", "content-type"}


def origin(url: str) -> str:
    """The serialized origin of ``url`` (``://`` for about:blank, as DevTools reports it)."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return "://"
    default = {"http": 80, "https": 443}[parts.scheme]
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    port = "" if parts.port in (None, default) else f":{parts.port}"
    return f"{parts.scheme}://{host}{port}"


def _site(url: str) -> tuple[str, str]:
    # Fixtures use example.com/.net/.org/.test, so no public suffix database is needed here.
    parts = urlsplit(url)
    return parts.scheme, ".".join((parts.hostname or "").split(".")[-2:])


def _cors_granted(headers: list[tuple[str, str]], origin: str, credentials: str) -> bool:
    allow = _get(headers, "access-control-allow-origin")
    if credentials == "include":
        return allow == origin and _get(headers, "access-control-allow-credentials") == "true"
    return allow in (origin, "*")


@dataclass
class Sub:
    """A request a loaded page makes (``frame``: the frame whose document makes it)."""

    url: str
    type: str = "xhr"
    frame: str = MAIN_FRAME
    method: str = "GET"
    headers: dict[str, str] = field(default_factory=dict)  # set by page script
    cors: bool = True  # fetch()/XHR are CORS-mode; images, scripts, frames are not
    credentials: str | None = None  # None: fetch/XHR same-origin; other resources include


@dataclass
class PageSpec:
    html: str | list[str] = "<html><body>ok</body></html>"  # list: content() call 1, 2, ...
    status: int = 200
    final_url: str | None = None  # Chromium followed a redirect here itself
    headers: dict[str, str] = field(default_factory=dict)
    xhr: list[tuple[str, str]] = field(default_factory=list)  # (content-type, body)
    error: str | None = None  # navigation failure message
    content_errors: dict[int, Exception] = field(default_factory=dict)
    settle_error: Exception | None = None
    # content() call index -> (status, headers) of a main-document response arriving just
    # before it (a challenge script reloading the page)
    reloads: dict[int, tuple[int, dict[str, str]]] = field(default_factory=dict)
    # requests the page makes once loaded: (url, resource_type) or a Sub
    subresources: list[tuple[str, str] | Sub] = field(default_factory=list)
    frames: list[tuple[str, str]] = field(default_factory=list)  # child frames: (id, url)


@dataclass
class Download:
    """A server's answer, on the httpx hops (``World.hop_transport``) and to Chromium."""

    body: bytes = b""
    status: int = 200
    headers: dict[str, str] | list[tuple[str, str]] = field(
        default_factory=lambda: {"content-type": "application/pdf"}
    )

    def header_items(self) -> list[tuple[str, str]]:
        items = self.headers.items() if isinstance(self.headers, dict) else self.headers
        return [(str(k), str(v)) for k, v in items]


@dataclass
class Decision:
    kind: str  # continue | fulfill | fail
    headers: list[tuple[str, str]] | None = None  # continue: overridden request headers
    status: int = 0
    response_headers: list[tuple[str, str]] = field(default_factory=list)
    body: bytes = b""


class FakeRequest:
    def __init__(
        self,
        url: str,
        resource_type: str,
        *,
        frame: Any = None,
        navigation: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.url, self.resource_type, self.frame = url, resource_type, frame
        self.method = "GET"
        self.post_data_buffer: bytes | None = None
        self.headers = headers or {"user-agent": "FakeChromium/1.0", "accept": "*/*"}
        self._navigation = navigation

    def is_navigation_request(self) -> bool:
        return self._navigation


class _FakeSync:
    def _sync(self, coro: Any) -> Any:
        # Also supports tests replacing content() with a genuinely suspended RPC.
        return asyncio.run(coro)


class FakeXhr(_FakeSync):
    def __init__(self, content_type: str, body: str) -> None:
        self.headers = {"content-type": content_type}
        self.status = 200
        self.request = FakeRequest("https://xhr.invalid/", "xhr")
        self._body = body

    def text(self) -> str:
        return self._body


class FakeResponse:
    """A main-document response."""

    def __init__(self, status: int, headers: dict[str, str], page: FakePage) -> None:
        self.status = status
        self.headers = dict(headers)
        self.request = FakeRequest(page.url, "document", frame=page.main_frame, navigation=True)


def _get(items: list[tuple[str, str]], name: str) -> str | None:
    return next((v for k, v in items if k.lower() == name.lower()), None)


def _without(items: list[tuple[str, str]], name: str) -> list[tuple[str, str]]:
    return [(k, v) for k, v in items if k.lower() != name.lower()]


class FakeCDPSession(_FakeSync):
    """The client's own DevTools session on one page."""

    def __init__(self, world: World, page: FakePage) -> None:
        self._world = world
        self._page = page
        self.handlers: dict[str, list[Any]] = {}
        self.patterns: list[dict[str, Any]] | None = None
        self.sent: list[tuple[str, dict[str, Any] | None]] = []
        self._decisions: dict[str, Decision | None] = {}
        self.detached = False

    def on(self, event: str, handler: Any) -> None:
        self.handlers.setdefault(event, []).append(handler)

    def detach(self) -> None:
        self.detached = True

    def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.sent.append((method, params))
        if method == "Page.getFrameTree":
            return self._page.frame_tree()
        if method == "Fetch.enable":
            assert params and all(p["requestStage"] == "Request" for p in params["patterns"])
            self.patterns = list(params["patterns"])
            return {}
        if method.startswith("Fetch."):
            assert params is not None
            request_id = params["requestId"]
            assert request_id in self._decisions, f"{method} for an unknown request {request_id}"
            assert self._decisions[request_id] is None, f"{request_id} answered twice"
            self._decisions[request_id] = self._decision(method, params)
            return {}
        raise AssertionError(f"unexpected CDP command {method}")

    @staticmethod
    def _decision(method: str, params: dict[str, Any]) -> Decision:
        if method == "Fetch.continueRequest":
            assert set(params) <= {"requestId", "headers", "url", "method", "postData"}
            headers = params.get("headers")
            if headers is not None:
                assert all(set(h) == {"name", "value"} for h in headers)
                return Decision("continue", headers=[(h["name"], h["value"]) for h in headers])
            return Decision("continue")
        if method == "Fetch.fulfillRequest":
            entries = params.get("responseHeaders") or []
            assert all(set(h) == {"name", "value"} for h in entries)
            body = base64.b64decode(params.get("body") or "")
            return Decision(
                "fulfill",
                status=int(params["responseCode"]),
                response_headers=[(h["name"], h["value"]) for h in entries],
                body=body,
            )
        if method == "Fetch.failRequest":
            assert params.get("errorReason")
            return Decision("fail")
        raise AssertionError(f"unexpected CDP command {method}")

    def matches(self, url: str) -> bool:
        if self.patterns is None:
            return False
        for pattern in self.patterns:
            text = pattern["urlPattern"]
            if text == "*" or (text.endswith("*") and url.startswith(text[:-1])):
                return True
        return False

    def pause(self, event: dict[str, Any]) -> Decision:
        request_id = event["requestId"]
        self._decisions[request_id] = None
        for handler in self.handlers.get("Fetch.requestPaused", []):
            handler(event)
        decision = self._decisions.pop(request_id)
        assert decision is not None, f"paused {event['request']['url']} was never answered"
        return decision


class FakePage(_FakeSync):
    def __init__(self, world: World, context: FakeContext | None = None) -> None:
        self._world = world
        self._context = context
        self._handlers: list[Any] = []
        self._spec: PageSpec | None = None
        self._calls = 0
        self.main_frame = object()
        self.url = "about:blank"
        self.closed = False
        self.cdp: FakeCDPSession | None = None

    def on(self, event: str, handler: Any) -> None:
        assert event == "response"
        self._handlers.append(handler)

    def _emit(self, response: Any) -> None:
        for handler in self._handlers:
            handler(response)

    # -- frames --------------------------------------------------------------------------------

    def _frames(self) -> dict[str, str]:
        frames = {MAIN_FRAME: self.url}
        if self._spec is not None:
            frames.update(dict(self._spec.frames))
        return frames

    def frame_tree(self) -> dict[str, Any]:
        def node(frame_id: str, url: str, parent: str | None) -> dict[str, Any]:
            frame = {"id": frame_id, "url": url, "securityOrigin": origin(url)}
            if parent:
                frame["parentId"] = parent
            return {"frame": frame}

        tree = node(MAIN_FRAME, self.url, None)
        children = self._spec.frames if self._spec is not None else []
        if children:
            tree["childFrames"] = [node(fid, url, MAIN_FRAME) for fid, url in children]
        return {"frameTree": tree}

    # -- the network, as Chromium sees it ------------------------------------------------------

    def _fetch(
        self,
        url: str,
        resource_type: str,
        frame: str,
        method: str,
        headers: list[tuple[str, str]],
        credentials: str = "include",
    ) -> tuple[str, Decision | None, int, list[tuple[str, str]], bytes, str]:
        """One request and its redirects; returns (final url, last decision, status, headers,
        body, how) where ``how`` is ``fulfill``, ``continue`` (Chromium fetched it) or
        ``native`` (not intercepted)."""
        w = self._world
        w.request_counter += 1
        network_id = f"net-{w.request_counter}"
        redirected: str | None = None
        cors_origin = _get(headers, "origin")
        initiator = self._frames().get(frame, "about:blank")
        top = self.url if self.url != "about:blank" else url
        same_site = True
        for _ in range(21):
            same_site = same_site and _site(url) == _site(top)
            native_headers = _without(headers, "cookie")
            if (
                resource_type != "Preflight"
                and credentials != "omit"
                and (credentials == "include" or origin(url) == origin(initiator))
            ):
                cookie = self._native_cookie_header(
                    url,
                    same_site and (initiator == "about:blank" or _site(initiator) == _site(url)),
                    resource_type == "Document"
                    and frame == MAIN_FRAME
                    and method in {"GET", "HEAD"},
                )
                if cookie:
                    native_headers.append(("Cookie", cookie))
            decision: Decision | None = None
            if self.cdp is not None and self.cdp.matches(url):
                w.request_counter += 1
                request_id = f"interception-{w.request_counter}"
                event: dict[str, Any] = {
                    "requestId": request_id,
                    "request": {
                        "url": url,
                        "method": method,
                        "headers": dict(native_headers),
                        "hasPostData": False,
                        "isSameSite": same_site,
                    },
                    "frameId": frame,
                    "resourceType": resource_type,
                    "networkId": network_id,
                }
                if redirected:
                    event["redirectedRequestId"] = redirected
                decision = self.cdp.pause(event)
                w.paused.append(
                    {
                        "url": url,
                        "type": resource_type,
                        "frame": frame,
                        "method": method,
                        "headers": dict(native_headers),
                        "decision": decision.kind,
                        "sent": dict(decision.headers) if decision.headers is not None else None,
                        "status": decision.status if decision.kind == "fulfill" else None,
                        "redirected": redirected,
                    }
                )
                redirected = request_id
            if decision is not None and decision.kind == "fail":
                raise RuntimeError(f"net::ERR_FAILED at {url}")
            if decision is not None and decision.kind == "fulfill":
                status, reply_headers, body = (
                    decision.status,
                    decision.response_headers,
                    decision.body,
                )
                self._store_cookies(url, reply_headers)
                how = "fulfill"
            else:
                sent = (
                    decision.headers
                    if decision and decision.headers is not None
                    else native_headers
                )
                w.native_requests.append(url)
                w.native_headers.append({"url": url, "headers": dict(sent)})
                status, reply_headers, body = self._native(url, resource_type)
                how = "continue" if decision is not None else "native"
            location = _get(reply_headers, "location")
            if 300 <= status < 400 and location:
                target = urljoin(url, location)
                if origin(target) != origin(url):
                    headers = _without(headers, "authorization")
                    if cors_origin is not None:
                        headers = [*_without(headers, "origin"), ("Origin", "null")]
                url = target
                continue
            return url, decision, status, reply_headers, body, how
        raise RuntimeError(f"net::ERR_TOO_MANY_REDIRECTS at {url}")

    def _native_cookie_header(self, url: str, same_site: bool, navigation: bool) -> str:
        """Small cookie-policy model for the fake's example domains; real policy is tested in
        test_browser_network with Chromium. No production cookie-selection code is used here."""
        parts = urlsplit(url)
        host, path = parts.hostname or "", parts.path or "/"
        selected = []
        for cookie in self._world.cookies:
            domain = cookie["domain"]
            if host != domain.lstrip(".") and not (
                domain.startswith(".") and host.endswith(domain)
            ):
                continue
            cpath = cookie.get("path", "/")
            if path != cpath and not path.startswith(cpath.rstrip("/") + "/"):
                continue
            if cookie.get("secure") and parts.scheme != "https":
                continue
            expiry = cookie.get("expires", -1)
            if expiry > 0 and expiry <= time.time():
                continue
            policy = cookie.get("sameSite", "Lax")
            if not same_site and policy != "None" and not (navigation and policy == "Lax"):
                continue
            selected.append(cookie)
        selected.sort(key=lambda c: -len(c.get("path", "/")))
        return "; ".join(f"{c['name']}={c['value']}" for c in selected)

    def _native(self, url: str, resource_type: str) -> tuple[int, list[tuple[str, str]], bytes]:
        spec = self._world.pages.get(url) if resource_type == "Document" else None
        if spec is not None:
            if spec.error:
                raise RuntimeError(spec.error)
            if spec.final_url and spec.final_url != url:
                # the server redirected; the scripted page is what the final URL shows
                landed = PageSpec(**{**spec.__dict__, "final_url": None})
                self._world.pages.setdefault(spec.final_url, landed)
                return 302, [("location", spec.final_url)], b""
            html = spec.html[0] if isinstance(spec.html, list) else spec.html
            return spec.status, list(spec.headers.items()), html.encode()
        download = self._world.downloads.get(url)
        if download is not None:
            return download.status, download.header_items(), download.body
        if resource_type == "Document":
            raise RuntimeError(f"net::ERR_NAME_NOT_RESOLVED at {url}")
        return 200, [], b""

    def _store_cookies(self, url: str, headers: list[tuple[str, str]]) -> None:
        host = (urlsplit(url).hostname or "").lower()
        for name, value in headers:
            if name.lower() != "set-cookie":
                continue
            pair, *attrs = value.split(";")
            cname, _, cvalue = pair.partition("=")
            cookie = {"name": cname.strip(), "value": cvalue.strip(), "domain": host, "path": "/"}
            for attr in attrs:
                key, _, raw = attr.partition("=")
                if key.strip().lower() == "domain":
                    cookie["domain"] = "." + raw.strip().lstrip(".")
                if key.strip().lower() == "path":
                    cookie["path"] = raw.strip()
            assert self._context is not None
            self._context.store(cookie)

    # -- navigation ----------------------------------------------------------------------------

    def goto(self, url: str, wait_until: str = "load", timeout: float = 30000) -> Any:
        self._world.navigations.append({"url": url, "wait_until": wait_until, "timeout": timeout})
        headers = [("user-agent", "FakeChromium/1.0"), ("accept", "text/html,*/*")]
        final, _decision, status, reply_headers, body, how = self._fetch(
            url, "Document", MAIN_FRAME, "GET", headers
        )
        native = how != "fulfill" and self._world.pages.get(final)
        if native:
            spec = self._world.pages[final]
        else:
            scripted = self._world.pages.get(final) or PageSpec()
            spec = PageSpec(
                html=body.decode(errors="replace"),
                status=status,
                headers=dict(reply_headers),
                xhr=scripted.xhr,
                subresources=scripted.subresources,
                frames=scripted.frames,
            )
        self._spec, self._calls = spec, 0
        self.url = final
        self._emit(FakeResponse(spec.status, spec.headers, self))
        for sub in spec.subresources:
            self._load_subresource(sub if isinstance(sub, Sub) else Sub(sub[0], sub[1], cors=False))
        for content_type, xhr_body in spec.xhr:
            self._emit(FakeXhr(content_type, xhr_body))
        return FakeResponse(spec.status, spec.headers, self)

    def _load_subresource(self, sub: Sub) -> None:
        w = self._world
        frame_origin = origin(self._frames().get(sub.frame, "about:blank"))
        resource_type = _RESOURCE_TYPES.get(sub.type, sub.type)
        headers = [("accept", "*/*"), *sub.headers.items()]
        cross = origin(sub.url) != frame_origin
        credentials = sub.credentials or (
            "same-origin" if sub.type in {"fetch", "xhr"} else "include"
        )
        if sub.cors and (cross or sub.method not in {"GET", "HEAD"}):
            headers.append(("Origin", frame_origin if frame_origin != "://" else "null"))
        result: dict[str, Any] = {"url": sub.url, "type": resource_type, "frame": sub.frame}
        w.subresource_results.append(result)
        non_simple = sub.method not in _SIMPLE_METHODS or any(
            k.lower() not in _SAFELISTED for k in sub.headers
        )
        try:
            if sub.cors and cross and non_simple:
                preflight = [
                    ("Origin", frame_origin),
                    ("Access-Control-Request-Method", sub.method),
                ]
                custom = sorted(k.lower() for k in sub.headers if k.lower() not in _SAFELISTED)
                if custom:
                    preflight.append(("Access-Control-Request-Headers", ",".join(custom)))
                _, _, pstatus, pheaders, _, phow = self._fetch(
                    sub.url, "Preflight", sub.frame, "OPTIONS", preflight
                )
                result["preflight"] = phow
                methods = (_get(pheaders, "access-control-allow-methods") or "").split(",")
                methods = {m.strip() for m in methods}
                allowed_headers = (
                    (_get(pheaders, "access-control-allow-headers") or "").lower().split(",")
                )
                allowed_headers = {h.strip() for h in allowed_headers}
                method_ok = sub.method in _SIMPLE_METHODS or sub.method in methods
                headers_ok = set(custom) <= allowed_headers
                if credentials != "include":
                    method_ok = method_ok or "*" in methods
                    headers_ok = headers_ok or "*" in allowed_headers
                if not (
                    200 <= pstatus < 300
                    and _cors_granted(pheaders, frame_origin, credentials)
                    and method_ok
                    and headers_ok
                ):
                    result["outcome"] = "blocked by preflight"
                    return
            final, _, status, reply_headers, _, how = self._fetch(
                sub.url, resource_type, sub.frame, sub.method, headers, credentials
            )
        except RuntimeError as exc:
            result["outcome"] = str(exc)
            return
        tainted = origin(final) != frame_origin
        result.update(
            outcome=how,
            final_url=final,
            status=status,
            readable=not (sub.cors and tainted)
            or _cors_granted(reply_headers, frame_origin, credentials),
            response_headers=dict(reply_headers),
        )

    def wait_for_timeout(self, ms: int) -> None:
        self._world.settles.append(ms)

    def wait_for_load_state(self, state: str, *, timeout: float) -> None:
        self._world.load_waits.append((state, timeout))
        assert self._spec is not None
        if self._spec.settle_error is not None:
            raise self._spec.settle_error

    def content(self) -> str:
        assert self._spec is not None
        error = self._spec.content_errors.get(self._calls)
        if error is not None:
            self._calls += 1
            raise error
        if self._calls in self._spec.reloads:
            status, headers = self._spec.reloads[self._calls]
            self._emit(FakeResponse(status, headers, self))
        html = self._spec.html
        if isinstance(html, list):
            html = html[min(self._calls, len(html) - 1)]
        self._calls += 1
        return html

    def evaluate(self, expression: str) -> Any:
        assert expression == "navigator.userAgent"
        return self._world.user_agent

    def close(self) -> None:
        self.closed = True


def _cookie_matches(cookie: dict[str, Any], url: str) -> bool:
    """Playwright's own ``filterCookies`` (looser than a browser on purpose: see cookies.py)."""
    parts = urlsplit(url)
    domain = str(cookie.get("domain", "")).lower()
    if not domain.startswith("."):
        domain = "." + domain
    if not ("." + (parts.hostname or "")).endswith(domain):
        return False
    if not (parts.path or "/").startswith(str(cookie.get("path", "/"))):
        return False
    return not (cookie.get("secure") and parts.scheme != "https")


class FakeContext(_FakeSync):
    def __init__(self, world: World, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.pages: list[FakePage] = []
        self.sessions: list[FakeCDPSession] = []
        self.route_handler: Any = None
        self._world = world

    def new_page(self) -> FakePage:
        page = FakePage(self._world, self)
        self.pages.append(page)
        return page

    def new_cdp_session(self, page: FakePage) -> FakeCDPSession:
        session = FakeCDPSession(self._world, page)
        page.cdp = session
        self.sessions.append(session)
        return session

    def route(self, pattern: str, handler: Any) -> None:
        raise AssertionError(
            "BrowserClient must not install a Playwright route: the driver would then answer "
            "every CORS preflight itself and add CORS grants to fulfilled responses"
        )

    def cookies(self, urls: list[str] | None = None) -> list[dict[str, Any]]:
        if self._world.cookie_read_error:
            raise RuntimeError(self._world.cookie_read_error)
        return [
            dict(c)
            for c in self._world.cookies
            if not urls or any(_cookie_matches(c, u) for u in urls)
        ]

    def store(self, cookie: dict[str, Any]) -> None:
        """Chromium's cookie store: one cookie per (name, domain, path); expired ones delete."""
        key = (cookie["name"], str(cookie["domain"]).lower(), cookie.get("path", "/"))
        self._world.cookies = [
            c
            for c in self._world.cookies
            if (c["name"], str(c["domain"]).lower(), c.get("path", "/")) != key
        ]
        expires = cookie.get("expires", -1)
        if isinstance(expires, int | float) and 0 < expires <= time.time():
            return
        self._world.cookies.append(dict(cookie))

    def add_cookies(self, cookies: list[dict[str, Any]]) -> None:
        if self._world.add_cookies_error:
            raise RuntimeError(self._world.add_cookies_error)
        for c in cookies:  # the driver's own checks (rewriteCookies)
            assert c.get("url") or (c.get("domain") and c.get("path")), c
            assert not (c.get("url") and (c.get("domain") or c.get("path"))), c
            expires = c.get("expires", -1)
            assert expires == -1 or expires > 0, c
        for c in cookies:
            self.store(dict(c))
        self._world.added_cookies.extend(dict(c) for c in cookies)

    def storage_state(self) -> dict[str, Any]:
        return self._world.login_state

    def close(self) -> None:
        self.closed = True


class FakeBrowser(_FakeSync):
    def __init__(self, world: World, launch_kwargs: dict[str, Any]) -> None:
        self.launch_kwargs = launch_kwargs
        self.contexts: list[FakeContext] = []
        self.closed = False
        self._world = world

    def new_context(self, **kwargs: Any) -> FakeContext:
        context = FakeContext(self._world, kwargs)
        self.contexts.append(context)
        return context

    def close(self) -> None:
        self.closed = True


class FakeChromium(_FakeSync):
    def __init__(self, world: World) -> None:
        self._world = world

    @property
    def executable_path(self) -> str:
        # An existing stand-in, never executed; individual tests can model a missing revision.
        return self._world.executable_path or str(Path(__file__))

    def launch(self, **kwargs: Any) -> FakeBrowser:
        self._world.launch_attempts.append(kwargs)
        if self._world.launch_failures > 0:
            self._world.launch_failures -= 1
            raise RuntimeError("Executable doesn't exist; run playwright install")
        browser = FakeBrowser(self._world, kwargs)
        self._world.browsers.append(browser)
        return browser


class FakePlaywright:
    def __init__(self, world: World) -> None:
        self.chromium = FakeChromium(world)
        self._world = world

    def executable_path(self, *, headed: bool) -> Path:
        if not headed and self._world.headless_executable_path is not None:
            return Path(self._world.headless_executable_path)
        return Path(self.chromium.executable_path)


class FakeManager:
    def __init__(self, world: World) -> None:
        self._world = world

    def __enter__(self) -> FakePlaywright:
        w = self._world
        if w.start_error:
            raise RuntimeError(w.start_error)
        w.started += 1
        w.env_at_start = {
            k: os.environ.get(k)
            for k in ("TMPDIR", "MAC_CHROMIUM_TMPDIR", "PLAYWRIGHT_BROWSERS_PATH")
        }
        return FakePlaywright(w)

    def __exit__(self, *_exc: object) -> None:
        self._world.stopped += 1


@dataclass
class World:
    pages: dict[str, PageSpec] = field(default_factory=dict)
    downloads: dict[str, Download] = field(default_factory=dict)  # the servers' answers
    cookies: list[dict[str, Any]] = field(default_factory=list)  # the context's cookie jar
    user_agent: str = "Mozilla/5.0 FakeChromium/1.0"
    hop_error: str | None = None  # every httpx hop fails with this message
    add_cookies_error: str | None = None  # context.add_cookies fails with this message
    cookie_read_error: str | None = None  # context.cookies fails with this message
    launch_failures: int = 0
    start_error: str | None = None
    executable_path: str | None = None
    headless_executable_path: str | None = None
    login_state: dict[str, Any] = field(default_factory=lambda: {"cookies": [], "origins": []})
    launch_attempts: list[dict[str, Any]] = field(default_factory=list)
    browsers: list[FakeBrowser] = field(default_factory=list)
    navigations: list[dict[str, Any]] = field(default_factory=list)
    hops: list[dict[str, Any]] = field(default_factory=list)  # httpx hops: method/url/headers
    paused: list[dict[str, Any]] = field(default_factory=list)  # Fetch.requestPaused + answer
    native_requests: list[str] = field(default_factory=list)  # fetched by "Chromium" itself
    native_headers: list[dict[str, Any]] = field(default_factory=list)  # ... and with what
    subresource_results: list[dict[str, Any]] = field(default_factory=list)
    added_cookies: list[dict[str, Any]] = field(default_factory=list)
    settles: list[int] = field(default_factory=list)
    load_waits: list[tuple[str, float]] = field(default_factory=list)
    env_at_start: dict[str, str | None] = field(default_factory=dict)
    started: int = 0
    stopped: int = 0
    request_counter: int = 0

    def factory(self) -> FakeManager:
        return FakeManager(self)

    def page(
        self, url: str, html: str | list[str] = "<html><body>ok</body></html>", **kw: Any
    ) -> PageSpec:
        spec = PageSpec(html=html, **kw)
        self.pages[url] = spec
        return spec

    def hop_transport(self) -> httpx.MockTransport:
        """Serves ``downloads`` (and records every httpx hop) instead of the network."""

        def handle(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            self.hops.append(
                {
                    "method": request.method,
                    "url": url,
                    "headers": dict(request.headers),
                    "body": request.content,
                }
            )
            if self.hop_error is not None:
                raise httpx.ConnectError(self.hop_error, request=request)
            spec = self.downloads.get(url)
            if spec is None:
                raise httpx.ConnectError(f"connection refused: {url}", request=request)
            return httpx.Response(spec.status, headers=spec.header_items(), content=spec.body)

        return httpx.MockTransport(handle)

    @property
    def urls(self) -> list[str]:
        return [n["url"] for n in self.navigations]
