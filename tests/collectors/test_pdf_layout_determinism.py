"""Regression coverage for deterministic PDF layout and deadline custody."""

from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mi.collectors import pdf_layout
from mi.collectors.parse import ParsedDocument, parse_pdf
from mi.collectors.pdf_reparse import reparse_pdfs


class FakePage:
    def __init__(self, count=2):
        self.chars = [{}] * count
        self.edges = []

    def extract_text(self):
        return "plain"

    def close(self):
        pass


@contextmanager
def fake_pdf(page):
    yield SimpleNamespace(pages=[page])


def setup_pdf(monkeypatch, page):
    import pdfplumber
    import pypdf

    monkeypatch.setattr(pdfplumber, "open", lambda _: fake_pdf(page))
    monkeypatch.setattr(pypdf, "PdfReader", lambda _: SimpleNamespace(metadata=None))
    monkeypatch.setattr(pdf_layout, "page_text", lambda _: "layout")


def test_layout_identical_with_fast_and_slow_clock(monkeypatch):
    setup_pdf(monkeypatch, FakePage())
    now = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(pdf_layout.signal, "getitimer", lambda _: (60, 0))
    monkeypatch.setattr(pdf_layout.signal, "setitimer", Mock(return_value=(60, 0)))
    monkeypatch.setattr(pdf_layout.signal, "sigpending", lambda: set())
    monkeypatch.setattr(pdf_layout.signal, "signal", Mock())
    for step in (0.001, 10):
        ticks = iter([0, 0, step])
        monkeypatch.setattr(pdf_layout, "monotonic", lambda ticks=ticks: next(ticks))
        result = parse_pdf.__wrapped__(b"fake", now=now)
        assert result.text == "layout"
        assert not result.layout_timeout


def test_content_bound_skips_page(monkeypatch):
    setup_pdf(monkeypatch, FakePage(count=11))
    monkeypatch.setenv("MI_PDF_LAYOUT_MAX_OBJECTS", "10")
    result = parse_pdf.__wrapped__(b"fake", now=datetime(2026, 1, 1, tzinfo=UTC))
    assert result.text == "plain"
    assert result.layout_skipped == 1
    assert not result.layout_timeout


def test_content_bound_applies_off_main_thread(monkeypatch):
    setup_pdf(monkeypatch, FakePage(count=11))
    monkeypatch.setenv("MI_PDF_LAYOUT_MAX_OBJECTS", "10")
    monkeypatch.setattr(pdf_layout.threading, "current_thread", lambda: object())
    result = parse_pdf.__wrapped__(b"fake", now=datetime(2026, 1, 1, tzinfo=UTC))
    assert result.text == "plain"
    assert result.layout_skipped == 1
    assert not result.layout_timeout


def test_layout_timeout_marks_parse(monkeypatch):
    setup_pdf(monkeypatch, FakePage())
    monkeypatch.setattr(pdf_layout, "page_text", Mock(side_effect=pdf_layout.LayoutTimeout))
    result = parse_pdf.__wrapped__(b"fake", now=datetime(2026, 1, 1, tzinfo=UTC))
    assert result.text == "plain"
    assert result.layout_skipped == 1
    assert result.layout_timeout


def test_timeout_reparse_never_revises(monkeypatch):
    from mi.collectors import pdf_reparse

    doc = SimpleNamespace(clean_text="old", blob_sha="hash", title="title")
    source = SimpleNamespace(slug="source", config={}, id=1)
    session = Mock()
    session.scalar.return_value = source
    session.scalars.return_value = [doc]
    blobs = Mock()
    blobs.read.return_value = b"pdf"
    monkeypatch.setattr(
        pdf_reparse,
        "parse_pdf",
        lambda *a, **kw: ParsedDocument(text="new", layout_skipped=1, layout_timeout=True),
    )
    replace = Mock()
    monkeypatch.setattr(pdf_reparse, "replace_document_content", replace)
    report = reparse_pdfs(session, blobs, source="source", apply=True, limit=None)
    assert report["layout_timeout"] == 1
    assert report["changed"] == 0
    assert report["after_chars"] == len("old")
    replace.assert_not_called()
    session.flush.assert_not_called()


@pytest.mark.parametrize("previous_handler", [None, lambda *_: None])
def test_alarm_restoration_blocks_pending_signal_and_handles_none(monkeypatch, previous_handler):
    sig = pdf_layout.signal
    calls = []
    mask = {sig.SIGUSR1}
    monkeypatch.setattr(
        sig, "pthread_sigmask", lambda how, signals: calls.append(("mask", how, signals)) or mask
    )
    monkeypatch.setattr(sig, "getsignal", lambda _: previous_handler)
    monkeypatch.setattr(sig, "getitimer", lambda _: (30.0, 2.0))
    monkeypatch.setattr(sig, "signal", lambda _, handler: calls.append(("handler", handler)))
    monkeypatch.setattr(
        sig,
        "setitimer",
        lambda _, delay, *interval: calls.append(("timer", delay, *interval)) or (30.0, 2.0),
    )
    monkeypatch.setattr(sig, "sigpending", lambda: set())
    ticks = iter([0.0, 0.0, 5.0])
    monkeypatch.setattr(pdf_layout, "monotonic", lambda ticks=ticks: next(ticks))
    with pdf_layout.page_layout_budget(20):
        calls.append(("pending",))
    assert callable(calls[2][1])
    assert calls == [
        ("mask", sig.SIG_BLOCK, set()),
        ("mask", sig.SIG_BLOCK, {sig.SIGALRM}),
        ("handler", calls[2][1]),
        ("timer", 0),
        ("mask", sig.SIG_BLOCK, set()),
        ("timer", 20),
        ("mask", sig.SIG_SETMASK, mask),
        ("pending",),
        ("mask", sig.SIG_BLOCK, {sig.SIGALRM}),
        ("timer", 0),
        ("handler", sig.SIG_IGN),
        ("handler", previous_handler if previous_handler is not None else sig.SIG_DFL),
        ("timer", 25.0, 2.0),
        ("mask", sig.SIG_SETMASK, mask),
    ]


def test_non_main_thread_layout_has_no_alarm(monkeypatch):
    monkeypatch.setattr(pdf_layout.threading, "current_thread", lambda: object())
    monkeypatch.setattr(pdf_layout.signal, "pthread_sigmask", Mock(side_effect=AssertionError))
    with pdf_layout.page_layout_budget(20):
        pass


def test_window_deadline_first_is_not_replaced(monkeypatch):
    sig = pdf_layout.signal
    monkeypatch.setattr(sig, "pthread_sigmask", Mock(return_value=set()))
    monkeypatch.setattr(sig, "getitimer", lambda _: (5, 1))
    change = Mock()
    monkeypatch.setattr(sig, "signal", change)
    monkeypatch.setattr(sig, "setitimer", change)
    with pdf_layout.page_layout_budget(20):
        pass
    change.assert_not_called()


class FakeSignals:
    """Model blocked alarms, pending delivery, dispositions and interval timers."""

    def __init__(self, sig, delay=30, interval=0):
        self.sig = sig
        self.mask = set()
        self.pending = False
        self.handler = self.previous
        self.timer = (delay, interval)
        self.now = 0.0
        self.deliveries = []
        self.on_block = None
        self.on_disarm = None
        self.unmasked_worker = False

    def previous(self, *_):
        self.deliveries.append("previous")
        raise PriorExpired

    def queue(self):
        self.pending = True
        self.deliver()

    def kill(self, *_):
        # A process-directed replay may be delivered by a worker later.
        if not self.unmasked_worker:
            self.queue()

    def pthread_kill(self, thread_id, signum):
        assert thread_id == pdf_layout.threading.get_ident()
        assert signum == self.sig.SIGALRM
        self.queue()

    def deliver(self):
        if self.pending and self.sig.SIGALRM not in self.mask:
            self.pending = False
            if self.handler == self.sig.SIG_DFL:
                raise AssertionError("default alarm delivered")
            if self.handler != self.sig.SIG_IGN:
                self.handler(self.sig.SIGALRM, None)

    def sigmask(self, how, values):
        old = self.mask.copy()
        if how == self.sig.SIG_BLOCK:
            self.mask.update(values)
            if self.sig.SIGALRM in values and self.on_block:
                callback, self.on_block = self.on_block, None
                callback()
        else:
            self.mask = set(values)
            self.deliver()
        return old

    def set_handler(self, _, handler):
        old, self.handler = self.handler, handler
        if handler == self.sig.SIG_IGN:
            self.pending = False
        return old

    def set_timer(self, _, delay, interval=0):
        old, self.timer = self.timer, (delay, interval)
        if delay == 0 and self.on_disarm:
            callback, self.on_disarm = self.on_disarm, None
            callback()
        return old

    def install(self, monkeypatch):
        monkeypatch.setattr(self.sig, "pthread_sigmask", self.sigmask)
        monkeypatch.setattr(self.sig, "getsignal", lambda _: self.handler)
        monkeypatch.setattr(self.sig, "getitimer", lambda _: self.timer)
        monkeypatch.setattr(self.sig, "setitimer", self.set_timer)
        monkeypatch.setattr(self.sig, "signal", self.set_handler)
        monkeypatch.setattr(self.sig, "pthread_kill", self.pthread_kill)
        monkeypatch.setattr(
            self.sig, "sigpending", lambda: {self.sig.SIGALRM} if self.pending else set()
        )
        monkeypatch.setattr(pdf_layout, "monotonic", lambda: self.now)
        monkeypatch.setattr("os.kill", self.kill)


class PriorExpired(Exception):
    pass


def test_pending_layout_alarm_is_discarded(monkeypatch):
    fake = FakeSignals(pdf_layout.signal)
    fake.install(monkeypatch)
    with pdf_layout.page_layout_budget(20):
        fake.on_disarm = fake.queue
    assert not fake.pending
    assert fake.deliveries == []
    assert fake.handler == fake.previous
    assert fake.timer == (30, 0)
    assert fake.mask == set()


def test_late_timeout_during_cleanup_block_restores_state(monkeypatch):
    fake = FakeSignals(pdf_layout.signal)
    fake.install(monkeypatch)
    with pytest.raises(pdf_layout.LayoutTimeout), pdf_layout.page_layout_budget(20):

        def late():
            fake.handler(fake.sig.SIGALRM, None)

        fake.on_block = late
    assert fake.handler == fake.previous
    assert fake.timer == (30, 0)
    assert fake.mask == set()


def test_layout_callback_after_cleanup_block_restores_state(monkeypatch):
    fake = FakeSignals(pdf_layout.signal, interval=2)
    fake.mask = {fake.sig.SIGUSR1}
    fake.install(monkeypatch)

    def late():
        # An unmasked worker can trip CPython's handler even with this mask.
        assert fake.sig.SIGALRM in fake.mask
        fake.handler(fake.sig.SIGALRM, None)

    with pytest.raises(pdf_layout.LayoutTimeout), pdf_layout.page_layout_budget(20):
        fake.now = 20
        fake.on_disarm = late
    assert fake.handler == fake.previous
    assert fake.timer == (10, 2)
    assert fake.mask == {fake.sig.SIGUSR1}


def test_prior_callback_after_entry_block_restores_mask(monkeypatch):
    fake = FakeSignals(pdf_layout.signal, delay=5, interval=1)
    fake.mask = {fake.sig.SIGUSR1}
    fake.install(monkeypatch)

    def prior_expiry():
        fake.timer = (1, 1)
        fake.handler(fake.sig.SIGALRM, None)

    fake.on_block = prior_expiry
    with pytest.raises(PriorExpired), pdf_layout.page_layout_budget(20):
        pytest.fail("prior deadline must unwind before layout")
    assert fake.deliveries == ["previous"]
    assert fake.handler == fake.previous
    assert fake.timer == (1, 1)
    assert fake.mask == {fake.sig.SIGUSR1}


def test_prior_callback_during_entry_disarm_restores_timer(monkeypatch):
    fake = FakeSignals(pdf_layout.signal, interval=2)
    fake.unmasked_worker = True
    fake.install(monkeypatch)
    fake.on_disarm = lambda: fake.handler(fake.sig.SIGALRM, None)
    with pytest.raises(PriorExpired), pdf_layout.page_layout_budget(20):
        pytest.fail("prior deadline must unwind before layout")
    assert fake.deliveries == ["previous"]
    assert fake.handler == fake.previous
    assert fake.timer == (30, 2)
    assert fake.mask == set()


@pytest.mark.parametrize("interval", [0, 1])
def test_pending_prior_alarm_is_delivered_to_prior_handler(monkeypatch, interval):
    fake = FakeSignals(pdf_layout.signal, delay=30, interval=interval)
    fake.install(monkeypatch)

    def prior_expiry():
        fake.timer = (interval, interval)
        fake.queue()

    fake.on_block = prior_expiry
    with pytest.raises(PriorExpired), pdf_layout.page_layout_budget(0.5):
        pytest.fail("prior deadline must unwind before layout")
    assert fake.deliveries == ["previous"]
    assert fake.handler == fake.previous
    assert fake.mask == set()


@pytest.mark.parametrize("unmasked_worker", [False, True])
def test_prior_expiry_during_layout_wins_over_timeout(monkeypatch, unmasked_worker):
    fake = FakeSignals(pdf_layout.signal, delay=21, interval=1)
    fake.unmasked_worker = unmasked_worker
    fake.install(monkeypatch)
    with pytest.raises(PriorExpired), pdf_layout.page_layout_budget(20):
        fake.now = 22
        raise pdf_layout.LayoutTimeout
    assert fake.deliveries == ["previous"]
    assert fake.timer == (1, 1)
    assert fake.mask == set()


def test_default_guard_allows_slow_page_and_more_than_twelve_pages(monkeypatch):
    import pdfplumber

    setup_pdf(monkeypatch, FakePage())
    pages = [FakePage() for _ in range(15)]
    monkeypatch.setattr(pdfplumber, "open", lambda _: fake_pdf_pages(pages))
    fake = FakeSignals(pdf_layout.signal, delay=60)
    fake.install(monkeypatch)

    def layout(_):
        fake.now += 1
        if fake.timer[0] < 1:
            fake.handler(fake.sig.SIGALRM, None)
        return "layout"

    monkeypatch.setattr(pdf_layout, "page_text", layout)
    result = parse_pdf.__wrapped__(b"fake", now=datetime(2026, 1, 1, tzinfo=UTC))
    assert result.text.split("\n\n") == ["layout"] * 15
    assert result.layout_skipped == 0
    assert not result.layout_timeout


@contextmanager
def fake_pdf_pages(pages):
    yield SimpleNamespace(pages=pages)


def test_earlier_window_alarm_unwinds_and_restores_mask(monkeypatch):
    fake = FakeSignals(pdf_layout.signal, delay=5, interval=1)
    fake.mask = {fake.sig.SIGUSR1}
    fake.install(monkeypatch)
    with pytest.raises(PriorExpired), pdf_layout.page_layout_budget(20):
        fake.queue()
    assert fake.deliveries == ["previous"]
    assert fake.handler == fake.previous
    assert fake.timer == (5, 1)
    assert fake.mask == {fake.sig.SIGUSR1}


def test_prior_alarm_arrives_during_entry_disarm(monkeypatch):
    fake = FakeSignals(pdf_layout.signal, delay=30)
    fake.install(monkeypatch)
    fake.on_disarm = fake.queue
    with pytest.raises(PriorExpired), pdf_layout.page_layout_budget(20):
        pytest.fail("prior deadline must unwind before layout")
    assert fake.deliveries == ["previous"]
    assert fake.handler == fake.previous
    assert fake.mask == set()


def test_real_layout_fixture_is_repeatable_with_fast_and_slow_clocks(monkeypatch):
    from tests.collectors.test_parse import region_pdf

    pdf = region_pdf(
        [
            (50, 720, "First column line one"),
            (50, 706, "First column line two"),
            (300, 720, "Second column line one"),
            (300, 706, "Second column line two"),
        ]
    )
    fake = FakeSignals(pdf_layout.signal, delay=60)
    fake.install(monkeypatch)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    results = []
    for step in (0.001, 10.0, 0.001):
        ticks = iter((0.0, 0.0, step))
        monkeypatch.setattr(pdf_layout, "monotonic", lambda ticks=ticks: next(ticks))
        results.append(parse_pdf.__wrapped__(pdf, now=now))
    assert len({result.text for result in results}) == 1
    assert all(not result.layout_timeout for result in results)


def test_edge_heavy_page_uses_bounded_column_fallback(monkeypatch):
    page = FakePage(count=6)
    page.edges = [{}] * 6
    setup_pdf(monkeypatch, page)
    monkeypatch.setenv("MI_PDF_LAYOUT_MAX_OBJECTS", "10")
    monkeypatch.setattr(pdf_layout, "column_page_text", lambda _: "columns")
    result = parse_pdf.__wrapped__(b"fake", now=datetime(2026, 1, 1, tzinfo=UTC))
    assert result.text == "columns"
    assert result.layout_skipped == 1
    assert not result.layout_timeout


def test_column_fallback_still_obeys_individual_object_caps(monkeypatch):
    page = FakePage(count=6)
    page.edges = [{}] * 11
    setup_pdf(monkeypatch, page)
    monkeypatch.setenv("MI_PDF_LAYOUT_MAX_OBJECTS", "10")
    monkeypatch.setattr(pdf_layout, "column_page_text", Mock(side_effect=AssertionError))
    result = parse_pdf.__wrapped__(b"fake", now=datetime(2026, 1, 1, tzinfo=UTC))
    assert result.text == "plain"
    assert result.layout_skipped == 1
