"""Credential redaction for collector error text, logs and coverage."""

from __future__ import annotations

import pytest

from mi.collectors.redact import REDACTED, describe_error, redact_text, redact_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://user:pw@example.com/a?b=1", f"https://{REDACTED}@example.com/a?b=1"),
        ("https://token@example.com/", f"https://{REDACTED}@example.com/"),
        (
            "https://example.com/a?token=abc&page=2",
            f"https://example.com/a?token={REDACTED}&page=2",
        ),
        ("https://example.com/a?API-Key=abc", f"https://example.com/a?API-Key={REDACTED}"),
        ("https://example.com/plain?page=2", "https://example.com/plain?page=2"),
        ("https://example.com:8443/x#frag", "https://example.com:8443/x#frag"),
        (
            "https://[2001:db8::1]/feed?token=abc",
            f"https://[2001:db8::1]/feed?token={REDACTED}",
        ),
        (
            "https://u:pw@[2001:db8::1]:8443/x?sig=abc",
            f"https://{REDACTED}@[2001:db8::1]:8443/x?sig={REDACTED}",
        ),
        (
            "https://example.com/cb#access_token=abc&state=1",
            f"https://example.com/cb#access_token={REDACTED}&state=1",
        ),
    ],
)
def test_redact_url(url: str, expected: str) -> None:
    assert redact_url(url) == expected


def test_redact_text_scrubs_urls_header_lines_and_known_secrets() -> None:
    text = (
        "GET https://u:SYNTH-PW@host.test/x?sig=SYNTH-SIG failed\n"
        "  - cookie: a=SYNTH-COOKIE; b=2\n"
        "  - Authorization: Bearer SYNTH-BEARER\n"
        "  set-cookie=SYNTH-SET\n"
        "  - x-custom: SYNTH-CONFIGURED\n"
        "for url 'https://v:SYNTH-PW2@host.test/y'"
    )
    out = redact_text(text, secrets=["SYNTH-CONFIGURED", "", "abc"])
    for secret in (
        "SYNTH-PW",
        "SYNTH-SIG",
        "SYNTH-COOKIE",
        "SYNTH-BEARER",
        "SYNTH-SET",
        "SYNTH-CONFIGURED",
        "SYNTH-PW2",
    ):
        assert secret not in out
    assert "host.test/x" in out and "host.test/y" in out


def test_describe_error_keeps_the_first_line_and_drops_the_call_log() -> None:
    exc = RuntimeError(
        "APIRequestContext.get: socket hang up\nCall log:\n"
        "  - → GET http://localhost/broken.pdf\n  -   cookie: review_cookie=SYNTH-VALUE"
    )
    assert describe_error(exc) == "RuntimeError: APIRequestContext.get: socket hang up"
    assert describe_error(ValueError()) == "ValueError"


def test_describe_error_redacts_inline_credentials() -> None:
    exc = RuntimeError("navigating to https://a:SYNTH@h.test/ with Cookie: s=SYNTH2 failed")
    text = describe_error(exc, secrets=["never-used"])
    assert "SYNTH" not in text and "h.test" in text


@pytest.mark.parametrize(
    "url",
    [
        "https://[2001:db8::1]/feed?token=SYNTH-V6",
        "http://[::1]:8080/a?password=SYNTH-V6",
        "https://reader:SYNTH-V6@[2001:db8::1]/",
        "https://[fe80::1%25en0]/x?api_key=SYNTH-V6",
        "https://[2001:db8::1]/cb#access_token=SYNTH-V6",
    ],
)
def test_ipv6_urls_are_redacted_in_text_errors_and_visit_logs(
    url: str, caplog: pytest.LogCaptureFixture
) -> None:
    from mi.collectors.web import VisitStats

    message = f"catalog {url}: fetch failed"
    stats = VisitStats()
    stats.error(message)
    assert "SYNTH-V6" not in redact_text(message)
    assert "SYNTH-V6" not in describe_error(RuntimeError(message))
    assert "SYNTH-V6" not in caplog.text + stats.errors[0]
    assert "[" in stats.errors[0]  # the host is still there


TEXT = "Subscriber-only-passage-1c9e"  # stands in for a document's (premium) text


def _raised(exc: BaseException) -> BaseException:
    try:
        raise exc
    except BaseException as caught:
        return caught


def test_failure_detail_names_database_errors_by_their_diagnostics_only() -> None:
    """Round 4: the collectors used a failure's text as their error and logged its traceback
    text, so a failed write put the document's text in both (SQLAlchemy lists the statement's
    parameters, Postgres repeats the failing row)."""
    import psycopg
    from sqlalchemy import exc as sa_exc

    from mi.collectors.redact import failure_detail, traceback_frames

    driver = psycopg.errors.CheckViolation(f"new row violates check\nDETAIL: Failing row ({TEXT})")
    wrapped = _raised(
        sa_exc.IntegrityError(
            "INSERT INTO documents (clean_text) VALUES (%(t)s)", {"t": TEXT}, driver
        )
    )
    rolled_back = sa_exc.PendingRollbackError(f"Original exception was: {wrapped}")
    assert TEXT in str(wrapped) and TEXT in str(rolled_back) and TEXT in str(driver)
    assert failure_detail(wrapped) == (
        "IntegrityError (psycopg.errors.CheckViolation, SQLSTATE 23514)"
    )
    assert (
        failure_detail(driver) == "CheckViolation (psycopg.errors.CheckViolation, SQLSTATE 23514)"
    )
    assert failure_detail(rolled_back) == "PendingRollbackError"
    frames = traceback_frames(wrapped)
    assert frames.startswith("Traceback (most recent call last):") and "in _raised" in frames
    assert TEXT not in frames and "IntegrityError" not in frames  # where, never what


def test_failure_detail_keeps_other_errors_described() -> None:
    from mi.collectors.redact import failure_detail

    error = RuntimeError("Browser.launch: closed\nCall log:\n  cookie: SYNTH-SECRET")
    assert failure_detail(error) == describe_error(error) == "RuntimeError: Browser.launch: closed"
    assert failure_detail(ValueError("bad https://u:pw@h.test/x")) == (
        f"ValueError: bad https://{REDACTED}@h.test/x"
    )
