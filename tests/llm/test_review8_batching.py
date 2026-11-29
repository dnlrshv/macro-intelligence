"""Review 8 regressions: per-call agy policy and preflight before document batches."""

import json

import pytest
from llm_fakes import claude_error, claude_ok, headless_ok

from mi.llm.batching import complete_batched
from mi.llm.providers import ClaudeCLI
from mi.llm.router import Router, Routing
from mi.llm.types import AllProvidersFailed, Document


def _router():
    return Router(
        Routing.from_mapping(
            {
                "tasks": {
                    "t": [
                        ["claude", "first", "cli"],
                        ["claude", "same-backend", "cli"],
                        ["agy", "gemini-test", "cli"],
                    ]
                }
            }
        )
    )


def _docs(n):
    return [Document(str(i), f"private document {i}") for i in range(n)]


def _reply(ids):
    return headless_ok(json.dumps({"results": [{"doc_id": str(i), "result": True} for i in ids]}))


def test_batches_probe_auth_before_sending_documents_and_deduplicate_backends(fake_cli):
    expired = fake_cli("claude", claude_error("OAuth token expired"))
    usable = fake_cli(
        "agy",
        headless_ok('{"ok":true}'),
        _reply(range(8)),
        headless_ok('{"ok":true}'),
        _reply(range(8, 16)),
    )
    out = complete_batched(_router(), "t", "p", {"type": "boolean"}, _docs(16))
    assert set(out) == {str(i) for i in range(16)}
    assert len(expired.calls) == 2  # one tiny probe per backend per batch
    assert all("private document" not in call["stdin"] for call in expired.calls)
    assert ["private document" in call["stdin"] for call in usable.calls] == [
        False,
        True,
        False,
        True,
    ]


def test_batch_preflight_retains_failover_after_successful_probes(fake_cli):
    first = fake_cli("claude", claude_ok('{"ok":true}'), claude_error("rate limit exceeded"))
    other = fake_cli("agy", headless_ok('{"ok":true}'), _reply(range(5)))
    router = Router(
        Routing.from_mapping(
            {
                "tasks": {
                    "t": [
                        ["claude", "first", "cli"],
                        ["agy", "gemini-test", "cli"],
                    ]
                }
            }
        )
    )
    out = complete_batched(router, "t", "p", {"type": "boolean"}, _docs(5))
    assert all(item.provenance.provider == "agy" for item in out.values())
    assert len(first.calls) == len(other.calls) == 2
    assert "private document" not in first.calls[0]["stdin"]
    assert "private document" in first.calls[1]["stdin"]


def test_failed_preflight_sends_no_documents(fake_cli):
    first = fake_cli("claude", claude_error("OAuth token expired"))
    other = fake_cli("agy", {"stderr": "rate limit exceeded", "exit": 1})
    with pytest.raises(AllProvidersFailed, match=r"AUTH_EXPIRED.*QUOTA"):
        complete_batched(_router(), "t", "p", {"type": "boolean"}, _docs(5))
    assert len(first.calls) == len(other.calls) == 1
    assert all("private document" not in c["stdin"] for cli in (first, other) for c in cli.calls)


def test_direct_provider_batch_preflights_before_completion(fake_cli):
    cli = fake_cli(
        "claude",
        claude_ok('{"ok":true}'),
        claude_ok(json.dumps({"results": [{"doc_id": "0", "result": True}]})),
    )
    out = complete_batched(ClaudeCLI("m"), "t", "p", {"type": "boolean"}, _docs(1))
    assert out["0"].data is True
    assert len(cli.calls) == 2
    assert "private document" not in cli.calls[0]["stdin"]
    assert "private document" in cli.calls[1]["stdin"]
