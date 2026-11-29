"""Provider base: prompt → call → validate/repair → provenance → raw log."""

from __future__ import annotations

import abc
import dataclasses
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

from mi.core.ids import uuid7
from mi.core.redistribution import WITHHELD, withholds_premium_body
from mi.llm import context as call_context
from mi.llm import rawlog, sandbox
from mi.llm.delivery import check_delivery
from mi.llm.failures import failure_error
from mi.llm.prompt import (
    block_sha256,
    coerce_documents,
    document_references,
    render_documents,
    render_prompt,
    render_repair,
    repair_reference,
    schema_version,
    sha256_hex,
)
from mi.llm.secrets import redact
from mi.llm.types import (
    AllProvidersFailed,
    Document,
    LLMError,
    LLMResult,
    NotConfigured,
    Provenance,
    ProviderError,
    ProviderUnavailable,
    RawResponse,
    SchemaValidationError,
    error_text,
)
from mi.llm.usage import CLIUsage, TokenUsage
from mi.llm.validate import (
    check_schema,
    check_self_contained,
    normalize_reply_text,
    parse_and_validate,
)

DEFAULT_TIMEOUT_S = 1800.0
DEFAULT_MAX_REPAIRS = 2
PROBE_TIMEOUT_S = 180.0
PROBE_SCHEMA: dict[str, Any] = {
    "$id": "mi.llm.preflight/1",
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


class Provider(abc.ABC):
    """One (provider, model, mode). `complete(task, prompt, json_schema, documents)` is the API."""

    name: ClassVar[str]
    modes: ClassVar[tuple[str, ...]] = ("cli",)

    def __init__(
        self,
        model: str,
        mode: str | None = None,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_repairs: int = DEFAULT_MAX_REPAIRS,
        **options: Any,
    ) -> None:
        mode = mode or self.modes[0]
        if mode not in self.modes:
            raise ValueError(f"{self.name} supports modes {self.modes}, not {mode!r}")
        if max_repairs < 0:
            raise ValueError("max_repairs must be >= 0")
        if "delivery" in options:  # synchronous only: provider Batch APIs run via panel seats
            check_delivery(options["delivery"], f"{self.name}/{model}/{mode}")
        self.model = model
        self.mode = mode
        self.timeout_s = float(timeout_s)
        self.max_repairs = int(max_repairs)
        self.options = options

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name}/{self.model}/{self.mode})"

    @property
    def label(self) -> str:
        return f"{self.name}/{self.model}/{self.mode}"

    @property
    def backend(self) -> tuple[str, ...]:
        """Backend identity for shared login/availability; quota can be model-specific."""
        return (self.name, self.mode)

    @abc.abstractmethod
    def check_configured(self) -> None:
        """Raise NotConfigured when this provider cannot run here."""

    @abc.abstractmethod
    def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
        """One model call. Raise LLMError subclasses with a `raw` attribute for the log."""

    def render(
        self, task: str, prompt: str, json_schema: Mapping[str, Any], docs: Sequence[Document]
    ) -> str:
        """The full prompt text sent to the model. API providers override this to put the
        cacheable static prefix first (Q9b)."""
        return render_prompt(task, prompt, json_schema, docs)

    def complete(
        self,
        task: str,
        prompt: str,
        json_schema: Mapping[str, Any],
        documents: Sequence[Document | Mapping[str, Any]] | None = None,
    ) -> LLMResult:
        rawlog.check_writable()  # the raw log is mandatory: fail before spending a call
        self.check_configured()
        check_schema(json_schema)
        check_self_contained(json_schema)
        docs = coerce_documents(documents)
        for doc in docs:
            if withholds_premium_body(doc.meta):
                raise ValueError(f"document {doc.id}: {WITHHELD}")
        base_prompt = self.render(task, prompt, json_schema, docs)
        prompt_sha = sha256_hex(base_prompt)
        request_id = str(uuid7())
        ctx = call_context.current()
        # Documents are referenced, never copied, in the call log: id, stored version and text
        # hash (when the caller knows them) and the hash of the exact block rendered for each.
        doc_refs = [
            {"id": d.id, **(ctx.document_refs or {}).get(d.id, {}), "block_sha256": block_sha256(d)}
            for d in docs
        ]
        archive = _RequestArchive(base_prompt, docs, doc_refs)
        started = time.monotonic()
        prompt_text = base_prompt
        in_tokens: int | None = None
        out_tokens: int | None = None
        usage: TokenUsage | CLIUsage | None = None
        usd: Decimal | None = None
        price_version: str | None = None
        resolved_model: str | None = None
        call_ids: list[str] = []
        errors: list[str] = []
        text = ""
        # A caller may bound the repairs of its calls further (never beyond the provider's own).
        max_repairs = (
            self.max_repairs if ctx.max_repairs is None else min(self.max_repairs, ctx.max_repairs)
        )
        tolerated = re.compile(ctx.tolerated_errors) if ctx.tolerated_errors else None
        for attempt in range(1, max_repairs + 2):
            call_id = str(uuid7())
            call_ids.append(call_id)
            log: dict[str, Any] = {
                "call_id": call_id,
                "request_id": request_id,
                "task": task,
                "seat": ctx.seat,
                "seat_revision": ctx.seat_revision,
                "run_id": ctx.run_id,
                "provider": self.name,
                "model": self.model,
                "mode": self.mode,
                "delivery": "sync",
                "effort": self.options.get("effort"),
                "attempt": attempt,
                "prompt_sha": prompt_sha,
                "schema_version": schema_version(json_schema),
                "documents": doc_refs,
                "request": {"prompt": archive.prompt(prompt_text), "json_schema": json_schema},
            }
            if ctx.caller_metadata:
                log["caller"] = dict(ctx.caller_metadata)
            call_started = time.monotonic()
            try:
                with call_context.call_context(
                    call_id=uuid.UUID(call_id),
                    request_id=request_id,
                    request_documents=tuple(doc_refs),
                ):
                    response = self._call(prompt_text, json_schema)
            except BaseException as exc:  # whatever failed, the attempt is logged
                raw = getattr(exc, "raw", None)
                log.update(
                    status=getattr(exc, "status", "ERROR"),
                    error=f"{type(exc).__name__}: {error_text(exc)}",
                    response=raw,
                    latency_ms=int((time.monotonic() - call_started) * 1000),
                )
                if isinstance(raw, Mapping):  # e.g. a billed refusal or a timeout charged
                    log.update({k: raw[k] for k in _LIFTED_FROM_RAW if raw.get(k) is not None})
                if isinstance(exc, KeyboardInterrupt):  # incl. the night window's WindowExpired
                    from mi.ops.window import checkpoint_work

                    with checkpoint_work():  # use the reserved recovery time for the log
                        _record(log, ctx, archive)
                else:
                    _record(log, ctx, archive)
                raise
            in_tokens = _add(in_tokens, response.input_tokens)
            out_tokens = _add(out_tokens, response.output_tokens)
            if response.usage is not None:
                usage = _usage_sum(usage, response.usage)
            if response.usd is not None:
                usd = (usd or Decimal(0)) + Decimal(response.usd)
                price_version = response.price_version
            resolved_model = response.resolved_model or resolved_model
            text = reply = response.text
            log.update(
                response={"text": text, **dict(response.raw)},
                latency_ms=int((time.monotonic() - call_started) * 1000),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                usage=response.usage.as_dict() if response.usage is not None else None,
                resolved_model=response.resolved_model,
                provider_request_id=response.provider_request_id,
                reasoning_settings=dict(response.reasoning_settings),
                reasoning=list(response.reasoning),
                usd=response.usd,
                price_version=response.price_version,
            )
            # An interrupt that arrived with this answer (the night window closing as the
            # dispatch lock closed) stops the worker once the answer is recorded and settled,
            # in the reserved recovery time; an OK record is replayed by the next run.
            with _recovery_time(response.interrupt):
                try:
                    text = normalize_reply_text(text)
                    data, errors = parse_and_validate(text, json_schema)
                    # Provider-echoed secrets never reach validation errors, repair prompts,
                    # exceptions, stored outputs or the call log.
                    data, errors, text = redact(data), [redact(e) for e in errors], redact(text)
                except BaseException as exc:  # the reply a call was spent on is logged regardless
                    log.update(status="ERROR", error=f"{type(exc).__name__}: {error_text(exc)}")
                    _record(log, ctx, archive)
                    _finalize(response)
                    raise
                if errors and tolerated is not None and all(tolerated.match(e) for e in errors):
                    # The caller validates these items itself (CallContext.tolerated_errors):
                    # the reply is usable as is, so no repair is bought for it.
                    log.update(
                        status="OK", validation_errors=errors, tolerated_validation_errors=True
                    )
                    errors = []
                else:
                    log.update(status="OK" if not errors else "INVALID", validation_errors=errors)
                _record(log, ctx, archive)
                _finalize(response)  # API settlement, only once the reply is durably recorded
            if response.interrupt is not None:
                raise response.interrupt
            if not errors:
                provenance = Provenance(
                    task=task,
                    provider=self.name,
                    mode=self.mode,
                    model=self.model,
                    prompt_sha=prompt_sha,
                    schema_version=schema_version(json_schema),
                    latency_ms=int((time.monotonic() - started) * 1000),
                    request_id=request_id,
                    created_at=datetime.now(UTC).isoformat(),
                    attempts=attempt,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    usage=usage.as_dict() if usage is not None else None,
                    usd=str(usd) if usd is not None else None,
                    price_version=price_version,
                    resolved_model=resolved_model,
                    call_ids=tuple(call_ids),
                )
                return LLMResult(data=data, text=text, provenance=provenance)
            prompt_text = render_repair(base_prompt, text, errors)
            # The repair quotes this reply and its errors: its archive references this attempt.
            archive.repair(prompt_text, call_id=call_id, reply=reply)
        raise SchemaValidationError(
            f"{self.label}: output invalid after {max_repairs} repair retries: {errors[:3]}",
            errors=errors,
            last_text=text,
        )

    def preflight(self, task: str) -> Provider:
        """Select this provider for one batch only after a tiny, document-free auth probe."""
        status = self.probe()
        if status != "OK":
            raise AllProvidersFailed(task, [(self.label, f"{status}: preflight")])
        return self

    def probe(self) -> str:
        """Cheap preflight: one tiny call. Returns OK, AUTH_EXPIRED, QUOTA, NOT_CONFIGURED or ERROR."""
        probe = type(self)(
            self.model,
            self.mode,
            timeout_s=min(self.timeout_s, PROBE_TIMEOUT_S),
            max_repairs=0,
            **self.options,
        )
        try:
            probe.complete("preflight", 'Reply with {"ok": true}.', PROBE_SCHEMA, [])
        except NotConfigured:
            return "NOT_CONFIGURED"
        except ProviderUnavailable as exc:
            return exc.status
        except LLMError:
            return "ERROR"
        return "OK"


# Call-log fields an API provider notes in a failed attempt's ``raw`` (Q9b).
_LIFTED_FROM_RAW = (
    "usage",
    "usd",
    "price_version",
    "reasoning_settings",
    "reasoning",
    "resolved_model",
    "provider_request_id",
)


def _finalize(response: RawResponse) -> None:
    if response.finalize is not None:
        response.finalize()


def _recovery_time(interrupt: BaseException | None) -> AbstractContextManager[None]:
    """The night window's reserved recovery time when an interrupt is pending."""
    if interrupt is None:
        return nullcontext()
    from mi.ops.window import checkpoint_work

    return checkpoint_work()


def _record(log: dict[str, Any], ctx: call_context.CallContext, archive: _RequestArchive) -> None:
    # The ledger can locate a paid call's body even when the metadata insert fails
    # or the provider answers on a different UTC day.
    when = rawlog.call_time(uuid.UUID(log["call_id"])) if log["mode"] == "api" else None
    rawlog.record(
        {**log, "response": archive.response(log.get("response"))}, engine=ctx.engine, when=when
    )


class _RequestArchive:
    """What the call log keeps of a request (docs/llm-call-log.md): the prompt and the provider
    request body exactly as sent, except that each rendered document block is replaced by its
    reference (``mi.llm.prompt.document_reference``: id, stored version, text hash and the
    SHA-256 of the block), and a repair section by a reference to the attempt whose reply it
    repairs (``mi.llm.prompt.repair_reference``: that attempt's call ID, the hash of its reply
    and the hash of the section). Document text lives in the database and a reply in its own
    attempt's record, not in a request; with the referenced blocks rendered back in, the prompt
    hashes to the record's ``prompt_sha``.

    The provider's raw response (reply, reasoning artifacts, CLI output) is never altered."""

    def __init__(
        self, base_prompt: str, docs: Sequence[Document], refs: Sequence[Mapping[str, Any]]
    ) -> None:
        self._base = base_prompt
        self._sent = render_documents(docs) if docs else ""
        self._blocks = [render_documents([doc]) for doc in docs]
        self._references = document_references(refs)
        self._archived_base = base_prompt
        # (repair section as sent, its reference) for the attempt being made, if a repair.
        self._repair: tuple[str, str] | None = None
        if self._sent:
            at = base_prompt.find(self._sent)
            if at < 0:  # every provider lays its documents out with render_documents
                raise ValueError("the rendered prompt does not contain its rendered documents")
            end = at + len(self._sent)
            self._archived_base = base_prompt[:at] + self._references + base_prompt[end:]

    def repair(self, prompt_text: str, *, call_id: str, reply: str) -> None:
        """The next attempt sends ``prompt_text``: the base prompt plus a repair section quoting
        the reply of attempt ``call_id`` (as its record keeps it: ``reply``) and its errors."""
        if not prompt_text.startswith(self._base):
            raise ValueError("a repair prompt extends its base prompt")
        section = prompt_text[len(self._base) :]
        reference = repair_reference(call_id, rawlog.archived_sha256(reply), section)
        self._repair = (section, reference)

    def prompt(self, prompt_text: str) -> str:
        """``prompt_text`` (the base prompt, or the registered repair prompt) as archived."""
        if not prompt_text.startswith(self._base):
            raise ValueError("an attempt's prompt extends its base prompt")
        rest = prompt_text[len(self._base) :]
        if rest:  # a repair: never archived inline, it can quote what the reply echoed
            if self._repair is None or rest != self._repair[0]:
                raise ValueError("a repair prompt must be registered with its archive")
            rest = self._repair[1]
        return self._archived_base + rest

    def response(self, response: Any) -> Any:
        """A logged API envelope whose ``request_body`` (the body sent, redacted like everything
        MI sends) keeps the same references in place of the documents and the repair section.

        The documents are replaced first, at their first occurrence: they precede any repair
        section in the request, while untrusted document text can contain a copy of the section
        (replacing the section first would rewrite that copy and leave the documents unmatched).
        A body that still holds a rendered document block afterwards is withheld, never
        copied."""
        if not isinstance(response, Mapping) or "request_body" not in response:
            return response
        body = response["request_body"]
        if self._sent:
            body = _replace(body, redact(self._sent), self._references, count=1)
        if self._repair is not None:  # the section can quote the documents again
            section, reference = self._repair
            body = _replace(body, redact(section), reference, count=-1)
        if _contains(body, [redact(self._sent), *(redact(block) for block in self._blocks)]):
            body = {"withheld": WITHHELD_REQUEST_BODY}
        return {**response, "request_body": body}


# The archived ``request_body`` of a request whose body still held a rendered document after its
# references were put in (never expected: e.g. a provider laying documents out its own way).
WITHHELD_REQUEST_BODY = (
    "a rendered document remained in the request body after its references were put in, so the "
    "body is not archived; request.prompt holds the prompt it was built from"
)


def _contains(value: Any, needles: Sequence[str]) -> bool:
    """Whether a string nested in ``value`` contains any non-empty ``needles``."""
    if isinstance(value, str):
        return any(needle and needle in value for needle in needles)
    if isinstance(value, Mapping):
        return any(_contains(v, needles) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_contains(v, needles) for v in value)
    return False


def _replace(value: Any, old: str, new: str, *, count: int) -> Any:
    """``value`` with ``old`` replaced in each string (nested in mappings and lists): the first
    ``count`` occurrences, or all for -1."""
    if isinstance(value, str):
        return value.replace(old, new, count)
    if isinstance(value, Mapping):
        return {k: _replace(v, old, new, count=count) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_replace(v, old, new, count=count) for v in value]
    return value


def _add(total: int | None, value: int | None) -> int | None:
    if value is None:
        return total
    return (total or 0) + value


def _usage_sum(
    total: TokenUsage | CLIUsage | None, part: TokenUsage | CLIUsage
) -> TokenUsage | CLIUsage:
    """The usage of a request's attempts so far: API usage adds up; CLI counts stay unknown for
    a kind any attempt did not report."""
    if total is None:
        return part
    if isinstance(total, TokenUsage) and isinstance(part, TokenUsage):
        return total + part
    return CLIUsage(**total.as_dict()) + part


class CLIProvider(Provider):
    """A subscription CLI using the same user session and existing provider login."""

    executable: ClassVar[str]
    env_keep: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def state_env(cls, home: Path) -> dict[str, str]:
        """Provider-specific inference settings, preserving HOME and the normal user session."""
        return {}

    def runtime_env(self, ws: sandbox.Workspace) -> dict[str, str]:
        """Pin native caches/state to the guarded workspace, independently of HOME."""
        return {
            f"XDG_{kind}_HOME": str(sandbox.private_dir(ws.root, "runtime", kind.lower()))
            for kind in ("CONFIG", "CACHE", "DATA", "STATE")
        }

    @property
    def exe(self) -> str:
        return str(self.options.get("executable") or self.default_exe())

    @classmethod
    def default_exe(cls) -> str:
        return os.environ.get(f"MI_LLM_{cls.name.upper()}_BIN") or cls.executable

    @property
    def backend(self) -> tuple[str, ...]:
        return (*super().backend, self.exe)

    def check_configured(self) -> None:
        if shutil.which(self.exe) is None:
            raise NotConfigured(f"{self.name}: CLI {self.exe!r} not found")

    def version_argv(self, ws: sandbox.Workspace) -> list[str]:
        return [shutil.which(self.exe) or self.exe, "--version"]

    def cli_version(self) -> str:
        """Read the installed version with the same guarded cache/state isolation as calls."""
        self.check_configured()
        with sandbox.workspace() as ws:
            proc = sandbox.run(
                self.version_argv(ws),
                ws=ws,
                stdin=None,
                timeout_s=self.timeout_s,
                env_keep=self.env_keep,
                env_extra={**self.state_env(Path.home()), **self.runtime_env(ws)},
            )
        version = proc.stdout.strip()
        if proc.returncode or not version:
            raise ProviderError(f"{self.name}: cannot determine CLI version")
        return version

    @abc.abstractmethod
    def build_argv(
        self, ws: sandbox.Workspace, prompt_text: str, json_schema: Mapping[str, Any]
    ) -> tuple[list[str], str | None]:
        """Return (argv, stdin text)."""

    @abc.abstractmethod
    def parse(self, proc: sandbox.ProcResult, ws: sandbox.Workspace) -> RawResponse:
        """Turn CLI output into a RawResponse or raise via `self.fail`."""

    def fail(self, proc: sandbox.ProcResult, message: str) -> LLMError:
        return failure_error(self.name, message.strip() or f"exit code {proc.returncode}")

    def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
        raw: dict[str, Any] = {}
        try:
            # Errors removing the workspace surface when this block exits, still with `raw`.
            with sandbox.workspace() as ws:
                argv, stdin = self.build_argv(ws, prompt_text, json_schema)
                argv[0] = shutil.which(argv[0]) or argv[0]
                raw["argv"] = _loggable_argv(argv, prompt_text)
                home = Path.home()
                proc = sandbox.run(
                    argv,
                    ws=ws,
                    stdin=stdin,
                    timeout_s=self.timeout_s,
                    env_keep=self.env_keep,
                    env_extra={
                        **self.state_env(home),
                        **self.runtime_env(ws),
                        **({"CLAUDE_CODE_TMPDIR": str(ws.tmp)} if self.name == "claude" else {}),
                    },
                )
                raw.update(_output(proc))
                response = self.parse(proc, ws)
        except BaseException as exc:  # e.g. undecodable output: what the call returned is logged
            if isinstance(partial := getattr(exc, "proc", None), sandbox.ProcResult):
                raw.update(_output(partial))  # e.g. timed out: what the CLI wrote until then
            exc.raw = raw  # type: ignore[attr-defined]
            raise
        # The adapter's response as parsed (token counts, served model, the CLI's id of the call,
        # reasoning settings and artifacts), with the invocation envelope merged into ``raw``.
        # What a CLI prints is untrusted: scrubbed of secrets before provenance or storage.
        return dataclasses.replace(
            response,
            raw={**raw, **dict(response.raw)},
            resolved_model=redact(response.resolved_model) if response.resolved_model else None,
            provider_request_id=(
                redact(response.provider_request_id) if response.provider_request_id else None
            ),
            reasoning=tuple(redact(dict(item)) for item in response.reasoning),
        )


def _output(proc: sandbox.ProcResult) -> dict[str, Any]:
    return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def _loggable_argv(argv: list[str], prompt_text: str) -> list[str]:
    # The prompt is logged once under "request"; keep argv readable.
    return ["<prompt>" if a == prompt_text else a for a in argv]


def write_schema(ws: sandbox.Workspace, json_schema: Mapping[str, Any]) -> Path:
    path = ws.io / "schema.json"
    path.write_text(json.dumps(json_schema), encoding="utf-8")
    return path


def json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def final_event(stdout: str) -> dict[str, Any] | None:
    """The result object from a JSON envelope, a JSON array of events or JSON lines."""
    parsed = json_or_none(stdout)
    if parsed is None:  # stream-shaped output: one JSON object per line
        parsed = [e for e in map(json_or_none, stdout.splitlines()) if e is not None]
    if isinstance(parsed, list):
        dicts = [e for e in parsed if isinstance(e, dict)]
        results = [e for e in dicts if e.get("type") == "result"]
        return (results or dicts or [None])[-1]
    return parsed if isinstance(parsed, dict) else None


def envelope_error(proc: sandbox.ProcResult, provider: str, detail: str) -> ProviderError:
    return ProviderError(f"{provider}: {detail} (exit {proc.returncode})")
