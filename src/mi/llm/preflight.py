"""`mi llm preflight`: cheaply probe each configured provider."""

from __future__ import annotations

from dataclasses import dataclass

import typer

from mi.llm.router import Routing

STATUSES = ("OK", "AUTH_EXPIRED", "QUOTA", "NOT_CONFIGURED", "ERROR")


@dataclass(frozen=True)
class ProbeResult:
    provider: str
    model: str
    mode: str
    status: str


def run_preflight(routing: Routing | None = None) -> list[ProbeResult]:
    routing = routing or Routing.load()
    results = []
    for entry in routing.providers():
        try:
            status = entry.build().probe()
        except ValueError:
            status = "ERROR"
        results.append(ProbeResult(entry.provider, entry.model, entry.mode, status))
    return results


app = typer.Typer(no_args_is_help=True, help="LLM provider tools")


@app.callback()
def _group() -> None:
    """LLM provider tools."""


@app.command()
def preflight(
    routing: str | None = typer.Option(
        None, help="Routing YAML (default: MI_LLM_ROUTING or packaged)"
    ),
) -> None:
    """Probe each configured provider; print OK, AUTH_EXPIRED or QUOTA per provider."""
    results = run_preflight(Routing.load(routing))
    for r in results:
        typer.echo(f"{r.provider}\t{r.model}\t{r.mode}\t{r.status}")
    if not any(r.status == "OK" for r in results):
        raise typer.Exit(code=1)
