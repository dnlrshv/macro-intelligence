"""Private-interface service entry points; optional dependencies are loaded on demand."""

from typing import Annotated, Literal

import typer

serve_app = typer.Typer(no_args_is_help=True, help="Serve the private API and read-only MCP.")


@serve_app.command("api")
def serve_api(
    host: Annotated[
        str | None, typer.Option(help="Loopback or Tailscale IP; auto-detect by default.")
    ] = None,
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
    allow_wildcard: Annotated[
        bool, typer.Option(help="Explicitly permit wildcard binding.")
    ] = False,
):
    from mi.api.security import bind_host

    address = bind_host(host, allow_wildcard=allow_wildcard)
    import uvicorn

    from mi.api.app import create_app

    uvicorn.run(create_app(), host=address, port=port, proxy_headers=False)


@serve_app.command("mcp")
def serve_mcp(
    transport: Annotated[Literal["stdio", "streamable-http"], typer.Option()] = "stdio",
    host: Annotated[str | None, typer.Option()] = None,
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8001,
    allow_wildcard: Annotated[bool, typer.Option()] = False,
):
    import anyio

    from mi.api.security import bind_host
    from mi.mcp.server import create_http_app, run_stdio

    if transport == "stdio":
        anyio.run(run_stdio)
    else:
        address = bind_host(host, allow_wildcard=allow_wildcard)
        import uvicorn

        uvicorn.run(create_http_app(), host=address, port=port, proxy_headers=False)


@serve_app.command("dashboard")
def serve_dashboard(
    host: Annotated[
        str | None, typer.Option(help="Loopback or Tailscale IP; auto-detect by default.")
    ] = None,
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8501,
    allow_wildcard: Annotated[
        bool, typer.Option(help="Explicitly permit wildcard binding.")
    ] = False,
):
    """Serve the authenticated, read-only dashboard on a private interface."""
    from mi.api.security import bind_host

    address = bind_host(host, allow_wildcard=allow_wildcard)
    import uvicorn

    from mi.dashboard.web import create_app

    uvicorn.run(create_app(), host=address, port=port, proxy_headers=False)
