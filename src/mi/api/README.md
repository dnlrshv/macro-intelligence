The private v1 API and MCP share `models.py` and `service.py`. Install with
`uv sync --python 3.12 --extra serve`. Configure `MI_PG_DSN`, `MI_DATA_ROOT`,
and either `MI_API_TOKEN` or an existing `keychain/api-token` file under the
data root. Services check the external-volume guard before startup and each
operation. They never create a token or a keychain outside that root.

Run `mi serve api` (port 8000), `mi serve mcp` (local stdio), or
`mi serve mcp --transport streamable-http` (port 8001, `/mcp`). HTTP binds
to `tailscale ip -4` when available, otherwise `127.0.0.1`; `--host` accepts
loopback and Tailscale IP literals. Use loopback behind `tailscale serve` for
Tailnet HTTPS. HTTP requests, including OpenAPI/docs and all MCP protocol
traffic, require `Authorization: Bearer <token>`. Stdio uses local pipe access.
`--allow-wildcard` explicitly permits `0.0.0.0` or `::`; use it only with
network controls that keep the listener private. Public IP literals are refused.

Authenticated OpenAPI is at `/openapi.json`. The GET operations are:

- `/v1/search?query=...` — existing Postgres full-text retrieval with availability cutoff.
- `/v1/documents` — optional `document_id` and `as_of`.
- `/v1/forecasts` — optional `forecast_id`, `target_id`, and `as_of`.
- `/v1/forecasters` — mapped people/institutions and unmapped forecast names.
- `/v1/leaderboard` — persisted score means within one metric and scoring policy;
  defaults to direction and the existing scoring policy version; empty is valid.
- `/v1/consensus?target_id=...` — unweighted active corpus direction counts,
  optionally as of a cutoff; not an external consensus or information-score baseline.
- `/v1/watchlist?owner_id=...` — this owner's existing preferences.
- `/v1/briefs?owner_id=...` — cached logs, optionally filtered by `topic` or `brief_id`.

Lists accept `limit` (1–100) and `offset`. `POST /v1/briefs` alone mutates data:
`{"owner_id":"...","topic":"...","since_last":false}` invokes the existing
brief engine and appends its log. MCP exposes the eight GET operations as tools,
with identical input/output models, and has no brief-run or preference-write tool.
Every read runs inside a Postgres read-only transaction. Retrieved document text,
titles, and derived briefs use `{"trust":"untrusted","text":"..."}` in both
interfaces; tools also instruct clients to treat returned content as data.

The bearer token grants access to this private service. `owner_id` filters private
preferences and brief history; it is not a separate authentication credential.
