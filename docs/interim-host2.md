# host2 interim (31 October–December 2026)

The owner requested this interim to serve briefs until the December move to host1.
It runs separately from the trading bots and the alos/MI build harnesses. The production
`host1.toml`, two-volume renderer and volume guards are unchanged.

## Storage and dependencies

- Image: `/Users/me/mi-interim/mi-data.sparsebundle`, APFS, maximum `60g`.
- Mount: `/Volumes/mi-interim`, attached with `nice -n 15 hdiutil attach -owners on -nobrowse
  -mountpoint /Volumes/mi-interim /Users/me/mi-interim/mi-data.sparsebundle`.
- Roots: `data/` and `state/`, each with a regular `.mi-data-root` marker.
- Checkout: `repo/`; Python 3.12 and caches are under `data/`.
- PGDATA: `state/pg`; Unix socket: `state/run`; logs: `data/logs/services/`.
- Environment: `etc/mi.env`, mode `0600`. It contains configuration and credential loaders,
  never literal secret values.
- Reports: `reports/`; copy of legacy input: `data/legacy/`.

The shell guards require roots strictly below the mount point. Both roots pass the existing
APFS/external-device/separate-container guard with ownership enabled. Do not set
`MI_ALLOW_ANY_DATA_ROOT`. If a guard fails, stop and repair the mount.

Postgres 17.11 is installed privately in `opt/postgresql17` with pgvector 0.8.2, leaving Homebrew
and other clusters unchanged. Run source builds at nice 15 with `make -j2`.
The PostgreSQL release archive is verified against its upstream SHA256 file. No sudo is
needed with the installed compiler tools. `uv sync --locked --extra serve --no-dev` uses the
on-volume Python and `UV_CACHE_DIR`. Preserve the locked dependencies.

## Preparation

This is a one-time setup, not a production-renderer configuration. The production renderer
requires two different mount points; passing this single volume to it is intentionally refused.

After cloning and installing dependencies, create the root directories and markers, then run:

```sh
nice -n 15 /bin/bash ops/bin/prepare-host2-interim
```

This validates the existing guards and writes configuration and five plists to
`prepared/LaunchAgents/`. It refuses to replace an existing environment file. It does not
initialise Postgres, generate credentials, load agents or change Tailscale.

Before API/MCP startup, create `data/keychain/api-token` privately with a cryptographically
random bearer token (directory `0700`, file `0600`), without printing it or committing it.
The applications load that file themselves. Give clients the token through an approved
private channel. Never copy it into this runbook or PR.
The interim environment unsets inherited API/Telegram token variables, so these services
always use their configured token files. It also unsets the test-only data-root bypass.

## Tailnet access and Telegram

The interim is configured with `exposure=bind`. Preparation runs `tailscale ip -4`, validates
the address, and sets `MI_BIND_HOST` plus the
API and MCP listener hosts to that Tailscale IPv4 address. The interim target is
`100.64.237.123:8710` for the token-authenticated API and
`100.64.237.123:8711/mcp` for token-authenticated streamable HTTP MCP. It fails closed if
Tailscale does not return one valid address in its IPv4 range. It never binds a wildcard.
The tailnet currently has no Tailscale Serve configuration. Serve is optional and requires a
tailnet admin to enable it; it is not needed for direct access to the bound addresses.

Telegram is loaded as `com.mi.interim.telegram` and uses long polling with the configured
owner chat allowlist; it has no public webhook. It reuses the owner's existing send-only
trading-bot notifier bot. The bot token is copied to
`/Volumes/mi-interim/data/secrets/telegram-token` with mode `0600`; the service environment
contains only the relative token-file path.

Initialise the new cluster with the existing `ops/bin/pg-init-cluster etc/mi.env --apply`.
It enables data checksums and creates database `mi` and extension `vector`. Run
`.venv/bin/alembic -c /Volumes/mi-interim/etc/alembic.ini upgrade head` with `etc/mi.env`
sourced and the correct checkout active, then `.venv/bin/mi db current --check`. Every libpq
command must explicitly specify `-h /Volumes/mi-interim/state/run -p 55440 -U mi`.
Never use default connection settings or port 55433.

The routing override `ops/config/host2-interim-routing.yaml` uses Codex, Gemini and Qwen only,
including the default route for all tasks. Qwen uses the existing Alibaba Token Plan
subscription through Codex CLI (`baba` provider), not a metered API fallback. No Claude route
is configured.
Calls go through `mi.llm`; do not invoke provider CLIs directly. Timeouts are two hours
per call, with five schema repairs; there is no agent turn cap.

The installed versions checked for this interim were `agy 1.4.12` and standalone
`qwen 0.24.4`. Agy text print mode consumes `-p`, ignoring stdin, and full document batches
can exceed the OS argument limit if placed in `-p`. The adapter instead uses the CLI's
`--input-format stream-json --output-format stream-json` contract: one newline-delimited
`{"event":"user","message":{"role":"user","content":"<complete request>"}}` on stdin,
without `-p`. It unwraps the terminal `event=result` envelope, adds `--mode plan`, and retains
the per-call forced deny-all tool policy. The interim selects `gemini-3.8-flash-high` because
the installed CLI does not recognize `gemini-3.1-pro`.

The working `seat.sh qwen` path invokes `baba.sh`: Codex CLI against
`https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1` with `qwen3.8-max`
and `BABA_API_KEY`. It does not use standalone Qwen Code's discontinued OAuth free tier.
MI's `baba` adapter uses that same subscription endpoint/model with the existing Codex
no-tools, read-only, structured-output contract and a private per-call `CODEX_HOME`.
Only the explicitly supplied `BABA_API_KEY` reaches that child; no OpenAI login is needed.
MI code reads `BABA_API_KEY` from the environment only; it does not read the secret file.
The owner-approved file setup and shell loader are documented in owner step 5 below.
It never sources the trading-bot `.env` or invokes its adapter/shared usage ledger.
The standalone `qwen` adapter remains available for other routes: it copies only the login
record and pins both `QWEN_HOME` and `QWEN_RUNTIME_DIR` to private per-call state, so OAuth
refreshes and `usage_record.jsonl` cannot update the shared home. Shared settings are unchanged.

October 31 P1 verification used this branch's checkout CLI and a mode-0600 temporary copy
of the interim environment, with data/cache/temp paths redirected to the isolated data root
and the shared `UV_CACHE_DIR`. No service or database was called and the volume guards stayed
enabled. A provider-only `mi llm preflight --routing <temporary-provider-route.yaml>` returned:

- `agy / gemini-3.8-flash-high / cli / OK` (exit 0), validated `{"ok":true}`.
- `baba / qwen3.8-max / cli / NOT_CONFIGURED` (exit 1): `BABA_API_KEY` was absent from the
  process environment. This fails before launching Codex or spending a Qwen request;
  it is not a successful live Qwen verification. This result predates the owner-approved
  credential setup in step 5. A successful provider-only preflight in a temporary environment
  copy remains unverified. Do not paste the credential into chat, argv, logs or this runbook,
  or read/copy the protected trading-bot `.env` to obtain it.

Evidence is under `/Volumes/mi-interim/data/tmp/p7-fallback-hxmlddjp/` (`agy.stdout`,
`baba.stdout`, private MI raw log). These historical probe results do not establish the
current deployment's provider health. The credential file and live service loader are now
installed by the owner; applying checkout/routing changes remains owner work.
Do not enable a metered API provider without the owner's decision.

## Imports and checks

Copy only the immutable serving snapshot `research_documents.duckdb` and parsed
`article.json`/`article.md` files from host1. Use `rsync --bwlimit=4096` for the snapshot
and `--bwlimit=2048` for parsed text; the remote rsync also runs at background priority.
Never use `--delete` or write to host1. The two optional source YAML files were copied from
an October 16 read-only archive at `host1:/Volumes/mi-archive/host1-archives/cleanup-20261016/
private/tmp/review-once-delivery-vu5kubtf/config/` into `data/legacy/config/` (274 registered
sources and 266 tier entries). Missing source metadata is inferred from the clone. The
protected trading and build checkouts were not accessed.

```sh
# Run inside a shell with etc/mi.env sourced; all writes stay on the volume.
nice -n 15 .venv/bin/mi import legacy \
  --duckdb /Volumes/mi-interim/data/legacy/research_documents.duckdb \
  --archive-root /Volumes/mi-interim/data/legacy/raw \
  --config-dir /Volumes/mi-interim/data/legacy/config
nice -n 15 .venv/bin/mi brief 'Switzerland' --format json
nice -n 15 .venv/bin/mi brief 'US inflation outlook' --format json
```

The importer can use parsed files or fall back to sections in DuckDB. It references raw
blobs by URI; raw PDFs/HTML are not transferred for this parsed-text interim. Those raw blob
URIs may therefore be unavailable locally. Citation text comes from the imported documents
and chunks. The custom JSONL importer supports Sponsr and Telegram records; use it only
when matching export inputs exist and the registered source has a supported format.

Keep import counts, retrieval results, brief JSON/Markdown, model provenance, measured
latencies and citation checks in `reports/`. Treat briefs as corpus summaries: check dates
and source relevance before relying on the current outlook. No extraction or embedding
backfill runs in this interim.

## Services

All plists use the `gui/501` user session and nice 15, supplying the owner-requested
background CPU priority. They use standard process/I/O policy: additional Darwin background
I/O can starve page-ins from the image on the busy shared host. In particular,
`diskimages-helper` outlives the attach command and inherits its policy, affecting every
client of the image. Do not add `taskpolicy -b` to the attach command or these plists.
The service wrapper rechecks both roots and cache containment before starting. It logs
inside the volume. The marker's PathState restarts services after the mount returns.

| Label | Binding / purpose |
|---|---|
| `com.mi.interim.mount` | Attach the image at login; helper in `~/mi-interim/bin/attach-data` |
| `com.mi.interim.postgres` | `127.0.0.1:55440` and private Unix socket, peer auth |
| `com.mi.interim.api` | `100.64.237.123:8710`, bearer authentication |
| `com.mi.interim.mcp` | `100.64.237.123:8711/mcp`, streamable HTTP, bearer authentication |
| `com.mi.interim.telegram` | Loaded; outbound long polling, owner-chat allowlisted |

The owner-operated deployment already has the mount/Postgres/API/MCP/Telegram agents loaded.
Do not copy or bootstrap a second Telegram poller. `prepared/LaunchAgents/` contains the
generated plists for review. Do not install workers, scheduler, backup calendar agents, or
recurring ingestion/extraction.
Inspect a service with `launchctl print gui/501/com.mi.interim.api`; stop it with
`launchctl bootout gui/501/com.mi.interim.api`. Stop application agents and Postgres before
manually detaching the volume. Boot out the mount agent first if uninstalling the interim.

## October 31 verification

- PostgreSQL 17.11, pgvector 0.8.2, checksums on, Alembic `0007 (head)`.
- 25,916 documents, 265 sources, 25,841 blob references and 87,654 usable chunks;
  zero failed documents. This includes 2,437 documents from 15 legacy Telegram sources.
  No separate supported Sponsr/Crimson or Telegram JSONL exports were found in the permitted
  locations searched; the protected checkouts were not accessed.
- 9,340 documents have no parsed text. The importer excluded 22,984 chunks whose offsets
  could not be matched and rejected 281 date candidates. Original raw PDFs/HTML remain
  on host1; this interim copies parsed text and the serving snapshot.
- Four retrieval queries each returned ten hits. Initial observed latency was 104.3 s
  (Switzerland), 224.8 s (US inflation outlook), 86.2 s (inflation), and 1.7 s (Swiss National
  Bank), under shared-host load and cache warmup.
- The first live brief exposed an unrestricted forecast-object schema rejected by codex.
  The synthesis schema now explicitly defines the renderer's forecast fields, permits null
  unavailable metadata, and records schema version 2. Unknown names render as an em dash.
  All 16 focused brief engine/CLI tests pass; Ruff and generated-plist checks pass.
- Both real CLI briefs succeeded using codex `gpt-6.1-sol`: Switzerland 69.501 s, three
  claims and three unique citations; US inflation outlook 83.898 s, four claims and two
  unique citations. All cited chunks exist and their character offsets match current text;
  no claims were dropped by citation validation. JSON, Markdown and metrics are in
  `reports/switzerland.*` and `reports/us-inflation-outlook.*`.
- Quality needs review: Switzerland was fiscal/defence-heavy, rather than a comprehensive
  macro overview. The US result relied on two chunks of one HSBC article published May 1,
  2026. These are cited archive summaries; freshness and semantic support were not established
  by the automated ID/offset checks. Ingestion and extraction remain deliberately unscheduled.

## Owner steps

If an image was attached with Darwin background I/O and reads stall under shared-host load,
recover without sudo: boot out only the MI application and Postgres agents, confirm
`pg_controldata /Volumes/mi-interim/state/pg` reports `shut down`, then normally detach
`/Volumes/mi-interim` from a shell outside that volume. Never force the detach. Bootstrap
the nice-15 mount agent, check ownership and both guards, and bootstrap Postgres before
resuming imports and application agents. The import is idempotent. This clean remount was
validated during the October 31 install; no sudo, forced unmount or other workload changes
were needed.

1. Reuse the owner's existing send-only trading-bot notifier bot. Use a bot with no existing
   webhook. On host2,
   create `/Volumes/mi-interim/data/secrets` mode `0700` and write its token to
   `/Volumes/mi-interim/data/secrets/telegram-token` mode `0600`, with no trailing spaces.
   Enter it through a private editor; do not put the token on a command line, in shell
   history, logs, Git or a chat message. The deployment agent does not read this file.

   ```sh
   install -d -m 700 /Volumes/mi-interim/data/secrets
   (umask 077; touch /Volumes/mi-interim/data/secrets/telegram-token)
   chmod 600 /Volumes/mi-interim/data/secrets/telegram-token
   /usr/bin/vi /Volumes/mi-interim/data/secrets/telegram-token
   ```
2. Telegram is already loaded with the owner's allowlist. Keep the existing single poller and
   do not append another Telegram LaunchAgent. For a future fresh deployment, the owner must
   set the numeric chat allowlist before loading Telegram. The token remains in the data-root
   secrets file and is never displayed or copied into the environment.

   Only one poller may use this bot. The default daily generation cap is 100 and the cache
   lifetime is 900 seconds.
3. Direct API and MCP access uses the node's Tailscale IPv4 address above. Tailscale Serve is
   optional, is not currently enabled on this tailnet, and requires a tailnet admin to enable
   it. If an admin chooses to enable Serve, check existing Serve configuration first.
   The current API/MCP listeners bind exclusively to `100.64.237.123`; loopback upstreams
   are unreachable until the listeners are reconfigured. During an owner-operated switch
   to `exposure=serve`, set `MI_BIND_HOST=127.0.0.1` and change the `--host` values in both
   `MI_SVC_API` and `MI_SVC_MCP` to `127.0.0.1` in the service configuration. Restart only
   API and MCP with the updated configuration and verify their token-authenticated loopback
   listeners on ports 8710 and 8711. Direct Tailscale-IP access then gives way to Serve.
   After that listener reconfiguration, publish only to the tailnet:

   ```sh
   tailscale serve status
   tailscale serve --bg --https=443 http://127.0.0.1:8710
   tailscale serve --bg --https=8443 http://127.0.0.1:8711
   tailscale serve status
   ```

   Use `https://<host2-tailnet-name>/` for the API and
   `https://<host2-tailnet-name>:8443/mcp` for MCP. Both still require the API bearer token.
   Configure clients privately from `data/keychain/api-token` and allow multi-hour request
   timeouts (at least 7200 seconds); the measured cold queries exceed short client defaults.
   Never use Funnel, reset existing Serve configuration, or expose Postgres.
4. Review the `interim-host2` PR; it is not merged by deployment. Setup needs no sudo with the installed compiler. Keep December migration
   and recurring jobs separate from this interim.
5. For a fresh Qwen setup, the owner installs the existing Alibaba Token Plan credential at
   `/Volumes/mi-interim/data/secrets/baba-api-key`, mode `0600`, in the mode-`0700` secrets
   directory, using a private editor. This owner-approved file is already installed; do not
   replace it. Never display, print or log its contents, paste the value into chat, argv,
   shell history or Git, or source the protected trading-bot `.env`.

   For a temporary CLI process, the owner uses an isolated shell with a mode-`0600` temporary
   copy of the interim environment and loads the credential with the following shell line
   before invoking the interim checkout CLI. Keep shell tracing (`set -x`) disabled.

   ```sh
   export BABA_API_KEY="$(cat /Volumes/mi-interim/data/secrets/baba-api-key)"
   ```

   The live service environment `/Volumes/mi-interim/etc/mi.env` already contains this exact
   loader. The shell loads the file into the process environment; MI code reads
   `BABA_API_KEY` from the environment only and never opens the secret file. Do not edit the
   live environment, read secrets or restart services as part of this documentation task.

   Gemini's corrected route passed the isolated checkout preflight. Before relying on Qwen,
   obtain a successful `baba / qwen3.8-max` provider-only preflight through the temporary
   interim checkout environment, keeping data/cache/temp paths isolated and volume guards
   enabled. Record only the outcome, never the credential. Live Qwen acceptance remains
   open; a non-credential failure is a follow-up issue and does not block gating. Codex is
   the verified serving model in the running deployment.

## Review follow-ups

P2-only follow-ups are deferred and do not request another review round: strengthen the
sandbox encoding test to inspect the constructed native environment (the current Python
fake can pass against the base); broaden installed-CLI contract coverage beyond the P1
regressions and isolated probes. Keep provider verification evidence distinct from operational
claims; the owner-approved Qwen credential setup is installed, and a successful live probe
remains pending.

## Local CI health regression

The health CLI failure on reviewed candidate `920ba6f` is a pre-existing test clock bug,
reproduced on both that candidate and base/main `ebdc732` in a private Postgres cluster
with TCP disabled. The health code and tests are unchanged by P7; the mixed-clock fixture
dates back to P1-health commit `68c2e2b`.

The fixture reset only the unparsed document relative to database `now()`. Its parsed
document still had publication time `2026-10-27T12:00:00Z` and no triage run. After
`2026-10-31T16:00:00Z`, the triage backlog correctly exceeds the 100-hour threshold;
both revisions reported 103.1 hours and exited 1 during reproduction. Production alert
behavior needs no change.

The test-only repair supplies the existing fixed seed time to the real health collector
and removes the partial timestamp rewrite. Regression cases simulate the clock just
past the failure boundary and ten years later, checking exact parsing/triage backlog
ages and the successful 100-hour exit. Both cases fail without the fixture repair.

Validation: `uv run --frozen --no-sync pytest tests/health -p no:cacheprovider` passed all
80 tests, including the original failure and both regression cases. Repository-wide
`ruff check .` and `ruff format --check .` passed (422 files already formatted). Checks
used the shared UV cache and `taskpolicy -b nice -n 10`; no live services were accessed.
