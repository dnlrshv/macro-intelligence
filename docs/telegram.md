# Telegram Q&A service

Run `uv run --python 3.12 mi serve telegram`. This service makes outbound requests
with httpx using `getUpdates` long polling. It opens no listener and registers no
webhook. Use a bot with no existing webhook, and run one polling instance per bot
and data root. Stop with Ctrl-C or SIGTERM; the current request can finish before
SIGTERM shutdown.

Configure the same data root, database, owner and model routing as `mi brief`:

| Variable | Meaning | Default |
|---|---|---|
| `MI_DATA_ROOT` | Mounted, guarded data volume | Shared core settings default |
| `MI_PG_DSN` | Postgres connection URL | Required by the brief backend |
| `MI_OWNER_ID` | Owner ID for private retrieval, watchlists and brief history | Required |
| `MI_TELEGRAM_ALLOWED_CHAT_IDS` | JSON array of numeric chat IDs, e.g. `[123456789]` | Required, nonempty |
| `MI_TELEGRAM_BOT_TOKEN` | Bot token; treated as a secret | Read the token file if absent |
| `MI_TELEGRAM_TOKEN_FILE` | Relative plain text secret file beneath the data root | `secrets/telegram-token` |
| `MI_TELEGRAM_DAILY_CALL_CAP` | Maximum generated topic briefs per UTC day; zero disables generation | `100` |
| `MI_TELEGRAM_CACHE_TTL_SECONDS` | Recent brief lifetime in seconds | `900` |

Create the token file privately (directory mode `0700`, file mode `0600`). The
service rejects escaping paths and symlinks in secret/state paths. The environment
token takes precedence. Tokens and Bot API response descriptions are never logged;
httpx/httpcore log records are redacted while the API client is active.
`MI_ALLOW_ANY_DATA_ROOT=1` bypasses volume checks for tests only.

Only allowlisted chats receive replies. Rejected chat IDs are logged without their
questions. Allowed chats can send:

- A free-text question or `/brief <topic>` to generate a cited brief.
- `/watchlist` to brief each item in the configured owner's watchlist.
- `/delta <topic>` to call the existing engine's cumulative cited-ID delta mode.
- `/status` to see today's UTC usage and cap without generating a brief.

The bot uses the same `BriefEngine`, forecast lookup, watchlist query and
`BriefLogStore` as the CLI. It never executes shell commands, model tool requests,
or preference mutations. The existing LLM adapters disable tools and treat
retrieved documents as untrusted evidence. Normal brief-history inserts, model
logs, and local cache/quota/cursor writes remain necessary for research and deltas.

The cap counts one generation attempt per topic, including each watchlist topic
and failed attempts. One brief can make multiple underlying model calls, with the
existing model layer's failover/repair policy. Cache hits, help, rejected chats and
status consume no generation calls. A watchlist stops at the first exhausted cap.
The cap is global to this service's data root and resets at 00:00 UTC. Cache keys
include the owner, case-insensitive topic and normal/delta mode; free text and
`/brief` share entries. Cached replies remain available at the cap. A repeated
delta returns its recent cached result until the TTL expires.

State lives in `MI_DATA_ROOT/cache/telegram/` as private files, with file locking
and atomic replacement. Quota is reserved before generation and survives process
failure. Poll offsets survive restarts; transient or unknown delivery failures leave an
update unacknowledged and generation cached for retry. Permanent send failures
(400 invalid request, 403 forbidden, 404 not found) are logged by status and update ID
and acknowledged so later updates can proceed. Authentication failures (401) remain
pending for operator repair. Delivery is at least once: a crash
after sending but before saving the cursor can repeat a reply. Corrupt state
fails closed. Every state operation rechecks the mounted data-root guard, and each write
checks it again immediately before saving (including after model generation).

Engine Markdown is sent literally using escaped MarkdownV2. This preserves
citations, tables and arbitrary unmatched markup as text. Unicode-safe chunks
are at most 4096 UTF-16 units including escape characters; no escape pair is split.
Link previews are disabled. A rate-limited send retries the same chunk after
Telegram's requested delay, preserving already delivered chunks.

## Single-poller guard and tailnet fencing

Telegram `getUpdates` long polling allows only one active poller per bot token across
the tailnet; two concurrent pollers steal updates from each other or trigger `409 Conflict`.
`mi serve telegram` enforces single-poller operation in two layers:

1. **Local / data-root lock file (`cache/telegram/poller-<token_fp>.lock`)**: before
   opening a database connection or calling `getUpdates`, `TelegramState.poller_lock`
   takes an exclusive non-blocking `flock` (`LOCK_EX | LOCK_NB`) on a private (`0600`)
   lock file keyed by the 16-hex-character SHA-256 prefix of the bot token (the raw token
   is never written to disk) and records `{pid, host, token_fingerprint, started_at}`. A
   second poller on the same host or data root fails closed immediately with
   `PollerConflictError` (exit code `1`).
2. **Cross-host tailnet fencing (`409 Conflict` fail-stop + LaunchAgent bootout)**: if
   another host on the tailnet (for example `host2` running `com.mi.interim.telegram`) is
   still polling the same bot token, Telegram's Bot API returns HTTP `409 Conflict` to
   `getUpdates`. `TelegramBot.run` treats `409` as a fatal `PollerConflictError` and exits
   immediately instead of retry-looping. During the `host2 -> host1` cutover (`docs/ops.md`),
   fence `host2`'s poller (`launchctl bootout gui/501/com.mi.interim.telegram` in the
   `stop-source` migration step) and verify `launchctl print gui/501/com.mi.interim.telegram`
   is unloaded before bootstrapping `com.mi.telegram` on `host1`.

Tests use a real loopback fake Bot API and no Telegram token or external model.
The database integration test uses the shared `MI_TEST_PG_DSN` scratch-database
fixtures, runs migrations, and rolls back its data.
