# Operations runbook (host1, production from December 2026)

Everything here is **prepared, not installed**. Until December, host1 runs only brief test
installs and no recurring jobs. The build renders and tests these files in temp directories.
Installing LaunchAgents, initialising the cluster and migrating are manual steps, described
below, for the December cutover.

Rules that apply to every step:

- **Two volumes, nothing on the internal disk.** PGDATA, the checkout and the second copy of
  dumps go on **mi-fast**. Blobs, exports, dumps, logs, caches and temp files go on
  **ARCHIVE**. Each root holds the marker file `.mi-data-root`. Every script checks both mounts
  before it writes, so a missing mount point is never written on the boot disk.
- **User session, never system daemons.** LaunchAgents run in `gui/501` (Aqua), so keychain
  and OAuth access work.
- **Tailnet only.** Postgres listens on localhost. The API and MCP listen on 127.0.0.1 behind
  `tailscale serve`, or on the Tailscale IP. Nothing is public, and Funnel is never used.
- **Nothing is deleted.** Backups are never pruned automatically. ARCHIVE cleanup (about 55 GB
  of old backups) needs the owner's explicit OK and is not part of these scripts. host2 stays
  untouched as the fallback after the migration.

## Layout

| What | Where |
|---|---|
| Host config | `ops/config/host1.toml` |
| Templates | `ops/templates/` (launchd plists, service env, Postgres config, tailscale serve) |
| Scripts | `ops/bin/mi-service`, `ops/bin/mi-ops`, `ops/bin/pg-init-cluster`, `ops/bin/prepare-host2-interim`, `ops/bin/migrate-host2-interim`, `ops/lib/volume-guard.sh` |
| Python | `mi ops ...` (`src/mi/ops/`) |
| MI_DATA_ROOT (ARCHIVE) | `/Volumes/mi-archive/market-intelligence` |
| MI_PG_ROOT (mi-fast) | `/Volumes/mi-fast/market-intelligence` |
| PGDATA | `/Volumes/mi-fast/market-intelligence/pg` |
| Checkout | `/Volumes/mi-fast/market-intelligence/repo` (venv in `.venv`) |
| Rendered env | `/Volumes/mi-fast/market-intelligence/etc/mi-ops.env` |
| Postgres socket | `/Volumes/mi-fast/market-intelligence/run` (peer auth, no password) |
| Service logs | `MI_DATA_ROOT/logs/services/<service>.log` |
| Browser scratch | `MI_DATA_ROOT/browser-tmp/` (one run directory per browser, downloads, slots, launch breaker; checked by the browser services only) |
| Owner RSS feeds config | `MI_DATA_ROOT/etc/rss-feeds.yaml` (template: `config/rss-feeds.example.yaml`) |
| Dumps | `MI_DATA_ROOT/backups/pg/<stamp>/` and `MI_PG_ROOT/backups/pg/<stamp>/` |
| Exports | `MI_DATA_ROOT/exports/YYYY-MM-DD/`, manifests copied to `MI_PG_ROOT/backups/exports/` |
| Drill reports | `MI_DATA_ROOT/backups/drills/<stamp>.json` |
| Drill scratch clusters | `MI_PG_ROOT/scratch/restore-drill-*` (deleted after each drill) |

One-time volume preparation (December, owner): create both roots and their markers.

```sh
mkdir -p /Volumes/mi-archive/market-intelligence /Volumes/mi-fast/market-intelligence
touch /Volumes/mi-archive/market-intelligence/.mi-data-root \
      /Volumes/mi-fast/market-intelligence/.mi-data-root
```

**Both volumes must be mounted with ownership enabled before the December install.** With
"Ignore ownership on this volume" (`noowners`), macOS treats every file as owned by whoever
accesses it, so the `0700`/`0600` modes of PGDATA, dumps and exports would not keep other
local users out. Today both volumes are mounted `noowners`; the owner switches that off (Finder
→ Get Info → uncheck "Ignore ownership on this volume", or `sudo diskutil enableOwnership
<volume>`) during volume preparation, then checks:

```sh
diskutil info /Volumes/mi-archive | grep Owners    # Owners: Enabled
diskutil info /Volumes/mi-fast | grep Owners     # Owners: Enabled
mount | grep -E 'mi-archive|mi-fast'           # no "noowners" in either line
```

Files created while ownership was ignored may carry an unexpected owner (e.g. uid 99): after
enabling it, check both roots with `ls -ln` and `chown -R` them to the service user if
needed. The only other volume whose mount settings change is host2's source data volume,
before the migration (see "Migration"); leave every other host alone. Every guard fails
closed on a `noowners` volume: `mi-service` and `pg-init-cluster` (`mi_guard_volume`), and
`mi ops preflight`, `dump`, `backup`, `restore-drill`, `restore`, `render` and `verify-dump
--copy-to-pg-root` (statfs `MNT_IGNORE_OWNERSHIP` and diskutil `Owners: Enabled`). The private modes stay as a second layer. Postgres itself checks
that PGDATA has mode 0700; `pg-init-cluster` sets it.

## Render

```sh
cd /Volumes/mi-fast/market-intelligence/repo
.venv/bin/mi ops render --config ops/config/host1.toml --out /Volumes/mi-fast/market-intelligence/rendered
```

`mi ops render` validates the config before writing anything. Both volumes must be
`/Volumes/<name>` and every path must sit inside its volume. Exposure must be loopback or a
Tailscale address, and the ports must be distinct. Values are escaped for each file type, and
the plists are parsed back to check them. It refuses to write into `~/Library/LaunchAgents`.
`--out` must be a directory inside the config's `MI_PG_ROOT` or `MI_DATA_ROOT`, and that root
must pass the volume guard (mounted, marker, ownership enabled). Every directory is resolved
inside that root, and no rendered file may be a symlink, before the first file is written;
files are replaced atomically.

Output:

- `LaunchAgents/com.mi.{postgres,api,mcp,telegram,workers,scheduler,backup,session-probes,annotation-panel,health-watch}.plist`
- `LaunchAgents/com.mi.collect-{web,rss,telegram,imap,disclosures}.plist` (each rendered when
  `[collectors.<kind>].enabled = true` in the host config; all five default to `enabled = false`
  in `ops/config/host1.toml` until cutover)
- `etc/mi-ops.env`: the service environment (including `MI_COLLECT_ENABLE_<KIND>` flags), sourced by the scripts. It holds no secrets.
- `etc/postgresql.mi.conf` and `etc/pg_hba.conf`.
- `etc/tailscale-serve.sh` (only when `exposure = "serve"`).

The `mi` sub-commands the services run are set in `[services.*]` in the host config. The
API, MCP, Telegram, worker and scheduler commands belong to their own packages; adjust the
args there when those land.

Set `[redistribution].premium_bodies = "allow"` in the deployed host1 host TOML, including
any `host1.local.toml` maintained outside git. The checked-in host1 template already sets it.
The renderer puts `MI_PREMIUM_BODIES` in the LaunchAgents and exports it from `mi-ops.env`.
Set `premium_bodies = "withhold"` and render, install and restart to restore withholding.
The same section accepts `premium_summary_grace_days` (default 3) for the annotation hold
when a publisher session is missing or expired.

Install the rendered environment where the plists expect it:

```sh
R=/Volumes/mi-fast/market-intelligence/rendered
mkdir -p /Volumes/mi-fast/market-intelligence/etc
cp $R/etc/* /Volumes/mi-fast/market-intelligence/etc/
```

## Postgres cluster

```sh
E=/Volumes/mi-fast/market-intelligence/etc/mi-ops.env
ops/bin/pg-init-cluster $E            # prints the plan only
ops/bin/pg-init-cluster $E --apply    # creates the cluster
```

`ops/bin/pg-init-cluster` refuses to run in any of these cases:

- either volume is not mounted;
- `$MI_PG_DATA` exists and is not empty (it never re-initialises a cluster);
- pgvector is not installed for `$MI_PG_BIN`;
- the rendered config is missing;
- `$MI_PG_DATA`, the socket directory or the log resolve outside their root (a symlink below
  `MI_PG_ROOT` or `MI_DATA_ROOT` pointing elsewhere), or the log file is a symlink.

With `--apply` it does the following:

1. Runs `initdb` with data checksums, builtin `C.UTF-8` collation, peer authentication on the
   socket and scram on localhost (PostgreSQL 17 from `/opt/homebrew/opt/postgresql@17/bin` to
   match the `host2` interim 17.x cluster).
2. Includes `mi.conf` (localhost only, socket in `MI_PG_ROOT/run`, `shared_buffers = '512MB'`,
   `work_mem = '16MB'`, `max_connections = 30`) and installs `pg_hba.conf`.
3. Starts the cluster briefly to create the `mi` database and `CREATE EXTENSION vector`.
4. Stops the cluster again.

If any step after the start fails, or the script is interrupted, an exit trap stops the
temporary server (`-m fast`, then `-m immediate`) so nothing is left running outside launchd.
The partial cluster stays in `$MI_PG_DATA` for inspection; remove it before re-running. If the
server cannot be stopped, the script says so and prints the `pg_ctl` command to use.

The new `mi` database already holds the `vector` extension. `preflight --require-empty-db`
and `mi ops restore` accept exactly that (vector in `public`, nothing that uses it); any other
object or extension still makes the database "not empty".

For the cutover, start only Postgres via launchd (next section). Keep the target database
empty: do not run `mi db upgrade` or start application services or the backup job yet.
Migration restores first (step 7), upgrades the restored schema (step 8), and only then
starts the remaining services (step 10).

## LaunchAgents

Install the plists and start only Postgres (December, before migration):

```sh
cp $R/LaunchAgents/com.mi.*.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.mi.postgres.plist
launchctl print gui/501/com.mi.postgres | head -30
ops/bin/mi-ops $E preflight --require-empty-db
```

After migration has restored the database, upgraded and checked its schema, and synced the
blobs (steps 7–9), start the remaining services at step 10:

```sh
for s in api mcp telegram workers scheduler backup; do
  launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.mi.$s.plist
done
launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.mi.health-watch.plist  # alerts on them
```

Each agent runs `ops/bin/mi-service <service> <env-file>` from the checkout, through a short
launcher in its plist: `ProgramArguments` is `/bin/bash -c <launcher> <checkout>/ops/bin/mi-service
<service> <env-file>` (`LAUNCHER` in `src/mi/ops/render.py`). The checkout and the env file live
on the Postgres volume (mi-fast). When the wrapper is not there, because that volume is not
mounted, bash alone would exit 127 with nothing recorded anywhere; the launcher instead refuses
the way `mi-service` does: exit 78, and the whole record (time, service, invocation id, reason
`<checkout>/ops/bin/mi-service is missing (is its volume mounted?)`) to syslog and stderr. It
writes no file. Otherwise it `exec`s the wrapper. `ops/bin/mi-service`:

1. Sources the env file. It exports `LANG=en_US.UTF-8`, which every plist also sets: launchd
   starts agents with no `LANG`/`LC_*`, and without a valid locale the postmaster exits on
   macOS ("postmaster became multithreaded during startup"). `LANG` covers every locale
   category, so `LC_ALL` is not set. The cluster's own collation is the builtin `C.UTF-8`
   and does not depend on it.
2. Runs `mi_guard_volume` (`ops/lib/volume-guard.sh`) for the data volume first. The root must
   exist inside its mount point and hold a regular `.mi-data-root`, and `df` must place it on
   that exact mount, which must be APFS with ownership enabled (no `noowners`). `diskutil info
   -plist` must confirm that mount, an external device (`Internal=false`), and an APFS
   container distinct from the boot container. Missing or unreadable device information
   is refused. If a check fails, it logs to syslog (`logger`) and to its stderr, writes
   nothing (not under an unmounted mount point either) and exits 78. Every refusal, here and
   below, goes to syslog as the whole record (time, service, invocation id, reason), so that
   `health-watch` can recover the ones that could not be written to a service log ("exit 78").
3. Checks the service log path and sends its output to `MI_DATA_ROOT/logs/services/<service>.log`
   (launchd's own stdout and stderr are `/dev/null`, so launchd never opens a file on a data
   volume). From here on every refusal is also in that log: the second volume's guard (the
   Postgres volume), then `TMPDIR` and every cache directory (see "Caches"), which are created
   (browser scratch is not among them: it has its own root, `MI_DATA_ROOT/browser-tmp`, which
   only the services that can launch a browser sweep and check, and the scan of `TMPDIR` leaves
   out its old location, `tmp/browser`, see "Stale browser temp directories"). Each of these
   directories, the log directory, the
   Postgres socket directory and PGDATA must resolve, symlinks followed, inside its root, and
   the log file must not be a symlink and must open for appending (one that a `sudo` start left
   owned by root does not, nor does any log on a data volume mounted read-only); otherwise it
   exits 78 as well and the service never starts. Only a refusal before the log is open (data
   volume not mounted, unsafe or unwritable log, unknown service, missing env file) is
   syslog-and-stderr-only (and `health-watch` recovers it from syslog).
4. Runs the service from the checkout, as a child of `mi-service`, and records the outcome of
   *each invocation*. Every line of the service log carries the invocation id (the wrapper's
   start time and pid):

   ```text
   2026-11-22T03:15:09Z mi-service[workers:1763780109-4242]: starting workers
   2026-11-22T03:15:09Z mi-service[workers:1763780110-4250]: exit 78: refused: <reason>
   2026-11-22T03:15:12Z mi-service[workers:1763780109-4242]: exited with status 17
   2026-11-22T03:16:14Z mi-service[workers:1763780174-4302]: starting workers
   2026-11-22T09:00:02Z mi-service[workers:1763780174-4302]: stopped by a signal (status 0)
   ```

   An invocation that is refused, or whose service (or a wrapper step before it, or Postgres)
   exits non-zero, is a failed start; one that ends with status 0 is logged as
   `exited cleanly`, and a stop by launchd as `stopped by a signal (status N)`; neither is a
   failure. Each of these records starts a line of its own: when the service's last output
   has no trailing newline (a crash mid-line), the wrapper ends that line first, and the
   health check also finds a record at the end of a line. SIGTERM, SIGINT and SIGHUP to the wrapper
   reach the service as SIGTERM (what launchd sends), and the wrapper exits only after the
   service has, with its status, inside the same `ExitTimeOut`; the service stays in the
   wrapper's process group, so launchd's SIGKILL reaches it too. Postgres runs in the
   foreground. On SIGTERM (stop or bootout) the wrapper sends SIGINT, a *fast* shutdown, so
   open client sessions cannot hold it until launchd's SIGKILL (`ExitTimeOut` is 300 s).

**`health-watch` is the exception to refusing.** It is how a refusal reaches the owner, so a
refusal at the service log path (shared by every agent: `logs/services` leading off the data
root, say), the second volume, `TMPDIR` or the caches does not stop it (a shared dangling link
would otherwise silence the very alert about it). It logs `degraded start (alerting only ...):
<reason>`, runs with `TMPDIR` and every cache variable pointed at new directories of its own
(`MI_DATA_ROOT/health-watch-safe/<NAME>`, checked like any other path), so nothing it does
goes through the refused path, and reports `MI_HEALTH_WATCH_DEGRADED` as an alert of its own.
If its own log is the refused one (an unsafe path, or a file it cannot append to) it logs to
`MI_DATA_ROOT/health-watch-safe/health-watch.log` instead (checked the same way; if that is refused
too, it exits 78 with both reasons in syslog), and it reads no service log that
leads off the data root; the other agents' refusals, which went to syslog only, it recovers from
there. It still needs the data volume (its log, the Telegram token and the alert state live
there), its environment file and its checkout: with any of these missing it exits 78 like every
other service (see "exit 78" for what is reported, and when).

The long-running agents (postgres, api, mcp, telegram, workers, scheduler) use
`KeepAlive` → `PathState` on both marker files. launchd starts them, and restarts them, only
while the markers exist. When a volume is unmounted, its marker disappears, so the agent
stays down until the volume comes back. launchd may treat the two PathState keys as
alternatives rather than requiring both, so `mi-service` checks both mounts on every start.
`ThrottleInterval` is 60 s.

`com.mi.backup` is a calendar job (`StartCalendarInterval`, 03:15). It has no KeepAlive and
goes through the same guard. Background collector/worker agents (`com.mi.workers`,
`com.mi.scheduler`) and `com.mi.backup` render with `Nice = 15` and `ProcessType = Background`;
serving agents (`com.mi.postgres`, `com.mi.api`, `com.mi.mcp`, `com.mi.telegram`) stay
`ProcessType = Standard`.

`com.mi.session-probes` is a separate daily calendar job at the host window start (00:30 by default). It runs
`mi collect probe-sessions` through the same volume and cache guards, independently of collector
enable flags, so premium session expiry and access failures are checked even when web collection
is disabled.

`com.mi.collect-{web,rss,telegram,imap,disclosures}` are scheduled background collector jobs
(`ProcessType = Background`, `Nice = 15`, window-start `StartCalendarInterval`) gated by
per-kind enable flags (`[collectors.<kind>].enabled` in `ops/config/host1.toml` and
`MI_COLLECT_ENABLE_<KIND>` in `mi-ops.env`). When enabled, `ops/bin/mi-service collect-<kind>`
passes the same two-volume and cache-containment guards and runs `mi collect schedule --kind
<kind>` followed by `mi collect work --kind <kind>` (enqueuing and leasing `collect.<kind>` jobs).
Heavy collector calendars start at `[window].start`. RSS and Telegram additionally get
an hourly `StartInterval` when `daytime = "light"`; `daytime = "off"` disables daytime polling.
The old `hour`/`minute` fields remain accepted for config compatibility; the window controls
heavy calendars. `interval_minutes` remains invalid. Heavy source visits keep their **UTC day**
idempotency key (`collect.<kind>:<slug>:YYYY-MM-DD`). Light collector visits use a UTC hourly
suffix, while an explicit `mi collect schedule --day ...` retains daily replay semantics.
An atomic database slot limits all daytime calls, including direct CLI calls, to one poll
per source per hour. Same-day challenge blocks still prevent visits. Source discovery is
uncapped; collection jobs retain at least 200 attempts.

The library scheduler enables web by default; RSS, Telegram, IMAP, and disclosures require their
per-kind flag or an explicit `--kind`. Owner RSS feed configuration still applies to queued RSS
jobs, which use `RssCollector`. Telegram jobs use native Telethon for `telegram_mtproto` or an
omitted access mode, and the paginated public-preview collector for `public_http`. Both paths
share the document time/revision/chunk contracts; their traversal cursors remain independent.
Sources with `source_type = "edisclosure"` or `config.collector = "edisclosure"` use Q1d's native
e-disclosure parser and rule scorer under the `disclosures` flag. Other disclosure web sources
continue through the web collector. The queue retry allowance remains 200 attempts; explicit
challenge and configuration blocks stop retries independently of that allowance.

### Stale browser temp directories and exit 78

Playwright makes a throwaway Chromium profile, `playwright_chromiumdev_profile-XXXXXX`, in its
driver's `TMPDIR` (before Q10d `TMPDIR/browser`, now a run directory in `MI_DATA_ROOT/browser-tmp`)
and deletes it when the browser closes cleanly. A Chromium that crashes, or is
killed with its driver, leaves it behind, together with `SingletonCookie`, `SingletonLock` and
`SingletonSocket` symlinks that dangle by design. The cache check refuses every dangling link
below `TMPDIR`, so on 2026-11-20..22 one such profile on host1 made `workers`, `scheduler`,
`collect-*`, `session-probes` and `backup` exit 78 on every launch for about 46 hours.

**Update (Q10d, incident 2026-11-23/24): a live browser never stops a service.** With Q10c
deployed, a *live* profile still did: while a collector had Chromium open (or had just been
restarted, which kills the browser and orphans its profile for the 10-minute grace), the cache
check refused its dangling `Singleton*` links and `api`, `mcp`, `telegram`, `workers` and the
`scheduler` all exited 78 until the profile was swept. Those links dangle by design, so now:

- **All browser scratch lives in its own root, `MI_DATA_ROOT/browser-tmp`**, not below `TMPDIR`:
  every browser run's directory (below), downloads, the browser slots and the launch breaker's
  state. It is no cache directory, so the cache-link scan (`mi_contained_caches`,
  `ops/lib/volume-guard.sh`) never reads it, and `TMPDIR` (like every cache directory) is
  checked with one exception only, its old browser directory (below, "Upgrading from before
  Q10d"). The services that launch no browser (`api`, `mcp`,
  `telegram`, `scheduler`, `backup`, `health-watch`, `annotation-panel`, `collect-imap`,
  `postgres` and `mi-ops`) neither scan nor sweep `browser-tmp`; a collector's open browser
  cannot stop them.
- The services that **can launch a browser** sweep `browser-tmp` (below) and check it as a
  containment root of its own (`mi_contained_browser_tmp`): `collect-web`, `collect-rss`
  (premium full text opens a session browser), `collect-telegram`, `collect-disclosures`,
  `session-probes` and `workers` (`collect work` for every enabled kind leases web visits,
  premium RSS, native e-disclosure and the rest). `browser-tmp` must be a real directory (a
  symlink there is refused, even one into the data root), and no link inside it may leave it,
  dangle or loop, **except** Chromium's own process-singleton links, exactly where and as
  Chromium makes them in a browser run's directory (`by_design` in `mi_links_inside`):
  - the run directory is `browser-tmp/playwright-artifacts-mi-<pid>-<12 hex>` (`RunScratch`:
    `BrowserClient`, the native e-disclosure fetcher and the guided login make one per browser).
    It is the Playwright driver's `TMPDIR`, so Playwright makes Chromium's profile
    `playwright_chromiumdev_profile-XXXXXX` in it, and Chromium's own temporary directory
    (`MAC_CHROMIUM_TMPDIR` on macOS, `TMPDIR` on Linux), so Chromium makes its singleton socket
    directory in it too (without `MAC_CHROMIUM_TMPDIR`, macOS Chromium makes it in the internal
    disk's `/var/folders/.../T/`: `NSTemporaryDirectory()` ignores `TMPDIR`);
  - in the profile, directly: `SingletonLock`, `SingletonCookie` and `RunningChromeVersion`,
    each a bare token (`host-pid`, a number, a version) that names no entry of the profile, not
    even another link (a self-loop or a loop through two links is refused as a loop); and
    `SingletonSocket`, the absolute path `<run>/<socket directory>/SingletonSocket` of the socket
    in Chromium's socket directory directly in the same run directory, with nothing there yet or
    any more (a socket that is there resolves inside the root and passes like any link);
  - in that socket directory: its own `SingletonCookie`, the same kind of token. It counts as
    Chromium's socket directory only when the socket is there (Chromium running, or killed) or a
    profile of the same run names it.
  Every target lies in the run directory, so nothing leaves the root. A singleton link anywhere
  else (directly in `browser-tmp`, in a profile outside a run directory, deeper, in a directory
  of another name), a token that is a path, and a `SingletonSocket` that names anything but the
  socket in its own run (a path in `/var/folders`, `/tmp`, elsewhere in the data root or in
  another run directory) are judged like any other link: dangling, they exit 78. A link of those
  names that resolves must resolve inside `browser-tmp`. Chromium (macOS) takes a socket path of
  up to 253 bytes; with the per-run directory that leaves about 145 for `MI_DATA_ROOT`
  (`/Volumes/mi-archive/market-intelligence` is 41).
- **Upgrading from before Q10d:** the browser scratch used to be `TMPDIR/browser`
  (`$MI_DATA_ROOT/tmp/browser`). A Q10c collector that has a browser open while the agents are
  restarted keeps its profile there (or the restart kills that browser and its profile stays),
  with `Singleton*` links that dangle or name a socket in the internal disk's `/var/folders`.
  Nothing is made or written there any more, so the scan of `TMPDIR` (`mi_contained_caches`, for
  every service and for `mi ops`) leaves that one directory out, unread, when it is a real
  directory: no service refuses or starts degraded because of it. Deploy and restart as usual;
  there is no manual step and no downtime. Everything else below `TMPDIR` is checked as before:
  a symlink called `browser` is judged like any link, a directory called `browser` deeper down
  is scanned, and a link elsewhere that leads into `tmp/browser` makes the directory it leads to
  a scan of its own, like any directory a link leads to (so an old profile's dangling links
  refuse there). The browser services sweep the old location as they sweep `browser-tmp` (stale,
  unused profile and run directories only), so it empties by itself.
  - Once after the upgrade, check that no browser of the old version still runs from there (a
    Chromium that outlived its driver keeps its profile in use, and the sweep keeps it):
    `ps -axww -o pid=,command= | D="$MI_DATA_ROOT/tmp/browser/" awk 'index($0, ENVIRON["D"])'`
    lists them (the path travels in the environment, so the check does not list itself). Stop
    each one listed (`kill <pid>`); the next start of a browser service sweeps its profile once it
    is stale.
  - Optional tidy-up once that check lists nothing: `rm -rf "$MI_DATA_ROOT/tmp/browser"`.
- A launch that keeps failing cannot pile up profiles, also across restarts: after
  `MI_BROWSER_START_FAILURES` (default 3, `0` disables) consecutive failed browser starts,
  **counted over every process sharing the data root**, launching is suspended for
  `MI_BROWSER_START_COOLDOWN_SECONDS` (default 600). The count lives in
  `browser-tmp/launch-breaker.json` (`flock`ed through `launch-breaker.lock` next to it, both
  opened through one directory descriptor of `browser-tmp`, so a directory replaced meanwhile
  cannot redirect them), because the generic worker drains its due jobs and exits and launchd
  starts a fresh one 60 s later: a per-process count started again with each (a replay of 27
  queued visits made 27 driver starts over nine workers). Each attempt in the suspension fails
  at once with `browser launching is suspended ... nothing was launched` (no driver, no profile,
  no scratch directory); a launch that waited for the browser slot asks again once it has it, so
  queued launches do not start a driver behind failing ones. After the cooldown exactly **one**
  process probes (a lease of 120 s, so a probe that dies blocks no one for longer; the others see
  `another process is making the one launch attempt`), its failure suspends launching again at
  once, its success closes the breaker for everyone. Memory pressure, busy slots and the
  caller's deadlines do not count (a probe that ended that way gives its lease back); failures
  older than an hour are not "in a row" with the next. The native e-disclosure fetcher (the
  `collect-disclosures` and `workers` jobs of `edisclosure` sources) shares the same count: it
  asks before it makes anything, and its failed start counts. It also starts at most once per
  run: a failed start (or a suspension) ends the run there, aborted, instead of starting another
  driver for the next issuer, also in a scheduled job, whose error then reads `home warmup
  failed: BrowserStartError: playwright failed to start: ...` (while suspended: `...: browser
  launching is suspended ...`). A state file that cannot be read or written (full or read-only
  volume, a symlink where it belongs, which is never followed) is not a reason to stop
  collecting: the process keeps its own count, which the file cannot lower until a write reaches
  it again (`launch breaker: cannot write its state ...; this process keeps its own count` in the
  log), so its own starts stay bounded. To reset by hand:
  `rm "$MI_DATA_ROOT/browser-tmp/launch-breaker.json"`.
  Incident: on 2026-11-23 about 27 starts in a
  row failed with `playwright failed to start: Exception: Connection.init: Connection closed
  while reading from the driver` and left about fifty profile/artifact directories; with the
  breaker that is three attempts. The cause of the failed starts is not established: the
  service logs carry no timestamps for them, the driver printed nothing before it closed (no
  Node error, no signal name), and Playwright words a driver that died by itself and one that
  our own start watchdog killed (30 s, or what is left of a visit's budget) the same way. A
  watchdog kill is now reported as `Playwright driver lifecycle deadline exceeded after N s
  (the driver was killed ...)`, so the next occurrence says which it was. On that night half
  of the browser launches that did succeed took 10-21 s on a host with a load average of about
  7 and almost no free memory (16 GB), which points at memory pressure or a slow volume.
- A stop (`launchctl stop`, `kickstart -k`, a reboot) is SIGTERM, then SIGKILL after the job's
  `ExitTimeOut`: 60 s for every collector, `session-probes` and `health-watch` (it was launchd's
  20 s default). On SIGTERM the process first asks the Playwright driver to stop (the driver
  closes its Chromium and deletes its profile, up to 3 s), then kills whatever is left, then
  removes the per-run directory, and only then exits. This holds at every moment of a
  browser's life: while the driver is still starting (a stop during the handshake kills the
  driver being spawned and removes the run directory made before it), while Chromium runs, for
  the native e-disclosure fetcher (it has a run directory and a registered tree like
  `BrowserClient`), while a start that failed is being cleaned up, and at interpreter exit. A
  stop that arrives while the run directory is being removed (the native fetcher removes it
  while its failed start is still covered for SIGTERM) finishes that removal itself instead of
  waiting for the removal it interrupted, and the process exits at once (an earlier Q10d build
  waited on its own lock there until launchd's SIGKILL). Nothing of a live browser is left to
  orphan. A close
  that cannot confirm the browser's processes gone (survivors, an unreadable process table)
  keeps custody of them, for `BrowserClient` and the native e-disclosure fetcher alike: the tree
  stays registered for SIGTERM and exit, this process launches no other browser until a later
  check confirms it gone, and only then is its run directory removed. The one gap: a stop in
  the instant the driver process is being spawned, before Playwright has recorded its pid, finds
  no driver to stop (the run directory is still removed, and the driver, whose stdin closes with
  the process, is expected to exit by itself).

If a browser service still refuses with a dangling link below `browser-tmp`, the link is not one
of Chromium's singleton links in a browser run's directory: read the path in the log line.

Two things also prevent stale leftovers (Q10c):

- Each browser run (`BrowserClient`, the native e-disclosure fetcher, the guided login) gives
  its Playwright driver and its Chromium a private temporary directory of their own,
  `browser-tmp/playwright-artifacts-mi-<pid>-<random>`, so the profile, the artifacts and
  Chromium's singleton socket land there. The run keeps a directory descriptor on `browser-tmp`
  and, once its browser processes are confirmed gone, removes that one directory through the
  descriptor: on a clean close, a wedged close, a launch timeout or failure, a driver lost
  before it spawned Chromium, a client dropped without `close()` (finalizer), a tree that was
  quarantined and is reaped later, and SIGTERM or interpreter exit. Replacing `browser-tmp` by
  a symlink afterwards cannot redirect the removal, and no symlink is followed while removing.
- `ops/bin/mi-service` calls `mi_sweep_browser_tmp` (`ops/lib/browser-tmp.sh`), for the browser
  services only, before the containment checks, on `browser-tmp` and on the old location
  `TMPDIR/browser`. It removes only `playwright_chromiumdev_profile-*` and `playwright-artifacts-*`
  directories directly below the swept directory, each with everything in it, that are older than
  `MI_BROWSER_TMP_GRACE_MINUTES` (default 10) and not in use: no process has the directory in
  its command line (Chromium's `--user-data-dir`) and `lsof` shows no open file below it. A
  run's private directory is named as an artifacts directory. So when the client was killed
  outright (SIGKILL, power loss) and none of its own cleanup ran, the next start removes that
  directory with its profile once its Chromium is gone. No other name is swept: any other
  directory there stays, and a dangling link in it still exits 78. If
  `ps` cannot answer, or `lsof` is missing, exits with a status other than 0/1 or prints
  anything on stderr (a scan that failed part-way proves nothing), the directory is kept and
  the reason is logged as `keeping browser temp dir <path> (...)`. The scan runs as
  `lsof -t +w +D <dir>`: lsof skips a subtree it cannot read and still exits 1 with no output,
  so only its warning shows the gap, and `-t` on its own turns warnings off. Any lsof warning
  keeps the directory, one about an unreachable mount elsewhere on the host included. Symlinks
  are never followed (a look-alike symlink is neither entered nor removed, and a symlinked
  `browser-tmp` or `TMPDIR/browser` is left to the containment checks). Each removal is logged
  to the service log as `removed stale browser temp dir <path>`. The sweep enters the swept
  directory once, checks that the directory it is in is the one it checked (the same physical
  path, inside the data root), and from then on lists, checks (`lsof`) and removes each
  candidate by its name relative to that directory: replacing it, `TMPDIR` or anything above it
  by a symlink while the sweep runs cannot send a removal anywhere else. A candidate that is no
  longer a real, stale directory when its turn comes is kept (`it changed while it was
  checked`). A dangling link anywhere else below `TMPDIR` (outside its old browser directory,
  which no scan reads) still exits 78.

**Troubleshooting exit 78.** `launchctl print gui/501/com.mi.<service>` shows
`last exit code = 78`. Read the reason in the service log:

```sh
tail -n 20 "$MI_DATA_ROOT/logs/services/<service>.log"
log show --predicate 'process == "logger"' --last 1h | grep mi-service   # syslog copy
```

- `a symlink below <dir> is dangling ...` with `<dir>` = `browser-tmp`: only a service that can
  launch a browser (`collect-web`, `collect-rss`, `collect-telegram`, `collect-disclosures`,
  `session-probes`, `workers`) checks it, and only a link that is not exactly one of Chromium's
  singleton links in a browser run's directory (see above) is refused (the realpath error in
  the message names the path). A live profile with its `Singleton*` links is not a reason to
  refuse: if that is what the message names, the checkout predates Q10d. With `<dir>` =
  `TMPDIR` and a path below `TMPDIR/browser` in the message, a link elsewhere below `TMPDIR`
  leads into the old location, which is then scanned like any directory a link leads to: delete
  that link (the old location itself is never scanned, see "Upgrading from before Q10d"; an
  earlier Q10d checkout still scanned it).
- `browser launching is suspended ...` in a collector or worker log: the launch breaker (above)
  opened after repeated failed starts of any process of this data root; read the failures before
  it (`playwright failed to start: ...`). Nothing is broken by the suspension itself: it ends
  after the cooldown (a restart does not end it: the state is in
  `browser-tmp/launch-breaker.json`; remove that file to try at once).
- `a symlink below <dir> is dangling (target ... does not exist)`: `<dir>` is the cache
  directory that holds the link; `find -P <dir> -type l ! -exec test -e {} \; -print` lists the
  dangling ones (with `<dir>` = `TMPDIR`, add `-path <dir>/browser -prune -o` before `-type l`
  to skip the old browser directory as the check does). Under `browser-tmp` (or the old
  `TMPDIR/browser`) the next start deletes a stale
  `playwright_chromiumdev_profile-*` or `playwright-artifacts-*` directory (a client's
  `playwright-artifacts-mi-*` included) by itself once it is older than the grace period and
  nothing uses it. If a Chromium of that profile is still running, stop it first. If the log
  says `keeping browser temp dir <path> (lsof could not verify it ...)`, the lsof warning
  quoted there says what it could not check; fix that, or delete the directory by hand once
  nothing uses it. Delete any other dangling link by hand, including one in any other
  directory there.
- `... leads to <path>, not inside <root>`: the link points off the data volume (or, with
  `<root>` = `browser-tmp`, out of the browser root). Move that data onto ARCHIVE or delete the
  link ("Caches").
- `<volume> is not mounted`, `marker ... is missing`, `noowners`: the volume guard. For the
  data volume the refusal happens before the log can be opened, so it is in syslog and the
  agent's stderr only (below); for the Postgres volume it is in the service log too, as long
  as the checkout on it can be run at all.
- `<checkout>/ops/bin/mi-service is missing (is its volume mounted?)`: the plist's launcher;
  the Postgres volume, which holds the checkout and the env file, is not mounted (below).
- `cannot open <log> for appending (<error>)`: the service log is safe but takes no append,
  so the refusal is in syslog and the agent's stderr only. `Permission denied`: the file (or
  `logs/services`) is not writable by the agents' account, typically a log that a `sudo` start
  left owned by root (`ls -l <log>`; `sudo chown "$(id -un)" <log>`). `Read-only file system`:
  the data volume is mounted read-only; every agent refuses then, `health-watch` too (its
  fallback log is on the same volume), and the first watcher run once it is writable again
  reports the refusals.

**When a volume, the checkout or the env file is missing**, no alert can be sent while it is:

- *Data volume.* Nothing may be written under its (unmounted) mount point, and the service
  logs, the Telegram token and the alert state are on it: every agent that launchd starts
  (calendar and interval jobs; the `PathState` condition keeps the long-running ones down)
  exits 78 with the reason in syslog only.
- *Postgres volume.* The checkout (`mi-service`, `mi` and its Python environment) and the env
  file are on it, so no MI code can run at all: the launcher exits 78 with the reason in
  syslog, and Postgres is down with it.
- *Env file alone.* It is where an agent learns where the data volume, its log and the
  Telegram chats are: every agent, `health-watch` included, exits 78 with the reason in
  syslog.

Each such refusal goes to syslog as a whole record. The first `health-watch` run that can run
again (the volume, the checkout and the env file are all back) recovers them from the unified
log (`log show`, from where its previous run stopped; at most 72 hours back), keeps them in
`health/recovered-refusals.json` under the data root and reports them like any other refusal,
for example `service backup: 3 consecutive failed start(s) since ...; last reason: refused:
/Volumes/mi-archive/market-intelligence does not exist (is /Volumes/mi-archive mounted?)`.
If `log show` fails (the agent's account may not read the unified log, say) the watcher says
so in an alert of its own, `health-watch: cannot read the system log ...`, rather than missing
them silently. While the outage lasts, observe it from the host:

```sh
log show --predicate 'process == "logger"' --last 1h | grep 'mi-service\['
launchctl print gui/501/com.mi.<service>   # last exit code = 78
```

Being told *during* such an outage needs an alert path that does not depend on the missing
storage: an external heartbeat that alerts when `health-watch` stops checking in, or a copy of
the watcher (code, configuration and token) off both volumes. Neither exists today.

Nothing else needs the owner to read logs to learn of a refusal: `com.mi.health-watch` (below)
alerts on it.

### Health watch (`com.mi.health-watch`)

`com.mi.health-watch` is an agent that runs `mi health-watch` every 10 minutes
(`StartInterval = 600`), through the same `mi-service` guards. Unlike `mi health` it needs no
Chromium, and an unreachable database is itself an alert, sent together with the others. So is
one that does not answer in time: the watcher gives up on a connection after 15 s, on a
statement after 2 minutes and on a lock wait (a migration's, say) after 30 s, so a stalled
database cannot hold back the other alerts. It sends alerts to the owner's
allowlisted Telegram chats through the existing bot token (the same path as session-probe
alerts), at most once per alert per 6 hours (`health/alert-state.json` under the data root).
It raises:

- **A LaunchAgent that keeps failing to start.** From `logs/services/<service>.log`, per
  invocation (the numbered steps under "LaunchAgents"), together with the refusals recovered
  from syslog (above): 3 consecutive failed invocations, or a failure still standing more than
  30 minutes after the first with no successful start since. An invocation fails when it is
  refused (exit 78) or when the wrapper or the service exits non-zero after starting, with its
  status. One that ended well (`exited cleanly`, `stopped by a signal`) ends the streak, and
  so does a start that has been running for 30 minutes; a younger start that has not ended yet
  neither ends nor extends it, so a crash loop is reported while launchd keeps restarting the
  agent. The alert names the service and the reason from its last failure, for example
  `service workers: 3 consecutive failed start(s) since 2026-11-21 03:10Z; last reason:
  exited with status 17 (a start at 2026-11-21 03:14Z has not ended yet)`. Failures older than
  72 hours are history. A `health-watch` that had to start in degraded mode adds an alert of its
  own with the refused reason. Credentials in a reason or an error (a password in a URL or DSN,
  a bot token) are masked before an alert is printed or sent.
- **A missed night of collection.** No `collect.*` job (including `collect.rss-fulltext`) has
  finished (state `done`) since the most recent night window opened (`[window]`, host timezone
  and DST rules), while at least one enabled source of a collector kind that is switched on
  (`MI_COLLECT_ENABLE_<KIND>`, as in the agent's environment) existed before that window
  opened. A job table that is still empty counts: an enabled collector whose scheduling never
  created the first job is a missed night too.
- Existing backlog alerts (`MI_HEALTH_ALERT_MAX_AGE_HOURS`) and web visit alerts.

`mi health` shows the same two checks in its `ALERTS` section (and `--fail-on-alert` exits 1
for them), with the refusals the watcher has recovered from syslog (it does not read syslog
itself); `mi health --notify-telegram` sends its alerts the same way.

### Host work window

Configure the same host timezone in macOS and `ops/config/<host>.toml` (launchd calendar
intervals use the host's timezone):

```toml
[window]
start = "00:30"
end = "07:00"
timezone = "Europe/Zurich"
grace_seconds = 600

[collectors.rss]
enabled = false
daytime = "light"
```

Apply Alembic migration `0017` before using the revised workers. It adds durable light-poll
slots, the window-only queue due marker, and `deferred` attempt outcomes.

Start is inclusive and end exclusive. IANA timezone rules handle summer/winter offsets,
overnight windows and DST transitions. A nonexistent start advances to the first real minute;
ambiguous starts use the first occurrence, and ambiguous ends the last. Equal endpoints and
invalid zones/times are rejected. The renderer exports `MI_WINDOW_START`, `MI_WINDOW_END`,
`MI_WINDOW_TIMEZONE`, `MI_WINDOW_GRACE_SECONDS`, and `MI_COLLECT_DAYTIME_<KIND>` to every
process and the shell environment. Interactive shells must source that rendered environment
to use a custom host policy; otherwise the defaults above apply.

Web/browser and premium collection (including Q1e session probes), backfill/imports, HTML/PDF
parsing, triage/extraction, the annotation panel, reaction-label maturation, and exports all
enforce the window in their existing Python entry points. The existing 03:15 nightly backup
remains inside the default window; a custom window that excludes it moves it to window start.
Services gate every queue lease themselves. No runtime bypass environment variable is provided.

Window-controlled workers run in a process main thread so each has its own signal deadline;
threaded worker entry is refused before claiming work. `mi collect work` stops taking heavy
jobs at window end. One absolute deadline covers worker setup, leased-document preparation,
client/subprocess cleanup, and checkpoint I/O. Work can finish until end + grace, with the
last 30 seconds (or half the remaining budget when shorter) reserved for recovery. Repeating
soft interrupts break blocked cleanup; an independent watchdog kills a worker that still
cannot exit by the absolute deadline, including native calls holding the Python GIL. Provider
process groups are also registered with that watchdog. Before a window-limited provider
executes, its isolated bootstrap registers the group and waits for the watchdog to acknowledge
custody. Missing/failed acknowledgement, worker EOF or expiry of the original absolute
deadline prevents provider execution. The independent process-group owner remains a fallback,
watching that same deadline and its separate worker lifeline. Owner death during process
creation or a stalled worker handoff therefore leaves watchdog custody intact. Registration
descriptors close in the fallback owner and before provider exec. Custody is released only after
group termination and leader reaping; startup never grants extra grace. Direct collection
uses the same lifecycle guard through its shared client cleanup.

Leases and heartbeats cannot extend past the lifecycle budget, and a leased job's
`window_deferred_until` records its recovery window before work starts. PostgreSQL query and
idle-transaction timeouts also follow the remaining budget. If forced termination prevents a
checkpoint, the next worker's existing lease reaper returns that job to its recorded window.
Both graceful and forced recovery return the same fenced job to `queued` with a
`deferred` attempt and next-window `run_after`, without consuming retry allowance. Committed
captures survive, and replay uses the existing document hashes and Telegram cursors to avoid
duplicate outputs. Extraction commits each finished batch and releases unstarted leases.
The panel commits each finished batch, rolls back an interrupted batch, and selects only
missing successful cells next time. KeepAlive workers resume at the next window; the panel's
daily calendar retries remaining cells then. One-shot CLI jobs report deferral and can be
rerun in the next window. A manual owner invocation can override timing:

```sh
mi ops run-now collect.web --source <slug>
mi ops run-now extract.triage --limit 100
mi ops run-now annotate.run --seat claude-opus-5-5
mi ops run-now labels.build --vintage <uuid> --evaluated-at <aware-ISO-timestamp>
mi ops run-now db.export
```

Rendered batch names (`backup`, `session-probes`, `annotation-panel`, and `collect-<kind>`)
are also accepted. Collector batch names reuse the existing scheduler followed by its worker.

The override is scoped to that invocation, preserves argument validation and exit codes,
and retains volume, session, quota, source and idempotency checks. Window-only due times are
admitted immediately; retry backoff and FloodWait deadlines are preserved. It installs nothing.

Daytime defaults are `light` for RSS/Atom and Telegram, `off` for web, IMAP and disclosures.
Only native public feed/channel requests qualify; authenticated/browser RSS waits for night.
Daytime polling is itself bounded to one minute. Telegram captures only the latest page and
retains the night traversal frontier, so historical pages and gaps remain for the night pass.
RSS records feed publication timestamps and first-seen times immediately. Owed article bodies
are durable `collect.rss-fulltext` jobs containing the feed item. Capture and enqueue commit
atomically, and full-text persistence checks the expected feed fingerprint while serializing
RSS writes for that source; an older in-flight fetch cannot overwrite a newer revision.
The night worker processes them independently of feed validators, including after HTTP 304. Repeated polls deduplicate
the pending job; superseded items cannot overwrite a newer revision.

`mi health` (text and `--json`) reports the configured window, whether it is open, its next
start, and `window.deferred` per stage. Counts combine existing document-stage backlogs with
queued collection/full-text/backfill/export work. Annotation counts documents without any
successful current-revision annotation; reaction counts retained windows without a final
evaluation. These are pending work counts, independent of quota or market maturity, rather
than throughput predictions. Health remains read-only. All captures, caches, logs, exports
and temporary workspaces retain the existing guarded external-data-root paths.

Before enabling `[collectors.imap] enabled = true`, provision these files on the mounted,
guarded data volume (directories mode 700; credentials mode 600):

- `MI_DATA_ROOT/secrets/imap.env`: `KEY=VALUE` lines for `MI_IMAP_HOST`, `MI_IMAP_USER`, and
  `MI_IMAP_PASSWORD` (use an app password). Optional `MI_IMAP_PORT`, `MI_IMAP_FOLDERS`,
  `MI_IMAP_TIMEOUT`, and `MI_IMAP_MAX_MESSAGE_BYTES` use the existing email collector settings.
- `MI_DATA_ROOT/config/imap_allowlist.yaml`: a `senders` mapping as documented in
  [the email allowlist module](../src/mi/collectors/email/allowlist.py), attributing each allowed sender
  to a source slug. Register the scheduled email source with `access_mode = "imap"`;
  its optional `mailbox` selects a single folder.

The scheduled IMAP runner reads these defaults directly from the guarded `MI_DATA_ROOT`, so
the rendered LaunchAgent works without shell credentials or hand-edited generated files.
Re-rendering preserves these separately provisioned files. Never put credentials in TOML,
plists, `mi-ops.env`, source configuration, or git. For manual invocations, environment values
override file settings; complete environment credentials do not require a secrets file.
`MI_IMAP_SECRETS_FILE`, `MI_IMAP_ALLOWLIST`, and a source's `allowlist_path` can override paths
for scheduled runs, but must stay inside the data root (relative paths start there). Symlinks,
including parent directories and files swapped during opening, are refused. The data-root
guard runs before either configuration file is read.

Verify with `mi collect schedule --kind imap` and `mi collect work --kind imap` under the
installed ops environment. Missing, unreadable or unsafe configuration blocks the job with a
`config:` error. UID/folder failures after some documents were created or found already stored
produce `partial` coverage and retain the error in the job result and `source_coverage.last_error`,
matching web collector behavior. Runs with no successful documents and errors are retried with
queue backoff. Unexpected collector failures become sanitized error results, release the job
lease through the queue failure path, and allow subsequent jobs to run.

Before installing `com.mi.telegram` or `com.mi.session-probes`, copy the host TOML into a local
config beneath a guarded root and fill in `[telegram].owner_id` (the MI owner identifier) and
`allowed_chat_ids` (an array of integer Telegram chat IDs). The checked-in host1 template leaves
both empty; it is not ready for alert delivery until these are set. Keep real recipient IDs out
of git. Render and install using this local config. The renderer shell-quotes and exports these
non-secret values as `MI_OWNER_ID` and JSON `MI_TELEGRAM_ALLOWED_CHAT_IDS` in `mi-ops.env`, so
launchd services do not depend on an interactive shell's environment. Configure both together.
The bot token continues to load from the private guarded file
`MI_DATA_ROOT/secrets/telegram-token`; never place it in TOML, rendered plists or `mi-ops.env`.
Run `mi collect probe-sessions` under the installed ops environment to verify alert delivery.

Premium `authenticated_manual` sessions (`wsj`, `barrons`, `ft`, `sponsr`) live under
`MI_DATA_ROOT/secrets/premium_<source>_state.json` and are checked with `mi collect
probe-sessions` (alerting on Telegram when a cookie has `<= 3` days left or a paywalled article
probe fails).
Copy `config/session_probes.example.yaml` to `MI_DATA_ROOT/config/session_probes.yaml` and
replace its placeholders (FT included) with current subscriber articles. Browser launches obey
`MI_BROWSER_MIN_FREE_MB` (default 1024), `MI_BROWSER_MAX_CONCURRENT` (default 1) and
`MI_BROWSER_SLOT_WAIT_SECONDS` (default 120); see
[browser lifecycle bounds](04-collector-access-modes.md#browser-lifecycle-bounds).

### Queue a premium RSS backfill

Use the installed service environment after syncing the updated owner feed registry with
`mi collect sync-rss`.

```sh
mi collect premium-backfill --source wsj_markets_rss --days 7 --limit 40
mi collect premium-backfill --source wsj_markets_rss --days 7 --limit 40 --apply
mi collect premium-backfill --all --days 3 --limit 100
```

Choose one source or `--all`. The look-back uses publication time when known and first sighting
otherwise. The default limit is 500 revisions, newest first. Dry runs report the count. Use
`--apply` to queue revision-specific jobs on the existing RSS worker. A revision with an existing
refetch job, a complete body and a summary with exhausted attempts are excluded. The worker
runs the fetches during the night window, shares each source's article and time limits with
its regular poll, and stops session requests for that source if a bot challenge persists.

Stop or uninstall:

```sh
launchctl bootout gui/501/com.mi.api          # one service
for s in backup scheduler workers telegram mcp api postgres; do
  launchctl bootout gui/501/com.mi.$s
done
```

## Tailnet

With `exposure = "serve"` (the default), the API (8710) and MCP (8711) listen on 127.0.0.1.
Publish them to the tailnet only:

```sh
bash /Volumes/mi-fast/market-intelligence/etc/tailscale-serve.sh   # tailscale serve --bg ...
tailscale serve status
```

This maps `https://<host1>.<tailnet>.ts.net/` to the API and `:8443` to MCP. `tailscale serve`
adds the Tailscale identity headers, and the apps still require their token. Never run
`tailscale funnel`. To withdraw: `tailscale serve reset`.

With `exposure = "bind"`, set `tailscale_ip` (100.64.0.0/10 or fd7a:115c:a1e0::/48). The
services then bind that address directly, and no serve script is rendered. The Telegram bot
only makes outbound connections. Postgres is never exposed.

## Caches

The rendered env and every plist pin these caches under `MI_DATA_ROOT`:

- `UV_CACHE_DIR` → `cache/uv`
- `PLAYWRIGHT_BROWSERS_PATH` → `cache/ms-playwright`
- `HF_HOME` → `cache/huggingface`
- `XDG_CACHE_HOME` → `cache/xdg`
- `PIP_CACHE_DIR`, `TORCH_HOME` and `npm_config_cache` → under `cache/`
- `TMPDIR` → `tmp`

The env file lists these variables in `MI_CACHE_VARS`. Before any service or `mi ops`
command runs, `ops/bin/mi-service` and `ops/bin/mi-ops` create each directory with the
containment check (`mi_contained_caches` in `ops/lib/volume-guard.sh`): it must resolve,
symlinks followed, inside `MI_DATA_ROOT`, before and after it is created. Then every symlink
below each directory, at any depth, must resolve inside `MI_DATA_ROOT` as well
(`mi_links_inside`): a directory link, a file link, the last link of a chain, and every link
below a directory that some link leads to. A dangling link or a loop is refused too: a write
through a dangling link creates its target, wherever that is. The one directory left out is
`TMPDIR`'s old browser directory, `tmp/browser`, when it is a real directory: nothing writes
there since Q10d, and a browser of the version before may still have its profile there while
the fleet is upgraded ("Stale browser temp directories"). Resolved targets containing
newlines are refused so one target cannot be mistaken for several paths. A symlinked `cache/`,
`cache/<name>` or `tmp` that leads off ARCHIVE (to the internal disk, say),
`cache/huggingface/hub` pointing at `~/.cache/huggingface/hub`, a model file linked from
elsewhere, or a dangling link makes them exit 78 before anything is written through it. The
message names the link or where it leads: move that data onto ARCHIVE, or delete the link.

The check runs before the service starts; a link created later is not covered. uv's cached
environments link `bin/python` to the interpreter they were made with; when that interpreter
is outside `MI_DATA_ROOT` (`~/.local/share/uv/python`, Homebrew), the check refuses the uv
cache. Delete the entry it names, or clear the cache (`uv cache clean` with the env file
sourced).

For interactive shells, `source` the env file first, or run through `ops/bin/mi-ops`. After
the first week, check the actual write locations, for example with `fs_usage -w -f filesys`
or by listing `~/Library/Caches` and `~/.cache`, and pin anything that still escapes.

### Install Playwright Chromium

Before enabling browser collectors or premium session probes on host1, and after every
Playwright package upgrade, install the Chromium revision required by that checkout. This is
an explicit operator download; the health check and collectors never download it themselves.
The service environment pins `PLAYWRIGHT_BROWSERS_PATH` to
`$MI_DATA_ROOT/cache/ms-playwright`, which differs from the interactive BrowserClient default
`$MI_DATA_ROOT/playwright-browsers`. Installing into the latter will not fix a service that
uses the former.

With both external volumes mounted, run from the production checkout:

```sh
(
  E=/Volumes/mi-fast/market-intelligence/etc/mi-ops.env
  . "$E"
  "$MI_BIN" ops preflight &&
    "$MI_BIN" ops prepare-dir "$PLAYWRIGHT_BROWSERS_PATH" &&
    uv run playwright install chromium &&
    "$MI_BIN" health
)
```

The preflight and directory guard must succeed before downloading. The sourced environment
keeps browser binaries, uv's cache and driver scratch space on the external data root. An
empty cache directory or an older Chromium revision does not satisfy the check. Install both
full Chromium (headed session probes) and its headless shell (public collectors); the command
above installs both. A full-only install cannot serve public headless launches. A shell-only
install can serve them, but cannot serve headed session probes. `mi health`
fails early (exit 2) if the installed Playwright driver's headless shell executable is missing,
showing the executable path and the install command for the effective browser cache. Run the
command from that diagnostic in the same guarded environment, then re-run health. No service
installation or recurring collection is part of this step.

## Nightly backup

`com.mi.backup` runs `mi ops backup` every night. By hand:

```sh
ops/bin/mi-ops $E backup
```

1. Checks both volumes (`mi.core.guard`, the same fail-closed checks as MI_DATA_ROOT) and
   that both enforce ownership (`Owners: Enabled`).
2. Runs `pg_dump --format=custom` into `MI_DATA_ROOT/backups/pg/<UTC stamp>/` with
   `manifest.json`. The manifest holds the dump's sha256 and, for every table, the row count
   and an order-independent checksum of all rows. These come from the **same snapshot** as the
   dump (`pg_export_snapshot` + `pg_dump --snapshot`). The directory appears complete or not
   at all.
3. Copies the dump to `MI_PG_ROOT/backups/pg/<stamp>/` (mi-fast) and verifies the copy's
   sha256. If that directory already exists it must hold the same `mi.dump` and
   `manifest.json` bytes as the source; a different dump under the same name fails the backup
   and the existing copy is left untouched.
4. Exports Parquet + JSONL to `MI_DATA_ROOT/exports/YYYY-MM-DD/` (`mi db export`), then copies
   the export's `manifest.json` and `blob_manifest.jsonl` to
   `MI_PG_ROOT/backups/exports/YYYY-MM-DD/`.

Privacy rests on ownership being enabled on both volumes (see "Layout"). As a second layer,
dump directories, their copies and the export are private (directories `0700`, files `0600`)
whatever the umask. The export is private while it is written: `exports/` is made `0700` and
the export runs under umask `077`, so its staging directory and files are never readable by
others, also when it fails or is killed half-way. The backup directories on both volumes are
resolved first and refused if a symlink takes them outside their root.

Nothing is pruned. Check sizes monthly. Deleting old dumps needs the owner's OK.

### Q7 offline consumer feed

The Q7 contract and recovery/parity procedure are in [tb-feed.md](tb-feed.md).
From the pinned, volume-guarded environment, run `uv run mi tb-feed export` before
prod's 01:00 preparation, then `uv run mi tb-feed verify <generation> --day YYYY-MM-DD`.
Use the command's JSON `directory` and `watermark` in the private delivery job. Feed
generations live at `MI_DATA_ROOT/exports/tb-feed/v1/YYYY-MM-DD/<digest>/`; they are
complete immutable Parquet snapshots, separate from the generic `mi db export` backup.
The 03:15 backup schedule does not deliver a same-night 01:00 feed. Schedule/export/copy
with enough time for local verification before prep, explicitly mapping the prod timezone
to the UTC snapshot day. Keep source coverage monitoring enabled: snapshot completeness
does not imply every publisher was successfully collected.

For incremental delivery, pass the consumer's exact retained watermark with
`uv run mi tb-feed export --since 'v1:YYYY-MM-DD:<digest>'`. Retain bases until consumers
advance; nothing is pruned. Guard failures, disk-full or DB failures leave previous
generations intact. Restore the external mount/free space/DB, rerun and verify; never
bypass the guard. Copy into hidden on-volume staging over authenticated private/Tailnet
transport, verify on the destination, then atomically promote. A missing base requires a
full bootstrap, not a guessed timestamp cursor.

Prod's later client must use the already synced local snapshot at 01:00, without a live
MI call. Missing/invalid days leave news/disclosure features empty and send an alert;
preparation continues. Keep the last good snapshot for history/recovery without marking
it as today's data. Before switching, run `uv run mi tb-feed parity` against an authorized
local normalized legacy reference as described in the contract. The client, its alert
wiring and trading-bot changes are deferred; this repository only supplies the feed.

Verify any dump by hand: `ops/bin/mi-ops $E verify-dump <dir>`.

## Restore drill

```sh
ops/bin/mi-ops $E restore-drill                  # latest ARCHIVE dump -> scratch cluster
ops/bin/mi-ops $E restore-drill --source fast # the second copy
ops/bin/mi-ops $E restore-drill --dump <dir>
```

`mi ops restore-drill` does the following:

1. Picks the newest complete dump.
2. Runs `initdb` for a scratch cluster under `MI_PG_ROOT/scratch/` and reads the cluster's
   system identifier from its control file (`pg_controldata`). The cluster listens on
   127.0.0.1 only, on a random port, with a random password and no socket.
3. Checks the dump's size and sha256.
4. Restores it into the cluster's empty `mi_drill` database in one transaction (see "Where a
   restore writes" below).
5. Recomputes every table's row count and checksum and compares them with the manifest.
   Missing, extra or differing tables all fail the drill, and so does an Alembic revision that
   differs.
6. Stops and deletes the scratch cluster. The files are deleted only after the server has
   stopped. If the stop fails, the directory is kept; if the deletion fails, part of the
   restored database is left on mi-fast. Either way the drill fails (exit 1) and the
   report gives the path: stop the server with `pg_ctl -D <dir>/pgdata -m immediate stop`
   if needed, then delete the directory.
7. Writes a JSON report (`0600`) to `MI_DATA_ROOT/backups/drills/`. The directory must resolve
   inside the data root (checked before the drill starts) and the report file must not be a
   symlink; it is written atomically.

Exit code: 0 pass, 1 fail (see the report), 2 refused.

SIGTERM stops and deletes the scratch cluster through the same cleanup path, then exits
143. Further SIGTERMs are ignored during cleanup. If a refusal or termination also encounters
a cleanup failure, stderr warns with the retained path even when no report was produced.

The drill restores only into the scratch cluster it creates; it takes no target (there is no
`--target-dsn` or `MI_DRILL_TARGET_DSN`), and neither `MI_PG_DSN` nor any `PG*` variable
changes where it restores. Restoring into the production database is
`mi ops restore --into-production`, for the cutover (see "Migration"). Every connection of the
drill requires SCRAM authentication (`require_auth=scram-sha-256`) with the cluster's random
password, which no other server can verify, and must reach a database of the cluster whose
control file the drill read. If anything else answers on the drill's port, even a server that
accepts the drill's login, the drill is refused (exit 2) and nothing is restored.

### Where a restore writes

The drill and `mi ops restore --into-production` both identify the target before restoring:
the cluster's system identifier and the database's OID, read through `psql` and through
Python, which must agree. A target that is not empty is refused. The restore is bound to that
identification: `pg_restore` only turns the dump into SQL (`--file=-`) and never connects; one
`psql` session opens a transaction, checks that it reached the identified database and that
the database is still empty, and only then runs the dump's SQL, which commits at its end. If
the route changed after the identification (a repointed socket symlink, another server on the
port), that check fails, the restore is refused and the database the route now leads to is
left as it was. If `pg_restore` stops half-way, nothing is committed. The verification checks
the identity again in its own transaction and fails the report if it reached another database.

Every Postgres client tool gets its connection as one connection string with each value
quoted, the password in its environment: a database called `dbname=mi` or
`postgresql:///mi` is that database, never `mi`.

Run a drill before the cutover, after any Postgres upgrade, and monthly.

## Migration

host2 → host1, in December. host2's interim DB is restored from a dump, which is also the
first restore drill.

On host1, complete cluster initialization and bootstrap **only Postgres** as above. Leave
the fresh `mi` database with just its `vector` extension; schema upgrades and all other
LaunchAgents wait until after the restore. If you already upgraded the empty target, it
will fail preflight: recreate the target using the rollback instructions before retrying.

`mi ops migrate` prints the plan. `--apply` executes it and stops at the first failing step;
resume with `--from-step N --stamp <name>`. Its defaults match the `host2` interim layout
(`/Volumes/mi-interim/etc/mi.env`, `/Volumes/mi-interim/repo/.venv/bin/mi`,
`/Volumes/mi-interim/data`, `/Volumes/mi-interim/data/blobs`, and labels
`com.mi.interim.telegram`, `com.mi.interim.api`, `com.mi.interim.mcp`). Run it on host1
through `ops/bin/migrate-host2-interim` (or `ops/bin/mi-ops`):

```sh
ops/bin/migrate-host2-interim $E            # dry run: prints the 10-step plan + parity command
ops/bin/migrate-host2-interim $E --apply    # executes steps 1-9 + writes parity report
```

Or with explicit `mi ops migrate` overrides:

```sh
ops/bin/mi-ops $E migrate \
  --source-env /Volumes/mi-interim/etc/mi.env --source-mi /Volumes/mi-interim/repo/.venv/bin/mi \
  --source-data-root /Volumes/mi-interim/data --source-blob-dir /Volumes/mi-interim/data/blobs \
  --source-label com.mi.interim.telegram --source-label com.mi.interim.api \
  --source-label com.mi.interim.mcp                               # dry run
ops/bin/mi-ops $E migrate ... --apply
ops/bin/mi-ops $E parity-report --dump $MI_DATA_ROOT/backups/pg/<stamp> \
  --source-data-root /Volumes/mi-interim/data
```

**Before the migration, host2's source data volume (the one holding its `MI_DATA_ROOT`)
must also be mounted with ownership enabled.** The dump written there holds the whole
database, and `mi ops dump` refuses to create anything or run `pg_dump` unless that root
passes the volume guard (marker, external APFS) with ownership enabled; a `noowners` mount,
or one whose ownership state diskutil does not report, fails step 3 with exit 2. Enable it
the same way as on host1 (see "Layout") and check on host2:

```sh
diskutil info <host2 data volume> | grep Owners    # Owners: Enabled
mount | grep '<host2 data volume>'                 # no "noowners"
```

The step unsets `MI_ALLOW_ANY_DATA_ROOT` after sourcing `--source-env`, so a test setting in
host2's env file cannot switch the guard off.

`--source-data-root` and `--source-blob-dir` reach host2's login shell through rsync, and
macOS `/usr/bin/rsync` (openrsync, or 2.6.9 on older systems) hands them over unquoted: a `;`
in the path would run a command on host2, and a space would split it. rsync 3.2.4 and later
escape them, so no quoting works for every version. Both must be absolute paths of letters,
digits and `. _ - + @ ,` only; anything else, including spaces, is refused (exit 2) before
the plan is printed or anything runs. Move or symlink the data on host2 to such a path first.

The steps:

1. **preflight**: both host1 volumes are mounted, and `MI_PG_DSN` (the fresh `mi` database
   from `pg-init-cluster`) is empty.
2. **stop-source**: `launchctl bootout` each host2 writer over ssh. Without `--source-label`,
   `--apply` stops here. Stop the writers by hand, then resume with `--from-step 3`.
3. **dump-source**: `mi ops dump --name <stamp>` on host2: a pg_dump plus manifest from one
   snapshot, refused before anything is written unless host2's data volume enforces
   ownership (above). Fix the volume, then resume with `--from-step 3`.
4. **fetch-dump**: `mi ops prepare-dir` creates `MI_DATA_ROOT/backups/pg/<stamp>/`, refusing
   it if it, or any symlink on the way or below it, resolves outside the data root; then rsync
   copies the dump directory into it.
5. **verify-dump**: check the sha256 and make the second copy on mi-fast.
6. **restore-drill**: scratch cluster restore and verification.
7. **restore**: `mi ops restore --into-production` into the empty `mi` database, verified the
   same way. It refuses any database that is not empty.
8. **migrate-db**: `mi db upgrade`, then `mi db current --check`.
9. **sync-blobs**: `mi ops prepare-dir` on the blob directory (same containment check), then
   rsync `--ignore-existing` (content-addressed; never `--delete`), followed by
   `mi ops verify-blobs` (recomputes SHA-256 on every copied content-addressed blob).
   Prepare `MI_DATA_ROOT/legacy/raw/` with the same containment checks and rsync only
   `legacy/raw/` from the source data root, also without deleting or overwriting files.
   This filtered copy succeeds even when the source has no legacy archive.
10. **start-services**: printed only. First run `ops/bin/mi-ops $E parity-report` (done
    automatically by `ops/bin/migrate-host2-interim $E --apply`) to verify per-table row-count
    and row-checksum parity against the dump manifest and SHA-256 parity across all `blobs` rows
    on disk (`MI_DATA_ROOT/backups/drills/<stamp>-parity.json`). Verify that `host2`'s Telegram
    poller (`com.mi.interim.telegram`, stopped in step 2) is unloaded before bootstrapping
    `com.mi.telegram` on `host1` (`docs/telegram.md`: single-Telegram-poller lock + HTTP 409
    fencing). Then bootstrap the remaining LaunchAgents (Postgres is already running; see
    "LaunchAgents"), run `tailscale-serve.sh`, then check the API and bot from another tailnet
    device.

Legacy `file://` URIs retain the source host's absolute paths so restored table checksums
stay identical. Pass `--source-data-root <host2-root>` to `parity-report` or
`verify-blobs --check-db` to map only `<host2-root>/legacy/raw/...` to
`MI_DATA_ROOT/legacy/raw/...`. The wrapper passes its migration source root automatically,
including an explicit override. Verification reads only the target copy, checks its size
and SHA-256 against the database, and rejects traversal, symlinks and paths outside the
target root. Missing target files cannot fall back to source-host files.

Afterwards, run a drill from the first nightly backup on host1.

## Rollback

- **Before step 7**: nothing on host1 production has changed. Fix the problem and resume.
- **After step 7**: host2 is untouched. Restart its writers (`launchctl bootstrap` on host2)
  to fall back. On host1, stop only the application agents and backup job; **keep the
  Postgres LaunchAgent running** while recreating the target database as below. If an
  application agent is already unloaded, omit it from the loop.
- **A bad nightly backup** never overwrites anything: each run writes a new `<stamp>`
  directory.

For the database reset on host1, use the rendered environment (`E` from "Render"):

```sh
(
  set -eu
  . "$E"
  for s in backup scheduler workers telegram mcp api; do
    launchctl bootout gui/501/com.mi.$s
  done
  "$MI_PG_BIN/dropdb" -h "$MI_PG_SOCKET_DIR" -p "$MI_PG_PORT" -U "$MI_PG_USER" "$MI_PG_DATABASE"
  "$MI_PG_BIN/createdb" -h "$MI_PG_SOCKET_DIR" -p "$MI_PG_PORT" -U "$MI_PG_USER" "$MI_PG_DATABASE"
  "$MI_PG_BIN/psql" -h "$MI_PG_SOCKET_DIR" -p "$MI_PG_PORT" -U "$MI_PG_USER" \
    -d "$MI_PG_DATABASE" -X -v ON_ERROR_STOP=1 -c 'CREATE EXTENSION vector'
)
```

`dropdb`, `createdb` and `psql` do not read `MI_PG_DSN`. Without explicit connection
arguments they use libpq defaults (typically `/tmp/.s.PGSQL.5432`) or ambient `PG*`
variables, which can select another cluster. Every command above pins the configured
socket, port, user and database; the subshell stops at the first failure. This recreates
only the target database, with its `vector` extension, without reinitialising PGDATA.
Before retrying migration, run `ops/bin/mi-ops "$E" preflight --require-empty-db` and keep
the application agents stopped until migration step 10.

## RSS collector and `news_unified` sync

MI ships a template with the 14 Russian RSS feeds from trading-bot plus 16 global feeds
(`config/rss-feeds.example.yaml`; the global feeds use `_rss` slugs where a web source of the
same slug exists, and `sync-rss` never rewrites an existing web/pdf source). To configure native RSS/Atom polling on
`host1`, copy the template under the guarded data root and sync the feed
definitions into `sources`. Run `mi db upgrade` first: RSS checkpoint migration
`0012` follows Telegram’s `0011` and preserves its channel state:

```sh
mkdir -p "$MI_DATA_ROOT/etc"
cp config/rss-feeds.example.yaml "$MI_DATA_ROOT/etc/rss-feeds.yaml"
.venv/bin/mi collect sync-rss "$MI_DATA_ROOT/etc/rss-feeds.yaml"
```

- **Owner feed overrides:** `RssCollector` resolves feed URLs and politeness
  settings from `--feeds <path>`, `MI_RSS_FEEDS_CONFIG`, or
  `$MI_DATA_ROOT/etc/rss-feeds.yaml` (falling back to `sources.url` /
  `sources.config` when no override file is present).
- **Polite polling & optional full text:** Requests enforce per-host minimum
  intervals (`min_host_interval_seconds`, default `2.0s`) plus random jitter
  (`jitter_seconds`, default `1.0s`), and store `ETag` / `Last-Modified`
  validators in `fetch_state` for HTTP `304` conditional GETs. Setting
  `fetch_full_text: true` fetches readable article bodies only on allowed
  `public` / `free_registration` feeds (respecting `link_allow`/`link_deny` and
  falling back cleanly to the RSS summary on consent/paywall/JS stubs or errors).
- **Scheduling and ad-hoc runs:** `mi collect schedule` enqueues
  `collect.web` (`web`/`pdf` sources), `collect.rss` (`rss` sources), and
  `collect.telegram` (supported Telegram sources) jobs. `mi collect work` drains
  all three kinds, preserving Telegram stop states and persistent FloodWait deadlines.
  Run an immediate RSS poll with
  `.venv/bin/mi collect rss` (or `--source <slug>`).
- **Historical / incremental parquet import:** Import read-only snapshots of
  trading-bot `news_unified` parquets with
  `.venv/bin/mi import news-unified <dir>` (see `docs/backfill.md`).

## Checks

- `ops/bin/mi-ops $E preflight`: both volumes are guarded.
- `launchctl print gui/501/com.mi.<service>`: state, last exit code and PathState.
- `log show --predicate 'process == "logger"' --last 1h | grep mi-service`: guard refusals.
- `ops/bin/mi-ops $E` / `.venv/bin/mi collect probe-sessions --no-send`: verify premium sessions (`wsj`, `barrons`, `ft`, `sponsr`) against paywalled articles.
- `.venv/bin/mi health`: pipeline stage backlog and per-source last success across `collect.*` job kinds, plus "LLM spend" (paid-API spend vs monthly budget per account and per seat; JSON key `llm_spend`, fail-soft).
- `.venv/bin/mi annotate budget [--json]`: paid-API spend vs budget for the month; `--unblock ACCOUNT --reason TEXT` lifts a billing block (Q9b, `docs/annotation.md` section 9).
- Paid API seats make synchronous calls (heavy work, night window), or, with `delivery: batch` (`openai`/`anthropic` API seats, Q9d), submit provider Batch API jobs in the night window and poll them on every run. `.venv/bin/mi annotate batches poll` is light network work allowed at any time (e.g. hourly); `mi annotate batches list|cancel|adopt` manage jobs (docs/llm-batches.md). `.venv/bin/mi annotate budget --reconcile-stale-hours N` settles sync reservations left open by a crashed worker (each `annotate.run` also does this after 24 hours).
- [Dashboard and health runbook](dashboard.md): private read-only model reports, source coverage,
  session probes, annotation progress and Q2c quota status; existing forecaster scoreboard retained.
- `tail MI_DATA_ROOT/logs/services/*.log`: start refusals (`exit 78: <reason>`), sweeps of stale browser temp dirs and non-zero exits.
- `.venv/bin/mi health-watch`: the checks `com.mi.health-watch` runs, once, with Telegram delivery.

## e-disclosure.ru operations & triage (Q1d)

- **Collect & score**:
  ```sh
  ops/bin/mi-ops $E collect edisclosure --days 7
  ops/bin/mi-ops $E collect score-disclosures
  ```
- **Stop-on-challenge**: If `servicepipe` serves a rotated-image CAPTCHA (`sp_rotated_captcha`) or
  `403` `REQUEST-IP` interstitial, `collect edisclosure` stops immediately on the first challenge,
  records an `edisclosure.challenge_stopped` event in `events` and updates `source_coverage`, saves
  one diagnostic capture under `MI_DATA_ROOT/edisclosure/unparsed/`, and exits `1`. Never attempt to
  solve or bypass the challenge.
- **Diagnose saved captures**:
  ```sh
  ops/bin/mi-ops $E collect diagnose-edisclosure "$MI_DATA_ROOT/edisclosure/unparsed"
  ```
  Classifies each sample as `challenge_interstitial`, `markup_selector_drift`,
  `incomplete_or_empty_shell`, or `unknown_dom_no_table`.
- **Provenance & append-only storage**: Deterministic scores are stored in the append-only
  `disclosure_scores` table (Alembic migration `0010`) with `scorer='rules'`, `scorer_version`,
  `input_signature`, and Q2b registry target/institution links (preserving `unresolved_target_text`
  and full disclosure text when no unambiguous registry match exists).

## Telegram channel collector (`collect.telegram`)

Public Telegram channels are collected using a **dedicated secondary Telegram user account** (never
the owner's main account). Enroll or re-authenticate the secondary session interactively on `host1`
with the service environment sourced:

```sh
(
  set -eu
  . "$E"
  .venv/bin/mi collect telegram-login
  .venv/bin/mi collect telegram --json
)
```

- The session is written to `$MI_DATA_ROOT/secrets/telegram_collector_session.json` (`0600` in
  `0700` `secrets/`) and locked via `fcntl.flock` on
  `$MI_DATA_ROOT/secrets/telegram_collector.lock` while in use.
- Per-channel cursors (`last_message_id`), `flood_wait_until` deadlines, and stop states
  (`auth_error`, `banned`) are tracked in `telegram_channel_state` (Alembic migration `0011`,
  following Q1d's `0010`); run `mi db upgrade` before collecting on an existing Q1d database.
- If a session is revoked (`auth_error`), `collector.telegram.alert` is recorded in `events` and
  further runs stop immediately without retry-looping until `mi collect telegram-login` refreshes
  the secondary session.
- Account-free full-history backfill of public channels over `t.me/s` (the `tgp_*` sources,
  never scheduled) is a manual foreground job: `mi collect telegram-history <slug>`. Runbook,
  pacing, volumes and the point-in-time caveat: [telegram-history.md](telegram-history.md).

## Reaction-label policy (Q3a)

[The versioned label policy](labels.md) defines session clocks, availability, units,
adjusted opens, CBR reference sampling, volatility, vintages and missing-data reasons.
Q3a remains I/O-free. Q3c now persists shared returns, evaluations and revision joins
through `mi labels build` (see below). Run the policy fixtures with the commands in that
document. Q3b supplies main-session opens and adjustment provenance under guarded
`MI_DATA_ROOT`.
Do not extrapolate the bundled calendar snapshots outside their stated coverage.

## Q3b price ingestion

Q3b appends MOEX, CBR and OFZ observations to the existing bitemporal `prices` table and
records one immutable source/adjustment manifest in `price_vintages` per load. Both tables
are append-only. Existing pre-Q3b price rows are assigned the `legacy` vintage with an
explicit note that their original source manifest is unavailable. Apply the
new migration with `mi db upgrade` before the first load. All live inputs and market-data
cache files must be under the guarded `MI_DATA_ROOT`; put the owner-provided
`prices_all` export in that root (for example, `MI_DATA_ROOT/imports/prices_all.parquet`).
The importer is read-only with respect to its source file. Completed date windows and a
normalized-input digest are also recorded through the shared `BackfillRange` table.

```sh
mi db upgrade
mi marketdata import-prices "$MI_DATA_ROOT/imports/prices_all.parquet"
mi marketdata moex SBER --start 2026-01-01 --end 2026-12-31
mi marketdata moex IMOEX --market index --start 2026-01-01 --end 2026-12-31
mi marketdata moex MCFTR --market index --start 2026-01-01 --end 2026-12-31
mi marketdata ofz SU26238RMFS4 --start 2026-01-01 --end 2026-12-31
mi marketdata cbr-fixing 2026-11-13 --valid-until 2026-11-16T00:00:00+03:00
```

The CSV/Parquet importer accepts long rows (`symbol, field, as_of/date, value`) or wide
daily OHLCV rows. Optional `known_at` is preserved; absent values use import time. Optional
`published_at`/`source_published_at` is preserved as vendor publication time; it is never
derived from `as_of`. For equities, `adjusted_open` is accepted only with a positive
`adjustment_factor`, `adjustment_vendor`, `adjustment_method`, `basis=main_open`, and
`session=main`. These factor and action-source details are copied into the immutable
vintage manifest. Wide OHLCV columns stay tagged `daily_aggregate` even when the row also
contains an adjusted open. A certified non-equity main open uses explicit `asset_type`
plus `open_basis=main_open` and `open_session=main`. A daily aggregate `open` remains an
aggregate and is not Q3a label input. Retain source, adjustment vendor/method, action
coverage and limits in the export manifest/context; unsupported corporate-action coverage
must remain `corporate_action_basis_unavailable`. The vintage manifest records factor
count, range, source/method and a SHA-256 over the exact factor rows; the values themselves
are stored on the corresponding adjusted-open `prices` rows under the same vintage ID. A
second digest covers the complete normalized point set, which remains append-only under
that vintage ID.

MOEX ISS is free and paced at one request per second. Its daily candles provide daily OHLCV
but do not identify certified 10:00 main-session opens or dividend/split-adjusted opens;
the loader records that limit in the vintage manifest. ISS retrieval time is `known_at`;
the API payload has no publication timestamp, so `published_at` remains unknown. The OFZ
history adapter stores the reported yield in percentage points, as a daily yield
observation. It is not a price return, and the ISS response is known at retrieval time.
Q3a does not provide an OFZ-specific calendar snapshot; the vintage manifest explicitly
does not certify the bond session grid.

CBR daily XML supplies USD/RUB and CNY/RUB values and an effective date. Its `Date` is
not a publication timestamp. `cbr-fixing` therefore requires the exclusive `valid_until`
from the effective interval; do not guess it from publication time. `Last-Modified` is
recorded as source publication provenance only when the HTTP response supplies it. If
absent, publication remains unknown and Q3a must report `reference_availability_unknown`;
retrieval time is still the bitemporal `known_at`. These are `reference_fixing` values on
the MOEX sampling clock, never tradable opens. Use an explicit source/export when exact
publication metadata or weekend-spanning effective intervals are required.

The price-vintage cutoff is the load retrieval/import instant; a UUID identifies the
immutable source and adjustment manifest independently of that cutoff. Revisions append
new `known_at` rows and manifests; do not update an earlier vintage. MOEX ISS does not
backfill unsupported calendar coverage or corporate-action factors. There is no
automatic network fallback from an imported prices_all export: run the desired source
command explicitly and inspect its manifest before using observations for Q3a labels.


## Q3c reaction-label materialization

Apply `mi db upgrade` (head `0016`) and load the registry with `mi registry sync`.
Use a Q3b vintage containing the complete immutable multi-asset point set you intend to
measure, including benchmark and volatility history. Importing a consolidated owner
export is supported; separate loader vintages are not merged or selected by latest time.
The loader prints the vintage UUID. Every numerical label requires certified opens,
consistent corporate-action provenance, a supported calendar and actual endpoint data.
Daily close/aggregate fallback inputs remain explicitly missing.

```sh
mi labels build --vintage <UUID> --evaluated-at 2026-11-15T18:00:00Z
# Restrict new document joins; all existing windows of the selected vintage still mature:
mi labels build --vintage <UUID> --evaluated-at 2026-11-16T18:00:00Z --document <DOCUMENT-UUID>
# Historical reaction analysis is marked separately from prospective grading:
mi labels build --vintage <UUID> --evaluated-at 2026-11-16T18:00:00Z --retrospective
```

Both `--vintage` and the timezone-aware `--evaluated-at` are required. Supply the evaluation
clock from the scheduler or run manifest; the builder never infers it from wall time.
The default is prospective. The JSON report counts documents considered, labels added,
shared returns added, and evaluations appended. Rerunning the same inputs adds nothing;
later evaluation instants append only due observations. A later price load is a new
vintage, requiring an explicit build for that UUID. Keep the old one for reproducibility.
Calendar/policy changes need new version identifiers. The CLI does not fetch prices,
call annotation seats or write a filesystem cache; guarded `MI_DATA_ROOT` is checked
before opening a writable database workflow.

Context input symbols are IMOEX, USD/RUB, OFZ10y, SPX (or ^GSPC), UST10y, DXY and Brent
(case insensitive); non-benchmark context assets also accept their dated registry
symbols, including OFZ `RUOFZ10Y`. Linked CNY/RUB uses its registered CBR reference-rate
binding and reference-fixing rules. Main-open export rows accept `market=US` for the reviewed NYSE clock;
the default remains MOEX. Date-only certified opens use that market's clock and DST.
Certified yield observations require `field=yield`, `basis=main_open`, `session=main`,
`asset_type=yield` and explicit `percentage_points`, `fractional_rate` or `basis_points`
units. This does not certify ISS daily OFZ observations as bond main opens; obtain a
reviewed source/calendar before making that claim. CBR remains reference-rate sampling.

Acceptance on the designated scratch Postgres (never a production database):

```sh
export UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache
export MI_ALLOW_ANY_DATA_ROOT=1 MI_DATA_ROOT="$PWD/.ci-data"
# Set MI_TEST_PG_DSN to a unique test DB on localhost:55433, OS user, no password.
uv run --python 3.12 pytest -p no:cacheprovider tests/labels tests/scoring tests/marketdata tests/db/test_q3c_labels.py tests/db/test_q3b_prices.py tests/db/test_migrations.py
uv run ruff check --no-cache src/mi/labels src/mi/marketdata/q3b.py src/mi/db/models.py src/mi/db/migrations/versions/0016_reaction_labels.py src/mi/cli.py tests/labels tests/db/test_q3c_labels.py
```

Check that two documents sharing an anchor reuse return IDs; immutable identity and
source-manifest references survive maturation; raw reactions survive missing benchmark
or volatility; missing endpoints mature without sliding forward; and reruns report zero
new rows. Query `mi.labels.build.label_results` with an explicit evaluation time for
consumer joins. For SQL consumers, join `reaction_labels` to `reaction_evaluations` by
`return_id`, selecting the latest `evaluated_at <= :evaluation_time`; missing anchors
use `anchor_reason` for each missing measurement. Always stratify prospective and
retrospective joins. Drop the scratch database after acceptance.

## Deploying paid annotation workers

Run `mi db upgrade` and `mi db current --check`, then run `mi registry sync` against
the deployed database and verify `mi registry coverage` succeeds. Do this after every
deployment that changes the tracked target files. The coverage check and the paid annotation
runner report an empty or stale registry. Keep paid seats off until the owner enables them
after reviewing a matched trial. See [the annotation runbook](annotation.md).


## Source recovery (Q8b, November 2026)

Use `mi collect diagnose <source> --json` for a bounded, read-only public probe and
`mi collect recover-sources` for the inclusive non-ok runtime-health plus legacy scope.
Both reuse the collector registry and health queries; diagnosis performs no ingestion.
Evidence is sanitized and stored under the guarded external `MI_DATA_ROOT/diagnose`.
A challenge/403/429 is a stop, never a reason to change clients or retry the same source.

Reviewed decisions are in `mi.collectors/source-recovery-2026-11.json` and are applied with
`mi collect recover-sources --apply` (or repeat `--source` to narrow the operation). Source
IDs, documents and collection history survive; disables carry reasons and recheck dates.
After the 2026-11-15 Q0b cutover retired the `host2` `/Volumes/mi-interim` interim runtime,
applying the final reviewed catalogue (`139 recovered / 50 disabled / 76 needs-owner`) is a
post-merge deployment step executed by the owner's operator on canonical `host1`
(`/Volumes/ARCHIVE/market-intelligence/data`, `/Volumes/mi-fast/market-intelligence/pg`,
port `55432`) through the guarded reconciliation harness, admitting the initial `d6cadf5`
applied state and verifying all 265 source IDs, all 25,916 existing documents, preserved
`config.recovery_history`, append-only `events`, and idempotent reapplication.
Checked-in probe receipts preserve Generation 1 (`tests/fixtures/source_recovery/diagnoses.json`)
byte-for-byte while Generation 2 (`tests/fixtures/source_recovery/diagnoses-gen2.json`)
explicitly marks the 34 timing-affected Generation-1 receipts superseded; `audit_live.py`
audits current active evidence (`exit 0`) and retains the original Generation-1 audit via
`audit_live.py --original` (`exit 1`).
Check the [source recovery table](source-recovery-2026-11.md) for each source's evidence,
status and owner action, including names absent from a particular runtime registry.
`recovered` denotes a verified public discovery route with fixture-tested configuration;
collection health remains unvisited until an authorized scheduled collection runs.

Recovered RSS sources use `collect.rss`; recovered HTML/API/sitemap sources use
`collect.web`. Keep the existing daily collector cadence and `mi ops render` setup; no new
LaunchAgent or independent scheduler is required. Ensure the existing per-kind RSS flag is
enabled in the host's ops configuration before rendering if adopting recovered feeds.
Rendering does not install or start services. No bulk ingestion is part of source recovery.
Bounded web visits checkpoint remaining URLs in the existing event log and resume on the
next visit, so a large catalogue cannot monopolize a collector or starve its later URLs.
See the [collector access runbook](04-collector-access-modes.md#source-recovery-and-polite-diagnosis-q8b)
for limits, fixture handling, selectors, checkpoints and the existing Q1e premium probe path.

## Web collection throughput (Q10a, November 2026)

`mi collect work` visits `collect.web` jobs in owner order: `my_pick` sources first (the
`sources.my_pick` flag, or the `my_picks` rows of the owner in `MI_OWNER_ID` - another owner's
picks, or no configured owner, rank nothing), then `sources.tier` ascending (tier 1 first), then
the least recently visited (`source_coverage.last_attempt_at`, never-visited first), then the
oldest source and a stable hash of the source id - never alphabetically. Set `MI_OWNER_ID` in
the collector launch agent for the picks to count. That order applies inside the web queue
only. A worker that also leases other kinds (RSS, Telegram, full text) keeps their order: jobs
lease by priority, then due time, and the web jobs due between two jobs of other kinds run in
owner order before the later of the two. No web job due after an RSS job runs before it, so an
older RSS job is never delayed by web priority. The web-only night worker
(`mi collect work --kind web`) has no such boundaries: its whole queue runs in owner order.

Every web visit - scheduled (`mi collect work`) or ad hoc (`mi collect web`) - is bounded; at
the first spent limit it checkpoints its frontier and the next night's visit resumes it (status
`partial`, no error, no retry). A single fetch is cut at the visit's wall-time limit too, waits
included: the request timeout, retry backoff and `Retry-After` (httpx and curl_cffi), per-host
pacing, and for Chromium the pacing, the global browser slot wait, the Playwright driver start,
the executable lookup, each launch attempt, confirming a failed attempt's processes gone and
the pause before the next one, and the browser context. A wait that cannot
finish before the limit sleeps only what is left and ends the fetch there. Closing Chromium is
not cut: page, context, browser and driver each keep their own close timeout (about two minutes
in all with the 30 s defaults), because an abandoned close would leave live Chromium processes
behind; the night window's end and grace still bound it. Every request counts
against the page limit even when it fails, and a night-window cutoff checkpoints the frontier
as well, also when it lands while the cursor itself is being saved (the save runs again in the
window's reserved recovery time). Defaults: 1200 s, 300 new
documents, 600 fetched pages. Override, per dimension (`0` = unlimited), with
`MI_WEB_VISIT_SECONDS`, `MI_WEB_VISIT_NEW_DOCUMENTS`, `MI_WEB_VISIT_PAGES`,
`mi collect work|web --visit-seconds/--visit-new-documents/--visit-pages`, or per source in
`sources.config` (`{"visit_budget": {"seconds": 3600, "new_documents": 0}}`). At least one
dimension must stay bounded: lifting all three is a configuration error, and a source's legacy
`crawl_budget_seconds` can only tighten the wall time. Bigger budgets for a deep backfill
source are a config edit, not a code change.

A URL whose fetch the wall-time limit cuts moves to the back of the frontier, so the next
visit starts with the URLs that were waiting behind it. A URL cut twice in one crawl cycle
(`MAX_FETCH_CUTS` in `mi.collectors.web`, not a setting) fails for that cycle: the visit records
it as an error (`partial`, or `error` when nothing else was fetched, so `consecutive_failures`
grows), the cycle saves no root validators, and the next cycle rediscovers and retries it. A
slow or hanging URL never holds the rest of the frontier.

The resume cursor is one mutable `web_frontier` row per source (migration `0018`), so URLs
that carry credentials (signed links, `?token=`) never enter the append-only event log; the
`collector.web.frontier` event records counts only. Apply `0018` before the revised worker.
Link labels and article titles are normalized before they enter the cursor (control characters
and NUL removed, as in the stored documents). A cursor save that the database still rejects
fails the visit with an error that names only the database error class: neither the statement's
parameters nor PostgreSQL's quote of the JSON (cursor URLs, credentials) reaches the log.

A sitemap index never keeps HTTP validators: its child sitemaps change on their own, so its
`304` says nothing about them. Every crawl cycle re-reads the index and its children (each
document is still a conditional GET); a URL set keeps its validators like any catalog page,
except in a recovery crawl (below). Migration `0018` clears the page validators that visits
before Q10a stored for sitemap-like URLs (an `.xml` path or `sitemap` in the URL; document rows
keep theirs), so none of them can answer `304` for an index; each such URL, an RSS feed among
them, costs one unconditional fetch.

A recovery crawl's catalog (a source with `crawl_budget_seconds`, which
`extract.pagination_selector` requires) keeps no HTTP validators either, as before Q10a: what
it leads to changes on its own. A paginated catalog's later pages gain entries (a listing in
date order gains them on its last page) that only the pages before them link to, and the
article pages and URL-set entries the crawl scans for links gain documents without keeping
validators of their own, so an unchanged catalog's `304` would end the cycle before they are
read. Every crawl cycle reads the catalog, all its pages and those article pages in full, even
with a root ETag on record; each document is still a conditional GET, a rolling document at the
source URL included. Visits before Q10a stored no validators for such a catalog (those crawls
saved none), so there is nothing for a migration to clear. Other sources keep their catalog's
validators once a crawl cycle drains cleanly, as their visits did before Q10a, so an unchanged
catalog stays one `304`.

A source has at most one open (`queued` or `leased`) `collect.web` job: `mi collect schedule`
skips a source whose earlier job has not run and records the skip (`collect.web.schedule_skipped`
event, `skipped N` in the command output). Collapse an existing backlog once with
`mi collect dedupe-web` (dry-run) and `mi collect dedupe-web --apply` (keeps the newest queued
job per source, never touches a leased one, idempotent). The removed jobs - with their attempt
history (outcome, error), which cascades away with the job - are recorded in one
`collect.web.backlog_collapsed` event. The scheduler and the cleanup take the same advisory
lock, so neither acts on the other's half-finished view of a source's open jobs.

`mi health` (table and `--json` `web_collection`) and `mi collect coverage` report queued /
leased / duplicate web jobs, the oldest queued job, never-visited sources, the stalest enabled
source and each source's last visit and resume-cursor size. Alert on a stall with
`mi health --alert-stage web_visits=36 --fail-on-alert` (or `--alert-max-age-hours`, which also
covers `web_visits`).

### PDF layout limits and reparsing

The layout pass groups repeated horizontal bars with nearby category labels,
recognizes compact text callouts and unruled numeric tables with aligned labels,
and uses repeated whitespace gutters to read columns. Detected panel text is
retained after the surrounding prose. Region assignment keeps words intact.
Column gutters can be as narrow as 8 points and are identified within vertical
sections so a spanning heading does not prevent column ordering. Candidate
positions are sampled across the text width and at word edges; repeated
aligned gaps and sufficient text on both sides are required. A vertical gap
larger than 24 points and both neighboring line heights starts a new section.
The staggered baseline check counts distinct lines in the shared vertical
interval. Gaps from 8 to under 24 points require at least three lines of
overlap. A page gets at most 250,000 word/candidate inspections across column
subdivisions. Remaining text falls back to row order when that bound is reached.

Horizontal bars are grouped from top to bottom by their horizontal origin and
vertical proximity. Labels must form an aligned group beside at least three
bars. The parser separates labels from adjacent prose at gaps of at least 8
points on each bar's row and keeps those words with the chart. Rectangular
regions use word centers, including words that slightly overhang a border.
These geometric heuristics can miss irregular layouts or misidentify unusual
spacing.

PDF layout is applied to at most 150 pages by default. Set
`MI_PDF_LAYOUT_MAX_PAGES` to change that limit. Each page is also bounded by
`MI_PDF_LAYOUT_MAX_OBJECTS` (default 5000), counting characters and edges before
layout. An edge-heavy page within the page limit can use a text-only column
pass if neither its character count nor its edge count exceeds this limit (and
their combined count is therefore at most twice the limit). This skips chart and
table detection and increments `layout_skipped`. Other capped pages use plain
text and also increment `layout_skipped`. These limits depend on the PDF content
rather than host speed. A last-resort
`MI_PDF_LAYOUT_PAGE_SECONDS` alarm defaults to 20 seconds per page; zero disables
it, and the collector's earlier process deadline takes precedence. The alarm is
not installed outside the main thread.

A page alarm marks the parse `layout_timeout` and falls back to plain text.
`reparse_pdfs` counts timed-out documents in `layout_timeout` and does not create
a revision or update chunks for them, even if the fallback text differs. Retry
these documents when the host has capacity. Deterministic page or object skips
remain eligible for normal reparse revisions.
