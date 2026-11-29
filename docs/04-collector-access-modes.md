# Collector access modes (P5-collectors-browser)

`sources.config.access_mode` picks the client `mi collect web|work` uses. The crawl itself
(two hops, `link_allow`/`link_deny`, `capture_articles`, coverage) is the same for all of them.

| mode | client | notes |
| --- | --- | --- |
| `public_http` | httpx | conditional GETs, per-host delay, retries |
| `public_cffi` | curl_cffi (`impersonate`, default `chrome`) | same contract; redirects followed hop by hop (header scope and `tls_trust` per hop) |
| `public_browser` | Playwright Chromium, headless | rendered pages, bot-challenge detection, `extract.discover_xhr`, `extract.disable_http2`; PDFs download over plain HTTP |
| `authenticated_manual` | Playwright Chromium, headed off-screen, stored `storage_state` | WSJ, Barron's, FT, Sponsr; human-paced randomized jitter between requests; PDFs download hop by hop with the browser context's cookies |

A bot-challenge shell (Cloudflare, DataDome, PerimeterX, Akamai, Imperva, servicepipe) is never
stored:

- In `public_*` modes, the fetch fails with `bot challenge (<vendor>)`, the visit is
  `partial`/`error`, and the queued job is retried with backoff.
- In `authenticated_manual` mode, the first `BotChallengeError` immediately aborts the entire
  source visit (later links on the catalog/page are never requested), records `last_status =
  'blocked'` in `source_coverage` and `state = 'blocked'` on the `jobs` row, and prevents the
  scheduler and worker from retrying that source again on the same UTC day.
- Authenticated browser requests add randomized human-like jitter (`1.5..4.5s`) on top of
  `request_delay_seconds` so premium visits are never spaced at a fixed mechanical cadence.

Challenge detection uses the status and headers of the main document currently
shown: a challenge that reloads the page is judged by the new response, a header-only challenge
that does not change never counts as cleared, and a challenge that clears in place does not leave
its refusal status (401/403/429/503) behind. Rendered pages have no validators, so they are
re-fetched every visit.

A challenge the page has shown stands until a poll reads the page cleared. Every poll that
answers in time is judged at once, the first one (right after the page's own read) included,
so a page a poll finds cleared is returned even when no time is left for another poll.
Running out of time is no answer of the page: when a deadline ends the grace (the fetch's
timeout, a web visit's remaining budget, a premium run's `max_seconds`), cuts a poll or
refuses the challenge's own reload, or when the run deadline passes while the page is closed,
the fetch still fails with `bot challenge (<vendor>)`, never as a timeout or the run deadline.
The visit or premium run then reacts as to any challenge (an `authenticated_manual` visit is
blocked, a premium run halts the source's session requests). Such a page is never returned, so
its final address gets no destination check either.

## Configured request headers (all modes)

`request_headers` are treated as credentials whatever their names (`Authorization`,
`X-Api-Key`, `Cookie`, ...). Every client sends them only to the source URL's own origin
(scheme, host, port), hop by hop:

- a link to another origin, an HTTPS downgrade, or another port never gets them;
- a redirect chain keeps them while it stays on the source origin; once a hop leaves it, no
  later hop of that chain gets them, even one redirected back (the other site chose that URL).

`public_http` and `public_cffi` follow redirects themselves for this (curl alone strips only
`Authorization` and `Cookie`). In browser modes they also go only to *first-party* requests (see
below).

## Scoped requests (browser modes)

Chromium runs with its default trust only and without context-wide extra headers, because both
would apply to every host a page touches, redirect targets included. When a source pins a CA or
configures headers, every request of each page is paused with a DevTools `Fetch` session of the
collector's own and handled on its own. Playwright's `route` is not used: with any route
installed, the driver answers every CORS preflight itself with a blanket grant, adds
`Access-Control-Allow-Origin` and `-Allow-Credentials` to fulfilled cross-origin responses, and
never shows the handler a redirect hop.

- HTTPS requests to a host in `tls_trust.domains` are sent by httpx, one hop, with the
  domain-scoped pinned CA, and the hop's response (a redirect included) is handed to Chromium
  unchanged. Chromium follows redirects itself: each document is committed at its real URL and
  origin (so its scripts get that origin and its relative URLs resolve against it), each next hop
  is paused and scoped again, CORS is judged on the server's real headers, and preflights are
  forwarded to the server like any request.
- Document/XHR/fetch requests to the source origin get the configured headers added and are then
  sent by Chromium itself (its TLS, cookies, CORS and redirects).
- Everything else is continued untouched.

*First-party* means the page's own navigation and its redirects while they stay on one origin, or
a request from a document whose origin, and every ancestor frame's, is the request's origin. A
request initiated from another origin (a page the source redirected to, a framed ad, a sandboxed
frame with a `null` origin, any cross-origin CORS request) never gets the configured headers, and
a pinned hop for it carries no cookies, except a top-level navigation, which carries the `Lax` and
`None` cookies Chromium would send. Cookies of a pinned hop are matched by RFC 6265 rules (domain,
host-only flag, path, Secure, expiry); Chromium stores the `Set-Cookie` answers itself. Requests
outside the page's own DevTools target (cross-site frames in another process, workers, popups) are
not paused: Chromium fetches them with its default trust and without the headers.

`authenticated_manual` document downloads are sent by httpx hop by hop, like a top-level
navigation: each hop gets the context's cookies for its URL (`SameSite=Strict` ones only until the
chain leaves the first hop's origin), the configured headers per the rules above, and the pinned
CA only for listed domains. Each hop's `Set-Cookie` is stored in the context by name, domain and
path before the next hop; failing to read or store the cookies fails the download.

## Credentials in errors

Error text that reaches logs, `source_coverage.last_error`, job errors and CLI output is redacted:
URL userinfo and credential-like query values (`token`, `api_key`, `sig`, ...; also in
query-like fragments such as `#access_token=`) whatever the host form (names, IPv4, bracketed
IPv6), credential header lines (`cookie`, `authorization`, ...), configured header values, and
Playwright's call log (only the first line of a library error is kept).

## Data-root layout

Everything the new modes write lives under `MI_DATA_ROOT`:

- `secrets/premium_<wsj|barrons|ft|sponsr>_state.json` — stored sessions (dir `0700`, files `0600`)
- `secrets/telegram_collector_session.json` and `secrets/telegram_collector.lock` — dedicated secondary Telegram user session and `fcntl` lock for `collect.telegram` (dir `0700`, files `0600`)
- `config/session_probes.yaml` — optional per-source paywalled probe URL overrides (`wsj`, `barrons`, `ft`, `sponsr`)
- `tls_ca/<ca_bundle>.pem` — pinned CA bundles
- `tmp/tls/cffi-<random>.pem` — `public_cffi` only: the public roots plus the checked pinned
  bundle, for the pinned hops' session (dir `0700`, file `0600`, deleted when the client closes)
- `browser-tmp/` — every browser's scratch, a root of its own (not below `TMPDIR`): run
  directories, downloads, slots and the launch breaker's state. Only the services that can launch
  a browser look at it at start; its live profiles hold dangling `Singleton*` links by design
  ([ops runbook](ops.md#stale-browser-temp-directories-and-exit-78))
- `browser-tmp/playwright-artifacts-mi-<pid>-<random>/` — one browser run's private directory
  (dir `0700`; `BrowserClient`, the native e-disclosure fetcher, the guided login): the
  temporary directory of its Playwright driver and its Chromium (`TMPDIR`, and
  `MAC_CHROMIUM_TMPDIR` for macOS Chromium), so it holds the profile, the artifacts and
  Chromium's singleton socket directory. It is removed once that browser is confirmed gone or,
  after a hard kill, by the next service start's sweep of stale Playwright directories
  ([ops runbook](ops.md#stale-browser-temp-directories-and-exit-78))
- `browser-tmp/slots/slot-<n>.lock` — the global browser cap's `flock` slots (dir `0700`), and
  `slot-<n>.tree` — the launch marker of the browser that slot is held for (file `0600`; written
  before the launch, removed once that browser is confirmed gone)
- `browser-tmp/launch-breaker.json` and `.lock` — the launch breaker's shared count (below)
- `playwright-browsers/` — default `PLAYWRIGHT_BROWSERS_PATH` unless the variable is already set;
  the rendered host1 service environment instead uses `cache/ms-playwright/` (see
  [the deploy runbook](ops.md#install-playwright-chromium)).

After installing or upgrading the Python Playwright package, explicitly install its matching
Chromium revision before running browser collectors or session probes. In an interactive shell,
with the guarded external data volume mounted and `MI_DATA_ROOT` set:

```sh
uv run mi ops prepare-dir "${PLAYWRIGHT_BROWSERS_PATH:-$MI_DATA_ROOT/playwright-browsers}"
PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$MI_DATA_ROOT/playwright-browsers}" \
  uv run playwright install chromium
uv run mi health
```

Use the same `PLAYWRIGHT_BROWSERS_PATH` for installation and execution; keep it on the guarded
external data root. An empty directory or a browser from an older Playwright revision is not
enough. `mi health` checks the installed driver's **Chromium headless shell** executable before querying Postgres;
a missing executable fails with exit 2 and names its exact path and install command (also for
`--json`, as a configuration error on stderr). `BrowserClient` raises `BrowserUnavailableError`
before launch with the same diagnostic. Neither path downloads browsers automatically.
Public headless launches require `chromium-headless-shell`; headed session launches require
full `chromium`. BrowserClient checks the binary for its launch mode, so a shell-only install
can serve public collectors. Health checks the default public headless mode; a healthy result
does not establish that headed session probes are installed. The install command above installs
both. The shell path comes from the installed Node driver's registry, rather than substituting
directory names in the headed path; this preserves platform and revision overrides.

Rendered HTML reads first wait for `load` for at most one second, then apply the configured
DOM settle delay. A load-state timeout is best-effort and still permits reading the page.
If `content()` races a site navigation, it gets at most three attempts, with up to 100 ms
between attempts. Navigation, settling, retries and challenge grace share the fetch timeout
budget. Retries never issue a new navigation; the site's own redirects remain authoritative.

DOM reads (including challenge polls) race the remaining deadline on Playwright's own event
loop. A suspended renderer RPC is interrupted; a successful result arriving after the deadline
is rejected too. Polls use the earlier of fetch expiry and challenge-grace expiry and never
start a read after the final polling sleep exhausts that budget; each poll that answers within
it is judged before the next sleep, and a poll that budget cuts ends the wait with the
challenge standing (see above). Only navigation-race errors are retried.
Other BrowserClient RPCs, including XHR bodies, user-agent evaluation, cookies and CDP
interception, use the same guard. The guard never passes a zero timeout to mean infinity.

Implementation tradeoffs: the sync API exposes no timeout on `content()` or `evaluate()`.
The adapter temporarily wraps the individual object's private `_sync` bridge, preserving
public argument/result mapping and running calls and lifecycle on their original thread,
including when that thread is a collector worker. It cancels a timed-out RPC without waiting
for the driver's cancellation acknowledgement, which can also stall. Pending cancellations
are released by normal driver teardown; no Playwright calls run in executor/timer threads.
These private interfaces must be checked when upgrading Playwright (the offline tests exercise
the installed sync dispatcher and the installed driver's executable registry).

Rate limiting and lazy startup precede the shared render/download budget. Startup has finite
launch attempts and per-call timeouts; a launch that times out is never retried (see "Browser
lifecycle bounds"). Creating the page has its own allowance, and the navigation's budget starts
once the page exists, so a slow window creation (headed, under memory pressure) cannot consume
it. A deadline error names the phase that ran out (`page`, `navigation`, `settle`, `content`,
`challenge`) and the time each phase took, e.g. `browser fetch deadline exceeded during
navigation (budget 30s; launch 2.1s, page 12.0s, navigation 30.0s)`. Page/context/browser
cleanup each gets its own finite request-timeout allowance, so teardown can finish after a fetch
expires; after a timed-out call the browser is presumed wedged and its process tree is killed
instead. Driver handshake and stop each have a separate 30-second watchdog: its timer may kill
only that driver's OS processes (Chromium's groups first, then the driver) to unblock the pipe;
it never invokes Playwright APIs. This trades browser reuse for bounded
failure recovery. Cleanup and first-launch overhead can therefore extend wall time beyond the
configured navigation budget; they cannot turn a blocked DOM read into an unlimited wait.

Browser HTTP downloads (including delegated public documents) and synchronous pinned-domain
callbacks share one absolute budget across final headers, bodies, redirects and retry waits.
The validated transport recomputes the remaining time before each socket read, partial write,
connection address attempt and TLS handshake. Pooled sockets consult the current request's
budget. The ordinary browser fallback and both domain-scoped TLS transports use this backend;
public-address pinning, TLS hostname checks and browser ownership of session cookies still
apply. These exchanges run on the caller's thread; no HTTP executor worker is abandoned on
timeout. Custom transports exposing an unguarded socket retain a joined body-read watchdog.

This bounds socket operations in sequential collector use, not strict end-to-end wall time:
synchronous DNS resolution, CPU decoding and contended library locks cannot be preempted by
this transport. Late DNS results are rejected before connecting, and late decoded bodies are
rejected before returning. Injected custom transports must enforce their own connect/header
deadlines; chunk and result checks alone cannot interrupt a blocking custom transport. The
HTTPCore sync stream and HTTPX pool-construction integration use private interfaces, which
must be checked on upgrades alongside the Playwright interfaces above.

These directories (`secrets/`, `tmp/`, `browser-tmp/`, `browser-tmp/downloads/`,
`browser-tmp/slots/`, `tmp/tls/`, `playwright-browsers/`) and the session files must not be symlinks: a symlink is refused before
anything is created, chmod-ed, read or written through it. Session files (and the cffi CA file)
are opened one path component at a time without following symlinks, so a directory swapped for a
symlink after the check makes the read or write fail instead of leaving the data root. Point
`PLAYWRIGHT_BROWSERS_PATH` at an install elsewhere explicitly instead of symlinking it.

## Sessions

```
mi collect login ft                      # visible browser; log in by hand, confirm in the terminal
mi collect import-session ft state.json  # or import a storage_state captured elsewhere
mi collect probe-sessions                # probe all premium sessions & send Telegram alerts if needed
mi collect probe-sessions -s wsj --no-send --json
```

A source's session is chosen by its host (`config.metadata.storage_state_path` overrides it, but
must stay inside the data root). Known auth-cookie lifespans are tracked via `AUTH_COOKIES` (`wsj`:
`sso`, `barrons`: `sso`, `ft`: `FTSession_s`, `sponsr`: `SESS`). A missing, unreadable or expired
(auth cookie) session is a `config:` error: the job is blocked and nothing is rendered anonymously.
Files older than 21 days without a known auth-cookie expiry only log a warning. The checked session
is handed to the browser as data: given a path, Playwright would read the file again, following
symlinks.

`mi collect probe-sessions` fetches one configured, known paywalled article per session. It has no
built-in article URLs: add verified subscriber article URLs to
`<MI_DATA_ROOT>/config/session_probes.yaml` (or pass `--url` for a one-off run). The tracked
template [`config/session_probes.example.yaml`](../config/session_probes.example.yaml) lists all
four keys, FT included (`ft: https://www.ft.com/content/<uuid>`); its URLs are shape-correct
placeholders that must be replaced with current subscriber articles checked by hand. Without a URL it
fails closed and alerts rather than navigating to a synthetic or unverified target. The probe
requires both a minimum extracted body length (`>= 800` chars) and the absence of paywall stub markers, and sends an owner
alert via the existing Telegram alert path (`TelegramSettings` + `BotAPI`) whenever an auth cookie
has `<= 3` days remaining or any probe fails.

## Browser lifecycle bounds

Every `BrowserClient` (web/RSS collectors, session probes, premium collection) launches Chromium
under hard bounds (`mi.collectors.browser_guard`). Playwright's driver launches Chromium
*detached*, in its own process group; when the driver is SIGKILLed, nothing kills that group and
Chromium is re-parented to launchd. That is how prod was left with about 51 Chromium processes
(1.26 GB) on 2026-11-18 after headed launches timed out under memory pressure.

| bound | setting (environment) | default |
| --- | --- | --- |
| no launch below a free-memory floor (macOS: free + inactive + speculative pages from `vm_stat`; Linux: `MemAvailable`), measured before the slot wait and again right before spawning | `MI_BROWSER_MIN_FREE_MB` (`0` disables) | `1024` |
| global cap of concurrent Chromium browsers across all processes sharing the data root (`flock` slots under `browser-tmp/slots/`; a slot whose process ended while its browser could not be confirmed gone stays taken until that browser is, see below) | `MI_BROWSER_MAX_CONCURRENT` | `1` |
| how long a launch waits for a free slot before giving up | `MI_BROWSER_SLOT_WAIT_SECONDS` | `120` |
| driver lifecycle step deadline (seconds; positive finite value) | `MI_BROWSER_DRIVER_DEADLINE_SECONDS` | `30` |
| one browser per process: a second client in the same process is refused while another's browser is alive | — | always |
| launch circuit breaker: after this many consecutive failed starts (driver or Chromium) of any process sharing the data root (the count is the file `browser-tmp/launch-breaker.json`, so a restarted worker keeps it; the native e-disclosure fetcher counts there too and starts at most once per run), launching is suspended (`BrowserLaunchSuspendedError`, nothing spawned, no profile or scratch directory) for the cooldown; then exactly one process makes one attempt, whose failure suspends again at once and whose success resets. A state that cannot be stored never lowers a process's own count | `MI_BROWSER_START_FAILURES` (`0` disables), `MI_BROWSER_START_COOLDOWN_SECONDS` | `3`, `600` |

If the driver handshake closes or its lifecycle deadline kills it, memory is checked again. A
reading below the floor classifies and logs the failure as memory pressure; it does not increment
the launch breaker. Other driver failures still count.

A preflight refusal is a `BrowserUnavailableError` (`BrowserMemoryPressureError`, `BrowserBusyError`)
before anything is spawned; a driver-start pressure refusal occurs after spawning. Probes report
the refusal message instead of a deadline, and premium RSS
full text skips the rest of the run. Chromium's process groups are found as the driver's
descendants, by a unique `--mi-browser-tag=…` switch each launch adds to Chromium's argv (Chromium
ignores it), and then as every member and descendant of the groups found (a helper Chromium starts
in a group of its own included). The marker still finds a Chromium whose driver died between
spawning it and answering `launch`, which launchd has already adopted. Nothing can start while the
tree is enumerated: the driver (the only process that launches a Chromium) is stopped first
(SIGSTOP), then each process found, until a fresh process table shows nothing new; only then is
everything killed. A launch in flight (even one a SIGTERM interrupts) therefore leaves its new
Chromium a child of the stopped driver, where the scan finds it. The process table, argv included,
is read from the kernel itself (libproc and `sysctl` on macOS, `/proc` on Linux: no `ps`, no fork;
`ps` is only its fallback), so no cleanup, the SIGTERM handler's included, depends on `ps` being
able to fork or answer under memory pressure, nor on the driver being alive: a Chromium whose
driver died is still found by its marker. The kernel's listing is used only if it reads this
process's own parent and group back correctly, so a misread one never picks what is signalled.
A listing counts only for what it could read. Under the same memory pressure the kernel can fail
to copy a live process's argv (`ENOMEM`/`EIO`); such a process is asked again (it may have been
exiting or mid-exec) and is otherwise listed with no command, never as one without the marker.
On Linux the same holds for an argv the kernel shows only in part, and for one its process has
blanked: Chromium zeroes its argv at startup while it rewrites its process title, so a read then
names no program at all. While such a process runs outside the recorded tree, no browser is
confirmed gone by a marker search (custody stays, below), and nothing is signalled on a guess. A
live process that cannot be read at all leaves no readable table (`ps`, which reads the same
kernel interfaces, would silently leave it out too).
Should no table be readable at all, the stopped driver's own children are still asked of the
kernel directly and their groups killed, so a launch in flight whose group no table has shown yet
still leaves no Chromium; only a driver that is still this process's child is asked. Chromium's
helpers (GPU, network, storage, renderers) share its group; only its crash handler
(`chrome_crashpad_handler`, and its `--monitor-self` twin) starts in a group of its own,
re-parented to launchd at birth (no ancestry scan reaches it, readable table or not), and it exits
by itself once no Chromium process is left (observed with Chrome for Testing 155 on macOS). The
groups are SIGKILLed with the driver:

- after a launch timeout (never retried: under memory pressure each retry adds a browser), and
  before retrying a launch that failed otherwise (retried only once the failed attempt's
  processes are confirmed gone: with no readable process table it is not retried);
- after any timed-out browser call (no graceful-close allowance is spent on a wedged browser);
- on every close where a graceful close left anything running (verified on the process table);
- when a client is dropped without `close()` (its finalizer hands the tree and its slot to the
  same custody as below, so the slot is not freed while that Chromium may still run);
- on SIGTERM (the handler is chained once at import, so a browser started on a worker thread is
  covered; it takes only reentrant locks, so it cannot deadlock on a critical section the main
  thread was in; it waits, bounded, until the trees are confirmed gone, and the default action
  still terminates);
- at interpreter exit; and, inside a heavy-work lifecycle, by the deadline watchdog, which
  also reaps them if the worker itself is SIGKILLed.

A browser whose processes cannot be listed right after its launch (no readable process table) is
closed unused: an unrecorded tree could not be found by a later cleanup. A close only frees the
browser's slot once the process table confirms the tree is gone. If something survives SIGKILL,
no process table can be read, or a process whose argv cannot be read may carry the browser's
marker, the tree stays in custody: its global slot stays held, it stays
registered for SIGTERM/exit and with the watchdog, and the process refuses to launch another
browser (`BrowserBusyError`) until a later launch attempt confirms it gone.

Custody outlives the process. The kernel drops a slot's lock when its process ends, even when that
process could not confirm its browser gone, and a browser can outlive it: one of a process
SIGKILLed outside a heavy-work lifecycle (no handler runs), or, should no process table be readable
at all (neither the kernel's nor `ps`'s), or should the argv of a live process stay unreadable,
through the bounded SIGTERM or exit cleanup (the default action still terminates), one whose
driver had already died (re-parented to launchd, so only its marker leads to it). So every launch
first
records its marker next to the slot (`slot-<n>.tree`), and the record is removed only when the slot
is released. Whoever takes that slot next (any process sharing the data root) kills whatever still
carries the marker, with its descendants and their groups, and uses the slot only once that is
confirmed gone (never while a process whose argv cannot be read may carry the marker); until then
the slot stays taken and the left-behind browser keeps counting against
the cap. Only the marker is trusted there, never a process or group id the ended process saw.

A caller's run deadline (`BrowserSettings.run_deadline`; premium collection passes its
`max_seconds` budget) bounds every phase of a fetch: host pacing is never slept past it, and the
slot wait, launch (including the Playwright driver's own start and handshake, whose watchdog kills
the driver once the run's time is up, even while it is still being spawned), page creation,
navigation, settle, content, challenge grace and download hops all stop at it with
`BrowserRunDeadlineError`, which returns nothing (a challenge the page or a download hop has
already answered with stays that challenge, see above); no destination check (`validate_url`,
below) starts once it is reached. Only teardown gets a short allowance past it: the page close;
then the context close, the browser close and the driver stop share one allowance (a close that
does not answer within it marks the browser wedged and its tree is killed instead); then the
process-tree kill. Inside a web visit the visit's remaining wall time (its budget, see
[web collection throughput](ops.md#web-collection-throughput-q10a-november-2026)) bounds the
same startup waits: pacing, the slot wait, confirming a failed launch attempt gone before a
retry, the driver start, each launch attempt and the context; when both apply, the earlier of
the two ends them.

A fetch given `validate_url` (premium RSS full text passes its article destination check: a public
address and the source's link filter) checks every hop of the page's own navigation, redirects
included, while Chromium holds it paused (DevTools `Fetch`): a rejected hop is failed before it is
sent and fails the fetch. Document downloads check each redirect hop before sending it. For a
premium fetch the check (its blocking DNS lookup included) runs on a helper thread and is
abandoned when the run's `max_seconds` is up, so a hanging resolver cannot hold the run past it
(the article stays owed; running out of time is not a failed attempt). Residual: Chromium
resolves the host again itself, so a check and Chromium can see different DNS answers.

Unmeasurable memory (an unknown platform) does not refuse a launch; it is logged. The interactive
`mi collect login` browser and the e-disclosure Playwright fetcher do not use `BrowserClient` and
are not covered by these bounds.

## Premium collection (night only, bounded)

The stored, authorized sessions can also collect premium text, per source and **off by
default**. Both forms share one policy block:

```yaml
enabled: false          # must be true to run
max_articles: 20        # premium article fetches per run
max_seconds: 900        # time allowance per run
min_session_days: 1     # skip when the auth cookie expires sooner
```

- **RSS items** (`premium_full_text` on a `license_class: premium` RSS source, in the owner feed
  YAML or `sources.config`): an item whose link is on a session host (`www.wsj.com`,
  `www.barrons.com`, `www.ft.com`, `sponsr.ru`) is read in one headed browser with that host's
  session, then stored as the document body (`meta.full_text_access = premium_session`). See the
  commented `wsj_markets_rss` example in `config/rss-feeds.example.yaml`: a shipped premium
  feed written out with the block (its `_rss` slug keeps `sync-rss` off the `wsj_markets` web
  source, which it protects rather than converting).
- **Barron's sections** (`premium_sections` on an `authenticated_manual`, `license_class: premium`
  web source whose URL is a section page; any other license is a config error): a bounded
  frontier crawl of the articles the section links, e.g.

  ```json
  {"access_mode": "authenticated_manual", "request_delay_seconds": 1.0,
   "extract": {"link_allow": ["https://www\\.barrons\\.com/articles/.+"]},
   "premium_sections": {"enabled": true, "max_articles": 20, "max_seconds": 900}}
  ```

  Only new articles count against `max_articles`; stored ones are never re-read. Pending links
  stay in the source's resume cursor (its `web_frontier` row; the `collector.web.frontier` events
  record counts only) for the next run. A paywall teaser is never stored as the article (it is a
  visit error: check the session).

Rules for both:

- **Night window only.** Premium sources are refused daytime light access. Ordinary feed polls
  retry owed RSS items in the night window. The owner's `mi collect premium-backfill` can
  queue a stored summary revision directly. A worker shares one allowance per source across
  its feed polls and deferred full-text jobs. The RSS allowance clock starts at its first
  session-gated premium request, not when the allowance is created; earlier unrelated work
  does not consume it.
- **Owed items are never stranded.** An item still owed a premium fetch (a bound was reached, the
  session or browser was unavailable, or a failure has retries left) keeps its feed entry on its
  stored document (`meta.premium_feed_item`). Every feed poll (`200`, `304`, or a feed request
  that fails) retries the owed items first, oldest first, whether or not the feed still lists
  them (a rotating feed cannot drop them), then processes the rest of the feed. While anything is owed the feed run also
  keeps no validators. A deferred job for such an item is never completed: skipped for this run
  (allowance, session, browser) or answered with a challenge, it is postponed to the next night
  window without spending one of its retries (`premium full text owed (...)`). Other failed
  attempts use the queue's normal backoff while article attempts remain. Deferred jobs skipped
  for these reasons count as skipped in the worker summary and do not cause a failing exit.
- **Bounded per run** by `max_articles` and `max_seconds`; reaching a bound is not an error.
  `max_seconds` is also the browser's run deadline (above): pacing, the slot wait, launch and
  navigation end at it, and a fetch cut by it stores nothing (the item stays owed; a section
  link stays pending). A section visit is also a bounded web visit: its wall time is the
  tighter of `max_seconds` and the visit budget (`MI_WEB_VISIT_*`, `visit_budget`), whose page
  and new-document limits apply as well, and a section link whose fetch that time cuts moves
  behind the rest of the frontier like any cut URL (cut twice in one crawl cycle, it fails for
  that cycle), so an article that hangs cannot hold the others back night after night. A
  challenge still shown when either limit ends its grace is no cut fetch: the section is
  blocked and an RSS source's session requests halt, as for any challenge (see above).
- **Skipped cleanly** when the session is missing, unreadable, expired, stale (no known expiry
  and older than 21 days) or expires within `min_session_days`: no browser is launched, the RSS
  summary is stored (`full_text_fallback_reason = premium_session_*`), a section visit returns
  `skipped` with a `collect.premium.skipped` event and leaves coverage untouched.
- A premium RSS item gets up to three failed fetches across runs
  (`meta.premium_full_text_attempts`). The full-text job then completes with the stored summary,
  at the next due slot if the last fetch triggered a challenge. A bot
  challenge also halts the source's premium fetches for the rest of the run (the summaries are
  still stored); counting it as an attempt of the challenged article keeps an owed article the
  publisher keeps refusing from taking the first fetch of every later run. The halt holds for
  the whole worker run: it is kept on the allowance the worker shares across the source's feed
  poll and deferred jobs, so no later job of that source makes a session request either (a job
  it postpones waits for the next night, as above, and no attempt of its article is counted). A
  challenge answering the feed request itself halts the source the same way, owed items
  included (other feed failures still retry them).
- Bodies stay in the guarded blob store under the data root and are marked
  `meta.license_class = premium`, `meta.full_text_access = premium_session`
  (`mi.core.redistribution`). The marker is the body's provenance: every later revision of the
  document keeps it, whatever refreshes it (e.g. the same source crawled as plain
  `authenticated_manual` after `premium_sections` was switched off), and so does a copy such a
  crawl of the same source stores under another row (a new link redirecting to the article, a
  page whose HTML changed but whose text did not): it is marked when that source already holds
  a premium body with the same text or the same canonical URL. Other sources are never matched
  (a public outlet republishing a text keeps its license). A plain crawl that first reads an
  article uses the source's ordinary access provenance.
- On 2026-11-27 the owner approved use of bodies collected through his stored premium sessions
  across MI, including paid model seats. The host1 host configuration sets
  `[redistribution].premium_bodies = "allow"`. That mode admits marked bodies to triage,
  annotation, extraction, API/MCP, search and briefs, the Russian feed for prod, and training
  exports under each consumer's regular eligibility rules. The code and other hosts default
  to `withhold`. An invalid policy value fails configuration validation at startup. In that mode, API/MCP document reads return the citation with
  `content: null` and `content_withheld: premium_body_withheld`, and the other distribution
  paths exclude the marked body. To restore withholding, render and install the host config
  with `premium_bodies = "withhold"` and restart the services. Existing provenance allows the
  readers and workers to apply the change immediately after restart. Telegram brief caches
  are scoped to the redistribution policy. Earlier deliveries and
  immutable export generations retain the content they already received.
- The nightly `mi db export` is a complete backup under the guarded roots. Collector logs,
  errors and events omit cookies and article text. Failed writes report the exception class,
  SQLSTATE, table and constraint, with traceback frames in the log. A deferred full-text
  write failure goes through the queue's normal retry path.

## Barron's probe timeout (2026-11-17/18): diagnosis and manual check

**Live observations (owner, host1; not reproduced here):** `probe-sessions` failed for `barrons`
on 11-17 and 11-18 with `browser fetch deadline exceeded`; `wsj`, probed right before it in the
same process, passed on 11-18 (DataDome 401 on 11-17). On 11-18 prod's headed launches timed out
under memory pressure. Neither the failing phase nor host1's free memory was recorded.

**Mocked evidence (`tests/collectors/test_probe_barrons_timeout.py`, offline):** that message
came from the bounded-RPC guard, not from Playwright's navigation timeout, and the old code
could not say which phase ran out. Two mechanisms fit the observations and both reproduce:

1. One 30-second budget covered page creation *and* navigation. A headed window that takes
   12 s to open plus a heavy article reaching DOMContentLoaded 20 s later failed with exactly
   `browser fetch deadline exceeded`, although each step was well within 30 s. Fixed: the
   navigation's budget starts once the page exists.
2. Barron's always launches right after WSJ's browser closes. When the driver is killed before
   it cleans up, WSJ's Chromium survives into Barron's launch on an already starved host. Fixed:
   close verifies and kills the whole tree before the next launch, plus the memory preflight and
   global cap above.

**Manual check on host1 (owner; inside the window or with the owner override).** It reads no
secrets and prints none (the probe output is redacted):

```sh
memory_pressure | tail -1                       # system-wide free percentage
vm_stat | head -6                               # free/inactive/speculative pages
pgrep -lf 'Chromium|chrome-headless-shell'      # expect nothing before the run
mi ops run-now collect.probe-sessions -s wsj -s barrons --no-send --json
pgrep -lf 'Chromium|chrome-headless-shell'      # expect nothing after the run
```

Read the `barrons` result's `reason`:

- `ok: true` — fixed on this host;
- `... deadline exceeded during page (...)` or a large `page` time — window creation is the slow
  part (memory pressure): raise `MI_BROWSER_MIN_FREE_MB` so the probe refuses cleanly instead;
- `... during navigation (...)` with a small `page` time — the article itself does not reach
  DOMContentLoaded in 30 s on this host; retry with `--url` on another Barron's article and
  compare with WSJ before changing any budget;
- `refusing to launch Chromium under memory pressure` — the preflight worked; free memory first;
- any Chromium left in the second `pgrep` — report it with the probe JSON (a bound was missed).

## TLS trust pins

```yaml
tls_trust:
  ca_bundle: russian_trusted_root_ca     # <data_root>/tls_ca/russian_trusted_root_ca.pem
  domains: [alfabank.ru, '*.alfabank.ru']
  fingerprints_sha256: ['D2:6D:...']     # must equal the SHA-256 of every certificate in the bundle
  provenance: where the CA came from
```

Verification stays on; the pinned CA is added for the listed domains only (a redirect off them
falls back to the public roots). The bundle must match its pins exactly (extra or swapped
certificates, symlinks and traversal fail closed) and `domains` must cover the source host.
Requires `verify_tls: true`. Every mode supports it: `public_http` through a domain-dispatching
httpx transport; `public_cffi` by sending only the HTTPS hops to listed domains through a second
impersonating session whose CA file is the public roots plus the bundle (one cookie jar for both);
browser modes on pinned hops (see above). Chromium is never given a certificate-error bypass.

## Telegram preview collection

Sources with `access_mode = "telegram_mtproto"` (or no explicit access mode) use the native
Telethon runner described below. Set `access_mode = "public_http"` for the paginated public
preview runner at `https://t.me/s/<channel>`; this requires no Telegram login. Both runners live
in `mi.collectors.telegram` and share the Q1a document writer (publication provenance, ingestion
and availability times, versioned revisions, story clusters, and synchronized chunks).
Preview collection never advances the native MTProto cursor or backfill checkpoint.
The first visit follows `before` links through historical pages with no page or document cap.
After a complete visit, an append-only `collector.telegram.completed` event stores the highest
message ID for that source/channel/preview URL. Later daily visits collect all newer pages and
revisit the last **20 message IDs**, ending at that completed frontier, for edits
(`post_id > high_id - 20`; an ID window, not 20 text posts or a time window). Edits older than that window require an explicit historical
recollection. Media-only pages above the boundary never stop pagination; their IDs also advance
the frontier after success. Older-page requests stop when their exclusive `before` cursor can
no longer contain IDs in the window. Overlapping posts are deduplicated by channel post ID.

Posts commit as they are stored; only the current page's document rows are loaded, and unchanged
content hashes are checked before blob writes. The completed frontier advances **only after all
eligible posts commit**, never from the largest stored document ID. A failed page or invalid
cursor records error coverage, retains committed pages, and leaves the old frontier intact so
retrying cannot skip missing older new posts. Coverage includes fetched pages and saved posts
from interrupted visits. Scheduler jobs remain idempotent per source and UTC day; failed jobs
can retry, while completed jobs wait for the next UTC day.

## Not ported

Automated credential login (`premium_session.automated_login`) and the MarketWatch headed-anonymous
fetch. Sessions are seeded by `login` / `import-session` and checked by `probe-sessions`.

## e-disclosure.ru collector & rule-based disclosure scoring (Q1d-edisclosure)

Mandatory Russian corporate disclosures (Bank of Russia Regulation 714-P) from Interfax
`e-disclosure.ru` are collected and scored deterministically in MI via `mi.edisclosure`:

```sh
mi collect edisclosure --days 7                          # polite collection + rule scoring
mi collect edisclosure --ticker SBER --since 2026-07-01  # targeted ticker / date window
mi collect score-disclosures                             # re-score stored disclosure documents
mi collect diagnose-edisclosure <file-or-dir>            # diagnose *_blocked_*.html / *_no_table_*.html
```

### Diagnosis of `*_blocked_*.html` and `*_no_table_*.html` failures

1. **Challenge interstitials (`*_blocked_*.html`)**:
   - `servicepipe` in front of `e-disclosure.ru` redirects untrusted or high-rate sessions to
     `/xpvnsulc/?back_location=...` serving a rotated-image CAPTCHA (`sp_rotated_captcha`,
     `id="captcha_root"`, `"Разверните картинку горизонтально"`, `"а не с ботом"`) or a `403
     Forbidden` shell carrying `id="REQUEST-IP"`.
   - `mi.collectors.challenge.detect_bot_challenge` and `mi.edisclosure.parsing.detect_interstitial`
     detect both the redirect URL and the DOM/CSS signatures.
   - **Stop-on-challenge**: `collect_edisclosure` halts immediately on the first challenge page
     (warmup page, company page, or event detail page). It never attempts to solve, click through,
     wait out, or bypass a CAPTCHA, and never continues hammering remaining tickers after a block.
2. **Missing table / selector drift (`*_no_table_*.html`)**:
   - The legacy parser required `table.zebra.noBorderTbl`. When a page returned without challenge
     markers and without that exact CSS selector (either because navigation had not settled or CSS
     classes drifted on the 714-P table), it was classified as `no_table`.
   - `mi.edisclosure.parsing.parse_company_page` waits for `domcontentloaded` + settle delay, checks
     the legacy selector first, and falls back to any table carrying 714-P headers (`Дата события`,
     `Дата публикации`, `Событие`) or `/portal/event.aspx?EventId=` links. True table-less pages are
     still counted as `no_table` errors.
3. **Polite pacing, dual-class deduplication, and guarded data root**:
   - Requests use configurable base delay + random uniform jitter (`--delay 2.0 --jitter 1.5`).
   - Dual-class MOEX shares sharing an `EmitentId` (e.g. `SBER`/`SBERP` → `3043`) fetch the company
     and event pages once per `EmitentId` / `EventId` while writing distinct per-ticker
     `disclosure_scores` rows.
   - All blobs (`MI_DATA_ROOT/blobs/sha256/...`), browser scratch (`MI_DATA_ROOT/browser/`), and
     unparsed diagnostic captures (`MI_DATA_ROOT/edisclosure/unparsed/{date}_{status}_{ticker}.html`)
     live strictly under the guarded `MI_DATA_ROOT`.

## Telegram channels (Q1c-telethon)

Public Telegram channels (`sources.source_type = "telegram"`, channel handle from `config.channel`
and/or `https://t.me/s/<channel>` / `https://t.me/<channel>`) are collected by `collect.telegram`
(`mi collect telegram`, or queued daily by `mi collect schedule` and drained by `mi collect work`):

- **Dedicated secondary user account**: never use the owner's main Telegram account or a bot
  account. Enroll interactively on `host1`:
  ```sh
  MI_TELEGRAM_API_ID=<id> MI_TELEGRAM_API_HASH=<hash> mi collect telegram-login
  ```
  The command requires explicit secondary-account confirmation, prompts for phone, login code, and
  optional 2FA password with hidden input, verifies via `get_me()` that the account is a non-bot
  user account (and not `MI_TELEGRAM_MAIN_USER_ID`), and never logs secrets.
- **Session storage and `fcntl` lock**: the session is stored only at
  `<MI_DATA_ROOT>/secrets/telegram_collector_session.json` (`0600` in `0700` `secrets/`) using
  `check_not_escaping` and `open_dir_nofollow` (`O_NOFOLLOW | O_NONBLOCK`, `S_ISREG`), matching
  `mi.collectors.sessions`. While logging in or collecting, the process holds an exclusive
  non-blocking `fcntl.flock` (`LOCK_EX | LOCK_NB`) on
  `<MI_DATA_ROOT>/secrets/telegram_collector.lock`.
- **Cursor, backfill, jitter, and Q1a contract**: per-channel state lives in
  `telegram_channel_state`. Initial backfill is capped at 365 days by default and configurable
  (`config.backfill_days`, `--backfill-days`, or `MI_TELEGRAM_BACKFILL_DAYS`, `1..365`). Subsequent
  runs resume from `last_message_id`, sleep a 2–5 second random jitter between pages, and persist
  posts (`published_at`, `edited_at` from `edit_date`, `forward_origin_at` +
  `meta.forward_origin`, and `meta.views`) through Q1a's document/chunk/time/revision and
  `story_cluster_id` contract. The configured publication cutoff also applies on later polls,
  including the edit lookback and HTTP fallback.
- **FloodWait and stop states**: `FloodWaitError` persists `flood_wait_until` in
  `telegram_channel_state` and emits `collector.telegram.flood_wait`; neither `mi collect telegram`
  nor `mi collect work` retries before the Telegram-provided deadline. Auth and ban errors set
  explicit stop states (`auth_error` / `banned`), emit a critical `collector.telegram.alert` event,
  block the queued job, and never retry-loop. Re-running `mi collect telegram-login` clears
  `auth_error` states.
- **`t.me/s/` fallback**: setting `config.access_mode = "public_http"` on a Telegram source uses
  the `https://t.me/s/<channel>` web preview parser without requiring a Telethon session.
  Preview posts are stored without advancing MTProto cursors or backfill checkpoints: the capped
  preview cannot prove that intervening posts were fetched. MTProto recovery resumes from its
  last checkpoint and deduplicates posts already stored by the preview.

## Source recovery and polite diagnosis (Q8b)

`mi collect diagnose <source>` performs a read-only anonymous probe; it never ingests a
production document or reads premium session files. It uses the existing public transport,
URL destination checks, challenge detector, RSS/Atom/link parsers and Q1e paywall detector.

```sh
export UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache
# Use the installed, guarded external MI_DATA_ROOT and configured MI_PG_DSN.
uv run mi collect diagnose cbr_analytics --json
uv run mi collect diagnose unknown-source --url https://publisher.example/research --json
# An explicitly identified public feed, sitemap or API can be checked in the same budget:
uv run mi collect diagnose source-slug --candidate https://publisher.example/feed.xml --json
uv run mi collect recover-sources                       # inclusive health/legacy scope, read-only
uv run mi collect recover-sources --source cbr_analytics --apply
```

The probe checks robots.txt before content on every origin, waits at least five seconds
between requests to a host (longer when robots specifies a crawl delay), and makes at most
ten wire attempts per source, including robots, redirects and failed attempts. There are
no retries. A challenge, HTTP 403 or HTTP 429 stops the investigation immediately. No
CAPTCHA solving, browser rendering, impersonation or alternate route attempts after a
challenge are performed. Robots denial, non-policy HTML or unavailable robots fails closed.
A 404/410 robots response permits probing. A sequential `Diagnoser` also preserves host
pacing across source slugs. Bounded follow-ups carry their previous requests and elapsed
probe time, and refuse to continue a challenged or rate-limited investigation.

Results use `url_moved`, `feed_or_sitemap_available`, `api_available`, `layout_changed`,
`bot_wall`, `auth_required`, `timeout/pagination`, or `dead`. Read the reason: `dead` can
mean that robots denied access or a URL/configuration is absent, rather than a claim that
the publisher has closed. A sitemap discovery is a candidate until its publication scope
has been checked; country, product and corporate sitemaps must not replace research feeds
merely because they return 200. Public HTML with eligible links still requires fixture
review before a recovery decision.

Sanitized receipts and structural samples go only to
`$MI_DATA_ROOT/diagnose/<slug>/<UTC timestamp>/`; `--no-record` suppresses writing. The
external data-root guard applies before probing. Receipts contain public URLs, request
counts, statuses, timestamps, byte counts and body hashes. Samples remove scripts, forms,
cookies and response headers, trim feed entries and retain public discovery structure.
They are untrusted publisher data. Never copy session files, credentials, cookies or full
premium article bodies into fixtures or reports.

`recover-sources` lists the union of legacy names and every source with non-ok coverage,
no successful collection, or zero yield in the `mi health` window. Disabled sources are
included; absent legacy rows are explicit. `--apply` writes only the reviewed checked-in
catalogue decisions. It keeps source IDs, documents and coverage intact, preserves prior
URL/configuration/enabled state in `config.recovery_history`, appends notes and an existing
`events` row, and is idempotent. Disabled decisions include a reason and recheck date.
Needs-owner decisions explicitly disable collection until the unresolved scope, URL or access question is resolved. A later legacy import preserves reviewed
recovery routes, disables and history. A URL move never rebinds the previous origin's custom
headers or session-file override to the new host. This uses existing JSONB/events and adds
no schema migration or collector kind. Following the 2026-11-15 Q0b cutover to canonical
`host1` (retiring the `host2` `/Volumes/mi-interim` interim), applying the final reviewed
catalogue (`139 recovered / 50 disabled / 76 needs-owner`) is a post-merge deployment step
executed by the owner's operator on `host1` through the guarded reconciliation harness,
admitting the initial `d6cadf5` applied state and verifying all 265 source IDs, all 25,916
documents, preserved `recovery_history`, `events`, and idempotent reapplication. Checked-in
probe evidence preserves Generation 1 (`tests/fixtures/source_recovery/diagnoses.json`)
byte-for-byte while Generation 2 (`tests/fixtures/source_recovery/diagnoses-gen2.json`)
marks the 34 timing-affected Generation-1 receipts superseded; `audit_live.py` exits `0` on
current active evidence and exits `1` with `--original` on Generation 1.

Recovered web/sitemap sources can set `crawl_budget_seconds`,
`extract.max_catalog_pages`, `extract.catalog_link_selector`,
`extract.pagination_selector` and `extract.sitemap_allow`. Selectors and regexes fail closed.
Sitemap index navigation stays on the same origin and uses `sitemap_allow` independently
of article `link_allow`. Pagination follows selected same-origin links and deduplicates
cycles. Budget checks run before fetches, and an in-flight request, with its backoff, pacing
and browser startup, is cut at the visit's wall-time limit. A cut URL moves to the back of the
frontier and is retried there; cut twice in one crawl cycle, it is recorded as a failed URL and
rediscovered next cycle. A sitemap index keeps no validators, so its children are re-read every
cycle. Nor does the catalogue of a source with `crawl_budget_seconds` (an HTML page, a URL set
or a paginated listing): an unchanged catalogue cannot hide what its later pages or the article
pages it links gained, because every cycle reads them all in full; documents stay conditional
GETs.
At a time/page boundary or a
night-window cutoff the existing web collector records its pending frontier in the source's
`web_frontier` row (the append-only `collector.web.frontier` events keep counts only, so URL
credentials never enter the log). The next scheduler visit
resumes it instead of repeatedly fetching an already completed prefix. Incomplete parent
validators are not saved; document identity, validators and revisions remain with the
existing writer. A configuration fingerprint change restarts discovery (the row is
overwritten; the count events remain). Once the frontier completes, the next visit starts at the catalogue to
find new material. There is no lifetime document cap.

For FT/WSJ access, keep using Q1e's `login`, `import-session` and `probe-sessions` commands.
A public feed proves metadata discovery, not premium full-body access. An anonymous
challenge does not establish whether a premium session is healthy. Recheck with a configured
known subscriber article through `mi collect probe-sessions -s ft --no-send --json` or
`-s wsj` only in a seat authorized to access the session. Do not navigate past a robots
restriction or challenge in order to test a session. See
[source recovery evidence and decisions](source-recovery-2026-11.md).

A recovered RSS section may set `extract.item_link_allow` / `item_link_deny`; these filter
feed entries themselves even when full-text fetching is off. They are independent of the
existing article-fetch `link_allow` filter. A publisher-wide feed must have an observed,
fixture-tested section scope before replacing a narrower source.
Public `t.me/s/<channel>` rows imported as `web` are routed to the existing Q1c
`telegram` preview collector after recorded identity/date/message fixtures verify the
channel. This uses `public_http`, never a session, and retains the existing Q1c pagination,
completed frontier, edit handling and document writer. Enable the existing Telegram kind
through the host's ops configuration when adopting these routes; no new collector kind is
added. A missing channel URL/configuration is an owner item, not a guessed handle.
