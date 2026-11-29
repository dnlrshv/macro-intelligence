# Telegram full-history backfill over `t.me/s` (no account)

Owner decision 2026-11-27: bulk collection of public channels is OK, from the **public web
preview with no Telegram account**, for the **full history** (no 365-day cap). The walk pages
`https://t.me/s/<channel>?before=<id>` back from the newest post to the channel's first, about
20 posts per page, storing each text post as a document. It is a manual, foreground job; nothing
schedules it.

Code: `mi.collectors.telegram.history` (walk, checkpoints, source rows),
`mi.collectors.telegram.tme_preview` (the one `t.me/s` parser, shared with the daily preview
collector and the MTProto collector's `t.me/s` fallback).

## Sources

The walk writes into its own `tgp_<channel>` sources (`source_type = telegram`,
`access_mode = public_http`, `config.collector_kind = telegram_history`). That collector kind is
not a scheduler kind, so `mi collect schedule` never enqueues them, even with
`MI_COLLECT_ENABLE_TELEGRAM=1`, and `mi collect telegram` without `--source` skips them.
Existing `tg_*` rows (for example `tg_markettwits`, collected by the web collector) are not
touched; a post seen by both is two documents in two sources, grouped by the story clusters.

```sh
.venv/bin/mi collect telegram-history-sources            # the built-in list below (idempotent)
.venv/bin/mi collect telegram-history-sources --channel some_channel [--slug tgp_x] [--name ...] [--tier 3]
```

A rerun only writes `tgp_` slugs, and an existing row only while it still has
`collector_kind: telegram_history`. A row you handed over (below), any `tg_*` row and any
non-telegram row are reported as `protected` and left alone (exit status 1). `--force` lifts the
first two rules for telegram rows only, for example to take a handed-over channel back.

| Slug | Channel | Header title (checked 2026-11-27) | Newest id then |
|---|---|---|---|
| `tgp_markettwits` | `markettwits` | MarketTwits | 395009 |
| `tgp_interfaxonline` | `interfaxonline` | Интерфакс | 82201 |
| `tgp_rbc_news` | `rbc_news` | РБК. Новости. Главное | 161542 |
| `tgp_prime1` | `prime1` | ПРАЙМ | 192264 |
| `tgp_tass_agency` | `tass_agency` | ТАСС | 407817 |
| `tgp_bbbreaking` | `bbbreaking` | Раньше всех. Ну почти. | 243275 |

## Running

```sh
(
  set -eu
  . "$E"   # the service environment, as for the other collector commands
  .venv/bin/mi collect telegram-history tgp_markettwits                 # inside the night window
  .venv/bin/mi ops run-now collect.telegram-history tgp_markettwits     # any time (owner override)
)
```

Options: `--delay S` (default 2.0), `--jitter S` (default 3.0: each wait is `delay + U(0, jitter)`,
so 2–5 s between pages), `--max-pages N` (stop after N pages, resumable), `--restart` (forget the
checkpoint and walk again from the newest post; stored documents stay and dedupe as unchanged),
`--json` (summary only). Every page prints one progress line:

```
tgp_markettwits: page=12 posts=20 media_only=0 new=240 updated=0 unchanged=0 cursor=394750 oldest=394750@2026-11-24T08:01:12+00:00
```

`cursor` is the `before` id of the next older page and `oldest` the oldest post on the page with
its time, so the date reached is visible. Exit status 1 means a stop that needs a look (below).

The walk is heavy work under the host window: plain `mi collect telegram-history` runs only
inside `[window]` and checkpoints at its end ("deferred to next window"); `mi ops run-now` runs
it once outside the window. Run **one channel at a time**: pacing is per process, so parallel
walks multiply the request rate to `t.me`. A second walk of the same source refuses to start.

## Pacing, failures, resume

- Requests go through `PoliteClient` (2–5 s from the end of one response to the next request)
  with client retries off: every attempt is one wire request, and the walk owns retrying.
- A failed page is retried after 60 s, then 120 s; the third consecutive failure stops the walk
  (`http_failures`). A 429/503 with `Retry-After` waits what Telegram asks (at least the
  backoff); an ask longer than 15 minutes stops the walk instead (`rate_limited`).
- A bot-challenge page stops it at once (`bot_challenge`). Wait before resuming.
- A page whose older-page cursor does not move below the current one, a redirect off `/s/`, a
  page without the channel preview, or an empty page mid-walk stops it (`feed_error`).
- Any other exception (database, disk, a parser bug) is recorded as `history error: ...`
  (`status = error`) and re-raised.
- The walk holds a per-source advisory lock and re-checks it before every request. If its lock
  connection drops (which would let a second walker in) it stops with `history error:
  HistoryLockLost` rather than continuing unguarded.
- After every page whose posts have committed, the cursor is saved. Ctrl-C, a crash, a
  `SIGKILL` or the window's end lose at most the page in flight; rerunning the same command
  continues from the saved cursor, not from the newest post.

### When is history complete?

A page without an older-page link is the channel's first page, or a page whose link is missing
(a markup change, a throttled answer). The walk never takes the page's word for it. It stores
the page, saves its lowest id as the cursor, and requests `?before=<that id>`. Below a
channel's first post `t.me/s` serves the channel header with no posts and no pagination; only
that answer records completion. Older posts, an older-page link, or no preview at all stop the
walk with `feed_error`, and nothing is marked complete. The same holds for an empty page met
when resuming: the walk checks the page holding the stored post (`?before=<cursor+1>`), and
completes only if nothing older exists. Completion and the daily collector's frontier commit in
one transaction.

State is one `telegram_channel_state` row per source (no new migration):

| Column | Meaning for the walk |
|---|---|
| `backfill_floor_id` | `before` id of the next page to fetch (resume point) |
| `last_message_id` | newest post id the walk has seen (its starting point) |
| `backfill_completed_at` | set when the first post's page committed; `NULL` until then |
| `status` / `stop_reason` | `ok` / `history completed`, `history page_limit`, `history interrupted: KeyboardInterrupt`; `error` / `history bot_challenge: ...`, `history http_failures: ...`, `history rate_limited: ...`, `history feed_error: ...`, `history error: ...` |

Check progress read-only:

```sql
SELECT s.slug, t.backfill_floor_id, t.last_message_id, t.backfill_completed_at,
       t.status, t.stop_reason, t.updated_at
FROM telegram_channel_state t JOIN sources s ON s.id = t.source_id
WHERE s.slug LIKE 'tgp\_%' ORDER BY s.slug;
```

Each run also records `source_coverage` and an `events` row of kind `collector.telegram.history`
(pages, new/updated/unchanged, media-only count, stop). On completion it records the preview
frontier (`collector.telegram.completed`). To hand a completed channel to the daily preview
collector, remove the `collector_kind` key from its `config` (and enable the telegram kind): it
then walks only from the newest post down to that frontier (plus its 20-id edit window), never
the whole history again, and `telegram-history-sources` reruns leave the row alone. The daily
collector ends a visit on a page with only a newer-page link only where its lookback is reached;
elsewhere that page is an error and its frontier does not advance.

## Expected volumes

About 20 posts per page; at 2–5 s per page plus the response itself, about 4 s per page.

| Channel | Posts (estimate) | First post | Pages | Time at ~4 s/page |
|---|---|---|---|---|
| MarketTwits | ~395K | 2017-11-09 | ~19.8K | ~22 h |
| TASS | ~408K | 2016 | ~20.4K | ~23 h |
| PRIME | ~192K | 2019-07 | ~9.6K | ~11 h |
| RBC | ~162K | 2016-10 | ~8.1K | ~9 h |
| Interfax | ~82K | 2017-10 | ~4.1K | ~5 h |
| bbbreaking | ≤243K ids | – | ≤12.2K | ≤14 h |

The five sized channels are about 60K requests, 2–3 days of continuous walking (several nights
if left to the window). Ids are not post counts (deleted posts leave gaps), so these are upper
bounds.

## What is stored

Each text post becomes a `documents` row (`doc_type = post`, `url = https://t.me/<channel>/<id>`,
`meta.external_id = <id>`), deduplicated per source and post id with revisions on text changes.
From the preview page:

- `published_at`: the post's `time[datetime]` (UTC, second precision), confidence `high`.
- `meta.edited = true` when the post shows "edited". The preview has no edit time, so
  `edited_at` is not set from it.
- `meta.forward_origin`: `from_name`, and when linked `from_url`, `from_channel`, `channel_post`.
  No forward time (the preview does not show it).
- `meta.links`: outbound links of the text and its link preview (hashtag search links dropped).
- `meta.views` (integer, "1.2K" -> 1200, "3.4M" -> 3400000) and `meta.views_raw` ("1.2K"). Views
  are a snapshot at collection time, not at publication.
- `meta.reply_to_id` (same-channel reply) and `meta.reply_to_url`; the quoted reply is not part of
  the text.
- `meta.media`: `photo`, `video`, `album`, `document`, `voice`, `poll`, ... when the post has them.

**Media-only posts** (no caption) are counted (`media_only` in progress, summary and the run
event) but not stored. An empty-text document would share its rendered blob and story-cluster
signature with every other uncaptioned post, so they would cluster together and pollute
retrieval and annotation; they carry no text to grade.

## Point in time

Backfilled rows have `backfill = true` (column and `meta.backfill`). For them `published_at` is
the original Telegram post time, while `first_seen_at` / `ingested_at` / `available_at` are the
time the page was stored by this walk (2026-11 or later), never earlier. Point-in-time queries on
`available_at` are therefore correct as they stand: a 2018 post backfilled in 2026 was not
available in 2018. Research that wants to treat post time as availability time (event studies on
historical Telegram posts) must do so explicitly and filter `backfill = true` itself, accepting
that edits are only visible as of collection.

**Edited posts.** The stored text is the post's *current* version as of the walk, while
`published_at` is the original post time. For backfilled documents `edited_at` is empty: the
preview shows no edit time, and `meta.edited = true` is the only signal that the text changed
after publication (when, and from what, is unknown). Studies that use post time as the
information time must flag or drop `meta.edited` posts, since their text may include later
corrections or updates.
