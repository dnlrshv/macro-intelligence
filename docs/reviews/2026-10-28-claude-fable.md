# Review: market-intelligence design + plan (Claude Fable, 2026-10-28)

The orchestrator condensed this review from the agent's output. The full findings are in
[../03-plan-review-synthesis.md](../03-plan-review-synthesis.md).

## 1. Design flaws
1. **Postgres data dir on a USB drive.** Transient disconnects make Postgres PANIC on
   fsync failure. Sleep/wake re-enumeration is another risk. A non-APFS filesystem would
   corrupt the data dir.
   - Sizing: metadata for 25k docs and 60k chunks is about 1–2 GB; it stays under 20 GB
     even with the backfill.
   - Fix: put PGDATA on mi-fast, blobs, weights and exports on ARCHIVE, and run a nightly
     pg_dump to ARCHIVE.
   - If PGDATA has to be on ARCHIVE: require APFS and use a launchd `KeepAlive.PathState`
     mount guard. Don't use Docker Desktop.
2. **Subscription CLIs as the base extraction layer repeat the failure that killed the old
   system.** That failure was the keychain/GUI-domain dependency. CLIs also hit 5-hour
   windows, give no JSON guarantee, and run into consumer-terms problems.
   - Alternative: an API-first design using batch endpoints. Triage would cost cents a day;
     strong extraction on about 30% of docs about $1–2/day; a 100k-doc backfill about
     $500–1,500 one-off.
   - Keep the CLIs as opportunistic overflow. Use local Qwen on the December Mac for triage.
3. **Direction scoring needs a base-rate adjustment.** A permabull scores 0.70 "right" on
   equities. Re-labelling calls as "early" at 2× or 3× the horizon makes every call
   "early", so those checks should stay diagnostic only.
4. **Metric C (deviation from corpus consensus) is circular.** It shifts as sources are
   added. Use vintage-stamped external consensus instead: SPF, ECB SPF, FOMC SEP, IMF WEO,
   OIS, FX forwards.
5. **Metric B has no defined position for level, range and count forecasts.** Quote
   conventions also flip the sign silently.
   - Keep `sign_convention`, `proxy_instrument` and `quote_direction` in a reviewed YAML
     target registry.
   - In v1, compute B only for direction and level calls.
6. **The eval gate is self-referential.** Claude both labels and competes, and the sample
   is about 12 docs per cell.
   - Have two models label, and the owner adjudicate only where they disagree.
   - Score each field, and report Wilson intervals.
7. **The phase order delays proof of value.**
   - First, import the 25k raw docs and run the existing IMAP collector.
   - Next, run extraction on the archive, plus about 200 anchor outlook PDFs.
   - Port the `public_http` sources after that, and Playwright, cffi and authenticated
     sources last.
8. **Single stocks in v1** carry about half of Phase 3's complexity for the lowest-value
   slice. Defer them.

## 2. Risks
Ranked by impact × likelihood:
1. Hindsight leakage from retrospective mentions. Require `made_at ≥ published_at − X`,
   unless the forecast is flagged retrospective.
2. Media selection bias in sightings. Weight primary sources higher and show `n_primary`.
3. ARCHIVE is the only copy.
4. IB Gateway auth and 2FA friction. Use IBC, or defer IBKR.
5. Ambiguous resolution timestamps. Resolve at the next session open, using first-print
   vintages.
6. Account lockouts on paid sessions. Prefer email digests.
7. Extraction drift between the backfill and live runs. Store prompt hash, model and raw
   JSON, and re-run a fixed probe set periodically.
8. Leaderboard multiple comparisons. Apply a minimum n per cell and show rank intervals.
9. yt-dlp ToS and Whisper throughput.
10. Telegram bot cost blow-up. Add a daily cap and cached briefs.

## 3. Cheap now
UUIDv7 and ULID keys, sha256 blob IDs, three timestamps per document, a deterministic
forecast key, an extraction-runs table keeping raw JSON and versions, an append-only events
table, input snapshots for resolutions, `user_id` on preferences only, a target registry
YAML, `license_class` per source, an OpenAPI `/v1` contract that the MCP layer generates
from, nightly Parquet exports, and sources stored as a table instead of a 6k-line YAML.

## 4. Enhancements
Institutional forecasters (IMF WEO, OECD EO, FOMC SEP, ECB/SNB projections, SPF) loaded from
day one, the market treated as a forecaster, calibration/Brier scores, stance-change alerts,
brief diff mode, and release-calendar pre-notes.

## 5. Cut or defer
Single stocks, OpenFIGI, ratings, delisting handling; the Playwright, cffi and premium
ports; audio, X and global Telegram; 10 adapters (start with 1 API + 1 CLI); the quota
ledger; MAE and "early" labels in ranking; 6 dashboard pages (start with leaderboard +
health); the coverage matrix (start with a per-source table).
