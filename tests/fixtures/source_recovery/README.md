# Q8b recorded public discovery evidence

The 2026-11-15 builder probed the union of all 265 unvisited runtime sources and the 19
legacy names. All legacy names were present. `runtime-scope.json` lists the sources
in that scope, without their live status; `diagnoses.json` retains every source's cumulative request receipts,
including robots, redirects, failed attempts and bounded follow-ups.

`recorded/` contains sanitized and minimized public discovery samples for every recovered
adapter. HTML retains selected links, title, or two brief public Telegram messages with
identity/date structure. XML retains a few relevant entries; RSS retains at most three brief
entries. Scripts, forms, cookies, request headers, media URLs and premium session contents
are absent. Fixtures are untrusted publisher data. Original response byte counts and SHA-256
hashes remain in the receipts. Minimization never changes request timestamps/statuses.

`synthetic/` contains clearly synthetic protocol fixtures for mocked tests. No tests fetch
publishers. Recovered feed routes store feed text/metadata; premium body/session health was
not tested. Telegram routes use the existing public Q1c preview collector.

## Evidence generations and strict pacing audit

The original HTTP client's delay clock began before request preparation/observation, which
allowed variable overhead to shorten a later interval. Generation-1 pre-send timestamps in
`diagnoses.json` (immutable SHA-256 `fc83bc56d6ea6b1fdc934c34de27eed447c7d8b49299ff751f681bd4f998e17a`)
include one 4.911595s Brookings interval and 35 sub-millisecond short intervals across 32 hosts
and 34 sources (33 sources with internal sub-5s intervals plus `ft_opinion`, whose initial
`/robots.txt` probe on `www.ft.com` followed `ft_lex[1]` by `4.999749s`). Those original records
are retained byte-for-byte; they have not been rounded, removed or rewritten.

The transport now waits from response completion and observes immediately before send.
`test_host_delay_cannot_be_shortened_by_variable_request_preparation_overhead` fails on the
previous implementation and passes on the repair. Under the 2026-11-15 owner ruling (historical
pacing not waived), only the 34 affected sources across those 32 hosts were re-probed in a new
evidence generation (`diagnoses-gen2.json`, 127 wire attempts, `<= 10` per source, starting with
`/robots.txt`, stopping at first challenge/403/429, minimum host interval `5.035857s`). The
remaining 231 compliant generation-1 receipts (including 8 sources on shared hosts whose internal
and cross-source gaps were all `>= 5.000367s`) were not re-contacted. `diagnoses-gen2.json`
explicitly marks the 34 prior receipts as `status = "superseded"` with per-source budget
justifications. Zero source classifications or recovery decisions changed.

`audit_live.py` audits the current active 265-source evidence set by default (exit `0`, 792 active
requests, minimum host interval `5.000010s`, zero sub-5s findings) and retains the honest original
generation-1 failure via `--original` / `--generation 1` (exit `1`, 36 findings):

```sh
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run --no-sync python tests/fixtures/source_recovery/audit_live.py
# Exit 0: current active evidence (generation 2 superseding the 34 affected generation-1 receipts).
UV_CACHE_DIR=/Users/me/alos-buildup/uv-cache uv run --no-sync python tests/fixtures/source_recovery/audit_live.py --original
# Exit 1: immutable generation-1 historical timing exceptions (36 findings), printed as sanitized JSON.
```

`test_strict_historical_audit_retains_and_reports_original_timing_exceptions` and
`test_current_evidence_generation_supersedes_timing_exceptions_and_passes_strict_audit` in
`tests/collectors/test_recovery_adapters.py` verify both the retained generation-1 failure and the
compliant generation-2 supersession.

## Offline publication audit (P1 fix round 1)

`web-publication-audit.json` independently reviews all 98 previously recovered web routes.
Every retained discovery link is classified as an individual publication destination or an
excluded navigation/non-publication/out-of-scope destination. Seven routes lacking verified
publication discovery are quarantined. Original discovery fixtures and receipts are retained.
The manifest records discovery evidence, not a successful live article-body fetch.

`test_recovery_publications.py` feeds the recorded discovery into the actual WebCollector,
using clearly synthetic publication leaf bodies and negative navigation controls. It checks
fetched/stored publication identities, text and zero navigation documents in a scratch DB.
Capture/scope mutation checks must fail those same assertions; they cannot pass merely by
extracting the expected links. No network tests or new source probes are used.

## Ruffer correction and independent negative oracle (P1 fix round 2)

The Ruffer audit now retains only the recorded dated November 2026 Green Line issue.
“All articles” and all six undated immediate series/category children are excluded with
recorded labels and reasons. The catalogue keeps its original three hub expectations as
`historical_expected_links`; the original discovery fixture and request receipts are unchanged.
All 91 retained web routes were re-reviewed offline (589 former approvals, 582 retained
publication destinations); no further navigation misclassification was identified.

The tests derive navigation from the actual recorded All articles label and parent/child
paths independently of the manifest. The dedicated Ruffer DB crawl never assigns synthetic
article bodies from manifest approvals: navigation responses reuse recorded anchors and
include a reachable synthetic PDF. The production start stores only the recorded dated
issue and fetches none of the seven controls. A mocked navigation starting root must collect
both the issue and reachable report, storing no navigation. Scope/capture mutations must
fail the same assertions. These synthetic responses establish traversal/storage behavior,
not live publication body availability.
