# Frozen evaluation: task-level analysis

Source: `tasks.csv`, the per-episode verifier JSON and captured OpenCode traces under `artifacts/eval-20261202a` and `artifacts/eval-20261202b`. These are descriptive observations from one checkpoint and one training run.

## Outcome groups

- Both passed (6): `courier-zones--fuel-rate-change`, `gpx-tracks--degrees`, `hike-elevation--descent-counted-as-ascent`, `iban-check--spaces-and-lowercase`, `polite-crawler--news-delay`, `ski-rental--child-age`.
- Both failed (20): `ascii-table--header-width`, `blood-bank--rh-negative`, `expense-rules--new-rule`, `geofences--closing-edge`, `hotel-bookings--back-to-back-stays`, `league-table--fix-tiebreak`, `library-holds--first-come`, `mac-address--reject-bad-mac`, `md-slides--html-render`, `pkg-resolver--prerelease-order`, `precommit-checks--temporary-aws-keys`, `ranked-choice--instant-runoff`, `rating-histogram--tiny-bars`, `sparklines--flat-series`, `tennis-score--tiebreak`, `ticket-scanner--scanner-normalise`, `timesheet-invoice--per-entry-rounding`, `tip-pool--largest-remainder`, `vaccine-schedule--month-end`, `wiki-links--labelled-links`.
- Base passed, LoRA failed (2): `coupon-codes--extend-vip`, `music-library--relative-playlists`.
- LoRA passed, base failed (2): `club-fees--household-keyerror`, `telemetry-latency--nearest-rank`.

## What the verifier and traces show

- Each arm has 22 failed episodes. All 22 have verifier `steps=0`; `answer=1` and `text=1` in each. `collateral=0` occurs on both arms for the same two tasks: MAC-address validation and temporary AWS-key checks. The other 18 shared failures retain `collateral=1`. This points to task completion/verification as the dominant recorded failure component; the score labels alone do not identify the exact hidden assertion that failed.
- A turn hit the 512-token completion cap in 21 failed episodes and in zero passing episodes. The other 23 failed episodes were not marked truncated, so truncation is a plausible contributor but does not explain most failures by itself. It is an association, not proof of cause.
- The captured native-tool error signal was uncommon and does not account for most failures: among failed episodes, 40 had no native-tool error and 4 had one or more. Tool errors also appeared in two passing episodes.

## The four discordant tasks

- `club-fees--household-keyerror` (LoRA-only pass): the base attempt produced no patch and was marked `truncated_turn`; the LoRA patch changed the household accumulator to `defaultdict(list)`, and the verifier passed.
- `telemetry-latency--nearest-rank` (LoRA-only pass): the base patch retained an off-by-one index (`ordered[rank]`). The LoRA patch returned `ordered[rank - 1]` after computing the ceiling rank, and passed.
- `coupon-codes--extend-vip` (base-only pass): the base patch changed the two requested coupon values and passed. The LoRA patch file is empty, and its final turn was truncated.
- `music-library--relative-playlists` (base-only pass): the base patch computed paths relative to the playlist directory with `os.path.relpath`; the LoRA patch constructed paths by prefixing `..`. The base passed and LoRA failed. The patch difference suggests path handling as the likely cause; the verifier detail does not expose the specific failing case.

## Interpretation

The two LoRA-only wins are concrete fixes to a data-structure error and an off-by-one error. The two base-only wins show LoRA regressions on this same small set: one absent patch at a truncated turn and one likely incorrect relative-path assumption. These four task outcomes cancel, consistent with the aggregate 8/30 versus 8/30 result. The traces suggest a useful diagnostic target for any later experiment: completion under the 512-token turn cap and correctness of the final patch. They do not establish that increasing the cap would improve either model or change the comparison.
