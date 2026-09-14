# Prospective Campaign Operations

This runbook is for collecting **genuinely prospective** first-innings score forecasts from future matches. It does not retrain, tune, reselect or recalibrate any frozen production model.

## Safety principle

Do not wait until the preregistered checkpoint to discover a configuration problem. Before arming the collector, run the read-only preflight. It verifies:

- the upstream response satisfies `normalized-cricket-live-feed-v1`;
- the feed format matches the expected format when one is supplied;
- the target format is actually loadable by `/v1/runtime/readiness`;
- a date-scoped `context_before` equals the live snapshot `match_date` when that field is required by the loaded runtime;
- the live-evaluation journal endpoint is reachable;
- the primary checkpoint has not already been missed;
- an existing primary record is preserved instead of duplicated;
- a completed innings is resolved only when a primary record was captured earlier.

The preflight itself creates **no prediction**, changes **no journal row** and changes **no model**.

## Before match day

1. Prepare the verified model artifacts with `scripts/prepare_college_demo.ps1` if the machine has not already been prepared.
2. Update and normalize legitimate historical data that is available before the new match date.
3. Build strict-before-date context for the format you will use with `scripts/prepare_live_match_contexts.py`.
4. Set the generated context path in the corresponding environment variable before starting the API:
   - T20: `T20_PLAYER_CONTEXT_PATH`
   - ODI: `ODI_CONTEXT_PATH`
   - Test: `TEST_CONTEXT_PATH`
5. Configure the authorized normalized feed. Store any credential in an environment variable; do not put the secret in a command, config file or Git commit.

## Read-only preflight

With the API running, check the feed without capturing anything:

```bash
python scripts/prospective_campaign_preflight.py \
  --feed-url "$LIVE_FEED_URL" \
  --api-base http://127.0.0.1:8000 \
  --expected-format T20 \
  --auth-value-env LIVE_FEED_AUTH_VALUE
```

A successful report has `"ready": true`.

Useful `capture_state` values:

| State | Meaning |
| --- | --- |
| `waiting_for_primary_checkpoint` | Safe to arm the collector; the checkpoint is still ahead. |
| `capture_due_now` | The feed is exactly at the preregistered primary checkpoint. Start/keep the collector running immediately. |
| `already_captured` | The immutable primary record already exists; do not create another one. |
| `resolution_due` | The first innings is complete and an earlier primary record is waiting for its final score. |
| `primary_record_resolved` | The primary observation is already fully resolved. |
| `primary_checkpoint_missed` | The feed moved beyond the checkpoint before a primary record existed. Do not reconstruct it from a later score. |
| `complete_without_primary_capture` | The innings ended without a prospective primary capture; it cannot count as prospective primary evidence. |

If the report contains `context_date_mismatch`, rebuild the serving context for the live match date. Do **not** bypass this check by changing the feed date or editing an evidence record.

## Windows one-command launcher

On the Windows machine used for the college project:

```powershell
$env:LIVE_FEED_AUTH_VALUE = "<credential supplied by the authorized feed>"

powershell -ExecutionPolicy Bypass -File scripts\start_prospective_campaign.ps1 `
  -FeedUrl $env:LIVE_FEED_URL `
  -ExpectedFormat T20 `
  -AuthValueEnv LIVE_FEED_AUTH_VALUE
```

The launcher:

1. reuses the verified local model environment when available;
2. starts the local FastAPI backend if it is not already healthy;
3. runs the read-only preflight;
4. refuses to arm collection when preflight fails;
5. launches `run_normalized_live_feed.py` only after preflight passes;
6. writes the preflight report and collector log below `data/live/campaign_runs/<UTC-run-id>/`;
7. keeps credential **values** out of logs and command output.

`data/live/` is Git-ignored by default so local journal files, raw provider evidence and operational logs are not accidentally committed to the public repository.

## Primary checkpoints

The default collector captures one primary point per first innings:

| Format | Primary checkpoint |
| --- | ---: |
| T20 | 108 legal balls / 18 overs |
| ODI | 270 legal balls / 45 overs |
| Test | 480 legal balls / 80 overs |

Use `-AllCheckpoints` on the PowerShell launcher, or `--all-checkpoints` on the Python collector, only for intentionally collected diagnostic observations. The primary research claim remains format- and checkpoint-specific.

## After the first innings

When the normalized feed switches to `first_innings_complete`, the collector resolves the earlier record using the feed's terminal total, outcome source and outcome reference. Resolution is one-time and immutable.

Then inspect the campaign:

```bash
python scripts/live_evaluation_cli.py summary --format T20
python scripts/export_live_evaluation_report.py
```

The dashboard is available at:

```text
http://127.0.0.1:3000/live-evaluation
```

## Evidence threshold

The preregistered primary threshold is **30 resolved prospective observations for the relevant format/checkpoint**. Before that threshold, report live results as provisional. Historical replays, reconstructed missed checkpoints, or predictions created after the terminal score is known do not count.

## Failure handling

- **Feed unavailable:** fix the authorized feed/adapter; do not substitute an unverified scrape.
- **Feed schema invalid:** fix the provider adapter until it emits the normalized contract.
- **Runtime not ready:** repair the model/context deployment before collecting evidence.
- **Context date mismatch:** rebuild strict-before-date context for the actual match date; do not retrain the frozen model.
- **Checkpoint missed:** leave the match out of the primary prospective cohort. Never backfill a prediction from a later state.
- **Duplicate record:** keep the original immutable record.
- **Outcome already attached:** keep the original outcome; never overwrite it.

These fail-closed rules are part of the scientific evidence quality, not merely operational restrictions.
