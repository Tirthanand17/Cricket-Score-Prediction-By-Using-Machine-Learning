# Live Prediction Dashboard

The live product path is separate from the college-demo/tunnel path. It runs the exact frozen T20, ODI and Test model artifacts against genuinely live first-innings cricket state and exposes the result at `/live`.

## Runtime flow

1. `scripts/prepare_live_dashboard.ps1` materializes the frozen production model artifacts when needed.
2. It downloads current Cricsheet history for T20/IT20, ODI and Test.
3. It builds normalized historical tables and strict-before-match-date serving contexts.
4. `scripts/run_live_dashboard.ps1` loads those model/context pairs into FastAPI.
5. The backend reads live fixtures and ball-by-ball state from Sportmonks using a server-side token.
6. The provider adapter normalizes deliveries into the project's existing `NormalizedLiveInningsSnapshot` contract.
7. The unified T20/ODI/Test serving handler produces the first-innings total forecast.
8. Next.js refreshes the selected live match every 10 seconds and displays the current score, players, forecast, intervals and model/context metadata.

The live provider integration consumes cricket score, delivery, player, team and venue data only. It does not consume or expose odds or wagering data.

## Credentials

Set the provider token in your Windows user environment or current PowerShell process. Do not place it in `.env`, source code, GitHub, frontend variables or screenshots.

```powershell
$env:SPORTMONKS_API_TOKEN="YOUR_TOKEN"
```

The backend sends the token only to `https://cricket.sportmonks.com/api/v2.0`. The browser calls only the local FastAPI/Next.js runtime.

Optional provider settings:

```powershell
$env:SPORTMONKS_CRICKET_BASE_URL="https://cricket.sportmonks.com/api/v2.0"
$env:SPORTMONKS_LIVE_PATH="/livescores"
```

## Prepare today's serving contexts

Run from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_live_dashboard.ps1
```

This preparation is date-scoped. It uses historical matches strictly earlier than today's date, so same-day or future results cannot leak into the model context. The frozen model parameters are not retrained, reselected or recalibrated.

If the frozen artifacts have not yet been materialized on the laptop:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_live_dashboard.ps1 -ForceModelPreparation
```

## Start the full live product

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_live_dashboard.ps1
```

The launcher verifies:

- today's strict-before serving context is loaded;
- all T20/ODI/Test model/context paths exist;
- all three model runtimes report ready;
- the live cricket provider token is configured;
- FastAPI responds;
- the Next.js same-origin API proxy responds;
- `/live` renders successfully.

It then opens:

```text
http://127.0.0.1:3000/live
```

## Live API

- `GET /v1/live-prediction/status` — provider configuration status, with no credential disclosure.
- `GET /v1/live-prediction/matches` — supported live T20/ODI/Test fixtures.
- `GET /v1/live-prediction/matches/{fixture_id}` — normalized live state plus current frozen-model prediction.

The prediction endpoint is read-only. It does not add a record to the prospective evidence journal. The existing `/v1/live-evaluation/*` routes remain the auditable, immutable evidence path.

## Format behavior

### T20

Predictions can refresh at legal-ball endpoints. Provider player IDs that cannot be mapped to the historical Cricsheet registry use the model's documented cold-start priors instead of fabricating historical player information.

### ODI

Point forecasts can refresh at legal-ball endpoints. Calibrated uncertainty intervals are shown only at the checkpoints for which the frozen ODI artifact has calibration evidence; between them the API intentionally returns point-only uncertainty status.

### Test

The frozen Test contract remains checkpoint-only. Live output is emitted only at 20, 40, 60, 80 and 100 overs. Between those points the dashboard shows the next validated checkpoint instead of interpolating an unsupported prediction.

## Daily operation

Serving contexts are intentionally tied to the match date. When the date changes, rerun `prepare_live_dashboard.ps1` before starting the runtime. The launcher refuses to run today's live matches with yesterday's context.

Generated model contexts, normalized source data, live databases and environment files live under ignored runtime directories and must not be committed.
