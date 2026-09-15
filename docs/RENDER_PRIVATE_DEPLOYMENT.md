# Private Render deployment

This repository is intended to remain private. Render must be granted GitHub access to this repository before it can create services from `render.yaml`.

## Blueprint services

`render.yaml` defines two Singapore-region free services:

- `cricket-intelligence-api` — FastAPI system/status/live-evaluation API
- `cricket-intelligence-dashboard` — Next.js dashboard

The services reference each other's Render-provided external URL automatically:

- `NEXT_PUBLIC_API_URL` points the dashboard at the API
- `FRONTEND_ORIGIN` allows the dashboard origin through API CORS

## Important runtime distinction

The Render deployment deliberately does **not** claim that the frozen production models are provisioned in the free cloud runtime.

The T20 frozen portable artifact is multi-gigabyte and ODI/Test also require their model/context files. Until these artifacts are provisioned through a suitably sized runtime, `/v1/runtime/readiness` must report those formats as unavailable/not configured.

That does not affect the verified historical evidence shown by `/competition` and `/accuracy`.

The cloud API can still serve:

- `/health`
- `/v1/runtime/readiness`
- prospective live-evaluation status/endpoints

The free service uses `/tmp/live_evaluation.sqlite3`, so prospective evidence on this cloud demo is ephemeral across service replacement/restart. The authoritative prospective evidence campaign should continue on the controlled local runtime or a deployment with persistent storage.

## Deployment steps

1. In Render, grant its GitHub integration access to `Tirthanand17/Cricket-Score-Prediction-By-Using-Machine-Learning`.
2. Create/sync a Blueprint from the repository root `render.yaml`.
3. Wait for both services to deploy successfully.
4. Open the dashboard URL and visit `/competition`.
5. Verify the dashboard labels runtime availability truthfully; do not convert historical tolerance hit-rates into a generic accuracy claim.

## Full model-backed deployment

To make the hosted `/predict` page fully operational for all three formats, provision a runtime with sufficient storage/memory and configure:

- `T20_MODEL_PATH`
- `T20_PLAYER_CONTEXT_PATH`
- `ODI_MODEL_PATH`
- `ODI_CONTEXT_PATH`
- `TEST_MODEL_PATH`
- `TEST_CONTEXT_PATH`

Use the exact frozen artifacts and strict-before-match-date contexts. Do not retrain or replace frozen model bytes merely to fit a smaller cloud instance.
