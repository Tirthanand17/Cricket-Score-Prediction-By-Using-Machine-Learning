# Cricket Score Prediction using Machine Learning

[![Tests](https://github.com/Tirthanand17/Cricket-Score-Prediction-By-Using-Machine-Learning/actions/workflows/test.yml/badge.svg)](https://github.com/Tirthanand17/Cricket-Score-Prediction-By-Using-Machine-Learning/actions/workflows/test.yml)

A complete cricket innings-total forecasting platform for **T20, ODI and Test cricket**, built as an academic machine-learning project with reproducible research, leakage-safe evaluation, a FastAPI backend and a Next.js frontend.

> **Purpose:** cricket analytics, machine-learning research and education. This repository is not a betting or gambling system.


## Recruiter Snapshot

| Area | Evidence |
|---|---|
| **Machine learning** | Separate T20, ODI, and Test forecasting pipelines with chronological leakage-safe evaluation |
| **Validated T20 holdout** | MAE **16.74 runs**, RMSE 24.03, R² 0.742 |
| **Late-innings T20 checkpoint** | MAE **5.75 runs** after 18 overs across 1,067 matches |
| **Serving** | FastAPI unified prediction API + Next.js frontend |
| **Research discipline** | Frozen holdouts, uncertainty intervals, artifact checksums, prospective unseen-match journal |
| **Engineering quality** | Automated tests/CI, runtime readiness checks, reproducible scripts and documentation |


## Try a prediction locally

Use Python 3.12, Node.js 24 and curl. Allow about 15 GB of free space during setup. The first run downloads about 5.45 GB of models plus match data, verifies the release checksums and builds player history. Rerun the command to resume an interrupted model download. Keep the API terminal open.

**Windows** users can use the [PowerShell setup](#windows-demo-with-automatic-setup) below. On Linux or macOS, start in the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[api]"
python -m scripts.local_demo
```

In a second terminal from the same folder, start the dashboard.

```bash
cd frontend
npm ci
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run dev -- --hostname 127.0.0.1
```

Open [the prediction form](http://127.0.0.1:3000/predict/manual). Select T20, ODI or Test, choose **Load sample innings**, then **Predict innings total**. The sample uses fictional teams. Each prediction comes from the selected trained model.

Check [model readiness](http://127.0.0.1:8000/v1/runtime/readiness) for all three formats. To verify them from a terminal, run `python scripts/college_demo_smoke.py` from the project root. Live match feeds require separate configuration. A bare API launch without the model paths only starts the web service.

## Project status

The original notebook and presentation are preserved as the early prototype. The repository now contains the completed three-format system:

- T20, ODI and Test data/research pipelines
- format-specific frozen model evidence
- chronological, leakage-safe evaluation
- prediction intervals / uncertainty where calibrated
- FastAPI serving endpoints
- one unified prediction endpoint
- runtime-readiness reporting
- Next.js runtime, historical-accuracy, prospective-live-evidence, competition and prediction pages
- automated Python and frontend CI
- checksum-verifiable production artifacts distributed through the project release workflow
- a development-only next-generation ODI benchmark
- one-command Windows preparation and live-demo launch scripts
- one-command temporary HTTPS competition tunnel backed by the real local models
- prospective real-match evaluation with immutable timestamped/hash-verified predictions

**Software implementation status: 100% complete for the current college scope.** The only intentionally unfinished item is the prospective evidence count: genuinely future match outcomes must occur before they can be measured.

No user-facing prediction feature is intentionally hidden for the college project. The research evidence files marked as frozen/spent preserve scientific validity; they do **not** disable the application.

## Validated historical results

| Format | Historical evaluation | Main result | Notes |
| --- | ---: | ---: | --- |
| T20 | 1,142-match final holdout | MAE **16.74 runs** | RMSE 24.03, R² 0.742, 88.28% empirical coverage for the nominal 90% interval |
| ODI | 317 locked final matches, 279 eligible | MAE **30.78 runs** | RMSE 42.27, R² 0.584; frozen ODI v1 remains the production reference |
| Test | 91-match final holdout | MAE **69.65 runs** | RMSE 89.74, R² 0.594; predictions are made only at the validated checkpoints |

These are error/coverage measurements, not a generic “accuracy percentage”. Tolerance rates are always reported together with their run tolerance and innings checkpoint.

For the strongest college demonstration, show the validated late-innings checkpoints:

- **T20 after 18 overs:** MAE 5.75 runs; 99.34% within ±20 runs; 1,067 matches.
- **ODI after 45 overs:** MAE 10.82 runs; 96.20% within ±30 runs; 237 matches.

## System architecture

```mermaid
flowchart LR
    A[Historical cricket data] --> B[Normalization + validation]
    B --> C[Leakage-safe chronological features]
    C --> D1[T20 model + player context]
    C --> D2[ODI model + context]
    C --> D3[Test model + context]
    D1 --> E[FastAPI prediction service]
    D2 --> E
    D3 --> E
    E --> F[Unified /v1/predict/innings-total]
    E --> G[/v1/runtime/readiness]
    F --> H[Next.js prediction UI]
    G --> H
    D1 --> I[Reproducibility / artifact evidence]
    D2 --> I
    D3 --> I
    J[Real live first-innings snapshot] --> K[Normalized legal-ball adapter]
    K --> E
    E --> L[Immutable prospective journal]
    L --> M[Attach verified final score once]
    M --> N[Live MAE / RMSE / tolerance / interval coverage]
    N --> O[Live-evaluation dashboard]
    H --> P[Competition dashboard]
    O --> P
    G --> P
    P --> Q[Temporary HTTPS tunnel for classroom demo]
```

The current implementation/evidence map is in [`docs/PROJECT_COMPLETION_REPORT.md`](docs/PROJECT_COMPLETION_REPORT.md). [`docs/RESEARCH_AND_ARCHITECTURE.md`](docs/RESEARCH_AND_ARCHITECTURE.md) is retained as the original research/design roadmap, so some of its future-tense planning language describes the project before the implementation was completed.

## API

Primary routes:

- `GET /health`
- `GET /v1/runtime/readiness`
- `GET /v1/models/current`
- `GET /v1/models/odi/current`
- `GET /v1/models/test/current`
- `POST /v1/predict/innings-total` — unified T20/ODI/Test route
- `POST /v1/predict/t20/innings-total`
- `POST /v1/predict/odi/innings-total`
- `POST /v1/predict/test/innings-total`
- `POST /v1/live-evaluation/capture` — capture an already-built live request before the result is known
- `POST /v1/live-evaluation/capture-normalized` — derive model features from chronological normalized deliveries and capture the prediction
- `POST /v1/live-evaluation/{record_id}/resolve` — attach the terminal first-innings score exactly once
- `GET /v1/live-evaluation/records`
- `GET /v1/live-evaluation/summary`

The Test model accepts only its validated legal-ball checkpoints: 120, 240, 360, 480 and 600 legal balls.

## Prospective real-match accuracy evaluation

Historical holdouts remain the frozen research evidence. The project also supports **prospective evaluation on genuinely unseen matches**.

During a real first innings, save a normalized chronological ball-by-ball snapshot immediately after a legal delivery and capture it:

```bash
python scripts/live_evaluation_cli.py capture-normalized --snapshot live_snapshot.json
```

The API derives the same rolling features used by historical training, calls the existing frozen production model, then stores the prediction with a server timestamp and SHA-256 digest. The same fixture/format/checkpoint cannot be captured twice.

After the first innings finishes, attach the verified terminal score once:

```bash
python scripts/live_evaluation_cli.py resolve \
  --record-id <record-id> \
  --actual-total 184 \
  --outcome-source official-scorecard \
  --outcome-reference <match-reference>
```

Then inspect live evidence at `/live-evaluation` or run:

```bash
python scripts/live_evaluation_cli.py summary --format T20
```

The preregistered primary live-evidence threshold is **30 resolved prospective predictions**. Before that, live metrics are explicitly provisional. The live journal is reporting evidence and is not reused to tune the current frozen models.

Full protocol and normalized JSON contract: [`docs/PROSPECTIVE_LIVE_EVALUATION.md`](docs/PROSPECTIVE_LIVE_EVALUATION.md).

## Run locally

### 1. Python backend

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[api,dev]"
```

Copy `.env.example` to `.env` and point the model/context variables to the extracted artifacts. `T20_MODEL_PATH` accepts either the legacy single-file joblib bundle or the verified portable directory containing `manifest.json`.

Start the API:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Check `http://127.0.0.1:8000/v1/runtime/readiness` before making predictions.

### 2. Frontend

```bash
cd frontend
npm ci
npm run dev
```

The frontend uses `NEXT_PUBLIC_API_URL` when supplied and otherwise targets `http://localhost:8000`. Competition tunnel mode uses the same-origin `/v1/*` proxy so only the frontend port needs to be exposed.

Useful pages:

- `/competition` — unified examiner-facing competition dashboard
- `/` — validated historical T20 research dashboard
- `/accuracy` — verified T20/ODI/Test checkpoint evidence
- `/live-evaluation` — prospective real-match evidence, hashes and live metrics
- `/runtime` — three-format model readiness
- `/predict` — unified prediction interface

## Windows demo with automatic setup

No GitHub login or live score provider is required. Prepare the public models once from the repository root.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_college_demo.ps1
```

For a local-only classroom run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_college_demo.ps1
```

For the recommended competition mode with a temporary HTTPS URL:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_competition_tunnel.ps1
```

The launchers wait for the real API, perform T20/ODI/Test smoke predictions, and require the runtime checks to pass before opening the dashboard. Tunnel mode exposes only the Next.js frontend and proxies `/v1/*` back to the real local FastAPI service, so the multi-gigabyte models remain on the laptop.

Detailed instructions: [`docs/COLLEGE_LIVE_DEMO.md`](docs/COLLEGE_LIVE_DEMO.md) and [`docs/COMPETITION_TUNNEL.md`](docs/COMPETITION_TUNNEL.md).

## Production model artifacts

The verified educational release is tagged:

`production-artifacts-2026-09-14-v1`

The repository source is public. Large verified model artifacts are distributed separately through the project release workflow rather than committed to Git; `scripts/prepare_college_demo.ps1` retrieves and verifies those artifacts without storing a GitHub token in the repository.

T20 is transported as three release parts because the exact source Actions artifact is about 4.69 GB. ODI and Test fit in one part each. Use [`docs/DURABLE_PRODUCTION_ARTIFACTS.md`](docs/DURABLE_PRODUCTION_ARTIFACTS.md) and `scripts/durable_artifact_parts.py` to verify and reconstruct the exact original ZIP bytes.

## Research integrity

Historical final holdouts are preserved as audit evidence and are not reused for tuning. That is a strength of the project: it prevents a model from being repeatedly adjusted against its final exam data. New experiments remain possible using development data or genuinely later unseen matches.

The next-generation ODI walk-forward benchmark is therefore correctly recorded as **development-only**. It found an Extra Trees + XGBoost blend with improved development MAE, but it does not overwrite the validated production ODI model without future unseen evidence.

Prospective live records are also kept separate from tuning. This makes the live dashboard defensible competition evidence rather than another hidden development set.

## College presentation

Use [`docs/COLLEGE_PRESENTATION_GUIDE.md`](docs/COLLEGE_PRESENTATION_GUIDE.md) for the short demo sequence, architecture explanation, key viva answers and correct interpretation of metrics.

Use [`docs/COLLEGE_LIVE_DEMO.md`](docs/COLLEGE_LIVE_DEMO.md) for the local end-to-end classroom run.

Use [`docs/COMPETITION_TUNNEL.md`](docs/COMPETITION_TUNNEL.md) for the recommended competition demo mode with a temporary HTTPS URL.

Use [`docs/PROSPECTIVE_LIVE_EVALUATION.md`](docs/PROSPECTIVE_LIVE_EVALUATION.md) to explain how future real-match accuracy is proven without data leakage.

Use [`docs/PROJECT_COMPLETION_REPORT.md`](docs/PROJECT_COMPLETION_REPORT.md) for the final implementation checklist and evidence map.

## Verification

Python quality checks:

```bash
ruff check .
pytest -q
```

Frontend quality checks:

```bash
cd frontend
npm run typecheck
npm run build
```

The repository CI also parses the Windows competition scripts before integration changes are accepted.
