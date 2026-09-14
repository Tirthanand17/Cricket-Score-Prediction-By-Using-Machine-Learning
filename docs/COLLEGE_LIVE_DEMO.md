# College Live Demo — End-to-End Running System

This guide is for the actual classroom/viva demonstration. It uses the real frozen T20, ODI and Test artifacts, the FastAPI backend and the Next.js frontend.

## What to show

Present the project in this order:

1. **Accuracy evidence** — `http://127.0.0.1:3000/accuracy`
2. **Runtime readiness** — `http://127.0.0.1:3000/runtime`
3. **Live prediction UI** — `http://127.0.0.1:3000/predict`
4. **API readiness JSON** — `http://127.0.0.1:8000/v1/runtime/readiness`
5. GitHub repository, CI and reproducibility evidence if the examiner asks.

The `/accuracy` page deliberately reports MAE and tolerance hit rates instead of inventing a generic regression “accuracy percentage”.

## Recommended hardware/storage

The exact frozen T20 artifact is large. Prepare the laptop before presentation day.

- Windows 10/11
- Python 3.11+ (Python 3.12 recommended)
- Node.js 20+
- at least 25 GB free disk space before initial preparation
- stable internet for the one-time artifact/source download

After preparation, the classroom demo can run locally without relying on the GitHub artifact download again.

## One-time preparation

From the repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_college_demo.ps1
```

The preparation script:

- creates/updates `.venv`;
- installs the backend and frontend dependencies;
- downloads the public educational production-artifact release;
- verifies and reconstructs the exact T20/ODI/Test source artifact ZIP bytes;
- extracts all three model packages;
- locates the ODI and Test model/context pairs;
- downloads the checksum-locked T20 Cricsheet source;
- builds a strict-before-2026-09-14 T20 player context;
- writes `demo_assets/demo.env.ps1` with the model/context paths.

The model files are not retrained by this process.

## Start the entire project

After preparation:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_college_demo.ps1
```

This launcher:

- starts the real FastAPI backend;
- waits for `/v1/runtime/readiness`;
- runs real T20, ODI and Test API smoke predictions;
- starts the Next.js frontend;
- waits for the web UI;
- opens the validated accuracy page automatically.

The terminal must print:

```text
COLLEGE_DEMO_SMOKE=PASS
```

before the classroom presentation.

## Best accuracy evidence to demonstrate

### T20

Use the 18-over checkpoint as the strongest live example:

- final-holdout matches at checkpoint: **1,067**
- MAE: **5.75 runs**
- within ±20 runs: **99.34%**
- within ±30 runs: **100.00%**

Say:

> “At 18 overs, on 1,067 independent chronological holdout matches, the model had a mean absolute error of 5.75 runs and 99.34% of predictions were within ±20 runs.”

Do **not** shorten this to “99.34% accuracy”; that changes the meaning of the metric.

### ODI

The strongest frozen ODI checkpoint is after 45 overs:

- evaluated matches: **237**
- MAE: **10.82 runs**
- within ±20 runs: **86.50%**
- within ±30 runs: **96.20%**
- R²: approximately **0.946**

### Test

At the validated 100-over checkpoint:

- evaluated matches: **31**
- MAE: **46.08 runs**

Test innings are substantially harder because declarations and long-duration scoring dynamics create more uncertainty.

## Classroom demo sequence

### Step 1 — Accuracy page

Open `/accuracy` and show that prediction improves as the innings progresses.

Explain that the system does not hide early-innings difficulty. The same model is measured at multiple innings stages.

### Step 2 — Runtime page

Open `/runtime`.

Show that T20, ODI and Test each report their own model version and context status. This proves that the frontend is connected to the actual backend/model runtime rather than displaying static screenshots.

### Step 3 — Live prediction

Open `/predict`.

For T20, use an 18-over state if you want the live example to correspond to the strongest validated checkpoint. Enter only information known at that state. Do not enter the terminal innings result.

Explain the point prediction and the calibrated 50%, 80% and 90% intervals.

Then switch briefly to ODI and Test to prove that all three format-specific contracts are wired through the unified endpoint.

### Step 4 — API proof

Open `/v1/runtime/readiness` directly in the browser. This shows the backend JSON response and makes it clear that the UI is not a standalone mockup.

## Before presentation day

Run this checklist while connected to power:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_college_demo.ps1
```

Confirm:

- `COLLEGE_DEMO_SMOKE=PASS`
- T20 = ready
- ODI = ready
- TEST = ready
- `/accuracy` opens
- `/runtime` opens
- `/predict` opens
- at least one prediction is generated from each format

Do not make a new model or update packages on presentation morning. Use the already prepared, tested project state.
