param(
    [switch]$SkipRuntimeSmoke,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LiveRoot = Join-Path $RepoRoot "data\live_runtime"
$LiveEnv = Join-Path $LiveRoot "live.env.ps1"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $LiveEnv)) {
    throw "Live runtime is not prepared. Run scripts\prepare_live_dashboard.ps1 first."
}
if (-not (Test-Path $VenvPython)) {
    throw "Python virtual environment is missing. Run preparation first."
}

. $LiveEnv
$today = (Get-Date).ToString("yyyy-MM-dd")
if ($env:LIVE_CONTEXT_MATCH_DATE -ne $today) {
    throw "Serving contexts are for $env:LIVE_CONTEXT_MATCH_DATE, not $today. Re-run scripts\prepare_live_dashboard.ps1 before using today's live matches."
}
if (-not $env:SPORTMONKS_API_TOKEN) {
    throw "SPORTMONKS_API_TOKEN is not set in the Windows environment. Keep the token outside the repository and set it before launch."
}

$required = @(
    "T20_MODEL_PATH",
    "T20_PLAYER_CONTEXT_PATH",
    "ODI_MODEL_PATH",
    "ODI_CONTEXT_PATH",
    "TEST_MODEL_PATH",
    "TEST_CONTEXT_PATH"
)
foreach ($name in $required) {
    $value = [Environment]::GetEnvironmentVariable($name, "Process")
    if (-not $value -or -not (Test-Path $value)) {
        throw "Required live runtime path is missing: $name"
    }
}

Write-Host "=== Cricket Intelligence · Live Prediction Runtime ===" -ForegroundColor Cyan
Write-Host "Starting model API with strict-before-date contexts for $today..."

$backendCommand = @"
Set-Location '$($RepoRoot.Replace("'", "''"))'
& '$($VenvPython.Replace("'", "''"))' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
"@
$backend = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $backendCommand
) -PassThru

$apiReady = $false
for ($i = 0; $i -lt 120; $i++) {
    try {
        $runtime = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/runtime/readiness" -TimeoutSec 5
        if ($runtime) { $apiReady = $true; break }
    }
    catch { Start-Sleep -Seconds 2 }
}
if (-not $apiReady) { throw "FastAPI did not become ready. Check the backend window." }

if (-not $SkipRuntimeSmoke) {
    if (-not $runtime.all_formats_ready) {
        throw "One or more frozen model runtimes are not ready. Open /v1/runtime/readiness for details."
    }
    $provider = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/live-prediction/status" -TimeoutSec 10
    if (-not $provider.configured) {
        throw "Live cricket provider is not configured."
    }
    Write-Host "Three-format model runtime and live provider configuration verified." -ForegroundColor Green
}

Write-Host "Starting Next.js live dashboard..." -ForegroundColor Yellow
$frontendDir = Join-Path $RepoRoot "frontend"
$frontendCommand = @"
Set-Location '$($frontendDir.Replace("'", "''"))'
`$env:NEXT_PUBLIC_API_URL=''
`$env:API_PROXY_TARGET='http://127.0.0.1:8000'
npm run dev
"@
$frontend = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $frontendCommand
) -PassThru

$webReady = $false
for ($i = 0; $i -lt 90; $i++) {
    try {
        $page = Invoke-WebRequest -Uri "http://127.0.0.1:3000/live" -UseBasicParsing -TimeoutSec 5
        $proxy = Invoke-RestMethod -Uri "http://127.0.0.1:3000/v1/live-prediction/status" -TimeoutSec 5
        if ($page.StatusCode -eq 200 -and $proxy.configured) { $webReady = $true; break }
    }
    catch { Start-Sleep -Seconds 2 }
}
if (-not $webReady) { throw "Live dashboard or same-origin API proxy did not become ready." }

Write-Host ""
Write-Host "=== LIVE PREDICTION DASHBOARD READY ===" -ForegroundColor Green
Write-Host "Dashboard: http://127.0.0.1:3000/live" -ForegroundColor Cyan
Write-Host "Runtime:   http://127.0.0.1:3000/runtime"
Write-Host "Manual:    http://127.0.0.1:3000/predict"
Write-Host "API:       http://127.0.0.1:8000/v1/live-prediction/matches"
Write-Host "Backend PID: $($backend.Id)"
Write-Host "Frontend PID: $($frontend.Id)"

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:3000/live"
}
