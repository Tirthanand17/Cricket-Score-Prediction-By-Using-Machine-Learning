param(
    [switch]$SkipSmoke,
    [switch]$SameOriginApiProxy
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DemoRoot = Join-Path $RepoRoot "demo_assets"
$EnvFile = Join-Path $DemoRoot "demo.env.ps1"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $EnvFile)) {
    throw "Demo environment is not prepared. Run: powershell -ExecutionPolicy Bypass -File scripts\prepare_college_demo.ps1"
}
if (-not (Test-Path $VenvPython)) {
    throw "Python virtual environment is missing. Run scripts\prepare_college_demo.ps1 first."
}

. $EnvFile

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
        throw "Required demo path is missing: $name=$value"
    }
}

if (-not $env:LIVE_EVALUATION_DB_PATH) {
    $env:LIVE_EVALUATION_DB_PATH = Join-Path $DemoRoot "live_evaluation.sqlite3"
}

Write-Host "=== Cricket Intelligence · Live College Demo ===" -ForegroundColor Cyan
Write-Host "Starting FastAPI backend..."

$backendCommand = @"
Set-Location '$($RepoRoot.Replace("'", "''"))'
`$env:LIVE_EVALUATION_DB_PATH='$($env:LIVE_EVALUATION_DB_PATH.Replace("'", "''"))'
& '$($VenvPython.Replace("'", "''"))' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
"@
$backend = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-Command", $backendCommand
) -PassThru

Write-Host "Waiting for API readiness..." -ForegroundColor Yellow
$apiReady = $false
for ($i = 0; $i -lt 90; $i++) {
    try {
        $response = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 5
        if ($response.status -eq "ok") {
            $apiReady = $true
            break
        }
    }
    catch {
        Write-Verbose "Waiting for the API to start."
    }
    Start-Sleep -Seconds 2
}
if (-not $apiReady) {
    throw "FastAPI did not start. Check the backend PowerShell window."
}

# A cold load verifies several GB. Polling it repeatedly can load multiple models at once.
Write-Host "Checking all three models. The first load can take several minutes."
$runtime = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/runtime/readiness" -TimeoutSec 300
if (-not $runtime.all_formats_ready) {
    $missing = $runtime.formats | Where-Object { -not $_.ready } | ForEach-Object { "$($_.format) ($($_.reason))" }
    throw "Models unavailable: $($missing -join ', '). Run scripts\prepare_college_demo.ps1 again."
}

if (-not $SkipSmoke) {
    Write-Host "Running real three-format API smoke predictions..." -ForegroundColor Yellow
    & $VenvPython (Join-Path $RepoRoot "scripts\college_demo_smoke.py")
    if ($LASTEXITCODE -ne 0) {
        throw "College demo smoke test failed. Do not present until the runtime issue is fixed."
    }
}

Write-Host "Starting Next.js frontend..." -ForegroundColor Yellow
$frontendDir = Join-Path $RepoRoot "frontend"
if ($SameOriginApiProxy) {
    $apiEnvironment = "`$env:NEXT_PUBLIC_API_URL='';`n`$env:API_PROXY_TARGET='http://127.0.0.1:8000'"
}
else {
    $apiEnvironment = "`$env:NEXT_PUBLIC_API_URL='http://127.0.0.1:8000';`nRemove-Item Env:API_PROXY_TARGET -ErrorAction SilentlyContinue"
}
$frontendCommand = @"
Set-Location '$($frontendDir.Replace("'", "''"))'
$apiEnvironment
npm.cmd run dev -- --hostname 127.0.0.1 --port 3000
"@
$frontend = Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-Command", $frontendCommand
) -PassThru

Write-Host "Waiting for frontend..." -ForegroundColor Yellow
$webReady = $false
for ($i = 0; $i -lt 60; $i++) {
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:3000/competition" -UseBasicParsing -TimeoutSec 5
        if ($response.StatusCode -eq 200) {
            $webReady = $true
            break
        }
    }
    catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $webReady) {
    throw "Next.js did not become ready. Check the frontend PowerShell window for the error."
}

if ($SameOriginApiProxy) {
    try {
        $proxyResponse = Invoke-RestMethod -Uri "http://127.0.0.1:3000/v1/runtime/readiness" -TimeoutSec 10
        if (-not $proxyResponse) {
            throw "Empty proxy response"
        }
        Write-Host "Same-origin API proxy is responding." -ForegroundColor Green
    }
    catch {
        throw "Next.js same-origin API proxy failed. The public tunnel would not reach the model API. $($_.Exception.Message)"
    }
}

Write-Host ""
Write-Host "=== LIVE DEMO READY ===" -ForegroundColor Green
Write-Host "1. Competition dashboard: http://127.0.0.1:3000/competition"
Write-Host "2. Historical evidence:   http://127.0.0.1:3000/accuracy"
Write-Host "3. Prospective evidence:  http://127.0.0.1:3000/live-evaluation"
Write-Host "4. Runtime readiness:     http://127.0.0.1:3000/runtime"
Write-Host "5. Sample prediction:     http://127.0.0.1:3000/predict/manual"
Write-Host "6. API readiness:         http://127.0.0.1:8000/v1/runtime/readiness"
Write-Host ""
Write-Host "Live evidence DB: $env:LIVE_EVALUATION_DB_PATH"
Write-Host "Backend PID: $($backend.Id)"
Write-Host "Frontend PID: $($frontend.Id)"

Start-Process "http://127.0.0.1:3000/competition"
