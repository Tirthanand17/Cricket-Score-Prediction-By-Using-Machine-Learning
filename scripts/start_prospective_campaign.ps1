param(
    [Parameter(Mandatory = $true)]
    [string]$FeedUrl,

    [ValidateSet("T20", "ODI", "TEST")]
    [string]$ExpectedFormat,

    [string]$ApiBase = "http://127.0.0.1:8000",
    [int]$PollSeconds = 5,
    [string]$AuthHeader = "Authorization",
    [string]$AuthValueEnv,
    [switch]$AllCheckpoints
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$DemoEnv = Join-Path $RepoRoot "demo_assets\demo.env.ps1"
$CampaignRoot = Join-Path $RepoRoot "data\live\campaign_runs"
$RunId = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$RunDir = Join-Path $CampaignRoot $RunId
$PreflightPath = Join-Path $RunDir "preflight.json"
$CollectorLog = Join-Path $RunDir "collector.log"

if (-not (Test-Path $VenvPython)) {
    throw "Python environment is missing. Run scripts\prepare_college_demo.ps1 first."
}
if ($PollSeconds -lt 1) {
    throw "PollSeconds must be at least 1."
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

# Reuse the verified local model paths produced by the college-demo preparation
# when available. Existing process environment values can still override them.
if (Test-Path $DemoEnv) {
    . $DemoEnv
}

if (-not $env:LIVE_EVALUATION_DB_PATH) {
    $env:LIVE_EVALUATION_DB_PATH = Join-Path $RepoRoot "data\live\live_evaluation.sqlite3"
}
$liveDbParent = Split-Path -Parent $env:LIVE_EVALUATION_DB_PATH
if ($liveDbParent) {
    New-Item -ItemType Directory -Force -Path $liveDbParent | Out-Null
}

if ($AuthValueEnv) {
    $secretValue = [Environment]::GetEnvironmentVariable($AuthValueEnv, "Process")
    if (-not $secretValue) {
        throw "Feed credential environment variable '$AuthValueEnv' is not set. Its value is never written to logs."
    }
}

function Test-ApiHealth {
    try {
        $response = Invoke-RestMethod -Uri "$($ApiBase.TrimEnd('/'))/health" -TimeoutSec 4
        return ($response.status -eq "ok")
    }
    catch {
        return $false
    }
}

$backendStartedHere = $false
$backend = $null
if (-not (Test-ApiHealth)) {
    Write-Host "Starting FastAPI backend..." -ForegroundColor Yellow
    $apiUri = [Uri]$ApiBase
    if ($apiUri.Host -notin @("127.0.0.1", "localhost")) {
        throw "Automatic backend start is allowed only for a local ApiBase. Start the remote API separately."
    }

    $port = $apiUri.Port
    $backendCommand = @"
Set-Location '$($RepoRoot.Replace("'", "''"))'
& '$($VenvPython.Replace("'", "''"))' -m uvicorn backend.app.main:app --host 127.0.0.1 --port $port
"@
    $backend = Start-Process -FilePath "powershell.exe" -ArgumentList @(
        "-NoExit",
        "-ExecutionPolicy", "Bypass",
        "-Command", $backendCommand
    ) -PassThru
    $backendStartedHere = $true

    Write-Host "Waiting for API health..." -ForegroundColor Yellow
    $healthy = $false
    for ($i = 0; $i -lt 60; $i++) {
        if (Test-ApiHealth) {
            $healthy = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    if (-not $healthy) {
        throw "FastAPI did not become healthy. Check the backend PowerShell window."
    }
}

$preflightArgs = @(
    (Join-Path $RepoRoot "scripts\prospective_campaign_preflight.py"),
    "--feed-url", $FeedUrl,
    "--api-base", $ApiBase
)
if ($ExpectedFormat) {
    $preflightArgs += @("--expected-format", $ExpectedFormat)
}
if ($AuthValueEnv) {
    $preflightArgs += @(
        "--auth-header", $AuthHeader,
        "--auth-value-env", $AuthValueEnv
    )
}

Write-Host "Running read-only campaign preflight..." -ForegroundColor Cyan
& $VenvPython @preflightArgs 2>&1 | Tee-Object -FilePath $PreflightPath
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "CAMPAIGN NOT STARTED" -ForegroundColor Red
    Write-Host "Preflight failed. No prediction was created and the journal was not changed."
    Write-Host "If context_date_mismatch is reported, rebuild the selected format context"
    Write-Host "for the live match date with scripts\prepare_live_match_contexts.py, then restart."
    Write-Host "Preflight report: $PreflightPath"
    if ($backendStartedHere -and $backend) {
        Write-Host "Backend PID left running for diagnosis: $($backend.Id)"
    }
    exit 2
}

$collectorArgs = @(
    (Join-Path $RepoRoot "scripts\run_normalized_live_feed.py"),
    "--feed-url", $FeedUrl,
    "--api-base", $ApiBase,
    "--poll-seconds", $PollSeconds
)
if ($AllCheckpoints) {
    $collectorArgs += "--all-checkpoints"
}
if ($AuthValueEnv) {
    $collectorArgs += @(
        "--auth-header", $AuthHeader,
        "--auth-value-env", $AuthValueEnv
    )
}

Write-Host ""
Write-Host "=== PROSPECTIVE CAMPAIGN ARMED ===" -ForegroundColor Green
Write-Host "Feed contract validated. Target runtime/context validated. Evidence journal reachable."
Write-Host "Run directory: $RunDir"
Write-Host "Live evidence DB: $env:LIVE_EVALUATION_DB_PATH"
if ($backendStartedHere -and $backend) {
    Write-Host "Backend PID: $($backend.Id)"
}
Write-Host "Credentials are referenced only by environment-variable name and are not logged."
Write-Host "Starting collector..." -ForegroundColor Cyan

& $VenvPython @collectorArgs 2>&1 | Tee-Object -FilePath $CollectorLog
$collectorExit = $LASTEXITCODE

Write-Host ""
if ($collectorExit -eq 0) {
    Write-Host "Collector exited normally." -ForegroundColor Green
}
else {
    Write-Host "Collector exited with code $collectorExit." -ForegroundColor Red
}
Write-Host "Collector log: $CollectorLog"
Write-Host "Prospective dashboard: http://127.0.0.1:3000/live-evaluation"
exit $collectorExit
