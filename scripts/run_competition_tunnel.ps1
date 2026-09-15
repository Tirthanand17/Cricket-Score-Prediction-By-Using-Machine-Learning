param(
    [switch]$SkipSmoke,
    [int]$TunnelStartupSeconds = 120
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DemoRoot = Join-Path $RepoRoot "demo_assets"
$TunnelRoot = Join-Path $DemoRoot "tunnel"
$DemoScript = Join-Path $PSScriptRoot "run_college_demo.ps1"

New-Item -ItemType Directory -Force -Path $TunnelRoot | Out-Null

Write-Host "=== Cricket Intelligence · Competition Tunnel ===" -ForegroundColor Cyan
Write-Host "Starting the verified local model runtime in same-origin proxy mode..." -ForegroundColor Yellow

$demoArgs = @(
    "-ExecutionPolicy", "Bypass",
    "-File", $DemoScript,
    "-SameOriginApiProxy"
)
if ($SkipSmoke) {
    $demoArgs += "-SkipSmoke"
}

& powershell.exe @demoArgs
if ($LASTEXITCODE -ne 0) {
    throw "Local college-demo runtime failed to start."
}

try {
    $localReadiness = Invoke-RestMethod -Uri "http://127.0.0.1:3000/v1/runtime/readiness" -TimeoutSec 15
    if (-not $localReadiness) {
        throw "empty readiness response"
    }
}
catch {
    throw "The same-origin API proxy is not ready. $($_.Exception.Message)"
}

$stdout = Join-Path $TunnelRoot "tunnel.stdout.log"
$stderr = Join-Path $TunnelRoot "tunnel.stderr.log"
$urlFile = Join-Path $TunnelRoot "public_url.txt"
foreach ($path in @($stdout, $stderr, $urlFile)) {
    if (Test-Path $path) { Remove-Item -Force $path }
}

Write-Host "Starting a temporary HTTPS tunnel..." -ForegroundColor Yellow
Write-Host "The URL exists only while the tunnel process is running."

$cloudflaredCommand = Get-Command "cloudflared" -ErrorAction SilentlyContinue
if ($cloudflaredCommand) {
    $tunnelMode = "cloudflared"
    Write-Host "Tunnel transport: installed cloudflared (stable Quick Tunnel path)." -ForegroundColor Green
    $tunnel = Start-Process -FilePath $cloudflaredCommand.Source -ArgumentList @(
        "tunnel",
        "--url",
        "http://127.0.0.1:3000"
    ) -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru -WindowStyle Hidden
}
else {
    $npxCommand = Get-Command "npx.cmd" -ErrorAction SilentlyContinue
    if (-not $npxCommand) {
        $npxCommand = Get-Command "npx" -ErrorAction SilentlyContinue
    }
    if (-not $npxCommand) {
        throw "Neither cloudflared nor npx was found. Install cloudflared, or install Node.js 20+ and run scripts\prepare_college_demo.ps1 first."
    }

    $tunnelMode = "wrangler"
    Write-Host "Tunnel transport: Wrangler Quick Tunnel fallback." -ForegroundColor Yellow
    $tunnel = Start-Process -FilePath $npxCommand.Source -ArgumentList @(
        "--yes",
        "wrangler@latest",
        "tunnel",
        "quick-start",
        "http://127.0.0.1:3000"
    ) -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru -WindowStyle Hidden
}

$deadline = (Get-Date).AddSeconds($TunnelStartupSeconds)
$publicUrl = $null
while ((Get-Date) -lt $deadline) {
    if ($tunnel.HasExited) {
        $combined = @()
        if (Test-Path $stdout) { $combined += Get-Content $stdout -Raw }
        if (Test-Path $stderr) { $combined += Get-Content $stderr -Raw }
        throw "Tunnel process ($tunnelMode) exited before publishing a URL.`n$($combined -join "`n")"
    }

    $combined = ""
    if (Test-Path $stdout) { $combined += (Get-Content $stdout -Raw) }
    if (Test-Path $stderr) { $combined += "`n" + (Get-Content $stderr -Raw) }
    $match = [regex]::Match($combined, "https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    if ($match.Success) {
        $publicUrl = $match.Value.TrimEnd('/')
        break
    }
    Start-Sleep -Seconds 2
}

if (-not $publicUrl) {
    Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue
    throw "The tunnel ($tunnelMode) did not publish a URL within $TunnelStartupSeconds seconds. See $stdout and $stderr."
}

Write-Host "Verifying the public dashboard and proxied API..." -ForegroundColor Yellow
$verified = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $page = Invoke-WebRequest -Uri "$publicUrl/competition" -UseBasicParsing -TimeoutSec 10
        $api = Invoke-RestMethod -Uri "$publicUrl/v1/runtime/readiness" -TimeoutSec 10
        if ($page.StatusCode -eq 200 -and $api) {
            $verified = $true
            break
        }
    }
    catch {
        Start-Sleep -Seconds 2
    }
}

if (-not $verified) {
    Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue
    throw "The public tunnel URL was created but end-to-end verification failed."
}

Set-Content -Path $urlFile -Value $publicUrl -Encoding UTF8

Write-Host ""
Write-Host "=== COMPETITION DASHBOARD ONLINE ===" -ForegroundColor Green
Write-Host "Tunnel:    $tunnelMode"
Write-Host "Dashboard: $publicUrl/competition" -ForegroundColor Cyan
Write-Host "Accuracy:  $publicUrl/accuracy"
Write-Host "Runtime:   $publicUrl/runtime"
Write-Host "Predict:   $publicUrl/predict"
Write-Host "Live eval: $publicUrl/live-evaluation"
Write-Host ""
Write-Host "Public URL file: $urlFile"
Write-Host "Tunnel PID: $($tunnel.Id)"
Write-Host "Closing that tunnel process makes the public URL stop working."

Start-Process "$publicUrl/competition"