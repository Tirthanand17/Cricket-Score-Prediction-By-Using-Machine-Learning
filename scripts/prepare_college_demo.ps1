param(
    [string]$DemoDate = "2026-09-14",
    [switch]$ForceDownload
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DemoRoot = Join-Path $RepoRoot "demo_assets"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
foreach ($command in "python", "node", "npm.cmd", "curl.exe") {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
        throw "Missing $command. Install Python 3.12, Node.js 24 and curl."
    }
}

Push-Location $RepoRoot
try {
    if (-not (Test-Path $VenvPython)) {
        & python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw "Failed to create the Python environment." }
    }
    & $VenvPython -m pip install -e ".[api]"
    if ($LASTEXITCODE -ne 0) { throw "Backend dependency installation failed." }
    & npm.cmd --prefix frontend ci --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw "Frontend dependency installation failed." }

    $options = @("--prepare-only", "--date", $DemoDate)
    if ($ForceDownload) { $options += "--force" }
    & $VenvPython -m scripts.local_demo @options
    if ($LASTEXITCODE -ne 0) { throw "Model preparation failed. Rerun to resume downloads." }

    $paths = Get-Content -Raw -Encoding UTF8 (Join-Path $DemoRoot "demo-paths.json") | ConvertFrom-Json
    $lines = foreach ($name in "T20_MODEL_PATH", "T20_PLAYER_CONTEXT_PATH", "ODI_MODEL_PATH", "ODI_CONTEXT_PATH", "TEST_MODEL_PATH", "TEST_CONTEXT_PATH") {
        $value = $paths.$name
        if (-not (Test-Path -LiteralPath $value)) { throw "Missing path for $name" }
        "`$env:${name}='$($value.Replace("'", "''"))'"
    }
    $lines += "`$env:NEXT_PUBLIC_API_URL='http://127.0.0.1:8000'"
    Set-Content -Path (Join-Path $DemoRoot "demo.env.ps1") -Value $lines -Encoding UTF8
    Write-Host "Models ready. Start with powershell -File scripts\run_college_demo.ps1"
}
finally {
    Pop-Location
}
