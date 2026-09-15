param(
    [string]$DemoDate = "2026-09-14",
    [switch]$ForceDownload
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DemoRoot = Join-Path $RepoRoot "demo_assets"
$Downloads = Join-Path $DemoRoot "downloads"
$Reconstructed = Join-Path $DemoRoot "reconstructed"
$Extracted = Join-Path $DemoRoot "extracted"
$ContextRoot = Join-Path $DemoRoot "t20_context_data"
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Repository = "Tirthanand17/Cricket-Score-Prediction-By-Using-Machine-Learning"
$ReleaseTag = "production-artifacts-2026-09-14-v1"
$ReleaseBase = "https://github.com/$Repository/releases/download/$ReleaseTag"

Write-Host "=== Cricket Intelligence · College Demo Preparation ===" -ForegroundColor Cyan
Write-Host "Repository: $RepoRoot"
Write-Host "Demo date: $DemoDate"

foreach ($path in @($DemoRoot, $Downloads, $Reconstructed, $Extracted, $ContextRoot)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

$rootPath = [System.IO.Path]::GetPathRoot($RepoRoot)
if ($rootPath) {
    $driveName = $rootPath.TrimEnd('\').TrimEnd(':')
    $drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
    if ($drive -and $drive.Free -lt 25GB) {
        Write-Warning "Less than 25 GB free disk space is available. The exact frozen artifacts are large; free additional space before continuing if extraction fails."
    }
}

function Require-Command([string]$Name, [string]$Hint) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "$Name was not found. $Hint"
    }
}

Require-Command "python" "Install Python 3.11+ and add it to PATH."
Require-Command "node" "Install Node.js 20+ and add it to PATH."
Require-Command "npm" "Install Node.js/npm and add it to PATH."

$pythonVersion = & python -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
Write-Host "Python: $pythonVersion"
Write-Host "Node: $(& node --version)"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python virtual environment..." -ForegroundColor Yellow
    & python -m venv (Join-Path $RepoRoot ".venv")
}

Write-Host "Installing/updating backend dependencies..." -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -e "${RepoRoot}[api,dev]"

Write-Host "Installing/updating frontend dependencies..." -ForegroundColor Yellow
Push-Location (Join-Path $RepoRoot "frontend")
try {
    & npm install
}
finally {
    Pop-Location
}

function Get-AuthenticatedGitHubCli {
    $gh = Get-Command "gh" -ErrorAction SilentlyContinue
    if (-not $gh) {
        return $null
    }

    & $gh.Source auth status --hostname github.com *> $null
    if ($LASTEXITCODE -ne 0) {
        return $null
    }
    return [string]$gh.Source
}

$GitHubCli = Get-AuthenticatedGitHubCli
if ($GitHubCli) {
    Write-Host "Authenticated GitHub CLI detected for private release downloads." -ForegroundColor Green
}
else {
    Write-Host "Authenticated GitHub CLI not detected. Existing local artifacts will still be reused." -ForegroundColor Yellow
}

function Download-File([string]$Name) {
    $target = Join-Path $Downloads $Name
    if ((Test-Path $target) -and -not $ForceDownload) {
        Write-Host "Using existing download: $Name"
        return
    }

    if (Test-Path $target) {
        Remove-Item -Force $target
    }

    Write-Host "Downloading $Name ..." -ForegroundColor Yellow

    if ($GitHubCli) {
        & $GitHubCli release download $ReleaseTag `
            --repo $Repository `
            --pattern $Name `
            --dir $Downloads `
            --clobber
        if ($LASTEXITCODE -eq 0 -and (Test-Path $target)) {
            return
        }
        if (Test-Path $target) { Remove-Item -Force $target }
        Write-Warning "Authenticated GitHub CLI download failed for $Name; trying the direct release URL."
    }

    $url = "$ReleaseBase/$Name"
    $directDownloadSucceeded = $false
    try {
        if (Get-Command "curl.exe" -ErrorAction SilentlyContinue) {
            & curl.exe -L --fail --retry 3 --retry-delay 3 --output $target $url
            $directDownloadSucceeded = ($LASTEXITCODE -eq 0 -and (Test-Path $target))
        }
        else {
            Invoke-WebRequest -Uri $url -OutFile $target -UseBasicParsing
            $directDownloadSucceeded = Test-Path $target
        }
    }
    catch {
        $directDownloadSucceeded = $false
    }

    if ($directDownloadSucceeded) {
        return
    }

    if (Test-Path $target) { Remove-Item -Force $target }
    throw @"
Unable to download private release asset: $Name

The repository is private. Use one of these safe options:
1. Install GitHub CLI: winget install --id GitHub.cli
2. Authenticate once: gh auth login
3. Re-run this preparation command.

No token should be placed in the repository. You can also manually place the exact release asset in:
$Downloads
"@
}

$releaseFiles = @(
    "t20.manifest.json",
    "t20-actions-artifact.zip.part-0001",
    "t20-actions-artifact.zip.part-0002",
    "t20-actions-artifact.zip.part-0003",
    "odi.manifest.json",
    "odi-actions-artifact.zip.part-0001",
    "test.manifest.json",
    "test-actions-artifact.zip.part-0001"
)
foreach ($file in $releaseFiles) { Download-File $file }

function Reconstruct-Artifact([string]$Format, [string]$ManifestName, [string]$OutputName) {
    $manifest = Join-Path $Downloads $ManifestName
    $output = Join-Path $Reconstructed $OutputName
    Write-Host "Verifying and reconstructing $Format exact artifact bytes..." -ForegroundColor Yellow
    & $VenvPython (Join-Path $RepoRoot "scripts\durable_artifact_parts.py") verify `
        --manifest $manifest `
        --parts-dir $Downloads `
        --reconstructed-output $output | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) { throw "$Format artifact verification failed" }
    return [string]$output
}

$t20Zip = Reconstruct-Artifact "T20" "t20.manifest.json" "t20-actions-artifact.zip"
$odiZip = Reconstruct-Artifact "ODI" "odi.manifest.json" "odi-actions-artifact.zip"
$testZip = Reconstruct-Artifact "Test" "test.manifest.json" "test-actions-artifact.zip"

function Expand-ZipExact([string]$ZipPath, [string]$Destination) {
    if (Test-Path $Destination) { Remove-Item -Recurse -Force $Destination }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Write-Host "Extracting $(Split-Path -Leaf $ZipPath) ..." -ForegroundColor Yellow
    $code = @'
import pathlib, sys, zipfile
archive = pathlib.Path(sys.argv[1])
dest = pathlib.Path(sys.argv[2])
with zipfile.ZipFile(archive) as zf:
    zf.extractall(dest)
print(f"extracted={archive.name} -> {dest}")
'@
    & $VenvPython -c $code $ZipPath $Destination
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $ZipPath" }
}

$t20Extract = Join-Path $Extracted "t20"
$odiExtract = Join-Path $Extracted "odi"
$testExtract = Join-Path $Extracted "test"
Expand-ZipExact $t20Zip $t20Extract
Expand-ZipExact $odiZip $odiExtract
Expand-ZipExact $testZip $testExtract

$t20Manifest = Get-ChildItem -Path $t20Extract -Recurse -Filter "manifest.json" -File | Select-Object -First 1
$odiModel = Get-ChildItem -Path $odiExtract -Recurse -Filter "odi-model.joblib" -File | Select-Object -First 1
$odiContext = Get-ChildItem -Path $odiExtract -Recurse -Filter "odi-context.joblib" -File | Select-Object -First 1
$testModel = Get-ChildItem -Path $testExtract -Recurse -Filter "test_model.joblib" -File | Select-Object -First 1
$testContext = Get-ChildItem -Path $testExtract -Recurse -Filter "test_context.joblib" -File | Select-Object -First 1

if (-not $t20Manifest) { throw "T20 portable manifest was not found after extraction" }
if (-not $odiModel -or -not $odiContext) { throw "ODI production model/context pair was not found after extraction" }
if (-not $testModel -or -not $testContext) { throw "Test production model/context pair was not found after extraction" }

$t20PortableRoot = $t20Manifest.Directory.FullName
$t20Context = Join-Path $DemoRoot "t20_player_context_$DemoDate.joblib"

if (-not (Test-Path $t20Context)) {
    Write-Host "Building strict-before-date T20 player context for $DemoDate ..." -ForegroundColor Yellow
    $snapshotId = "college-demo-20260914"
    $rawRoot = Join-Path $ContextRoot "raw"
    $processedDir = Join-Path $ContextRoot "processed"
    $extractedDir = Join-Path $rawRoot "t20i\$snapshotId\extracted"

    & $VenvPython (Join-Path $RepoRoot "scripts\download_cricsheet.py") `
        --dataset t20i `
        --output-root $rawRoot `
        --snapshot-id $snapshotId `
        --lock-file (Join-Path $RepoRoot "config\cricsheet_t20_snapshot_lock.json") `
        --extract
    if ($LASTEXITCODE -ne 0) { throw "Locked T20 source download failed" }

    & $VenvPython (Join-Path $RepoRoot "scripts\build_dataset.py") `
        --extracted-dir $extractedDir `
        --output-dir $processedDir `
        --match-types T20 IT20
    if ($LASTEXITCODE -ne 0) { throw "T20 normalized dataset build failed" }

    & $VenvPython (Join-Path $RepoRoot "scripts\build_t20_player_context.py") `
        --data-dir $processedDir `
        --before-date $DemoDate `
        --output $t20Context
    if ($LASTEXITCODE -ne 0) { throw "T20 player-context build failed" }
}

function Escape-SingleQuoted([string]$Value) {
    return $Value.Replace("'", "''")
}

$envFile = Join-Path $DemoRoot "demo.env.ps1"
$envContent = @"
# Generated by scripts/prepare_college_demo.ps1
`$env:T20_MODEL_PATH='$(Escape-SingleQuoted $t20PortableRoot)'
`$env:T20_PLAYER_CONTEXT_PATH='$(Escape-SingleQuoted $t20Context)'
`$env:ODI_MODEL_PATH='$(Escape-SingleQuoted $odiModel.FullName)'
`$env:ODI_CONTEXT_PATH='$(Escape-SingleQuoted $odiContext.FullName)'
`$env:TEST_MODEL_PATH='$(Escape-SingleQuoted $testModel.FullName)'
`$env:TEST_CONTEXT_PATH='$(Escape-SingleQuoted $testContext.FullName)'
`$env:NEXT_PUBLIC_API_URL='http://127.0.0.1:8000'
"@
Set-Content -Path $envFile -Value $envContent -Encoding UTF8

Write-Host ""
Write-Host "=== PREPARATION COMPLETE ===" -ForegroundColor Green
Write-Host "Verified model artifacts and contexts are ready."
Write-Host "Environment file: $envFile"
Write-Host "Next command:"
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\run_competition_tunnel.ps1" -ForegroundColor Cyan
