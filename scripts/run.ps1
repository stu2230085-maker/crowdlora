# CrowdLoRA 1-command launcher for Windows PowerShell
# Usage:
#   irm https://raw.githubusercontent.com/stu2230085-maker/crowdlora/main/scripts/run.ps1 | iex

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"

$RepoSlug = if ($env:CROWDLORA_REPO) { $env:CROWDLORA_REPO } else { "stu2230085-maker/crowdlora" }
$Branch   = if ($env:CROWDLORA_BRANCH) { $env:CROWDLORA_BRANCH } else { "main" }
$BaseDir  = if ($env:CROWDLORA_HOME) { $env:CROWDLORA_HOME } else { Join-Path $HOME ".crowdlora" }
$RepoDir  = Join-Path $BaseDir "repo"
$WorkDir  = Join-Path $BaseDir "work"
$BinDir   = Join-Path $BaseDir "bin"

New-Item -ItemType Directory -Force -Path $BaseDir, $WorkDir, $BinDir | Out-Null
$env:PATH = "$BinDir;$(Join-Path $HOME '.local\bin');$(Join-Path $HOME '.cargo\bin');$env:PATH"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " CrowdLoRA One-Command Launcher (Windows PowerShell)" -ForegroundColor Cyan
Write-Host " Repository: https://github.com/$RepoSlug"
Write-Host " Workspace : $BaseDir"
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Ensure uv is installed (no admin privileges required)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/4] Installing uv package manager ..." -ForegroundColor Yellow
    Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
    $env:PATH = "$BinDir;$(Join-Path $HOME '.local\bin');$(Join-Path $HOME '.cargo\bin');$env:PATH"
}

# 2. Fetch or update repository (works even if git is not installed)
Write-Host "[2/4] Preparing CrowdLoRA scripts ..." -ForegroundColor Yellow
if (Get-Command git -ErrorAction SilentlyContinue) {
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (Test-Path (Join-Path $RepoDir ".git")) {
            git -C $RepoDir fetch --quiet origin $Branch 2>$null
            git -C $RepoDir checkout --quiet $Branch 2>$null
            git -C $RepoDir pull --quiet --ff-only origin $Branch 2>$null
        } else {
            if (Test-Path $RepoDir) { Remove-Item -Recurse -Force $RepoDir }
            git clone --depth 1 --branch $Branch "https://github.com/$RepoSlug.git" $RepoDir
            if ($LASTEXITCODE -ne 0) { throw "git clone failed with exit code $LASTEXITCODE" }
        }
    } finally {
        $ErrorActionPreference = $PrevEap
    }
} else {
    $TmpZip = Join-Path $BaseDir "repo.zip"
    $TmpExtract = Join-Path $BaseDir "repo_extract"
    Invoke-WebRequest -Uri "https://github.com/$RepoSlug/archive/refs/heads/$Branch.zip" -OutFile $TmpZip -UseBasicParsing
    if (Test-Path $TmpExtract) { Remove-Item -Recurse -Force $TmpExtract }
    Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force
    $InnerDir = Get-ChildItem -Path $TmpExtract -Directory | Select-Object -First 1
    if (Test-Path $RepoDir) { Remove-Item -Recurse -Force $RepoDir }
    Move-Item -Path $InnerDir.FullName -Destination $RepoDir
    Remove-Item -Recurse -Force $TmpZip, $TmpExtract -ErrorAction SilentlyContinue
}

# 3. Best-effort standalone GitHub CLI (`gh.exe`) setup for one-click browser PR auth
if (-not (Get-Command gh -ErrorAction SilentlyContinue) -and -not $env:GH_TOKEN -and -not $env:GITHUB_TOKEN) {
    try {
        $Arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "amd64" }
        $Latest = Invoke-RestMethod -Uri "https://api.github.com/repos/cli/cli/releases/latest" -Headers @{ "User-Agent" = "CrowdLoRA" }
        $GhVer = ($Latest.tag_name -replace '^v', '')
        if ($GhVer) {
            Write-Host "[Info] Installing standalone gh CLI v$GhVer into $BinDir ..." -ForegroundColor DarkCyan
            $GhZip = Join-Path $BaseDir "gh.zip"
            $GhTmp = Join-Path $BaseDir "gh_tmp"
            Invoke-WebRequest -Uri "https://github.com/cli/cli/releases/download/v$GhVer/gh_${GhVer}_windows_${Arch}.zip" -OutFile $GhZip -UseBasicParsing
            if (Test-Path $GhTmp) { Remove-Item -Recurse -Force $GhTmp }
            Expand-Archive -Path $GhZip -DestinationPath $GhTmp -Force
            $GhExe = Get-ChildItem -Path $GhTmp -Filter "gh.exe" -Recurse | Select-Object -First 1
            if ($GhExe) { Copy-Item $GhExe.FullName (Join-Path $BinDir "gh.exe") -Force }
            Remove-Item -Recurse -Force $GhZip, $GhTmp -ErrorAction SilentlyContinue
        }
    } catch {
        Write-Host "[Info] Skipping optional gh CLI install (local ZIP backup remains available)." -ForegroundColor DarkYellow
    }
}

# 4. Detect NVIDIA GPU & install exact lockfile environment
Push-Location $RepoDir
try {
    $NvidiaSmi = $null
    $CmdSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($CmdSmi) {
        $NvidiaSmi = $CmdSmi.Source
    } elseif (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe") {
        $NvidiaSmi = "$env:SystemRoot\System32\nvidia-smi.exe"
    }

    $UseCuda = $false
    if ($NvidiaSmi) {
        try {
            $VramRaw = (& $NvidiaSmi --query-gpu=memory.total --format=csv,noheader,nounits | Select-Object -First 1).Trim()
            if ([int]$VramRaw -ge 6000) {
                $UseCuda = $true
                Write-Host "[3/4] NVIDIA GPU detected (${VramRaw} MB VRAM) -> syncing Windows CUDA 4-bit QLoRA environment ..." -ForegroundColor Green
            }
        } catch {
            $UseCuda = $false
        }
    }

    if ($UseCuda) {
        uv sync --frozen --python 3.12 --extra cuda
    } else {
        Write-Host "[3/4] No >=6GB NVIDIA GPU detected -> syncing lightweight dataset-only environment ..." -ForegroundColor Yellow
        uv sync --frozen --python 3.12
    }

    Write-Host "[4/4] Launching CrowdLoRA pipeline ..." -ForegroundColor Cyan
    uv run crowdlora run --work-dir $WorkDir @args
} finally {
    Pop-Location
}
