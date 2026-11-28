# CrowdLoRA 1-command launcher for Windows PowerShell
# Usage (pinned release tag recommended):
#   irm https://raw.githubusercontent.com/stu2230085-maker/crowdlora/v0.1.1/scripts/run.ps1 | iex

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"

$RepoSlug = if ($env:CROWDLORA_REPO) { $env:CROWDLORA_REPO } else { "stu2230085-maker/crowdlora" }
$Ref      = if ($env:CROWDLORA_REF) { $env:CROWDLORA_REF } elseif ($env:CROWDLORA_BRANCH) { $env:CROWDLORA_BRANCH } else { "v0.1.1" }
$BaseDir  = if ($env:CROWDLORA_HOME) { $env:CROWDLORA_HOME } else { Join-Path $HOME ".crowdlora" }
$RepoDir  = Join-Path $BaseDir "repo"
$WorkDir  = Join-Path $BaseDir "work"
$BinDir   = Join-Path $BaseDir "bin"

New-Item -ItemType Directory -Force -Path $BaseDir, $WorkDir, $BinDir | Out-Null
$env:PATH = "$BinDir;$(Join-Path $HOME '.local\bin');$(Join-Path $HOME '.cargo\bin');$env:PATH"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " CrowdLoRA One-Command Launcher (Windows PowerShell)" -ForegroundColor Cyan
Write-Host " Repository: https://github.com/$RepoSlug (ref: $Ref)"
Write-Host " Workspace : $BaseDir"
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Ensure uv is installed (no admin privileges required)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Installing uv package manager ..." -ForegroundColor Yellow
    Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
    $env:PATH = "$BinDir;$(Join-Path $HOME '.local\bin');$(Join-Path $HOME '.cargo\bin');$env:PATH"
}

# 2. Fetch repository at pinned tag / commit SHA / branch (works even if git is not installed)
Write-Host "[2/5] Preparing CrowdLoRA scripts (ref: $Ref) ..." -ForegroundColor Yellow
if (Get-Command git -ErrorAction SilentlyContinue) {
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (Test-Path (Join-Path $RepoDir ".git")) {
            git -C $RepoDir remote set-url origin "https://github.com/$RepoSlug.git" 2>$null
        } else {
            if (Test-Path $RepoDir) { Remove-Item -Recurse -Force $RepoDir }
            New-Item -ItemType Directory -Force -Path $RepoDir | Out-Null
            git -C $RepoDir init --quiet
            git -C $RepoDir remote add origin "https://github.com/$RepoSlug.git"
        }
        git -C $RepoDir fetch --quiet --depth 1 origin $Ref
        if ($LASTEXITCODE -ne 0) { throw "git fetch failed for ref '$Ref' with exit code $LASTEXITCODE" }
        git -C $RepoDir -c advice.detachedHead=false checkout --quiet --force FETCH_HEAD
        if ($LASTEXITCODE -ne 0) { throw "git checkout failed for ref '$Ref' with exit code $LASTEXITCODE" }
    } finally {
        $ErrorActionPreference = $PrevEap
    }
} else {
    $TmpZip = Join-Path $BaseDir "repo.zip"
    $TmpExtract = Join-Path $BaseDir "repo_extract"
    Invoke-WebRequest -Uri "https://github.com/$RepoSlug/archive/$Ref.zip" -OutFile $TmpZip -UseBasicParsing
    if (Test-Path $TmpExtract) { Remove-Item -Recurse -Force $TmpExtract }
    Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force
    $InnerDir = Get-ChildItem -Path $TmpExtract -Directory | Select-Object -First 1
    if (Test-Path $RepoDir) { Remove-Item -Recurse -Force $RepoDir }
    Move-Item -Path $InnerDir.FullName -Destination $RepoDir
    Remove-Item -Recurse -Force $TmpZip, $TmpExtract -ErrorAction SilentlyContinue
}

# 3. Stage 1: Lightweight sync + GPU detection + mandatory opt-in consent BEFORE GB-scale downloads
Push-Location $RepoDir
try {
    Write-Host "[3/5] Syncing lightweight CLI environment for consent review ..." -ForegroundColor Yellow
    uv sync --frozen --python 3.12
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $NvidiaSmi = $null
    $CmdSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($CmdSmi) {
        $NvidiaSmi = $CmdSmi.Source
    } elseif (Test-Path "$env:SystemRoot\System32\nvidia-smi.exe") {
        $NvidiaSmi = "$env:SystemRoot\System32\nvidia-smi.exe"
    }

    $UseCuda = $false
    $ConsentMode = "collect_only"
    if ($NvidiaSmi) {
        try {
            $VramRaw = (& $NvidiaSmi --query-gpu=memory.total --format=csv,noheader,nounits | Select-Object -First 1).Trim()
            if ([int]$VramRaw -ge 6000) {
                $UseCuda = $true
                $ConsentMode = "train"
                Write-Host "[Info] NVIDIA GPU detected (${VramRaw} MB VRAM) -> 4-bit QLoRA train mode." -ForegroundColor Green
            }
        } catch {
            $UseCuda = $false
            $ConsentMode = "collect_only"
        }
    }
    if (-not $UseCuda) {
        Write-Host "[Info] No >=6GB NVIDIA GPU detected -> lightweight dataset-only mode." -ForegroundColor Yellow
    }

    $ConsentArgs = @("consent", "--accept", "--mode", $ConsentMode)
    if (($args -contains "--yes") -or ($args -contains "-y")) {
        $ConsentArgs += "--yes"
    }
    uv run crowdlora @ConsentArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # 4. Stage 2 (post-consent): SHA-256-verified optional gh CLI + CUDA sync (if GPU detected)
    if (-not (Get-Command gh -ErrorAction SilentlyContinue) -and -not $env:GH_TOKEN -and -not $env:GITHUB_TOKEN) {
        $GhZip = $null
        $GhSums = $null
        $GhTmp = $null
        try {
            $Arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "amd64" }
            $Latest = Invoke-RestMethod -Uri "https://api.github.com/repos/cli/cli/releases/latest" -Headers @{ "User-Agent" = "CrowdLoRA" }
            $GhVer = ($Latest.tag_name -replace '^v', '')
            if ($GhVer) {
                Write-Host "[Info] Installing SHA-256-verified gh CLI v$GhVer into $BinDir ..." -ForegroundColor DarkCyan
                $GhAsset = "gh_${GhVer}_windows_${Arch}.zip"
                $GhBaseUrl = "https://github.com/cli/cli/releases/download/v$GhVer"
                $GhZip = Join-Path $BaseDir $GhAsset
                $GhSums = Join-Path $BaseDir "gh_checksums.txt"
                $GhTmp = Join-Path $BaseDir "gh_tmp"
                Invoke-WebRequest -Uri "$GhBaseUrl/$GhAsset" -OutFile $GhZip -UseBasicParsing
                Invoke-WebRequest -Uri "$GhBaseUrl/gh_${GhVer}_checksums.txt" -OutFile $GhSums -UseBasicParsing

                $ExpectedLine = Get-Content $GhSums | Where-Object {
                    $_ -match ("^([0-9a-fA-F]{64})\s+" + [regex]::Escape($GhAsset) + "$")
                } | Select-Object -First 1
                if (-not $ExpectedLine) {
                    throw "Checksum entry for $GhAsset not found in gh_${GhVer}_checksums.txt"
                }
                $ExpectedSha = ($ExpectedLine -split '\s+')[0].ToLowerInvariant()
                $ActualSha = (Get-FileHash -Path $GhZip -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($ActualSha -ne $ExpectedSha) {
                    throw "SHA-256 mismatch for $GhAsset (expected $ExpectedSha, got $ActualSha)"
                }

                if (Test-Path $GhTmp) { Remove-Item -Recurse -Force $GhTmp }
                Expand-Archive -Path $GhZip -DestinationPath $GhTmp -Force
                $GhExe = Get-ChildItem -Path $GhTmp -Filter "gh.exe" -Recurse | Select-Object -First 1
                if ($GhExe) { Copy-Item $GhExe.FullName (Join-Path $BinDir "gh.exe") -Force }
            }
        } catch {
            Write-Host "[Warn] Skipping optional gh CLI install ($($_.Exception.Message)); local ZIP backup remains available." -ForegroundColor DarkYellow
        } finally {
            foreach ($p in @($GhZip, $GhSums, $GhTmp)) {
                if ($p -and (Test-Path $p)) { Remove-Item -Recurse -Force $p -ErrorAction SilentlyContinue }
            }
        }
    }

    if ($UseCuda) {
        Write-Host "[4/5] Consent granted -> syncing Windows CUDA 4-bit QLoRA environment (~3-4 GB) ..." -ForegroundColor Green
        uv sync --frozen --python 3.12 --extra cuda
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host "[4/5] Consent granted -> using lightweight dataset-only environment." -ForegroundColor Yellow
    }

    Write-Host "[5/5] Launching CrowdLoRA pipeline ..." -ForegroundColor Cyan
    uv run crowdlora run --work-dir $WorkDir @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
