# ChessLens First-Run Auto-Setup (Windows PowerShell 5.1+)
# Idempotent: skips any component that is already installed.

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$PythonW = Join-Path $Root ".venv\Scripts\pythonw.exe"
$SfDir = Join-Path $Root "assets\stockfish"
$SfExe = Join-Path $SfDir "stockfish.exe"
$Lc0Dir = Join-Path $Root "assets\lc0"
$Lc0Exe = Join-Path $Lc0Dir "lc0.exe"
$Lc0Weights = Join-Path $Lc0Dir "weights.pb.gz"

$SfUrl = "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-windows-x86-64-universal.zip"
$Lc0Url = "https://github.com/LeelaChessZero/lc0/releases/download/v0.32.1/lc0-v0.32.1-windows-onnx-dml.zip"
$WeightsUrl = "https://storage.lczero.org/files/networks-contrib/t1-256x10-distilled-swa-2432500.pb.gz"

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $fallback = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $fallback) { return $fallback }
    return $null
}

Push-Location $Root
try {
    Write-Host "=== ChessLens Setup ===" -ForegroundColor Cyan

    # 1. Python 3.12 virtual environment & dependencies via uv
    if (-not (Test-Path $PythonW)) {
        Write-Host "[1/3] Setting up Python environment (.venv)..." -ForegroundColor Yellow
        $uvPath = Find-Uv
        if (-not $uvPath) {
            Write-Host "      Installing uv package manager..."
            Invoke-RestMethod "https://astral.sh/uv/install.ps1" | Invoke-Expression
            $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
            $uvPath = Find-Uv
        }
        if (-not $uvPath) {
            throw "Failed to install or locate 'uv'. Install it manually from https://docs.astral.sh/uv/ and try again."
        }
        & $uvPath sync --python 3.12
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PythonW)) {
            throw "uv sync failed (exit code $LASTEXITCODE)."
        }
        Write-Host "      Done." -ForegroundColor Green
    } else {
        Write-Host "[1/3] Python environment already ready." -ForegroundColor Green
    }

    # 2. Stockfish 19 CPU engine (required)
    if (-not (Test-Path $SfExe)) {
        Write-Host "[2/3] Downloading Stockfish 19 (~81 MB)..." -ForegroundColor Yellow
        New-Item -ItemType Directory -Force -Path $SfDir | Out-Null
        $sfZip = Join-Path $env:TEMP "chesslens-sf19.zip"
        $sfTmp = Join-Path $env:TEMP "chesslens-sf19"
        if (Test-Path $sfTmp) { Remove-Item -Recurse -Force $sfTmp }
        try {
            curl.exe -fL --retry 3 -o $sfZip $SfUrl
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to download Stockfish 19 (curl exit code $LASTEXITCODE)."
            }
            Expand-Archive -Path $sfZip -DestinationPath $sfTmp -Force
            $exe = Get-ChildItem -Path $sfTmp -Recurse -File -Filter "stockfish*.exe" |
                Sort-Object Length -Descending |
                Select-Object -First 1
            if (-not $exe) {
                throw "Could not find stockfish*.exe inside downloaded archive."
            }
            Copy-Item -Path $exe.FullName -Destination $SfExe -Force
            Write-Host "      Installed Stockfish 19 to assets\stockfish\stockfish.exe." -ForegroundColor Green
        } finally {
            Remove-Item -Force -ErrorAction SilentlyContinue $sfZip
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $sfTmp
        }
    } else {
        Write-Host "[2/3] Stockfish 19 already installed." -ForegroundColor Green
    }

    # 3. Lc0 v0.32.1 onnx-dml GPU engine + compact weights (optional; graceful fallback)
    if (-not (Test-Path $Lc0Exe) -or -not (Test-Path $Lc0Weights)) {
        Write-Host "[3/3] Installing Lc0 v0.32.1 GPU engine (DirectML) + weights..." -ForegroundColor Yellow
        New-Item -ItemType Directory -Force -Path $Lc0Dir | Out-Null
        try {
            if (-not (Test-Path $Lc0Exe)) {
                $lc0Zip = Join-Path $env:TEMP "chesslens-lc0-dml.zip"
                $lc0Tmp = Join-Path $env:TEMP "chesslens-lc0-dml"
                if (Test-Path $lc0Tmp) { Remove-Item -Recurse -Force $lc0Tmp }
                try {
                    curl.exe -fL --retry 3 -o $lc0Zip $Lc0Url
                    if ($LASTEXITCODE -ne 0) {
                        throw "curl exit code $LASTEXITCODE"
                    }
                    Expand-Archive -Path $lc0Zip -DestinationPath $lc0Tmp -Force
                    Get-ChildItem -Path $lc0Tmp -Recurse -File |
                        Where-Object { $_.Name -eq "lc0.exe" -or $_.Extension -eq ".dll" } |
                        Copy-Item -Destination $Lc0Dir -Force
                } finally {
                    Remove-Item -Force -ErrorAction SilentlyContinue $lc0Zip
                    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $lc0Tmp
                }
            }
            if (-not (Test-Path $Lc0Weights)) {
                curl.exe -fL --retry 3 -o $Lc0Weights $WeightsUrl
                if ($LASTEXITCODE -ne 0) {
                    Remove-Item -Force -ErrorAction SilentlyContinue $Lc0Weights
                    throw "weights download curl exit code $LASTEXITCODE"
                }
            }
            Write-Host "      Installed Lc0 v0.32.1 + t1-256x10 weights." -ForegroundColor Green
        } catch {
            Write-Warning "Lc0 optional setup failed ($_). ChessLens will still run in Stockfish-only mode."
        }
    } else {
        Write-Host "[3/3] Lc0 GPU engine and weights already installed." -ForegroundColor Green
    }

    # 4. Create branded ChessLens shortcut with app logo icon
    $IcoPath = Join-Path $Root "assets\chesslens_logo.ico"
    $VbsPath = Join-Path $Root "Start-ChessLens.vbs"
    $LnkPath = Join-Path $Root "ChessLens.lnk"
    if ((Test-Path $IcoPath) -and (Test-Path $VbsPath)) {
        try {
            $wsh = New-Object -ComObject WScript.Shell
            $sc = $wsh.CreateShortcut($LnkPath)
            $sc.TargetPath = "wscript.exe"
            $sc.Arguments = "`"$VbsPath`""
            $sc.WorkingDirectory = $Root
            $sc.IconLocation = "$IcoPath,0"
            $sc.Description = "Launch ChessLens"
            $sc.Save()
            Write-Host "[4/4] Created ChessLens shortcut icon." -ForegroundColor Green
        } catch {
            Write-Warning "Could not create shortcut icon: $_"
        }
    }

    Write-Host "Ready! Launching ChessLens..." -ForegroundColor Cyan
} finally {
    Pop-Location
}
