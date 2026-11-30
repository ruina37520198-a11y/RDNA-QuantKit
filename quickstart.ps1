<#
.SYNOPSIS
    One-click Quickstart for RDNA-QuantKit (Windows x64 + AMD RDNA / ROCm HIP).
.DESCRIPTION
    1. Creates local Python virtualenv (`server_venv`) and installs `requirements.txt`.
    2. Downloads prebuilt `rdna9070.exe` from GitHub Releases if not already present.
    3. Downloads `Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf` from Hugging Face if `-Model` is not provided.
    4. Starts the OpenAI-compatible resident server (`http://127.0.0.1:8090`).
#>
param(
    [string]$Model       = "",
    [string]$HfRepo      = "Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M",
    [string]$HfFile      = "Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf",
    [string]$ReleaseTag  = "v2.14.6",
    [string]$GhRepo      = "ruina37520198-a11y/RDNA-QuantKit",
    [int]$Port           = 8090,
    [int]$MaxCtx         = 16384,
    [string]$Kv          = "q8_0",
    [string]$PhraseRules = "",
    [string]$RocmBin     = "",
    [string]$Python      = "",
    [switch]$SkipDownload,
    [switch]$NoStart
)

$ErrorActionPreference = "Stop"
$kit    = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPy = Join-Path $kit "server_venv\Scripts\python.exe"
$exe    = Join-Path $kit "rdna9070_engine\rdna9070.exe"
$reqTxt = Join-Path $kit "requirements.txt"

# 1. Ensure local Python virtualenv & dependencies
if (-not (Test-Path $venvPy)) {
    $basePy = if ($Python -ne "") { $Python } else { "python" }
    Write-Host "[QUICKSTART] Creating Python virtualenv at $kit\server_venv ..."
    & $basePy -m venv (Join-Path $kit "server_venv")
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python virtualenv (Python 3.10+ required)." }
}

$hasDeps = $true
try {
    & $venvPy -c "import fastapi, uvicorn, llguidance, httpx" 2>$null
    if ($LASTEXITCODE -ne 0) { $hasDeps = $false }
} catch {
    $hasDeps = $false
}
if (-not $hasDeps) {
    Write-Host "[QUICKSTART] Installing server dependencies from requirements.txt ..."
    & $venvPy -m pip install --upgrade pip
    & $venvPy -m pip install -r $reqTxt
    if ($LASTEXITCODE -ne 0) { throw "pip install -r requirements.txt failed." }
}

# 2. Ensure prebuilt rdna9070.exe + bundled ROCm runtime DLLs exist (download from GitHub Release ZIP if missing)
$needEngine = (-not (Test-Path $exe)) -or (-not (Test-Path (Join-Path (Split-Path -Parent $exe) "amdhip64_7.dll")))
if ($needEngine) {
    if ($SkipDownload) {
        if (-not (Test-Path $exe)) {
            throw "rdna9070.exe not found at $exe (rerun without -SkipDownload or extract GitHub Release ZIP)."
        }
    } else {
        $zipName = "RDNA-QuantKit-$ReleaseTag-Windows-x64.zip"
        $relUrl  = "https://github.com/$GhRepo/releases/download/$ReleaseTag/$zipName"
        $tmpZip  = Join-Path $env:TEMP $zipName
        Write-Host "[QUICKSTART] Downloading prebuilt engine + ROCm DLLs from $relUrl ..."
        Invoke-WebRequest -Uri $relUrl -OutFile $tmpZip -UseBasicParsing
        $tmpDir = Join-Path $env:TEMP ("rdna_extract_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
        Expand-Archive -Path $tmpZip -DestinationPath $tmpDir -Force
        $foundExe = Get-ChildItem -Path $tmpDir -Recurse -Filter "rdna9070.exe" | Select-Object -First 1
        if (-not $foundExe) {
            throw "rdna9070.exe not found inside $zipName"
        }
        $srcEngDir = $foundExe.DirectoryName
        $dstEngDir = Split-Path -Parent $exe
        New-Item -ItemType Directory -Force -Path $dstEngDir | Out-Null
        Copy-Item -Force "$srcEngDir\rdna9070.exe" $exe
        Get-ChildItem -Path $srcEngDir -Filter "*.dll" | ForEach-Object {
            Copy-Item -Force $_.FullName (Join-Path $dstEngDir $_.Name)
        }
        $srcLic = Join-Path $srcEngDir "licenses"
        if (Test-Path $srcLic) {
            Copy-Item -Recurse -Force $srcLic (Join-Path $dstEngDir "licenses")
        }
        Remove-Item -Recurse -Force $tmpDir, $tmpZip -ErrorAction SilentlyContinue
        Write-Host "[QUICKSTART] Installed self-contained engine + ROCm DLLs into: $dstEngDir"
    }
}

# 3. Ensure model GGUF exists (resumable download from Hugging Face if missing)
if ($Model -eq "") {
    $Model = Join-Path $kit "models_9b\$HfFile"
}
if (-not (Test-Path $Model)) {
    if ($SkipDownload) {
        throw "Model GGUF not found at $Model (rerun without -SkipDownload or pass -Model <path>)."
    }
    $modelDir = Split-Path -Parent $Model
    New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
    $hfUrl = "https://huggingface.co/$HfRepo/resolve/main/$HfFile"
    Write-Host "[QUICKSTART] Downloading model weight (~5.24 GiB) from $hfUrl ..."
    $curlExe = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curlExe) {
        & $curlExe.Source -L -C - --retry 3 --progress-bar -o $Model $hfUrl
        if ($LASTEXITCODE -ne 0) { throw "curl.exe failed to download $hfUrl" }
    } else {
        Invoke-WebRequest -Uri $hfUrl -OutFile $Model -UseBasicParsing
    }
    Write-Host "[QUICKSTART] Model saved to: $Model"
}

# 4. Verify Windows ROCm runtime DLL visibility
$dllDirs = @()
if ($RocmBin -ne "") { $dllDirs += ($RocmBin -split ";") }
if ($env:RDNA_ROCM_BIN) { $dllDirs += ($env:RDNA_ROCM_BIN -split ";") }
if ($env:ROCM_PATH) { $dllDirs += (Join-Path $env:ROCM_PATH "bin") }
$dllDirs += (Split-Path -Parent $exe)
$dllDirs += ($env:PATH -split ";")
$hasHip = $false
foreach ($d in $dllDirs) {
    if ($d -and (Test-Path (Join-Path $d "amdhip64_7.dll"))) { $hasHip = $true; break }
}
if (-not $hasHip) {
    Write-Warning (
        "amdhip64_7.dll was not detected in PATH or -RocmBin. " +
        "rdna9070.exe requires Windows AMD ROCm 7 HIP runtime DLLs (amdhip64_7.dll, rocblas.dll, libhipblaslt.dll). " +
        "Pass -RocmBin <dir> or set `$env:RDNA_ROCM_BIN if startup reports STATUS_DLL_NOT_FOUND."
    )
}

if ($NoStart) {
    Write-Host "[QUICKSTART] Setup complete (-NoStart specified). Run .\start_rdna_server.ps1 to start."
    exit 0
}

# 5. Launch resident OpenAI server
Write-Host "[QUICKSTART] Starting RDNA-QuantKit OpenAI Server on http://127.0.0.1:$Port ..."
$startArgs = @{
    Model  = $Model
    Port   = $Port
    MaxCtx = $MaxCtx
    Kv     = $Kv
    Python = $venvPy
    NoMtp  = $true
}
if ($PhraseRules -ne "") { $startArgs["PhraseRules"] = $PhraseRules }
if ($RocmBin -ne "")     { $startArgs["RocmBin"]     = $RocmBin }

& (Join-Path $kit "start_rdna_server.ps1") @startArgs
exit $LASTEXITCODE
