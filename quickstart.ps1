<#
.SYNOPSIS
    One-click Quickstart for RDNA-QuantKit v2.20.0 (Windows x64 + AMD RDNA / ROCm HIP + RDNA 4 WMMA GQA FlashDecoding + Fused QKV/SwiGLU + Burst RPC + PASTA System Prompt Steering + Auto-dGPU + MiniCPM5 MoE + Bonsai PTQ1_0 + Native DFlash + CPU Embeddings).
.DESCRIPTION
    1. Creates local Python virtualenv (`server_venv`) and installs `requirements.txt`.
    2. Downloads prebuilt `rdna9070.exe` + `rdna_embed_cpu.exe` + matched ROCm 7 DLLs from GitHub Releases if missing.
    3. Downloads the selected Ornith-1.5-9B RDNA-GGUF (`Q4_M`, `Q5_M-E8`, or `Q6-E8`) from Hugging Face if `-Model` is not provided.
    4. Starts the OpenAI-compatible resident server (`http://127.0.0.1:8090`), automatically enabling `-CpuEmbd` for `-E8` models and optional `-DFlash` sidecar acceleration.
#>
param(
    [string]$Model          = "",
    [ValidateSet("Q4_M", "Q5_M-E8", "Q6-E8")]
    [string]$Quant          = "Q4_M",
    [string]$HfRepo         = "Roland2531/Ornith-1.5-9B-uncensored-RDNA-Q4_M",
    [string]$HfFile         = "",
    [string]$DFlash         = "",
    [string]$ReleaseTag     = "latest",
    [string]$GhRepo         = "ruina37520198-a11y/RDNA-QuantKit",
    [string]$Device         = "auto",
    [int]$Port              = 8090,
    [int]$MaxCtx            = 16384,
    [string]$Kv             = "q8_0",
    [string]$PhraseRules    = "",
    [string]$RocmBin        = "",
    [string]$Python         = "",
    [string]$EmbedModel     = "",
    [string]$EmbedTokenizer = "",
    [int]$EmbedThreads      = 6,
    [switch]$CpuEmbd,
    [switch]$NoDFlashAutoK1,
    [switch]$SkipDownload,
    [switch]$NoStart
)

$ErrorActionPreference = "Stop"
$kit    = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPy = Join-Path $kit "server_venv\Scripts\python.exe"
$exe    = Join-Path $kit "rdna9070_engine\rdna9070.exe"
$reqTxt = Join-Path $kit "requirements.txt"

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {}

$script:ResolvedReleaseTag = ""
function Resolve-ReleaseTag {
    param([string]$RequestedTag, [string]$Repo)
    if ($script:ResolvedReleaseTag -ne "") {
        return $script:ResolvedReleaseTag
    }
    $tag = if ($null -eq $RequestedTag) { "" } else { $RequestedTag.Trim() }
    if ($tag -eq "" -or $tag.ToLowerInvariant() -eq "latest") {
        $latestUrl = "https://github.com/$Repo/releases/latest"
        $resolved = ""
        # 1) Fast redirect-header probe (avoids GitHub REST API 60/hr unauthenticated rate limit)
        try {
            $req = [System.Net.HttpWebRequest]::Create($latestUrl)
            $req.Method = "HEAD"
            $req.AllowAutoRedirect = $false
            $req.Timeout = 15000
            $req.UserAgent = "RDNA-QuantKit-Quickstart"
            $resp = $req.GetResponse()
            try {
                $loc = $resp.Headers["Location"]
                if (-not $loc -and $resp.ResponseUri) { $loc = $resp.ResponseUri.AbsoluteUri }
                if ($loc -match "/releases/tag/([A-Za-z0-9][A-Za-z0-9._-]*)(?:[/?#]|$)" -and ($Matches[1] -notmatch "\.\.")) {
                    $resolved = $Matches[1]
                }
            } finally {
                $resp.Close()
            }
        } catch [System.Net.WebException] {
            if ($_.Exception.Response) {
                try {
                    $loc = $_.Exception.Response.Headers["Location"]
                    if ($loc -match "/releases/tag/([A-Za-z0-9][A-Za-z0-9._-]*)(?:[/?#]|$)" -and ($Matches[1] -notmatch "\.\.")) {
                        $resolved = $Matches[1]
                    }
                } finally {
                    $_.Exception.Response.Close()
                }
            }
        } catch {}

        # 2) Fallback: GitHub REST API
        if ($resolved -eq "") {
            try {
                $apiUrl = "https://api.github.com/repos/$Repo/releases/latest"
                $meta = Invoke-RestMethod -Uri $apiUrl -Headers @{ "User-Agent" = "RDNA-QuantKit-Quickstart" } -TimeoutSec 15
                if ($meta -and $meta.tag_name -and ($meta.tag_name -match "^[A-Za-z0-9][A-Za-z0-9._-]*$") -and ($meta.tag_name -notmatch "\.\.")) {
                    $resolved = [string]$meta.tag_name
                }
            } catch {}
        }

        if ($resolved -eq "") {
            throw "Failed to resolve latest release tag from $latestUrl. Check network access or pass an explicit tag (e.g. -ReleaseTag v2.20.0)."
        }
        Write-Host "[QUICKSTART] Resolved latest GitHub Release: $resolved"
        $script:ResolvedReleaseTag = $resolved
        return $resolved
    }

    if (($tag -notmatch "^[A-Za-z0-9][A-Za-z0-9._-]*$") -or ($tag -match "\.\.")) {
        throw "Invalid -ReleaseTag '$tag' (expected 'latest' or a tag like 'v2.20.0')."
    }
    $script:ResolvedReleaseTag = $tag
    return $tag
}

if ($HfFile -eq "") {
    $HfFile = "Ornith-1.5-9B-uncensored-RDNA-$Quant.gguf"
}
# Auto-enable --cpu-embd for Q5_M-E8 / Q6-E8 (lossless Q8I Host-RAM token_embd saves ~985 MiB VRAM at 0 tok/s loss)
$useCpuEmbd = $CpuEmbd.IsPresent -or ($Quant -match "-E8$") -or ($Model -match "-E8\.gguf$")

# 1. Ensure local Python virtualenv & dependencies
if (-not (Test-Path $venvPy)) {
    $basePy = if ($Python -ne "") { $Python } else { "python" }
    Write-Host "[QUICKSTART] Creating Python virtualenv at $kit\server_venv ..."
    & $basePy -m venv (Join-Path $kit "server_venv")
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python virtualenv (Python 3.10+ required)." }
}

$hasDeps = $true
try {
    & $venvPy -c "import fastapi, uvicorn, llguidance, httpx, tokenizers" 2>$null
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

# 2. Ensure prebuilt rdna9070.exe + core ROCm 7 DLLs (+ optional rdna_embed_cpu.exe) exist
$dstEngDir = Split-Path -Parent $exe
$dstCpuDir = Join-Path $kit "cpu_embed_engine"
$needEngine = (-not (Test-Path $exe)) -or (-not (Test-Path (Join-Path $dstEngDir "amdhip64_7.dll")))
if ($needEngine) {
    if ($SkipDownload) {
        if (-not (Test-Path $exe)) {
            throw "rdna9070.exe not found at $exe (rerun without -SkipDownload or extract GitHub Release ZIP)."
        }
    } else {
        $activeTag = Resolve-ReleaseTag -RequestedTag $ReleaseTag -Repo $GhRepo
        $zipName = "RDNA-QuantKit-$activeTag-Windows-x64.zip"
        $relUrl  = "https://github.com/$GhRepo/releases/download/$activeTag/$zipName"
        $tmpZip  = Join-Path $env:TEMP $zipName
        Write-Host "[QUICKSTART] Downloading prebuilt engine + core ROCm DLLs from $relUrl ..."
        Invoke-WebRequest -Uri $relUrl -OutFile $tmpZip -UseBasicParsing
        $tmpDir = Join-Path $env:TEMP ("rdna_extract_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
        Expand-Archive -Path $tmpZip -DestinationPath $tmpDir -Force
        $foundExe = Get-ChildItem -Path $tmpDir -Recurse -Filter "rdna9070.exe" | Select-Object -First 1
        if (-not $foundExe) {
            throw "rdna9070.exe not found inside $zipName"
        }
        $srcEngDir = $foundExe.DirectoryName
        New-Item -ItemType Directory -Force -Path $dstEngDir | Out-Null
        Copy-Item -Force "$srcEngDir\rdna9070.exe" $exe
        Get-ChildItem -Path $srcEngDir -Filter "*.dll" | ForEach-Object {
            Copy-Item -Force $_.FullName (Join-Path $dstEngDir $_.Name)
        }
        $srcLic = Join-Path $srcEngDir "licenses"
        if (Test-Path $srcLic) {
            Copy-Item -Recurse -Force $srcLic (Join-Path $dstEngDir "licenses")
        }
        $foundCpuExe = Get-ChildItem -Path $tmpDir -Recurse -Filter "rdna_embed_cpu.exe" | Select-Object -First 1
        if ($foundCpuExe) {
            New-Item -ItemType Directory -Force -Path $dstCpuDir | Out-Null
            Copy-Item -Force $foundCpuExe.FullName (Join-Path $dstCpuDir "rdna_embed_cpu.exe")
        }
        Remove-Item -Recurse -Force $tmpDir, $tmpZip -ErrorAction SilentlyContinue
        Write-Host "[QUICKSTART] Installed engine + core ROCm DLLs into: $dstEngDir"
    }
}

# 2b. Ensure matched amd_comgr.dll exists (auto-download paired ROCm7-Comgr-DLL.zip if missing)
$comgrCheckDirs = @($dstEngDir)
if ($RocmBin -ne "")    { $comgrCheckDirs += ($RocmBin -split ";") }
if ($env:RDNA_ROCM_BIN) { $comgrCheckDirs += ($env:RDNA_ROCM_BIN -split ";") }
if ($env:ROCM_PATH)     { $comgrCheckDirs += (Join-Path $env:ROCM_PATH "bin") }
$hasComgr = $false
foreach ($d in $comgrCheckDirs) {
    if ($d -and (Test-Path (Join-Path $d "amd_comgr.dll"))) { $hasComgr = $true; break }
}
if (-not $hasComgr -and -not $SkipDownload) {
    $activeTag    = Resolve-ReleaseTag -RequestedTag $ReleaseTag -Repo $GhRepo
    $comgrZipName = "RDNA-QuantKit-$activeTag-ROCm7-Comgr-DLL.zip"
    $comgrUrl     = "https://github.com/$GhRepo/releases/download/$activeTag/$comgrZipName"
    $tmpComgrZip  = Join-Path $env:TEMP $comgrZipName
    Write-Host "[QUICKSTART] Downloading matched ROCm 7 amd_comgr.dll from $comgrUrl ..."
    Invoke-WebRequest -Uri $comgrUrl -OutFile $tmpComgrZip -UseBasicParsing
    $tmpComgrDir = Join-Path $env:TEMP ("rdna_comgr_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    Expand-Archive -Path $tmpComgrZip -DestinationPath $tmpComgrDir -Force
    $foundComgr = Get-ChildItem -Path $tmpComgrDir -Recurse -Filter "amd_comgr.dll" | Select-Object -First 1
    if (-not $foundComgr) {
        throw "amd_comgr.dll not found inside $comgrZipName"
    }
    New-Item -ItemType Directory -Force -Path $dstEngDir | Out-Null
    Copy-Item -Force $foundComgr.FullName (Join-Path $dstEngDir "amd_comgr.dll")
    $srcComgrLic = Join-Path $foundComgr.DirectoryName "licenses"
    if (Test-Path $srcComgrLic) {
        New-Item -ItemType Directory -Force -Path (Join-Path $dstEngDir "licenses") | Out-Null
        Get-ChildItem -Path $srcComgrLic -File | ForEach-Object {
            Copy-Item -Force $_.FullName (Join-Path $dstEngDir "licenses\$($_.Name)")
        }
    }
    Remove-Item -Recurse -Force $tmpComgrDir, $tmpComgrZip -ErrorAction SilentlyContinue
    Write-Host "[QUICKSTART] Installed amd_comgr.dll into: $dstEngDir"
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
    Write-Host "[QUICKSTART] Downloading $HfFile from $hfUrl ..."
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
$hasComgrFinal = $false
foreach ($d in $dllDirs) {
    if ($d -and (Test-Path (Join-Path $d "amdhip64_7.dll"))) { $hasHip = $true }
    if ($d -and (Test-Path (Join-Path $d "amd_comgr.dll")))  { $hasComgrFinal = $true }
}
if (-not $hasHip -or -not $hasComgrFinal) {
    $warnTag = if ($script:ResolvedReleaseTag -ne "") { $script:ResolvedReleaseTag } elseif ($ReleaseTag -and $ReleaseTag.ToLowerInvariant() -ne "latest") { $ReleaseTag } else { "<version>" }
    Write-Warning (
        "Required Windows AMD ROCm 7 HIP runtime DLLs (amdhip64_7.dll / amd_comgr.dll) were not all detected. " +
        "Extract both GitHub Release ZIPs (RDNA-QuantKit-$warnTag-Windows-x64.zip + RDNA-QuantKit-$warnTag-ROCm7-Comgr-DLL.zip from https://github.com/$GhRepo/releases/latest), " +
        "rerun without -SkipDownload, or pass -RocmBin <dir>."
    )
}

if ($NoStart) {
    Write-Host "[QUICKSTART] Setup complete (-NoStart specified). Run .\start_rdna_server.ps1 to start."
    exit 0
}

# 5. Launch resident OpenAI server
Write-Host "[QUICKSTART] Starting RDNA-QuantKit OpenAI Server on http://127.0.0.1:$Port (CpuEmbd=$useCpuEmbd) ..."
$startArgs = @{
    Model  = $Model
    Device = $Device
    Port   = $Port
    MaxCtx = $MaxCtx
    Kv     = $Kv
    Python = $venvPy
    NoMtp  = $true
}
if ($useCpuEmbd)              { $startArgs["CpuEmbd"]        = $true }
if ($DFlash -ne "")           { $startArgs["DFlash"]         = $DFlash }
if ($NoDFlashAutoK1)          { $startArgs["NoDFlashAutoK1"] = $true }
if ($PhraseRules -ne "")      { $startArgs["PhraseRules"]    = $PhraseRules }
if ($RocmBin -ne "")          { $startArgs["RocmBin"]        = $RocmBin }
if ($EmbedModel -ne "")       { $startArgs["EmbedModel"]     = $EmbedModel; $startArgs["EmbedThreads"] = $EmbedThreads }
if ($EmbedTokenizer -ne "")   { $startArgs["EmbedTokenizer"] = $EmbedTokenizer }

& (Join-Path $kit "start_rdna_server.ps1") @startArgs
exit $LASTEXITCODE
