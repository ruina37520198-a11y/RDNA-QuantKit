param(
    [string]$Model       = "",
    [string]$Mtp         = "",
    [string]$DFlash      = "",
    [string]$Kv          = "q8_0",
    [string]$PpMode      = "auto",
    [int]$MaxCtx         = 16384,
    [string]$HostAddr    = "127.0.0.1",
    [int]$Port           = 8090,
    [string]$Device      = "auto",
    [string]$PhraseRules    = "",
    [double]$SystemPromptBoost      = 0.0,
    [double]$SystemPromptBoostGamma = 0.0,
    [double]$SystemPromptBoostRefLen = 1024.0,
    [double]$SystemPromptBoostMax   = 2.5,
    [string]$SystemPromptBoostLayers = "mid-late",
    [string]$RocmBin        = "",
    [string]$Python         = "",
    [string]$EmbedModel     = "",
    [string]$EmbedTokenizer = "",
    [int]$EmbedThreads      = 6,
    [string]$MoeCpuExperts  = "0",
    [int]$MoeCpuThreads     = 0,
    [switch]$NoMoeCache,
    [switch]$CpuEmbd,
    [switch]$NoMtp,
    [switch]$NoDFlashAutoK1
)
$kit = Split-Path -Parent $MyInvocation.MyCommand.Path
$py  = if ($Python -ne "") { $Python } else { Join-Path $kit "server_venv\Scripts\python.exe" }
$srv = Join-Path $kit "rdna_server.py"
$exe = Join-Path $kit "rdna9070_engine\rdna9070.exe"

if (-not (Test-Path $py)) {
    [Console]::Error.WriteLine("[RDNA-SERVER] ERROR: Python runtime not found: $py")
    exit 1
}
if (-not (Test-Path $exe)) {
    [Console]::Error.WriteLine("[RDNA-SERVER] ERROR: Engine binary not found: $exe")
    exit 1
}

if ($Model -eq "") {
    $m9 = Join-Path $kit "models_9b\Ornith-1.5-9B-uncensored-RDNA-Q4_M.gguf"
    $m27 = Join-Path $kit "models_27b\Huihui-Qwen3.8-27B-abliterated-RDNA-Q3G-PERM.gguf"
    $Model = if (Test-Path $m9) { $m9 } else { $m27 }
}
if (-not (Test-Path $Model)) {
    [Console]::Error.WriteLine("[RDNA-SERVER] ERROR: Model GGUF not found: $Model")
    exit 1
}

$mtpExplicit = $PSBoundParameters.ContainsKey("Mtp")
if (-not $mtpExplicit -and $Mtp -eq "") {
    $Mtp = Join-Path $kit "models_27b\Huihui-Qwen3.8-27B-abliterated-MTP-Q4I.gguf"
}
if ($mtpExplicit -and (-not $NoMtp) -and ($Mtp -ne "") -and (-not (Test-Path $Mtp))) {
    [Console]::Error.WriteLine("[RDNA-SERVER] ERROR: Explicit -Mtp sidecar not found: $Mtp")
    exit 1
}

$argsList = @(
    $srv,
    "--exe", $exe,
    "--model", $Model,
    "--kv", $Kv,
    "--pp-mode", $PpMode,
    "--max-ctx", "$MaxCtx",
    "--device", $Device,
    "--host", $HostAddr,
    "--port", "$Port"
)
if ($PhraseRules -ne "") {
    $argsList += @("--phrase-rules", $PhraseRules)
}
$hasAttnFocusArgs = ($SystemPromptBoost -ne 0.0) -or
    $PSBoundParameters.ContainsKey("SystemPromptBoost") -or
    $PSBoundParameters.ContainsKey("SystemPromptBoostGamma") -or
    $PSBoundParameters.ContainsKey("SystemPromptBoostRefLen") -or
    $PSBoundParameters.ContainsKey("SystemPromptBoostMax") -or
    $PSBoundParameters.ContainsKey("SystemPromptBoostLayers")
if ($hasAttnFocusArgs) {
    $argsList += @(
        "--system-prompt-boost", "$SystemPromptBoost",
        "--system-prompt-boost-gamma", "$SystemPromptBoostGamma",
        "--system-prompt-boost-ref-len", "$SystemPromptBoostRefLen",
        "--system-prompt-boost-max", "$SystemPromptBoostMax",
        "--system-prompt-boost-layers", $SystemPromptBoostLayers
    )
}
if ($RocmBin -ne "") {
    $argsList += @("--rocm-bin", $RocmBin)
}
if ($CpuEmbd) {
    $argsList += "--cpu-embd"
}
if ($MoeCpuExperts -ne "" -and $MoeCpuExperts -ne "0") {
    $argsList += @("--moe-cpu-experts", $MoeCpuExperts)
    if ($NoMoeCache) {
        $argsList += @("--moe-cache", "0")
    }
}
if ($MoeCpuThreads -gt 0) {
    $argsList += @("--moe-cpu-threads", "$MoeCpuThreads")
}
if ($EmbedModel -ne "") {
    $argsList += @("--embed-model", $EmbedModel, "--embed-threads", "$EmbedThreads")
    if ($EmbedTokenizer -ne "") {
        $argsList += @("--embed-tokenizer", $EmbedTokenizer)
    }
}
if ($DFlash -ne "" -and (-not (Test-Path $DFlash))) {
    [Console]::Error.WriteLine("[RDNA-SERVER] ERROR: DFlash sidecar not found: $DFlash")
    exit 1
}
$useMtp = (-not $NoMtp) -and ($DFlash -eq "") -and ($Mtp -ne "") -and (Test-Path $Mtp)
if ($useMtp -and -not $mtpExplicit -and (($Model -notmatch "27B") -or ($Model -match "PTQ1_0|Bonsai|MiniCPM|-mtp\.gguf"))) {
    # Guard against accidentally attaching the default Huihui 27B MTP sidecar to non-27B or embedded-MTP (e.g. Bonsai PTQ1_0) models
    $useMtp = $false
}
if ($useMtp) {
    $argsList += @("--mtp", $Mtp)
}
if ($DFlash -ne "") {
    $argsList += @("--dflash", $DFlash)
    if ($NoDFlashAutoK1) {
        $argsList += @("--dflash-auto-k1", "0")
    }
}
& $py @argsList
exit $LASTEXITCODE
