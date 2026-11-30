param(
    [string]$OutExe  = "rdna9070.exe",
    [string]$Arch    = "gfx1201",
    [string]$RocmSdk = "",
    [switch]$AuditArchs
)

$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
if ($RocmSdk -eq "") {
    if ($env:ROCM_SDK_DEVEL -and (Test-Path $env:ROCM_SDK_DEVEL)) {
        $RocmSdk = $env:ROCM_SDK_DEVEL
    } elseif ($env:ROCM_PATH -and (Test-Path $env:ROCM_PATH)) {
        $RocmSdk = $env:ROCM_PATH
    }
}
if ($RocmSdk -eq "" -or -not (Test-Path $RocmSdk)) {
    [Console]::Error.WriteLine("[BUILD] ERROR: ROCm SDK directory not found. Pass -RocmSdk <path> or set ROCM_PATH / ROCM_SDK_DEVEL.")
    exit 1
}

$clang = Join-Path $RocmSdk "lib\llvm\bin\clang++.exe"
if (-not (Test-Path $clang)) {
    $clang = Join-Path $RocmSdk "bin\clang++.exe"
}
$inc   = Join-Path $RocmSdk "include"
$lib   = Join-Path $RocmSdk "lib\amdhip64.lib"
$rblas = Join-Path $RocmSdk "lib\rocblas.lib"
$hblt  = Join-Path $RocmSdk "lib\libhipblaslt.dll.a"
if (-not (Test-Path $hblt)) {
    $hblt = Join-Path $RocmSdk "lib\hipblaslt.lib"
}

foreach ($req in @($clang, $inc, $lib, $rblas, $hblt)) {
    if (-not (Test-Path $req)) {
        [Console]::Error.WriteLine("[BUILD] ERROR: Required ROCm SDK asset not found: $req")
        exit 1
    }
}

function Resolve-ArchList([string]$spec) {
    switch ($spec.ToLower()) {
        "rdna4"     { return @("gfx1200","gfx1201") }
        "rdna35"    { return @("gfx1150","gfx1151","gfx1152") }
        "rdna3"     { return @("gfx1100","gfx1101","gfx1102","gfx1103") }
        "rdna2"     { return @("gfx1030","gfx1031","gfx1032","gfx1035") }
        "all"       { return @("gfx1030","gfx1031","gfx1032","gfx1035","gfx1100","gfx1101","gfx1102","gfx1103","gfx1150","gfx1151","gfx1152","gfx1200","gfx1201") }
        "all-rdna1" { return @("gfx1010","gfx1012","gfx1030","gfx1031","gfx1032","gfx1035","gfx1100","gfx1101","gfx1102","gfx1103","gfx1150","gfx1151","gfx1152","gfx1200","gfx1201") }
        default     { return ($spec -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }) }
    }
}

$ErrorActionPreference = "Continue"

if ($AuditArchs) {
    $auditTargets = @("gfx1010","gfx1012","gfx1030","gfx1100","gfx1151","gfx1200","gfx1201")
    foreach ($t in $auditTargets) {
        $obj = Join-Path $dir "_audit_$t.obj"
        $out = & $clang -x hip --offload-arch=$t -O3 -DNDEBUG -std=c++20 -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS -Wno-implicit-const-int-float-conversion -Wno-ignored-attributes -Xclang --dependent-lib=msvcrt -Rpass-analysis=kernel-resource-usage -I"$inc" -c "$dir\rdna9070.hip" -o "$obj" 2>&1
        $rc = $LASTEXITCODE
        Remove-Item $obj -ErrorAction SilentlyContinue
        $nKernels = ($out | Select-String "Function Name:").Count
        $vSpills  = ($out | Select-String "VGPRs Spill: [1-9]").Count
        $sSpills  = ($out | Select-String "SGPRs Spill: [1-9]").Count
        $maxVgpr  = 0
        foreach ($m in ($out | Select-String "VGPRs: (\d+)")) {
            $v = [int]$m.Matches[0].Groups[1].Value
            if ($v -gt $maxVgpr) { $maxVgpr = $v }
        }
        Write-Host ("{0,-8} | rc={1} | kernels={2,3} | VGPR_Spill={3} | SGPR_Spill={4} | max_VGPR={5,3}" -f $t, $rc, $nKernels, $vSpills, $sSpills, $maxVgpr)
        if ($rc -ne 0) {
            $out | Select-String "error:" | Select-Object -First 10 | ForEach-Object { Write-Host "  $_" }
        }
    }
    exit 0
}

$archList = Resolve-ArchList $Arch
$archFlags = @()
foreach ($a in $archList) { $archFlags += "--offload-arch=$a" }
Write-Host ("Building {0} for {1} target(s): {2}" -f $OutExe, $archList.Count, ($archList -join ", "))

$objPath = Join-Path $dir "rdna9070.obj"
$compileOut = & $clang -x hip @archFlags -O3 -DNDEBUG -std=c++20 -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS -Wno-implicit-const-int-float-conversion -Wno-ignored-attributes -Xclang --dependent-lib=msvcrt -Rpass-analysis=kernel-resource-usage -I"$inc" -c "$dir\rdna9070.hip" -o "$objPath" 2>&1
$rc = $LASTEXITCODE
if ($rc -ne 0) {
    $compileOut | ForEach-Object { Write-Host $_ }
    exit $rc
}
$vSpills  = ($compileOut | Select-String "VGPRs Spill: [1-9]").Count
$sSpills  = ($compileOut | Select-String "SGPRs Spill: [1-9]").Count
$nKernels = ($compileOut | Select-String "Function Name:").Count
Write-Host ("Compiled {0} kernel instantiations across {1} arch(s): VGPR_Spills={2} SGPR_Spills={3}" -f $nKernels, $archList.Count, $vSpills, $sSpills)

$outPath = if ([System.IO.Path]::IsPathRooted($OutExe)) { $OutExe } else { Join-Path $dir $OutExe }
& $clang --hip-link @archFlags -D_DLL -D_MT -Xclang --dependent-lib=msvcrt "$objPath" "$lib" "$rblas" "$hblt" -o "$outPath"
$rc = $LASTEXITCODE
Remove-Item $objPath -ErrorAction SilentlyContinue
if ($rc -ne 0) { exit $rc }
Write-Host "Build succeeded: $outPath"
