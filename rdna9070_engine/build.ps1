param(
    [string]$OutExe  = "rdna9070.exe",
    [string]$Arch    = "gfx1201",
    [string]$RocmSdk = "",
    [switch]$AuditArchs
)

$dir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Resolve ROCm SDK cleanly from -RocmSdk or environment variables:
#   1) Unified devel SDK: -RocmSdk <path> | RDNA_ROCM_DEVEL | ROCM_SDK_DEVEL
#   2) Split ROCm layout: RDNA_ROCM_CORE (+ RDNA_ROCM_LIBS and optional ROCM_PATH)
#   3) Fallback unified:  ROCM_PATH
$hasUnifiedSdk = {
    param($p)
    $p -and (
        (Test-Path (Join-Path $p "lib\llvm\bin\clang++.exe")) -or
        (Test-Path (Join-Path $p "bin\clang++.exe"))
    ) -and (
        (Test-Path (Join-Path $p "lib\libhipblaslt.dll.a")) -or
        (Test-Path (Join-Path $p "lib\hipblaslt.lib"))
    )
}

$develCandidates = @(
    $RocmSdk,
    $env:RDNA_ROCM_DEVEL,
    $env:ROCM_SDK_DEVEL
) | Where-Object { & $hasUnifiedSdk $_ }

if ($develCandidates.Count -eq 0 -and -not ($env:RDNA_ROCM_CORE -and (Test-Path $env:RDNA_ROCM_CORE))) {
    $develCandidates = @($env:ROCM_PATH) | Where-Object { & $hasUnifiedSdk $_ }
}

$incArgs = @()
$extraCompileArgs = @()
if ($develCandidates.Count -gt 0) {
    $sdk   = $develCandidates[0]
    $clang = Join-Path $sdk "lib\llvm\bin\clang++.exe"
    if (-not (Test-Path $clang)) {
        $clang = Join-Path $sdk "bin\clang++.exe"
    }
    $incArgs += ("-I" + (Join-Path $sdk "include"))
    $bitcode = Join-Path $sdk "lib\llvm\amdgcn\bitcode"
    if (Test-Path $bitcode) {
        $extraCompileArgs += "--rocm-path=$sdk"
        $extraCompileArgs += "--rocm-device-lib-path=$bitcode"
    }
    $lib   = Join-Path $sdk "lib\amdhip64.lib"
    $rblas = Join-Path $sdk "lib\rocblas.lib"
    $hblt  = Join-Path $sdk "lib\libhipblaslt.dll.a"
    if (-not (Test-Path $hblt)) {
        $hblt = Join-Path $sdk "lib\hipblaslt.lib"
    }
} elseif ($env:RDNA_ROCM_CORE -and (Test-Path $env:RDNA_ROCM_CORE)) {
    $core   = $env:RDNA_ROCM_CORE
    $libs   = if ($env:RDNA_ROCM_LIBS) { $env:RDNA_ROCM_LIBS } else { $core }
    $rocm   = if ($env:ROCM_PATH) { $env:ROCM_PATH } else { "" }
    $clang  = Join-Path $core "lib\llvm\bin\clang++.exe"
    if (-not (Test-Path $clang)) {
        $clang = Join-Path $core "bin\clang++.exe"
    }
    if (-not (Test-Path $clang)) {
        [Console]::Error.WriteLine("[BUILD] ERROR: clang++ not found under RDNA_ROCM_CORE ($core).")
        exit 1
    }
    $incArgs += ("-I" + (Join-Path $core "include"))
    if ($rocm -and (Test-Path (Join-Path $rocm "include"))) {
        $incArgs += ("-I" + (Join-Path $rocm "include"))
    }
    $bitcode = Join-Path $core "lib\llvm\amdgcn\bitcode"
    if (Test-Path $bitcode) {
        $extraCompileArgs += "--rocm-path=$core"
        $extraCompileArgs += "--rocm-device-lib-path=$bitcode"
    }
    $lib   = Join-Path $core "lib\amdhip64.lib"
    $rblas = Join-Path $libs "lib\rocblas.lib"
    if (-not (Test-Path $rblas) -and $rocm) {
        $rblas = Join-Path $rocm "lib\rocblas.lib"
    }
    $hblt = Join-Path $libs "lib\libhipblaslt.dll.a"
    if (-not (Test-Path $hblt)) {
        $hblt = Join-Path $libs "lib\hipblaslt.lib"
    }
    if (-not (Test-Path $hblt)) {
        $hblt = Join-Path $dir "_libhipblaslt_import.dll.a"
        $hbltDll = Join-Path $libs "bin\libhipblaslt.dll"
        if (-not (Test-Path $hblt)) {
            if (-not (Test-Path $hbltDll)) {
                [Console]::Error.WriteLine("[BUILD] ERROR: libhipblaslt import lib or DLL not found under RDNA_ROCM_LIBS ($libs).")
                exit 1
            }
            $objdump = Join-Path $core "lib\llvm\bin\llvm-objdump.exe"
            $dlltool = Join-Path $core "lib\llvm\bin\llvm-dlltool.exe"
            $defPath = Join-Path $dir "_libhipblaslt_import.def"
            $defLines = [System.Collections.Generic.List[string]]::new()
            $defLines.Add("LIBRARY libhipblaslt.dll")
            $defLines.Add("EXPORTS")
            & $objdump -p $hbltDll | ForEach-Object {
                if ($_ -match '^\s+\d+\s+0x[0-9a-fA-F]+\s+(\S+)') {
                    $defLines.Add("  $($Matches[1])")
                }
            }
            [System.IO.File]::WriteAllLines($defPath, $defLines)
            & $dlltool -m i386:x86-64 -d $defPath -l $hblt
            $dtRc = $LASTEXITCODE
            Remove-Item $defPath -ErrorAction SilentlyContinue
            if ($dtRc -ne 0) {
                [Console]::Error.WriteLine("[BUILD] ERROR: llvm-dlltool failed generating $hblt")
                exit $dtRc
            }
        }
    }
} else {
    [Console]::Error.WriteLine("[BUILD] ERROR: ROCm SDK not found. Pass -RocmSdk <path> or set RDNA_ROCM_DEVEL / ROCM_SDK_DEVEL / ROCM_PATH (or split RDNA_ROCM_CORE + RDNA_ROCM_LIBS).")
    exit 1
}

foreach ($req in @($clang, $lib, $rblas, $hblt)) {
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
        $out = & $clang -x hip --offload-arch=$t @extraCompileArgs -O3 -DNDEBUG -std=c++20 -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS -Wno-implicit-const-int-float-conversion -Wno-ignored-attributes -Xclang --dependent-lib=msvcrt -Rpass-analysis=kernel-resource-usage @incArgs -c "$dir\rdna9070.hip" -o "$obj" 2>&1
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
        $q3Vgprs = @()
        for ($i = 0; $i -lt $out.Count; $i++) {
            if ($out[$i] -match "rdna_gemv_kw_kernelILj154") {
                for ($j = $i + 1; $j -lt [Math]::Min($i + 8, $out.Count); $j++) {
                    if ($out[$j] -match "VGPRs: (\d+)") { $q3Vgprs += $Matches[1]; break }
                }
            }
        }
        $q3Str = if ($q3Vgprs.Count -gt 0) { ($q3Vgprs | Select-Object -Unique) -join "/" } else { "n/a" }
        Write-Host ("{0,-8} | rc={1} | kernels={2,3} | VGPR_Spill={3} | SGPR_Spill={4} | max_VGPR={5,3} | Q3G_154_VGPR={6}" -f $t, $rc, $nKernels, $vSpills, $sSpills, $maxVgpr, $q3Str)
        if ($vSpills -gt 0 -or $sSpills -gt 0) {
            for ($i = 0; $i -lt $out.Count; $i++) {
                if ($out[$i] -match "(VGPRs|SGPRs) Spill: [1-9]") {
                    $fnLine = ""
                    for ($k = $i - 1; $k -ge [Math]::Max(0, $i - 12); $k--) {
                        if ($out[$k] -match "Function Name:") { $fnLine = $out[$k]; break }
                    }
                    Write-Host "  SPILL[$t]: $fnLine | $($out[$i])"
                }
            }
        }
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
$compileOut = & $clang -x hip @archFlags @extraCompileArgs -O3 -DNDEBUG -std=c++20 -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS -Wno-implicit-const-int-float-conversion -Wno-ignored-attributes -Xclang --dependent-lib=msvcrt -Rpass-analysis=kernel-resource-usage @incArgs -c "$dir\rdna9070.hip" -o "$objPath" 2>&1
$rc = $LASTEXITCODE
if ($rc -ne 0) {
    $compileOut | ForEach-Object { Write-Host $_ }
    exit $rc
}
$vSpills  = ($compileOut | Select-String "VGPRs Spill: [1-9]").Count
$sSpills  = ($compileOut | Select-String "SGPRs Spill: [1-9]").Count
$nKernels = ($compileOut | Select-String "Function Name:").Count
Write-Host ("Compiled {0} kernel instantiations across {1} arch(s): VGPR_Spills={2} SGPR_Spills={3}" -f $nKernels, $archList.Count, $vSpills, $sSpills)
if ($vSpills -gt 0 -or $sSpills -gt 0) {
    for ($i = 0; $i -lt $compileOut.Count; $i++) {
        if ($compileOut[$i] -match "(VGPRs|SGPRs) Spill: [1-9]") {
            $fnLine = ""
            for ($k = $i - 1; $k -ge [Math]::Max(0, $i - 12); $k--) {
                if ($compileOut[$k] -match "Function Name:") { $fnLine = $compileOut[$k]; break }
            }
            $vgLine = ""
            for ($k = [Math]::Max(0, $i - 4); $k -le [Math]::Min($compileOut.Count - 1, $i + 4); $k++) {
                if ($compileOut[$k] -match "VGPRs: \d+") { $vgLine = $compileOut[$k]; break }
            }
            Write-Host "  SPILL: $fnLine | $vgLine | $($compileOut[$i])"
        }
    }
}

$outPath = if ([System.IO.Path]::IsPathRooted($OutExe)) { $OutExe } else { Join-Path $dir $OutExe }
& $clang --hip-link @archFlags -D_DLL -D_MT -Xclang --dependent-lib=msvcrt "$objPath" "$lib" "$rblas" "$hblt" -o "$outPath"
$rc = $LASTEXITCODE
Remove-Item $objPath -ErrorAction SilentlyContinue
if ($rc -ne 0) { exit $rc }
Write-Host "Build succeeded: $outPath"
