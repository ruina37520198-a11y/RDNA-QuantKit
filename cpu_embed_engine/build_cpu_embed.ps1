<#
.SYNOPSIS
    Build rdna_embed_cpu.exe (portable x86-64 with runtime AVX-512 VNNI + AVX2 dispatch).
.DESCRIPTION
    Compiles rdna_embed_cpu.cpp using Clang++ (LLVM 18+ or ROCm LLVM toolchain) with zero external
    runtime DLL dependencies beyond standard Windows MSVCRT.
#>
param(
    [string]$OutExe = "rdna_embed_cpu.exe",
    [string]$Clang  = ""
)

$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path

if ($Clang -eq "") {
    $candidates = @()
    if ($env:LLVM_CLANG)     { $candidates += $env:LLVM_CLANG }
    if ($env:ROCM_SDK_DEVEL) { $candidates += (Join-Path $env:ROCM_SDK_DEVEL "lib\llvm\bin\clang++.exe") }
    if ($env:ROCM_PATH)      { $candidates += (Join-Path $env:ROCM_PATH "lib\llvm\bin\clang++.exe") }
    $cmd = Get-Command clang++ -ErrorAction SilentlyContinue
    if ($cmd)                { $candidates += $cmd.Source }

    foreach ($c in $candidates) {
        if ($c -and (Test-Path $c)) { $Clang = $c; break }
    }
}

if (-not $Clang -or -not (Test-Path $Clang)) {
    throw "clang++.exe not found. Pass -Clang <path>, set LLVM_CLANG / ROCM_PATH, or install LLVM Clang++ on PATH."
}

$outPath = if ([System.IO.Path]::IsPathRooted($OutExe)) { $OutExe } else { Join-Path $dir $OutExe }
Write-Host "Building $outPath with $Clang (portable x86-64 with runtime AVX-512 VNNI + AVX2 dispatch)..."
& $Clang -O3 -DNDEBUG -std=c++20 -D_DLL -D_MT -Xclang --dependent-lib=msvcrt `
    -fno-math-errno -fno-trapping-math `
    "$dir\rdna_embed_cpu.cpp" -o "$outPath"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Build succeeded: $outPath ($((Get-Item $outPath).Length) bytes)"
