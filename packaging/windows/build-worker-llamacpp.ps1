#Requires -Version 5.1
<#
.SYNOPSIS
    Build the native Windows LSP1 llama.cpp worker (ls-worker-llamacpp.exe).

.DESCRIPTION
    Configures and builds layer-splice/native/CMakeLists.txt against an
    existing llama.cpp source checkout and CMake build directory, then copies
    ls-worker-llamacpp.exe into layer-splice/native/ (or -OutDir) so
    layersplice.adapters._resolve_bin and packaging/windows/package-release.ps1
    find it automatically.

.PARAMETER LlamaSrc
    Path to the llama.cpp source checkout (must contain include/llama.h).

.PARAMETER LlamaBuild
    Path to the llama.cpp CMake build directory (default: <LlamaSrc>\build-ls).

.PARAMETER BuildDir
    CMake build directory for the worker (default: layer-splice\native\build-win).

.PARAMETER OutDir
    Destination directory for ls-worker-llamacpp.exe (default: layer-splice\native).

.PARAMETER Config
    CMake build configuration (default: Release).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File packaging/windows/build-worker-llamacpp.ps1 -LlamaSrc C:\src\llama.cpp -LlamaBuild C:\src\llama.cpp\build-ls
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$LlamaSrc,
    [string]$LlamaBuild = "",
    [string]$BuildDir = "",
    [string]$OutDir = "",
    [string]$Config = "Release"
)

$ErrorActionPreference = "Stop"

$nativeDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..\layer-splice\native")).Path
if ([string]::IsNullOrWhiteSpace($LlamaBuild)) {
    $LlamaBuild = Join-Path $LlamaSrc "build-ls"
}
if ([string]::IsNullOrWhiteSpace($BuildDir)) {
    $BuildDir = Join-Path $nativeDir "build-win"
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = $nativeDir
}

$llamaHeader = Join-Path $LlamaSrc "include\llama.h"
if (-not (Test-Path -LiteralPath $llamaHeader -PathType Leaf)) {
    throw "llama.h not found under LlamaSrc: $llamaHeader"
}
if (-not (Test-Path -LiteralPath $LlamaBuild -PathType Container)) {
    throw "LlamaBuild directory not found: $LlamaBuild"
}

& cmake -S $nativeDir -B $BuildDir "-DLLAMA_SRC=$LlamaSrc" "-DLLAMA_BUILD=$LlamaBuild"
if ($LASTEXITCODE -ne 0) {
    throw "cmake configure failed with exit code $LASTEXITCODE"
}

& cmake --build $BuildDir --config $Config --target ls-worker-llamacpp
if ($LASTEXITCODE -ne 0) {
    throw "cmake build failed with exit code $LASTEXITCODE"
}

$candidates = @(
    (Join-Path $BuildDir "$Config\ls-worker-llamacpp.exe"),
    (Join-Path $BuildDir "ls-worker-llamacpp.exe")
)
$built = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $built) {
    throw "ls-worker-llamacpp.exe not found under $BuildDir"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$dest = Join-Path $OutDir "ls-worker-llamacpp.exe"
Copy-Item -LiteralPath $built -Destination $dest -Force
Write-Host "built ls-worker-llamacpp.exe -> $dest"

# Windows has no rpath and llama.cpp defaults to BUILD_SHARED_LIBS=ON for
# MSVC, so the exe only finds llama.dll / ggml*.dll when they sit beside it
# or on PATH. Stage every runtime DLL the build produced next to the exe.
$dllDirs = @(
    (Split-Path -Path $built -Parent),
    (Join-Path $LlamaBuild "bin\$Config"),
    (Join-Path $LlamaBuild "bin"),
    (Join-Path $LlamaBuild "src\$Config"),
    (Join-Path $LlamaBuild "src"),
    (Join-Path $LlamaBuild "ggml\src\$Config"),
    (Join-Path $LlamaBuild "ggml\src")
) | Select-Object -Unique
$staged = @{}
foreach ($dir in $dllDirs) {
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { continue }
    foreach ($dll in (Get-ChildItem -LiteralPath $dir -Filter *.dll -File)) {
        if (-not $staged.ContainsKey($dll.Name)) {
            Copy-Item -LiteralPath $dll.FullName -Destination (Join-Path $OutDir $dll.Name) -Force
            $staged[$dll.Name] = $true
            Write-Host "  + $($dll.Name) -> $OutDir"
        }
    }
}
if ($staged.Count -eq 0) {
    Write-Host "no DLLs staged (static llama.cpp build or BUILD_SHARED_LIBS=OFF)"
}

# Launch check: the staged exe with no arguments must reach main() and print
# its usage line. A missing DLL aborts the Windows loader before main() runs,
# so the marker line is the proof the exe and its DLLs resolve.
$prevErrorAction = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $probe = & $dest 2>&1 | Out-String
} finally {
    $ErrorActionPreference = $prevErrorAction
}
if ($probe -notmatch "ls-worker-llamacpp") {
    throw "staged ls-worker-llamacpp.exe did not reach main() (a required DLL is missing?): $probe"
}
Write-Host "launch check OK: $dest loads and runs"
