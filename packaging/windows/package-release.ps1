#Requires -Version 5.1
<#
.SYNOPSIS
    Build the NeuralSplice Windows x86_64 release payload.

.DESCRIPTION
    Copies the five PE32+ executables produced by `zig build windows`
    (layer-splice/native/splice-core/build.zig win_bins) into a staging
    directory and writes a sha256sum-compatible SHA256SUMS manifest.

    Default layout:

        dist/neuralsplice-windows-x86_64/
            splice-core.exe
            splice-engine-door.exe
            splice-heat-replay.exe
            splm-dump.exe
            tier2-shm-tool.exe
            splice-windows-smoke.ps1
            SHA256SUMS

    SHA256SUMS uses the `<hash> *<name>` binary-marker format so the same
    file verifies with GNU sha256sum -c on Linux and with
    splice-windows-smoke.ps1 on Windows.

.PARAMETER ZigOut
    Directory containing the built .exe files. Defaults to
    layer-splice/native/splice-core/zig-out/windows relative to the repo
    root (three levels up from this script's packaging/windows/ dir).

.PARAMETER OutDir
    Staging/output directory for the release payload.

.PARAMETER Verify
    Do not rebuild: verify an existing OutDir against its SHA256SUMS and
    the required payload list, then exit.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File packaging/windows/package-release.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File packaging/windows/package-release.ps1 -Verify
#>
[CmdletBinding()]
param(
    [string]$ZigOut = "",
    [string]$OutDir = "",
    [switch]$Verify
)

$ErrorActionPreference = "Stop"

# PowerShell 5.1 leaves $PSScriptRoot empty during param() binding under
# [CmdletBinding()] + -File, so resolve default paths in the script body.
if ([string]::IsNullOrWhiteSpace($ZigOut)) {
    $ZigOut = Join-Path $PSScriptRoot "..\..\layer-splice\native\splice-core\zig-out\windows"
}
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $PSScriptRoot "..\..\dist\neuralsplice-windows-x86_64"
}

# Keep in sync with win_bins in layer-splice/native/splice-core/build.zig.
$RequiredExes = @(
    "splice-core.exe",
    "splice-engine-door.exe",
    "splice-heat-replay.exe",
    "splm-dump.exe",
    "tier2-shm-tool.exe"
)
$RequiredScripts = @(
    "splice-windows-smoke.ps1"
)
$AllowedPayload = @($RequiredExes + $RequiredScripts)

function Assert-Payload {
    param([string]$Dir)

    $sumsPath = Join-Path $Dir "SHA256SUMS"
    if (-not (Test-Path -LiteralPath $sumsPath -PathType Leaf)) {
        throw "SHA256SUMS not found in $Dir"
    }
    $listed = @{}
    $lineNo = 0
    foreach ($line in Get-Content -LiteralPath $sumsPath) {
        $lineNo += 1
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        if ($line -notmatch '^([0-9a-fA-F]{64}) [ *](\S+)\s*$') {
            throw "malformed SHA256SUMS entry at line $lineNo`: $line"
        }
        $name = $Matches[2]
        $hash = $Matches[1].ToLowerInvariant()
        if ($AllowedPayload -notcontains $name) {
            throw "unexpected or disallowed SHA256SUMS entry at line $lineNo`: $name"
        }
        if ($listed.ContainsKey($name)) {
            throw "duplicate SHA256SUMS entry for $name at line $lineNo"
        }
        $listed[$name] = $hash
    }
    foreach ($name in $AllowedPayload) {
        if (-not $listed.ContainsKey($name)) {
            throw "SHA256SUMS does not list required payload file $name"
        }
        $path = Join-Path $Dir $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "required payload file missing: $path"
        }
        if ($RequiredExes -contains $name) {
            # PE32+ check: every shipped binary is a Windows executable.
            $fs = [System.IO.File]::OpenRead($path)
            try {
                $magic = New-Object byte[] 2
                [void]$fs.Read($magic, 0, 2)
            } finally {
                $fs.Close()
            }
            if ($magic[0] -ne 0x4D -or $magic[1] -ne 0x5A) {
                throw "$name is not a PE image (missing MZ header)"
            }
        }
        $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $listed[$name]) {
            throw "SHA256 mismatch for $name`: expected $($listed[$name]), got $actual"
        }
    }
    Write-Host "package OK: $Dir ($($RequiredExes.Count) executables + $($RequiredScripts.Count) script, SHA256 verified)"
}

if ($Verify) {
    Assert-Payload -Dir $OutDir
    exit 0
}

if (-not (Test-Path -LiteralPath $ZigOut -PathType Container)) {
    throw "zig output directory not found: $ZigOut (run 'zig build windows' first)"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$payload = @()
foreach ($exe in $RequiredExes) {
    $src = Join-Path $ZigOut $exe
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "missing build output: $src"
    }
    Copy-Item -LiteralPath $src -Destination (Join-Path $OutDir $exe) -Force
    $payload += $exe
}

# Ship the smoke script inside the package so the payload is self-checking.
foreach ($scriptName in $RequiredScripts) {
    $src = Join-Path $PSScriptRoot $scriptName
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "missing required packaging script: $src"
    }
    Copy-Item -LiteralPath $src -Destination (Join-Path $OutDir $scriptName) -Force
    $payload += $scriptName
}

$sums = foreach ($name in $payload) {
    $hash = (Get-FileHash -LiteralPath (Join-Path $OutDir $name) -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash *$name"
}
Set-Content -LiteralPath (Join-Path $OutDir "SHA256SUMS") -Value ($sums -join "`n") -Encoding ascii

Assert-Payload -Dir $OutDir
Write-Host "release payload staged at $OutDir"
