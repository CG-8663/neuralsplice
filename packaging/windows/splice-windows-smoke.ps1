#Requires -Version 5.1
<#
.SYNOPSIS
    Smoke-test a staged NeuralSplice Windows release payload.

.DESCRIPTION
    Verifies, on the machine that will run the payload:

      1. SHA256SUMS exists and every listed file matches its hash
         (same `<hash> *<name>` format GNU sha256sum -c accepts).
      2. All five required PE32+ executables are present, start with the
         MZ header, and match their recorded hashes.
      3. Unprivileged Task Scheduler registration works cleanly: two
         LIMITED tasks are created with the same /SC + /RL LIMITED shape
         hccomposer.service.windows_schtasks_commands uses for the
         standing door (ONLOGON frontdoor + MINUTE watchdog), queried,
         then deleted. No elevation is requested or needed.

    Exits 0 on PASS, 1 on any failure. Task names carry a per-run suffix
    and are always deleted unless -KeepTasks is passed.

.PARAMETER PackageDir
    Directory containing the .exe files, splice-windows-smoke.ps1, and
    SHA256SUMS. Defaults to the directory this script lives in.

.PARAMETER TaskPrefix
    Scheduled-task name prefix. Defaults to NeuralSpliceSmoke.

.PARAMETER KeepTasks
    Leave the smoke tasks registered for inspection instead of deleting
    them in the finally block.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\splice-windows-smoke.ps1
#>
[CmdletBinding()]
param(
    [string]$PackageDir = "",
    [string]$TaskPrefix = "NeuralSpliceSmoke",
    [switch]$KeepTasks
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($PackageDir)) {
    $PackageDir = $PSScriptRoot
}
$script:Failures = New-Object System.Collections.Generic.List[string]

# Keep in sync with win_bins in layer-splice/native/splice-core/build.zig.
$RequiredExes = @(
    "splice-core.exe",
    "splice-engine-door.exe",
    "splice-heat-replay.exe",
    "splm-dump.exe",
    "tier2-shm-tool.exe"
)

function Add-Failure([string]$msg) {
    $script:Failures.Add($msg) | Out-Null
    Write-Host "FAIL: $msg"
}

function Test-Exe([string]$Dir, [string]$Name, [hashtable]$Sums) {
    $path = Join-Path $Dir $Name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        Add-Failure "missing executable: $Name"
        return
    }
    $fs = [System.IO.File]::OpenRead($path)
    try {
        $magic = New-Object byte[] 2
        [void]$fs.Read($magic, 0, 2)
    } finally {
        $fs.Close()
    }
    if ($magic[0] -ne 0x4D -or $magic[1] -ne 0x5A) {
        Add-Failure "$Name is not a PE image (missing MZ header)"
        return
    }
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Sums.ContainsKey($Name)) {
        if ($actual -ne $Sums[$Name]) {
            Add-Failure "SHA256 mismatch for $Name`: manifest $($Sums[$Name]), actual $actual"
        }
    } else {
        Add-Failure "SHA256SUMS does not list $Name"
    }
}

# --- 1+2: manifest and executables -------------------------------------

$sumsPath = Join-Path $PackageDir "SHA256SUMS"
$sums = @{}
if (Test-Path -LiteralPath $sumsPath -PathType Leaf) {
    foreach ($line in Get-Content -LiteralPath $sumsPath) {
        if ($line -match '^([0-9a-fA-F]{64}) [ *](\S+)\s*$') {
            $sums[$Matches[2]] = $Matches[1].ToLowerInvariant()
        }
    }
    foreach ($entry in $sums.GetEnumerator()) {
        $p = Join-Path $PackageDir $entry.Key
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            Add-Failure "SHA256SUMS lists $($entry.Key) but the file is absent"
            continue
        }
        $actual = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) {
            Add-Failure "SHA256 mismatch for $($entry.Key)`: manifest $($entry.Value), actual $actual"
        }
    }
} else {
    Add-Failure "SHA256SUMS not found in $PackageDir"
}

foreach ($exe in $RequiredExes) {
    Test-Exe -Dir $PackageDir -Name $exe -Sums $sums
}

if ($script:Failures.Count -eq 0) {
    Write-Host "PASS: payload files verified ($($RequiredExes.Count) executables + SHA256SUMS)"
}

# --- 3: unprivileged schtasks registration ------------------------------
#
# Mirrors hccomposer.service.windows_schtasks_commands: /SC ONLOGON for
# the standing door and /SC MINUTE /MO 1 for the watchdog, both /RL
# LIMITED so a standard user session can register them. The smoke
# payloads are deliberately inert (cmd exit 0 / powershell exit 0);
# registration shape is what is under test, not the workload.

$suffix = [guid]::NewGuid().ToString("N").Substring(0, 8)
$frontdoorTask = "$TaskPrefix-frontdoor-$suffix"
$watchdogTask = "$TaskPrefix-watchdog-$suffix"
$tasks = @($frontdoorTask, $watchdogTask)

$cmdExe = Join-Path $env:SystemRoot "System32\cmd.exe"
$psExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$frontdoorAction = "`"$cmdExe`" /d /c exit 0"
$watchdogAction = "`"$psExe`" -NoProfile -NonInteractive -Command exit 0"

try {
    & schtasks.exe /Create /F /SC ONLOGON /RL LIMITED /TN $frontdoorTask /TR $frontdoorAction | Out-Null
    if ($LASTEXITCODE -ne 0) { Add-Failure "schtasks /Create $frontdoorTask exited $LASTEXITCODE" }

    & schtasks.exe /Create /F /SC MINUTE /MO 1 /RL LIMITED /TN $watchdogTask /TR $watchdogAction | Out-Null
    if ($LASTEXITCODE -ne 0) { Add-Failure "schtasks /Create $watchdogTask exited $LASTEXITCODE" }

    foreach ($task in $tasks) {
        $query = & schtasks.exe /Query /TN $task /FO LIST /V 2>&1
        if ($LASTEXITCODE -ne 0) {
            Add-Failure "schtasks /Query $task exited $LASTEXITCODE"
            continue
        }
        $runAs = ($query | Select-String -Pattern "Run As User\s*:\s*(.+)$" | Select-Object -First 1)
        if ($runAs) { Write-Host "  $task -> $($runAs.Matches[0].Groups[1].Value.Trim())" }
    }
    Write-Host "PASS: unprivileged LIMITED task registration ($frontdoorTask ONLOGON, $watchdogTask MINUTE)"
} catch {
    Add-Failure "schtasks registration threw: $_"
} finally {
    if (-not $KeepTasks) {
        foreach ($task in $tasks) {
            & schtasks.exe /End /TN $task 2>$null | Out-Null
            & schtasks.exe /Delete /TN $task /F 2>$null | Out-Null
        }
    } else {
        Write-Host "NOTE: -KeepTasks set; smoke tasks left registered: $($tasks -join ', ')"
    }
}

if ($script:Failures.Count -gt 0) {
    Write-Host "SMOKE FAIL: $($script:Failures.Count) failure(s)"
    exit 1
}
Write-Host "SMOKE PASS: $PackageDir"
exit 0
