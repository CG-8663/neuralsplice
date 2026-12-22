#Requires -Version 5.1
<#
.SYNOPSIS
    Smoke-test a staged NeuralSplice Windows release payload.

.DESCRIPTION
    Verifies, on the machine that will run the payload:

      1. SHA256SUMS exists, contains only well-formed, unique entries from
         the fixed payload allowlist, and every listed file matches its hash
         (same `<hash> *<name>` format GNU sha256sum -c accepts).
      2. All five required PE32+ executables (MZ header + SHA256) and the
         shipped smoke script (SHA256) are present and match their hashes.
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
$RequiredScripts = @(
    "splice-windows-smoke.ps1"
)
$BundledExes = @(
    "splice.exe",
    "ls-worker-llamacpp.exe"
)
$AllowedPayload = @($RequiredExes + $BundledExes + $RequiredScripts)

function Add-Failure([string]$msg) {
    $script:Failures.Add($msg) | Out-Null
    Write-Host "FAIL: $msg"
}

function Test-PayloadFile([string]$Dir, [string]$Name, [hashtable]$Sums, [bool]$RequireMz) {
    $path = Join-Path $Dir $Name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        Add-Failure "missing payload file: $Name"
        return
    }
    if ($RequireMz) {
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

# --- 1+2: manifest, executables, and shipped script --------------------

$sumsPath = Join-Path $PackageDir "SHA256SUMS"
$sums = @{}
if (Test-Path -LiteralPath $sumsPath -PathType Leaf) {
    $lineNo = 0
    foreach ($line in Get-Content -LiteralPath $sumsPath) {
        $lineNo += 1
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        if ($line -notmatch '^([0-9a-fA-F]{64}) [ *](\S+)\s*$') {
            Add-Failure "malformed SHA256SUMS entry at line $lineNo`: $line"
            continue
        }
        $name = $Matches[2]
        $hash = $Matches[1].ToLowerInvariant()
        if ($AllowedPayload -notcontains $name) {
            Add-Failure "unexpected or disallowed SHA256SUMS entry at line $lineNo`: $name"
            continue
        }
        if ($sums.ContainsKey($name)) {
            Add-Failure "duplicate SHA256SUMS entry for $name at line $lineNo"
            continue
        }
        $sums[$name] = $hash
    }
} else {
    Add-Failure "SHA256SUMS not found in $PackageDir"
}

foreach ($name in $AllowedPayload) {
    Test-PayloadFile -Dir $PackageDir -Name $name -Sums $sums -RequireMz (($RequiredExes + $BundledExes) -contains $name)
}

if ($script:Failures.Count -eq 0) {
    Write-Host "PASS: payload files verified ($($RequiredExes.Count) executables + $($RequiredScripts.Count) script + SHA256SUMS)"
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
$createdTasks = New-Object System.Collections.Generic.List[string]
$taskFailuresBefore = $script:Failures.Count

$cmdExe = Join-Path $env:SystemRoot "System32\cmd.exe"
$psExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$frontdoorAction = "`"$cmdExe`" /d /c exit 0"
$watchdogAction = "`"$psExe`" -NoProfile -NonInteractive -Command exit 0"

try {
    & schtasks.exe /Create /F /SC ONLOGON /RL LIMITED /TN $frontdoorTask /TR $frontdoorAction | Out-Null
    if ($LASTEXITCODE -eq 0) {
        $createdTasks.Add($frontdoorTask) | Out-Null
    } else {
        Add-Failure "schtasks /Create $frontdoorTask exited $LASTEXITCODE"
    }

    & schtasks.exe /Create /F /SC MINUTE /MO 1 /RL LIMITED /TN $watchdogTask /TR $watchdogAction | Out-Null
    if ($LASTEXITCODE -eq 0) {
        $createdTasks.Add($watchdogTask) | Out-Null
    } else {
        Add-Failure "schtasks /Create $watchdogTask exited $LASTEXITCODE"
    }

    foreach ($task in $createdTasks) {
        $query = & schtasks.exe /Query /TN $task /FO LIST /V 2>&1
        if ($LASTEXITCODE -ne 0) {
            Add-Failure "schtasks /Query $task exited $LASTEXITCODE"
            continue
        }
        $runAs = ($query | Select-String -Pattern "Run As User\s*:\s*(.+)$" | Select-Object -First 1)
        if ($runAs) { Write-Host "  $task -> $($runAs.Matches[0].Groups[1].Value.Trim())" }
    }
    if ($script:Failures.Count -eq $taskFailuresBefore) {
        Write-Host "PASS: unprivileged LIMITED task registration ($frontdoorTask ONLOGON, $watchdogTask MINUTE)"
    }
} catch {
    Add-Failure "schtasks registration threw: $_"
} finally {
    if (-not $KeepTasks) {
        foreach ($task in $createdTasks) {
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                & schtasks.exe /End /TN $task 2>$null | Out-Null
                $delOut = & schtasks.exe /Delete /TN $task /F 2>&1
                $delRc = $LASTEXITCODE
                if ($delRc -ne 0) {
                    Add-Failure "schtasks /Delete $task exited $delRc`: $($delOut -join ' ')"
                }
            } catch {
                Add-Failure "schtasks cleanup for $task threw: $_"
            } finally {
                $ErrorActionPreference = $prevEap
            }
        }
    } else {
        Write-Host "NOTE: -KeepTasks set; smoke tasks left registered: $($createdTasks -join ', ')"
    }
}

if ($script:Failures.Count -gt 0) {
    Write-Host "SMOKE FAIL: $($script:Failures.Count) failure(s)"
    exit 1
}
Write-Host "SMOKE PASS: $PackageDir"
exit 0
