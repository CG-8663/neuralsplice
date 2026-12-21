#Requires -Version 5.1
<#
.SYNOPSIS
    Smoke-test a staged NeuralSplice Windows release payload.

.DESCRIPTION
    Verifies, on the machine that will run the payload:

      1. SHA256SUMS exists, contains only well-formed, unique entries from
         the fixed payload allowlist, and every listed file matches its hash
         (same `<hash> *<name>` format GNU sha256sum -c accepts).
      2. All five required PE32+ executables (plus optional
         ls-worker-llamacpp.exe when shipped) and the shipped smoke script
         are present and match their hashes (MZ header + SHA256 for .exe).
      3. Non-elevated Windows 11 autostart and watchdog registration work
         cleanly, matching hccomposer.service.windows_schtasks_commands:
           - Frontdoor autostart uses HKCU:\Software\Microsoft\Windows\CurrentVersion\Run
             (unlike ONLOGON scheduled tasks, which fail Access is denied in
             standard non-elevated Windows 11 shells).
           - Watchdog uses an unelevated /SC MINUTE /MO 1 /RL LIMITED task.
         Both registrations are queried back and cleaned up automatically.

    Exits 0 on PASS, 1 on any failure. Smoke names carry a per-run suffix
    and are always deleted unless -KeepTasks is passed.

.PARAMETER PackageDir
    Directory containing the .exe files, splice-windows-smoke.ps1, and
    SHA256SUMS. Defaults to the directory this script lives in.

.PARAMETER TaskPrefix
    Registration name prefix. Defaults to NeuralSpliceSmoke.

.PARAMETER KeepTasks
    Leave the smoke autostart value and watchdog task registered for
    inspection instead of deleting them in the finally block.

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
        if ($AllowedPayload -notcontains $name -and -not $name.ToLower().EndsWith(".dll")) {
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

# Runtime DLLs are payload only alongside the managed worker (no rpath on Windows).
$dllsListed = @($sums.Keys | Where-Object { $_.ToLower().EndsWith(".dll") })
if ($dllsListed.Count -and -not $sums.ContainsKey("ls-worker-llamacpp.exe") -and
    -not (Test-Path -LiteralPath (Join-Path $PackageDir "ls-worker-llamacpp.exe") -PathType Leaf)) {
    Add-Failure "SHA256SUMS lists $($dllsListed.Count) DLL(s) but no ls-worker-llamacpp.exe"
}
$AllowedPayload = @($AllowedPayload + $dllsListed)

foreach ($name in $AllowedPayload) {
    Test-PayloadFile -Dir $PackageDir -Name $name -Sums $sums -RequireMz (($RequiredExes + $BundledExes) -contains $name -or $name.ToLower().EndsWith(".dll"))
}

if ($script:Failures.Count -eq 0) {
    Write-Host "PASS: payload files verified ($($RequiredExes.Count) executables + $($RequiredScripts.Count) script + SHA256SUMS)"
}

# --- 3: non-elevated HKCU Run autostart + MINUTE watchdog ---------------
#
# Mirrors hccomposer.service.windows_schtasks_commands: HKCU Run registry
# autostart for the standing door (works without UAC elevation on Win11)
# and /SC MINUTE /MO 1 /RL LIMITED for the watchdog. The smoke payloads
# are deliberately inert (cmd exit 0 / powershell exit 0); registration
# shape is what is under test, not the workload.

$suffix = [guid]::NewGuid().ToString("N").Substring(0, 8)
$runKeyPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
$frontdoorRegValue = "$TaskPrefix-frontdoor-$suffix"
$watchdogTask = "$TaskPrefix-watchdog-$suffix"
$createdRegValue = $false
$createdTasks = New-Object System.Collections.Generic.List[string]
$taskFailuresBefore = $script:Failures.Count

$cmdExe = Join-Path $env:SystemRoot "System32\cmd.exe"
$frontdoorAction = "`"$cmdExe`" /d /c exit 0"
# The watchdog /TR mirrors hccomposer.service.windows_schtasks_commands
# verbatim: bare powershell.exe, the deployed healthcheck path, no -Launcher
# (the healthcheck finds the launcher beside itself). An inert short action
# would pass while the real /TR overflows schtasks' 261-character limit, so
# assert the length here before registering it.
$healthcheckDeployed = Join-Path $env:USERPROFILE ".local\share\splice\deploy\splice-healthcheck.ps1"
$watchdogAction = "powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$healthcheckDeployed`" -BaseUrl `"http://127.0.0.1:18092`""
if ($watchdogAction.Length -gt 261) {
    Add-Failure "watchdog /TR is $($watchdogAction.Length) chars; schtasks rejects /TR values over 261"
}

try {
    if (-not (Test-Path -LiteralPath $runKeyPath)) {
        New-Item -Path $runKeyPath -Force | Out-Null
    }
    Set-ItemProperty -Path $runKeyPath -Name $frontdoorRegValue -Value $frontdoorAction -Type String
    $createdRegValue = $true

    $readBack = (Get-ItemProperty -Path $runKeyPath -Name $frontdoorRegValue -ErrorAction Stop).$frontdoorRegValue
    if ($readBack -ne $frontdoorAction) {
        Add-Failure "HKCU Run readback mismatch for $frontdoorRegValue"
    } else {
        Write-Host "  $frontdoorRegValue -> HKCU Run ($readBack)"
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
        Write-Host "PASS: non-elevated Windows 11 autostart ($frontdoorRegValue HKCU Run, $watchdogTask MINUTE LIMITED)"
    }
} catch {
    Add-Failure "autostart/watchdog registration threw: $_"
} finally {
    if (-not $KeepTasks) {
        if ($createdRegValue) {
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Stop"
                Remove-ItemProperty -Path $runKeyPath -Name $frontdoorRegValue -ErrorAction Stop
            } catch {
                Add-Failure "HKCU Run cleanup for $frontdoorRegValue threw: $_"
            } finally {
                $ErrorActionPreference = $prevEap
            }
        }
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
        Write-Host "NOTE: -KeepTasks set; smoke entries left registered: $frontdoorRegValue (HKCU Run), $($createdTasks -join ', ')"
    }
}

if ($script:Failures.Count -gt 0) {
    Write-Host "SMOKE FAIL: $($script:Failures.Count) failure(s)"
    exit 1
}
Write-Host "SMOKE PASS: $PackageDir"
exit 0
