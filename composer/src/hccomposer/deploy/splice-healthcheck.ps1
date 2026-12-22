# splice-healthcheck.ps1 [-BaseUrl URL] [-Launcher CMD_PATH] [-RestartTask TASK]
# Exit 0 when the front door answers /v1/splice/ready with HTTP 200 within
# three attempts, 1 otherwise. Runs standalone or under the NeuralSpliceWatchdog
# Scheduled Task (where -Launcher starts splice-frontdoor.cmd directly without
# elevation, or legacy -RestartTask restarts a named scheduled task). When
# -Launcher is omitted, the launcher next to this script is used, keeping the
# scheduled task's /TR command under schtasks' 261-character limit. Before the
# new door starts, whichever process still listens on the door port is stopped
# so a hung door cannot pile up under the per-minute task.
param(
    [string]$BaseUrl = "http://127.0.0.1:18092",
    [int]$Attempts = 3,
    [int]$TimeoutSec = 3,
    [int]$DelaySec = 2,
    [string]$Launcher = "",
    [string]$RestartTask = ""
)

$ErrorActionPreference = "Stop"
$url = "$($BaseUrl.TrimEnd('/'))/v1/splice/ready"

for ($i = 0; $i -lt $Attempts; $i++) {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec $TimeoutSec -Method Get
        if ($resp.StatusCode -eq 200) {
            exit 0
        }
    } catch {
        # Retry until attempt budget is exhausted.
    }
    if ($i + 1 -lt $Attempts) {
        Start-Sleep -Seconds $DelaySec
    }
}

if ($Launcher -eq "" -and $RestartTask -eq "") {
    $Launcher = Join-Path $PSScriptRoot "splice-frontdoor.cmd"
}

if ((Test-Path -LiteralPath $Launcher -PathType Leaf)) {
    try {
        $port = ([uri]$BaseUrl).Port
        foreach ($conn in (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
            try { Stop-Process -Id $conn.OwningProcess -Force -ErrorAction Stop } catch {}
        }
    } catch {}
    try {
        Start-Process -FilePath $Launcher -WindowStyle Hidden | Out-Null
    } catch {}
} elseif ($RestartTask -ne "") {
    try { & schtasks.exe /End /TN $RestartTask | Out-Null } catch {}
    try { & schtasks.exe /Run /TN $RestartTask | Out-Null } catch {}
}

exit 1
