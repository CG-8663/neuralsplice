# splice-healthcheck.ps1 [-BaseUrl URL] [-Launcher CMD_PATH] [-RestartTask TASK]
# Exit 0 when the front door answers /v1/splice/ready with HTTP 200 within
# three attempts, 1 otherwise. Runs standalone or under the NeuralSpliceWatchdog
# Scheduled Task (where -Launcher starts splice-frontdoor.cmd directly without
# elevation, or legacy -RestartTask restarts a named scheduled task).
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

if ($Launcher -ne "" -and (Test-Path -LiteralPath $Launcher -PathType Leaf)) {
    try {
        Start-Process -FilePath $Launcher -WindowStyle Hidden | Out-Null
    } catch {}
} elseif ($RestartTask -ne "") {
    try { & schtasks.exe /End /TN $RestartTask | Out-Null } catch {}
    try { & schtasks.exe /Run /TN $RestartTask | Out-Null } catch {}
}

exit 1
