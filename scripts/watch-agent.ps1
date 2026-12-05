param(
    [Parameter(Mandatory = $true)][string]$SessionId,
    [int]$IntervalSeconds = 15,
    [int]$TimeoutMinutes = 180,
    [switch]$PrintResult
)

# Polls a CloudCLI agent session until it is idle (or the timeout expires).
# Requires CLOUDCLI_API_KEY in the environment.

$ErrorActionPreference = 'Stop'
$base = 'http://localhost:3001/api/agent'
$headers = @{ 'X-API-Key' = $env:CLOUDCLI_API_KEY }
$deadline = (Get-Date).AddMinutes($TimeoutMinutes)

while ((Get-Date) -lt $deadline) {
    try {
        $s = Invoke-RestMethod -Uri "$base/$SessionId" -Headers $headers -TimeoutSec 20
        $seq = if ($s.run) { $s.run.lastSeq } else { '-' }
        Write-Output ('{0:HH:mm:ss} status={1} lastSeq={2}' -f (Get-Date), $s.status, $seq)
        if ($s.status -eq 'idle') {
            Write-Output 'IDLE'
            if ($PrintResult) {
                $r = Invoke-RestMethod -Uri "$base/$SessionId/result?limit=40" -Headers $headers -TimeoutSec 30
                Write-Output '--- REPLY ---'
                Write-Output $r.reply
            }
            exit 0
        }
    } catch {
        Write-Output ('{0:HH:mm:ss} poll error: {1}' -f (Get-Date), $_.Exception.Message)
    }
    Start-Sleep -Seconds $IntervalSeconds
}

Write-Output 'TIMEOUT'
exit 1
