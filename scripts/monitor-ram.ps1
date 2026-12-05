param(
    [string]$Name = 'llama-cli',
    [string]$Out = 'runs/00-baseline/64k-ram.csv',
    [int]$Hours = 12,
    [int]$IntervalSeconds = 30
)

$deadline = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $deadline) {
    $p = Get-Process -Name $Name -ErrorAction SilentlyContinue
    if (-not $p) { break }
    '{0},{1},{2}' -f (Get-Date -Format o), $p.WorkingSet64, $p.CPU |
        Out-File -Append -Encoding ascii $Out
    Start-Sleep -Seconds $IntervalSeconds
}
