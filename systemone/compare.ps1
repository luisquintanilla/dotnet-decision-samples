# Runs every System One sample with both decision clients and saves the output
# to systemone/results/<client>-<sample>.txt so the two runs can be diffed.
#
#   pwsh systemone/compare.ps1 [-Samples 01-decide,02-route] [-RestoreArgs @('-p:RestoreConfigFile=...')]
param(
    [string[]] $Samples = @('01-decide', '02-route', '03-evaluate', '04-tool'),
    [string[]] $Clients = @('llama', 'minos'),
    [string[]] $RestoreArgs = @()
)

$ErrorActionPreference = 'Stop'
$results = Join-Path $PSScriptRoot 'results'
New-Item -ItemType Directory -Force $results | Out-Null

foreach ($sample in $Samples) {
    foreach ($client in $Clients) {
        $env:SYSTEMONE_CLIENT = $client
        $out = Join-Path $results "$client-$sample.txt"
        Write-Host "== $sample ($client)"
        & dotnet run (Join-Path $PSScriptRoot "$sample.cs") @RestoreArgs 2>&1 | Out-File -Encoding utf8 $out
        Get-Content $out | Write-Host
    }
}
Remove-Item Env:SYSTEMONE_CLIENT
