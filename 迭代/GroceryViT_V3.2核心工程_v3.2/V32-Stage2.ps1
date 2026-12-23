[CmdletBinding()]
param([ValidatePattern('^Stage2_[A-Za-z0-9_-]+$')][string]$Batch='Stage2_01',[switch]$TestsPassed)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $out=Join-Path 'runs32' $Batch
    if(Test-Path -LiteralPath $out){throw "Directory exists: $out"}
    if(!$TestsPassed){
        python -B -m pytest -q tests/test_stage2.py tests/test_v32.py tests/test_v3.py tests/test_core.py
        if($LASTEXITCODE -ne 0){throw 'Tests failed'}
    }
    $timer=[Diagnostics.Stopwatch]::StartNew()
    python -u -B stage2.py --out $out
    if($LASTEXITCODE -ne 0){throw 'Stage 2 failed'}
    $timer.Stop()
    $timer.Elapsed.TotalSeconds.ToString('F3',[Globalization.CultureInfo]::InvariantCulture) | Set-Content "$out/wall_seconds.txt" -Encoding ascii
    Import-Csv "$out/summary.csv" | Select-Object -First 10 experiment,feasible,fine_acc,net,correct,wrong,rejected | Format-Table -AutoSize
} finally {Pop-Location}
