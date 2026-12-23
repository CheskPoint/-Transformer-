[CmdletBinding()]
param(
 [Parameter(Mandatory=$true)][ValidateSet('Run','Summary')][string]$Action,
 [Parameter(Mandatory=$true)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Batch
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Read-StageJson([string]$File) {
    Get-Content -LiteralPath $File -Encoding UTF8 -Raw | ConvertFrom-Json
}
function Convert-StagePercent($Value) {
    if ($null -ne $Value) { [Math]::Round(100.0 * $Value, 5) }
}
$workspace = Split-Path (Split-Path $PSScriptRoot)
Push-Location -LiteralPath $PSScriptRoot
try {
    $groups='Base','Utility','Cal','Singleton'
    $data=Join-Path $workspace '迭代/共用数据/GroceryStoreDataset-master'
    $source=Join-Path $workspace '迭代/GroceryViT_V3.1核心实验_v3.1/runs/GLH-DINOv2-F42'
    $root=Join-Path 'runs32' $Batch
    $expected='51977329c3f5c38528e5bb81b90750d0b21294fddc5bf2413e1061482f6d0093'
    if ($Action -eq 'Run') {
        if (Test-Path -LiteralPath $root) {
            if (!(Test-Path -LiteralPath $root -PathType Container) -or (Get-ChildItem -LiteralPath $root -Force | Select-Object -First 1)) {
                throw "Batch not empty: $root. Choose a new batch."
            }
            Write-Host "Reusing empty batch directory: $root"
        }
        $python=Join-Path $workspace '.venv/Scripts/python.exe'
        $oldLock=Read-StageJson "$source\locked.json"
        if ($oldLock.checkpoint_sha256 -ne $expected -or (Get-FileHash "$source\best.pt" -Algorithm SHA256).Hash -ne $expected) { throw 'F42 hash mismatch' }
        if (!(Test-Path -LiteralPath $data -PathType Container)) { throw "Missing $data" }
        foreach($name in $groups){
            $cfg=Read-StageJson "configs\V32-$name.json"
            if (!$cfg.cache -or $cfg.tta -ne 'single_view' -or $cfg.arch -ne 'dinov2' -or $cfg.pool -ne 'mean') { throw "Unexpected config $name" }
        }
        if (!(Test-Path -LiteralPath $root)) { New-Item -ItemType Directory -Path $root | Out-Null }
        foreach ($name in $groups) {
            $out="$root\V32-$name"
            $config="configs\V32-$name.json"
            if ((Get-FileHash "$source\best.pt" -Algorithm SHA256).Hash -ne $expected) { throw 'F42 changed' }
            Write-Host "Starting V32-$name"
            Write-Host "Loading Python libraries and checking dataset files. This step can run silently."
            $start=[DateTime]::UtcNow
            $timer=[Diagnostics.Stopwatch]::StartNew()
            & $python -u -B main.py --device cpu --threads 4 calibrate --data $data --run $source --config $config --out $out
            $code=$LASTEXITCODE
            $timer.Stop()
            [pscustomobject]@{
                Experiment="V32-$name"; F42_SHA256=$expected; Config_SHA256=(Get-FileHash $config).Hash
                StartedUTC=$start.ToString('o'); WallSeconds=[Math]::Round($timer.Elapsed.TotalSeconds,3); ExitCode=$code
            } | Export-Csv -LiteralPath "$root\timing.csv" -NoTypeInformation -Append -Encoding UTF8
            if ($code -ne 0) { throw "Failed: V32-$name, exit $code" }
            $lock=Read-StageJson "$out\locked.json"
            if ($lock.calibration_split -ne 'val') { throw 'Unexpected calibration split' }
            if (!$lock.validation_target_met) { Write-Warning "V32-$name has no feasible threshold pair." }
        }
        Write-Host "Finished: $root"
    } else {
        $times=Import-Csv -LiteralPath "$root\timing.csv"
        $rows=foreach ($name in $groups) {
            $id="V32-$name"
            $out="$root\$id"
            $time=@($times | Where-Object { $_.Experiment -eq $id })
            if ($time.Count -ne 1 -or $time[0].ExitCode -ne '0' -or $time[0].F42_SHA256 -ne $expected) { throw "Missing or unsuccessful run: $id" }
            $lock=Read-StageJson "$out\locked.json"
            $m=Read-StageJson "$out\val_metrics.json"
            $cache=Read-StageJson "$out\validation_cache.json"
            $c=$m.calibrated
            $s=$m.selective
            if ($lock.calibration_split -ne 'val' -or $s.n -ne 296) { throw "Unexpected dev split: $id" }
            $before=$s
            if ($name -eq 'Singleton') { $before=$s.before_fold }
            [pscustomobject][ordered]@{
                Experiment=$id; N=$s.n; Feasible=$lock.validation_target_met
                FineAcc_pct=Convert-StagePercent $c.fine.accuracy
                FineMacroF1_pct=Convert-StagePercent $c.fine.f1_macro_present
                CoarseAcc_pct=Convert-StagePercent $c.coarse.accuracy
                CoarseMacroF1_pct=Convert-StagePercent $c.coarse.f1_macro_present
                FineMacroF1All_pct=Convert-StagePercent $c.fine.f1_macro_all
                CoarseMacroF1All_pct=Convert-StagePercent $c.coarse.f1_macro_all
                RawFCC_pct=Convert-StagePercent $before.fine_correct_coverage
                SemanticCorrectCoverage_pct=Convert-StagePercent $s.fine_correct_coverage
                RawFineOutput_pct=Convert-StagePercent $before.fine_output_coverage
                SemanticOutputCoverage_pct=Convert-StagePercent $s.fine_output_coverage
                MultiN=$c.multi_support
                MultiFineAcc_pct=Convert-StagePercent $c.multi_accuracy
                MultiParentCorrectAcc_pct=Convert-StagePercent $c.multi_parent_correct_accuracy
                SingletonAcc_pct=Convert-StagePercent $c.singleton_accuracy
                SiblingErrors=$c.sibling_errors
                WrongBeforeFold_pct=Convert-StagePercent $before.wrong_rate
                WrongRate_pct=Convert-StagePercent $s.wrong_rate
                Coverage_pct=Convert-StagePercent $s.coverage
                FineECE_pct=Convert-StagePercent $c.fine_calibration.ece_10
                FineNLL=$c.fine_calibration.nll; FineBrier=$c.fine_calibration.brier
                CoarseECE_pct=Convert-StagePercent $c.coarse_calibration.ece_10
                CoarseNLL=$c.coarse_calibration.nll; CoarseBrier=$c.coarse_calibration.brier
                Tf=$lock.temperatures[0]; Tc=$lock.temperatures[1]
                FineThreshold=$lock.fine_threshold; CoarseThreshold=$lock.coarse_threshold
                WallSeconds=$time[0].WallSeconds; NewFeatureViews=$cache.computed
                CacheReadSeconds=$cache.read_s; CacheBuildSeconds=$cache.extract_s
            }
        }
        $file=Join-Path $root ('summary-'+(Get-Date -Format 'yyyyMMdd-HHmmss-fff')+'.csv')
        $rows | Export-Csv -LiteralPath $file -NoTypeInformation -NoClobber -Encoding UTF8
        $rows | Format-Table Experiment,Feasible,FineAcc_pct,CoarseAcc_pct,RawFCC_pct,SemanticCorrectCoverage_pct,WrongRate_pct,Coverage_pct,WallSeconds -AutoSize
        Write-Host "Full comparison: $file"
    }
} finally { Pop-Location }
