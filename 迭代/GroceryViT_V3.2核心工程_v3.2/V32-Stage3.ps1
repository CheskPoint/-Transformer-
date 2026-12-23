[CmdletBinding()]
param(
 [ValidateSet("Check","Test","Train","Summary","Compare","External")][string]$Action="Check",
 [ValidatePattern("^Stage3_[A-Za-z0-9_-]+$")][string]$Batch="Stage3_42",
 [ValidateSet(42,43,44)][int]$Seed=42,
 [ValidateSet("Linear","Cosine","Sibling","Projection","Projection-Sibling")][string[]]$Models,
 [string]$Source,
 [string]$Extra,
 [ValidateSet("extra_val","extra_test")][string]$Split,
 [switch]$ExtractExtra
)
$ErrorActionPreference="Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $dest=Join-Path "runs32" $Batch
    $params=@("-u","-B","stage3.py",$Action.ToLowerInvariant())
    if ($Action -eq "Test") {
        $params=@("-B","-m","pytest","-q","tests/test_stage3.py","tests/test_stage2.py")
    } elseif ($Action -ne "Check") {
        $params+=@("--out",$dest)
        if ($Action -eq "Train") {
            $params+=@("--seed","$Seed")
            if ($Models) {$params+=@("--models")+$Models}
        }
        if ($Action -in @("Compare","External")) {
            if (!$Source) {throw "Specify -Source pointing to the selected S3 head directory"}
            $params+=@("--source",$Source)
        }
        if ($Action -eq "External") {
            if (!$Extra -or !$Split -or !$ExtractExtra) {throw "New photos require -Extra, -Split and explicit -ExtractExtra"}
            $params+=@("--extra",$Extra,"--split",$Split,"--extract-extra")
        }
    }
    $clock=[Diagnostics.Stopwatch]::StartNew()
    & python @params
    if ($LASTEXITCODE -ne 0) {throw "Stage 3 $Action failed with exit code $LASTEXITCODE"}
    $clock.Stop()
    if ($Action -in @("Train","Compare","External")) {
        $clock.Elapsed.TotalSeconds.ToString("F3",[Globalization.CultureInfo]::InvariantCulture) | Set-Content -Encoding ascii -LiteralPath "$dest/wall_seconds.txt"
    }
} finally {Pop-Location}

