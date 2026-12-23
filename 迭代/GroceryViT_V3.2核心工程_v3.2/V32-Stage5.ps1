[CmdletBinding()]
param(
  [ValidateSet("Check","Audit","Freeze","Test","Smoke")][string]$Action="Check",
  [string]$Csv="runs32/Stage5/field/collection.csv",
  [string]$Out="runs32/Stage5/field_run"
)
$ErrorActionPreference="Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
  if ($Action -eq "Smoke") {
    & python -B -m pytest -q -s tests/test_stage5.py --tb=short
  } else {
    & python -B stage5.py $Action.ToLowerInvariant() --csv $Csv --out $Out
  }
  if ($LASTEXITCODE -ne 0) { throw "Stage 5 $Action failed, exit $LASTEXITCODE" }
} finally {
  Pop-Location
}
