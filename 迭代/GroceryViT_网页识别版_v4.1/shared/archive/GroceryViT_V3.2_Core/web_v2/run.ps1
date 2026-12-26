[CmdletBinding()]
param(
 [ValidateSet('Check','Seal','Evaluate')][string]$Action = 'Check',
 [switch]$ConfirmEvaluation
)
$ErrorActionPreference = 'Stop'
if ($Action -eq 'Evaluate' -and -not $ConfirmEvaluation) {
 throw 'Evaluation requires explicit confirmation. No model was run.'
}
$arguments = @('-B','-X','utf8',(Join-Path $PSScriptRoot 'protocol.py'),$Action)
if ($ConfirmEvaluation) { $arguments += '--confirm-evaluation' }
& python @arguments
if ($LASTEXITCODE -ne 0) { throw "web_v2 failed with status $LASTEXITCODE" }
