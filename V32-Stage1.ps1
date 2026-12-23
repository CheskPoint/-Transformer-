[CmdletBinding()]
param(
 [Parameter(Mandatory=$true)][ValidateSet('Run','Summary')][string]$Action,
 [Parameter(Mandatory=$true)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Batch
)
& (Join-Path $PSScriptRoot '迭代/GroceryViT_V3.2核心工程_v3.2/V32-Stage1.ps1') @PSBoundParameters
