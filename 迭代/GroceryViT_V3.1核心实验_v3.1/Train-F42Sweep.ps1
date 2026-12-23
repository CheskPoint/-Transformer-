[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()]
    [ValidateSet('cls', 'mean', 'attention')]
    [string[]]$Pools = @('cls', 'mean', 'attention'),

    [ValidateNotNullOrEmpty()]
    [ValidateScript({ $_ -gt 0 -and -not [double]::IsInfinity($_) })]
    [double[]]$HeadLrs = @(3e-4, 1e-3, 3e-3),

    [ValidateSet('cpu', 'cuda', 'auto')]
    [string]$Device = 'cpu',

    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')]
    [string]$RunTag = 'F42-25ep',

    [switch]$Plan
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $configPath = 'configs/V3-F.json'
    $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    $culture = [Globalization.CultureInfo]::InvariantCulture
    $poolNames = $Pools.ToLowerInvariant() | Select-Object -Unique
    $experiments = foreach ($poolName in $poolNames) {
        foreach ($headLr in ($HeadLrs | Select-Object -Unique)) {
            $rate = $headLr.ToString('R', $culture)
            [pscustomobject]@{
                Pool = $poolName
                HeadLr = $rate
                Epochs = $config.epochs
                Patience = $config.patience
                Seed = $config.seed
                Output = Join-Path 'runs' "$RunTag-$poolName-lr$rate"
            }
        }
    }

    if ($Plan) {
        $experiments | Format-Table -AutoSize
        return
    }

    $python = '..\GroceryViT\.venv\Scripts\python.exe'
    $data = '..\GroceryStoreDataset-master\dataset'
    $weights = 'weights\vit_small_patch14_dinov2.lvd142m.safetensors'
    foreach ($inputPath in @($python, (Join-Path $data 'train.txt'), $weights)) {
        if (-not (Test-Path -LiteralPath $inputPath -PathType Leaf)) {
            throw "Required file not found: $inputPath"
        }
    }
    foreach ($experiment in $experiments) {
        if (Test-Path -LiteralPath $experiment.Output) {
            throw "Output already exists: $($experiment.Output). Use another -RunTag for a new run."
        }
    }

    foreach ($experiment in $experiments) {
        Write-Host "Training $($experiment.Pool), head LR $($experiment.HeadLr) -> $($experiment.Output)"
        $trainArgs = @(
            '-u', 'main.py', '--device', $Device, 'train',
            '--config', $configPath, '--weights', $weights, '--data', $data,
            '--pool', $experiment.Pool, '--head-lr', $experiment.HeadLr,
            '--out', $experiment.Output
        )
        & $python @trainArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Training failed for $($experiment.Output) (exit code $LASTEXITCODE)."
        }
    }
} finally {
    Pop-Location
}
