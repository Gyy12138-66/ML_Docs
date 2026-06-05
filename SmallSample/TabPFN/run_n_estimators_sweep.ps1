# Parameterized version kept for reference.
# Uncomment this block if you want to pass settings from the command line again.

#seed 0-50 参数estimators 4, 8, 16, 32
<#
param(
    [int]$SeedStart = 0,
    [int]$SeedCount = 50,
    [int]$NSplits = 10,
    [int[]]$Estimators = @(4, 8, 16, 32),
    [string]$Device = "cuda",
    [switch]$ShowProgressBar,
    [switch]$IncludeLog1p,
    [string]$OutputDir = "",
    [string]$UvCacheDir = "C:\Users\user\Desktop\ML_Docs\.uv-cache"
)
#>

# Fixed settings for 2026-06-04 accelerated n_estimators optimization.

$SeedStart = 3027
$SeedCount = 1
$NSplits = 10
$Estimators = 1..500
$Device = "cuda"
$ShowProgressBar = $false
$IncludeLog1p = $false
$OutputDir = ""
$UvCacheDir = "C:\Users\user\Desktop\ML_Docs\.uv-cache"

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
$PythonScript = Join-Path $ScriptDir "tabpfn_seed_cv_r2.py"
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $ScriptDir "output\Opt"
}
$OutputDir = [System.IO.Path]::GetFullPath($OutputDir)

if (-not (Test-Path -LiteralPath $PythonScript)) {
    throw "Cannot find $PythonScript"
}
if (-not (Test-Path -LiteralPath $OutputDir)) {
    New-Item -ItemType Directory -Path $OutputDir | Out-Null
}

$env:UV_CACHE_DIR = $UvCacheDir

Write-Host "Project root: $ProjectRoot"
Write-Host "UV cache: $env:UV_CACHE_DIR"
Write-Host "Device: $Device"
Write-Host "Seed range: $SeedStart..$($SeedStart + $SeedCount - 1)"
Write-Host "CV folds: $NSplits"
Write-Host "n_estimators values: $($Estimators -join ', ')"
Write-Host "Output dir: $OutputDir"

Push-Location $ProjectRoot
try {
    foreach ($n in $Estimators) {
        $prefix = "opt_est${n}_raw_seed${SeedStart}_$($SeedStart + $SeedCount - 1)"
        if ($IncludeLog1p) {
            $prefix = "opt_est${n}_raw_log1p_seed${SeedStart}_$($SeedStart + $SeedCount - 1)"
        }

        $cmdArgs = @(
            "run",
            $PythonScript,
            "--seed-start", $SeedStart,
            "--seed-count", $SeedCount,
            "--n-splits", $NSplits,
            "--device", $Device,
            "--n-estimators", $n,
            "--experiment", "opt",
            "--output-dir", $OutputDir,
            "--output-prefix", $prefix
        )

        if ($ShowProgressBar) {
            $cmdArgs += "--show-progress-bar"
        }
        if ($IncludeLog1p) {
            $cmdArgs += "--include-log1p"
        }

        Write-Host ""
        Write-Host "=== Running n_estimators=$n ==="
        Write-Host "Output prefix: $prefix"

        & uv @cmdArgs
        if ($LASTEXITCODE -ne 0) {
            throw "uv run failed for n_estimators=$n with exit code $LASTEXITCODE"
        }
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Sweep finished."
