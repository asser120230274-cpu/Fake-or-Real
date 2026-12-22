param(
    [int]$Port = 8000,
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DeliveryDir = Split-Path -Parent $ScriptDir
$VenvPy = Join-Path $DeliveryDir ".venv\Scripts\python.exe"

if (Test-Path -LiteralPath $VenvPy) {
    $PyExe = $VenvPy
    Write-Host "Using isolated venv: $PyExe"
} else {
    $PyExe = "python"
    Write-Warning "Isolated venv not found at $VenvPy; falling back to system python."
}

$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Push-Location $DeliveryDir
try {
    Write-Host "Starting Beyond ProGAN offline demo at http://127.0.0.1:$Port (device=$Device)..."
    & $PyExe -m demo.app --host 127.0.0.1 --port $Port --device $Device
} finally {
    Pop-Location
}
