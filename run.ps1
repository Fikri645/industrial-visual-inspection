param([int]$Port = 8765, [string]$Device = 'auto')
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:TORCH_HOME = Join-Path $projectRoot '.cache\torch'
$env:INSPECTION_DEVICE = $Device
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Create .venv and install requirements first. See README.md.' }
& $pythonPath -m uvicorn api.main:app --host 127.0.0.1 --port $Port
