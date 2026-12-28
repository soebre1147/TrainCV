$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
$assets = Join-Path $PWD 'build/assets'
New-Item $assets -ItemType Directory -Force | Out-Null
Get-ChildItem -LiteralPath 'app/assets' -File | Where-Object { $_.Name -notlike 'dino*' } | Copy-Item -Destination $assets
if (-not (Test-Path "$assets/labels.json")) { throw 'Labels missing' }
python -m PyInstaller --clean --noconfirm --onefile --windowed --name TrainCV --workpath build/tmp --specpath build --distpath release --add-data "$assets;assets" app/main.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }
} finally { Pop-Location }
