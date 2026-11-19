# Train and evaluate only the custom PhoBERT Hybrid model.
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $root "..\.venv\Scripts\python.exe"
$logDir = Join-Path $root "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Push-Location $root

Write-Output "=== [1/2] Prepare auxiliary legal dataset ==="
& $py prepare_legal_dataset.py 2>&1 | Tee-Object -FilePath (Join-Path $logDir "prepare_legal.log")
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

Write-Output "=== [2/2] Train PhoBERT Hybrid ==="
& $py train_phobert.py 10 2>&1 | Tee-Object -FilePath (Join-Path $logDir "train_phobert_hybrid.log")
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

Pop-Location
Write-Output "=== DONE ==="
