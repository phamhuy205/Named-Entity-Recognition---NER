$ErrorActionPreference = "Stop"

$pythonVersion = "3.13.5"
$torchVersion = "2.7.1+cpu"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonAiRoot = Join-Path $projectRoot "python_ai"
$runtimePath = Join-Path $projectRoot "build\python-runtime"
$requirementsPath = Join-Path $pythonAiRoot "requirements-runtime.txt"
$cachePath = Join-Path $env:LOCALAPPDATA "Vietnamese NER Studio\build-cache"
$workPath = Join-Path $env:TEMP "vietnamese-ner-python-$PID"
$embedArchive = Join-Path $cachePath "python-$pythonVersion-embed-amd64.zip"
$getPipPath = Join-Path $cachePath "get-pip.py"
$runtimeMarker = Join-Path $runtimePath ".ner-runtime-managed"
$requirementsHash = (Get-FileHash -Algorithm SHA256 $requirementsPath).Hash
$markerContents = "python=$pythonVersion;torch=$torchVersion;requirements=$requirementsHash"

if ($env:OS -ne "Windows_NT") {
    throw "The bundled Python runtime is currently supported only when building on Windows."
}

if ((Get-CimInstance Win32_OperatingSystem).OSArchitecture -notmatch "64") {
    throw "The bundled Python runtime requires 64-bit Windows."
}

if (Test-Path $runtimePath) {
    if (-not (Test-Path $runtimeMarker)) {
        throw "Refusing to replace unmanaged runtime directory: $runtimePath"
    }

    if ((Get-Content $runtimeMarker -Raw).Trim() -eq $markerContents) {
        $runtimePython = Join-Path $runtimePath "python.exe"
        & $runtimePython -c "import fastapi, numpy, pyvi, sentencepiece, torch, transformers, uvicorn"
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Bundled Python runtime is already prepared."
            exit 0
        }
        Write-Warning "The cached Python runtime failed its import check; rebuilding it."
    }
}

New-Item -ItemType Directory -Force -Path $cachePath, $workPath | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not (Test-Path $embedArchive)) {
    $embedUrl = "https://www.python.org/ftp/python/$pythonVersion/python-$pythonVersion-embed-amd64.zip"
    Write-Host "Downloading Python $pythonVersion embedded runtime..."
    Invoke-WebRequest -Uri $embedUrl -OutFile $embedArchive
}

if (-not (Test-Path $getPipPath)) {
    Write-Host "Downloading pip bootstrap..."
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPipPath
}

$stagePath = Join-Path $workPath "runtime"
Expand-Archive -Path $embedArchive -DestinationPath $stagePath -Force
$runtimePython = Join-Path $stagePath "python.exe"
$pthPath = Join-Path $stagePath "python313._pth"
if (-not (Test-Path $runtimePython) -or -not (Test-Path $pthPath)) {
    throw "The downloaded Python archive is missing its expected runtime files."
}

New-Item -ItemType Directory -Force -Path (Join-Path $stagePath "Lib\site-packages") | Out-Null
@(
    "python313.zip"
    "."
    "Lib\site-packages"
    "import site"
) | Set-Content -Path $pthPath -Encoding ASCII

Write-Host "Installing pip into the embedded runtime..."
& $runtimePython $getPipPath --no-warn-script-location
if ($LASTEXITCODE -ne 0) {
    throw "Failed to bootstrap pip in the embedded Python runtime (exit code $LASTEXITCODE)."
}

Write-Host "Installing CPU-only PyTorch $torchVersion..."
& $runtimePython -m pip install --disable-pip-version-check --no-warn-script-location `
    --index-url "https://download.pytorch.org/whl/cpu" `
    --extra-index-url "https://pypi.org/simple" `
    "torch==$torchVersion"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install CPU-only PyTorch (exit code $LASTEXITCODE)."
}

Write-Host "Installing inference service dependencies..."
& $runtimePython -m pip install --disable-pip-version-check --no-warn-script-location `
    --index-url "https://pypi.org/simple" `
    -r $requirementsPath
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install inference dependencies (exit code $LASTEXITCODE)."
}

Write-Host "Checking bundled Python imports..."
& $runtimePython -c "import fastapi, numpy, pyvi, sentencepiece, torch, transformers, uvicorn; print('Python', __import__('sys').version.split()[0], '| PyTorch', torch.__version__, '| CPU', not torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) {
    throw "The prepared Python runtime failed its import check (exit code $LASTEXITCODE)."
}
Set-Content -Path (Join-Path $stagePath ".ner-runtime-managed") -Value $markerContents -Encoding ASCII

$runtimeParent = Split-Path -Parent $runtimePath
New-Item -ItemType Directory -Force -Path $runtimeParent | Out-Null
$backupPath = Join-Path $workPath "previous-runtime"
if (Test-Path $runtimePath) {
    Move-Item -Path $runtimePath -Destination $backupPath
}

try {
    Move-Item -Path $stagePath -Destination $runtimePath
}
catch {
    if (Test-Path $backupPath) {
        Move-Item -Path $backupPath -Destination $runtimePath
    }
    throw
}

if (Test-Path $backupPath) {
    Remove-Item -LiteralPath $backupPath -Recurse -Force
}

Write-Host "Bundled Python runtime is ready at $runtimePath"
