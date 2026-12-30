$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    uv venv --python 3.12 .venv
    if ($LASTEXITCODE) { throw 'Python environment setup failed' }
    uv pip install -r requirements-local.txt
    if ($LASTEXITCODE) { throw 'Package installation failed' }
}
& '.\.venv\Scripts\python.exe' -B setup_model.py
if ($LASTEXITCODE) { throw 'Model verification failed' }
& '.\.venv\Scripts\python.exe' -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8787 --no-access-log
