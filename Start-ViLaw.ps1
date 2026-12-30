$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
foreach ($file in 'vilaw_index.faiss', 'vilaw_keys.json') {
    if (-not (Test-Path -LiteralPath "data_pipeline/data/processed/$file" -PathType Leaf)) {
        throw "Missing $file. See docs/RUN-LOCAL.md for required competition files."
    }
}
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    uv venv --python 3.12 .venv
    if ($LASTEXITCODE) { throw 'Python environment setup failed' }
    uv pip install -r requirements-local.txt
    if ($LASTEXITCODE) { throw 'Package installation failed' }
}
& '.\.venv\Scripts\python.exe' -B setup_model.py
if ($LASTEXITCODE) { throw 'Model verification failed' }
foreach ($doc in '179942', '215832', '218107') {
    $folder = if ($doc -eq '179942') { 'supplement' } else { 'expanded' }
    if (-not (Test-Path -LiteralPath "data_pipeline/data/$folder/$doc.npz" -PathType Leaf)) {
        & '.\.venv\Scripts\python.exe' -B -m backend.scripts.embed_supplement --doc $doc
        if ($LASTEXITCODE) { throw "Embedding failed for $doc" }
    }
}
& '.\.venv\Scripts\python.exe' -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8787 --no-access-log
