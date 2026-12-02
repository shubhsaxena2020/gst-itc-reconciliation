# Local web demo: opens http://127.0.0.1:5000 in the browser. Upload a GSTR-2B and a purchase register, or press
# "Try the demo data". Runs only on this computer; uploads are deleted after each run. Ctrl+C in this window stops it.
# A Kaggle-exported model (models/requirements-model.txt present) must be loaded with .venv-model (its pinned versions);
# a locally trained model with .venv. Needs flask and openpyxl in that environment.
Set-Location (Join-Path $PSScriptRoot "..")
$env:PYTHONIOENCODING = "utf-8"
$py = if ((Test-Path models\requirements-model.txt) -and (Test-Path .\.venv-model\Scripts\python.exe)) { ".\.venv-model\Scripts\python.exe" } else { ".\.venv\Scripts\python.exe" }
& $py -c "import flask" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "Flask is missing: uv pip install --python $py flask openpyxl"; exit 1 }
& $py -m gstrecon.web @args
