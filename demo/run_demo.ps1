# Conference demo: reconcile one buyer-month, score it against the answer key, open the report.
# A Kaggle-exported model (models/requirements-model.txt present) must be loaded with .venv-model (its pinned versions);
# a locally trained model with .venv.
# First run on a new computer: if neither environment exists, .venv-model is created with Python 3.13 (the "py" launcher
# from python.org) and the pinned packages are installed (internet needed once, a few minutes).
# $env:GST_PYTHON can name an existing python.exe to use instead.
Set-Location (Join-Path $PSScriptRoot "..")
$env:PYTHONIOENCODING = "utf-8"
if ($env:GST_PYTHON) {
    $py = $env:GST_PYTHON
} elseif ((Test-Path models\requirements-model.txt) -and (Test-Path .\.venv-model\Scripts\python.exe)) {
    $py = ".\.venv-model\Scripts\python.exe"
} elseif (Test-Path .\.venv\Scripts\python.exe) {
    $py = ".\.venv\Scripts\python.exe"
} else {
    Write-Host "First run: setting up Python packages in .venv-model (needs internet once)..."
    # the "py" launcher if present; otherwise "python" on PATH, if it is 3.13
    $base = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.13 -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $base = @("py", "-3.13") }
    }
    if (-not $base -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $v = (& python --version 2>&1) | Out-String
        if ($v -match "Python 3\.13\.") { $base = @("python") }
    }
    if (-not $base) { Write-Host "Python 3.13 not found: install it from python.org, then run this again."; exit 1 }
    $exe, $rest = $base
    & $exe @rest -m venv .venv-model
    if (-not (Test-Path .\.venv-model\Scripts\python.exe)) { Write-Host "Python 3.13 not found: install it from python.org, then run this again."; exit 1 }
    .\.venv-model\Scripts\python.exe -m pip install --quiet -r models\requirements-model.txt openpyxl flask
    $py = ".\.venv-model\Scripts\python.exe"
}
Remove-Item demo\report.xlsx -ErrorAction SilentlyContinue
& $py -m gstrecon.reconcile run --pr demo\purchase_register.csv --b2b demo\gstr2b_B2B.csv --out demo\report.csv --xlsx demo\report.xlsx
& $py demo\check_report.py
# the Excel report (Summary, CLEAR, REVIEW, UNMATCHED sheets) if it was written; the CSV otherwise (e.g. openpyxl missing)
if ($env:GST_NO_OPEN) { exit 0 }
if (Test-Path demo\report.xlsx) { Invoke-Item demo\report.xlsx } else { Invoke-Item demo\report.csv }
