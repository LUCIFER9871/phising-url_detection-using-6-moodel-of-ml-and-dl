# PhishGuard AI v2.0 — PowerShell Launcher
Set-Location -Path $PSScriptRoot

$candidates = @(
    (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
    "python",
    (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe")
)

$py = $null
foreach ($c in $candidates) {
    if ($c -eq "python" -or (Test-Path $c)) {
        try {
            & $c -c "import streamlit" 2>$null
            if ($LASTEXITCODE -eq 0) {
                $py = $c
                break
            }
        } catch { }
    }
}

if (-not $py) {
    Write-Host "[ERROR] Could not find a Python environment with Streamlit installed." -ForegroundColor Red
    Write-Host "Install dependencies with: pip install -r requirements.txt"
    exit 1
}

Write-Host "Launching PhishGuard AI v2.0 using: $py" -ForegroundColor Cyan
& $py -m streamlit run app.py
