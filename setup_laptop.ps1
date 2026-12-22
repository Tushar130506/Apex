# Set up APEX on Windows. Safe to run again. In the project folder:
#   powershell -ExecutionPolicy Bypass -File .\setup_laptop.ps1
# Keep this file ASCII: Windows PowerShell 5.1 misreads other characters.

# Not "Stop": PowerShell 5.1 would then treat any text a program writes to stderr as fatal.
$ErrorActionPreference = 'Continue'

function Stop-Setup([string]$Message) {
    Write-Host ''
    Write-Host "SETUP STOPPED: $Message" -ForegroundColor Red
    exit 1
}

if (-not $PSScriptRoot -or -not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'pyproject.toml'))) {
    Stop-Setup 'pyproject.toml is not here; run this from the complete project.'
}
Set-Location -LiteralPath $PSScriptRoot

# Single quotes inside, no double quotes: PowerShell 5.1 drops them when it calls a program.
$check = "import sys; print('good' if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 'old')"
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Test-Python([string]$Exe, [string[]]$Prefix) {
    # The Microsoft Store "python" placeholder is found but prints no answer.
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $false }
    try { $answer = & $Exe @Prefix -c $check 2>$null } catch { return $false }
    return ("$answer".Trim() -eq 'good')
}

$ready = $false
if (Test-Path -LiteralPath $venv) {
    if (-not (Test-Python $venv @())) {
        Stop-Setup 'the .venv folder has a broken or old Python. Delete .venv and run this again.'
    }
    & $venv -m pip --version 2>$null | Out-Null
    $ready = ($LASTEXITCODE -eq 0)
}
if (-not $ready) {
    $found = $null
    foreach ($candidate in @(@('py', '-3'), @('python'), @('python3'))) {
        $exe = $candidate[0]
        $prefix = @($candidate | Select-Object -Skip 1)
        if (Test-Python $exe $prefix) { $found = $exe; break }
    }
    if (-not $found) {
        Stop-Setup 'no 64-bit Python 3.10 or newer. Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), open a new PowerShell window and run this again.'
    }
    Write-Host "Creating .venv with $found $prefix"
    & $found @prefix -m venv .venv
    if ($LASTEXITCODE -ne 0) { Stop-Setup 'could not create .venv. Close programs that use this folder and run this again.' }
}

Write-Host 'Installing packages (a few minutes the first time)'
& $venv -m pip install --disable-pip-version-check -q -e '.[ml,fastf1,app,dashboard,dev]'
if ($LASTEXITCODE -ne 0) {
    Stop-Setup 'packages did not install. Stop APEX if it is running, check the internet connection and run this again.'
}

Write-Host ''
& $venv -m apex.cli doctor
if ($LASTEXITCODE -ne 0) { Stop-Setup 'see the FAIL lines above.' }

Write-Host ''
Write-Host 'Setup is done. Start the dashboard and the API (Ctrl+C stops them):'
Write-Host ''
Write-Host '    .\.venv\Scripts\apex start' -ForegroundColor Green
Write-Host ''
Write-Host 'Then open http://localhost:8501. Guide: docs\LAPTOP.md'
