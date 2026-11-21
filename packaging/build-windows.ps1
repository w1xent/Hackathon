[CmdletBinding()]
param(
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
if (-not ($env:OS -eq 'Windows_NT')) {
    throw 'Build this distribution on Windows.'
}

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    & $Python -m PyInstaller --noconfirm --distpath dist --workpath build packaging/SciExtract.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller exited with code $LASTEXITCODE."
    }
    & (Join-Path $root 'dist/SciExtract/SciExtract.exe') --check
    if ($LASTEXITCODE -ne 0) {
        throw "The built application could not start. Exit code: $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
