[CmdletBinding()]
param(
    [string]$Python = 'python',
    [string]$VCRedist
)

$ErrorActionPreference = 'Stop'
if (-not ($env:OS -eq 'Windows_NT')) {
    throw 'Build this distribution on Windows.'
}

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (-not $VCRedist) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
        $vs = if (Test-Path $vswhere) { & $vswhere -latest -products '*' -property installationPath }
        if ($vs) {
            $VCRedist = Get-ChildItem -Path "$vs/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT" -Directory |
                Sort-Object { [version]$_.Parent.Parent.Name } -Descending |
                Select-Object -First 1 -ExpandProperty FullName
        }
    }
    if (-not $VCRedist -or -not (Test-Path (Join-Path $VCRedist 'msvcp140.dll'))) {
        throw 'Microsoft Visual C++ x64 redistributable DLLs are required. Install the Visual Studio C++ build tools or pass -VCRedist with their app-local CRT directory.'
    }
    & $Python -c "import struct, platform; assert platform.machine().lower() in ('amd64', 'x86_64') and struct.calcsize('P') == 8, 'Use x64 CPython for the Windows release'"
    if ($LASTEXITCODE -ne 0) { throw 'x64 CPython is required.' }
    & $Python -m PyInstaller --noconfirm --distpath dist --workpath build packaging/SciExtract.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller exited with code $LASTEXITCODE."
    }
    Copy-Item (Join-Path $VCRedist '*.dll') dist/SciExtract/_internal/
    & $Python packaging/stage_engine.py dist/SciExtract/engine $VCRedist
    if ($LASTEXITCODE -ne 0) {
        throw "Preparing the portable Python engine failed. Exit code: $LASTEXITCODE."
    }
    & (Join-Path $root 'dist/SciExtract/SciExtract.exe') --check
    if ($LASTEXITCODE -ne 0) {
        throw "The built application could not start. Exit code: $LASTEXITCODE."
    }
    & $Python packaging/stage_engine.py zip dist/SciExtract
    if ($LASTEXITCODE -ne 0) { throw 'Creating the distribution ZIP failed.' }
} finally {
    Pop-Location
}
