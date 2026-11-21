[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Destination
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$version = & $Python -c "import platform, sys; assert sys.version_info[:2] == (3, 13) and platform.machine() == 'AMD64'; print(platform.python_version())"
if ($LASTEXITCODE -ne 0) { throw 'The engine requires 64-bit Python 3.13.' }

$engine = Join-Path $Destination 'engine'
$runtime = Join-Path $engine 'python'
$project = Join-Path $engine 'project'
New-Item -ItemType Directory -Path $runtime, $project -Force | Out-Null
$archive = Join-Path ([IO.Path]::GetTempPath()) ("sciextract-python-" + [guid]::NewGuid() + ".zip")
try {
    Invoke-WebRequest "https://www.python.org/ftp/python/$version/python-$version-embed-amd64.zip" -OutFile $archive
    Expand-Archive -LiteralPath $archive -DestinationPath $runtime
} finally {
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive }
}

$packages = Join-Path $runtime 'Lib/site-packages'
$pipArgs = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-compile', '--target', $packages,
    '-c', (Join-Path $root 'constraints.txt'), $root, 'onnxruntime',
    '--extra-index-url', 'https://download.pytorch.org/whl/cpu', 'torch', 'torchvision')
& $Python @pipArgs
if ($LASTEXITCODE -ne 0) { throw 'Could not install the bundled engine dependencies.' }

foreach ($name in 'cli.py', 'core', 'domains') {
    Copy-Item -LiteralPath (Join-Path $root $name) -Destination $project -Recurse
}
# The project and site-packages are resolved relative to the relocated python.exe.
@('python313.zip', '.', '..\project', 'Lib\site-packages', 'import site') |
    Set-Content -LiteralPath (Join-Path $runtime 'python313._pth') -Encoding Ascii

$embedded = Join-Path $runtime 'python.exe'
& $embedded (Join-Path $project 'cli.py') --help
if ($LASTEXITCODE -ne 0) { throw 'The bundled CLI could not start.' }
