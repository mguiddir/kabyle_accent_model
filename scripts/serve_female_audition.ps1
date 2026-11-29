$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$pythonLauncher = Get-Command py -ErrorAction SilentlyContinue

Write-Host 'Open http://127.0.0.1:8765/outputs/female_voice_audition.html in your browser.'
Write-Host 'Press Ctrl+C to stop the local server.'

if ($pythonLauncher) {
    & $pythonLauncher.Source -3 -m http.server 8765 --bind 127.0.0.1 --directory $root
    exit $LASTEXITCODE
}

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw 'Python 3 is required to serve the audition page.'
}

& $python.Source -m http.server 8765 --bind 127.0.0.1 --directory $root
exit $LASTEXITCODE
