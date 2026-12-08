param([int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectDirectory = $PSScriptRoot
$candidates = @()
$localPython = Join-Path $projectDirectory '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $localPython) { $candidates += $localPython }
# Reuse Codex's already installed NumPy/Pillow runtime on this computer.
$popplerCommand = Get-Command pdftoppm -ErrorAction SilentlyContinue
if ($popplerCommand) {
    $dependencyDirectory = $popplerCommand.Source
    for ($level = 0; $level -lt 5; $level++) {
        $dependencyDirectory = Split-Path -Parent $dependencyDirectory
    }
    $bundledPython = Join-Path $dependencyDirectory 'python\python.exe'
    if (Test-Path -LiteralPath $bundledPython) { $candidates += $bundledPython }
}
if (Get-Command Get-AppxPackage -ErrorAction SilentlyContinue) {
    try {
        foreach ($package in (Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*')) {
            if ($package.InstallLocation) {
                $bundledPython = Join-Path $package.InstallLocation 'dependencies\python\python.exe'
                if (Test-Path -LiteralPath $bundledPython) { $candidates += $bundledPython }
            }
        }
    } catch { }
}
$runtimeBase = Join-Path $env:ProgramFiles 'WindowsApps'
if (Test-Path -LiteralPath $runtimeBase) {
    $runtimes = Get-ChildItem -LiteralPath $runtimeBase -Directory -Filter 'OpenAI.CodexPrimaryRuntime*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    foreach ($runtime in $runtimes) {
        $candidatePath = Join-Path $runtime.FullName 'dependencies\python\python.exe'
        if (Test-Path -LiteralPath $candidatePath) { $candidates += $candidatePath }
    }
}
foreach ($name in @('python', 'python3.14', 'python3')) {
    $command = Get-Command $name -ErrorAction SilentlyContinue
    if ($command) { $candidates += $command.Source }
}
$selectedPython = $null
foreach ($candidate in ($candidates | Select-Object -Unique)) {
    try {
        & $candidate -c 'import numpy; from PIL import Image' 2>$null
        if ($LASTEXITCODE -eq 0) { $selectedPython = $candidate; break }
    } catch { continue }
}
if (-not $selectedPython) {
    throw 'Install Python with numpy and Pillow: python -m pip install -r requirements.txt'
}
Push-Location -LiteralPath $projectDirectory
try {
    Write-Host "Using $selectedPython"
    & $selectedPython server.py --port $Port
} finally {
    Pop-Location
}
