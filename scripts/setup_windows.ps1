[CmdletBinding()]
param(
    [switch]$InstallFFmpeg,
    [switch]$SkipTorch,
    [switch]$WithPose,
    [switch]$WithVideoMAEV2,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$FfmpegTargetVersion = "7.1.1"

function Assert-LastExitCode {
    param([Parameter(Mandatory = $true)][string]$Step)
    if ($LASTEXITCODE -ne 0) {
        throw "$Step failed with exit code $LASTEXITCODE."
    }
}

function Get-PythonVersion {
    param([Parameter(Mandatory = $true)][string]$PythonExe)
    $Version = & $PythonExe -c 'import sys; print(sys.version_info.major,sys.version_info.minor,sys.version_info.micro,sep=chr(46))'
    Assert-LastExitCode "Checking Python version"
    return $Version.Trim()
}

function Find-FFmpegBin {
    $Command = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($Command) {
        return Split-Path -Parent $Command.Source
    }
    $WingetPackages = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    $Candidates = Get-ChildItem -LiteralPath $WingetPackages -Directory -Filter "Gyan.FFmpeg.Shared_*" -ErrorAction SilentlyContinue
    foreach ($Candidate in $Candidates) {
        $Executable = Get-ChildItem -LiteralPath $Candidate.FullName -Recurse -Filter "ffmpeg.exe" -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($Executable) {
            return $Executable.DirectoryName
        }
    }
    return $null
}

Set-Location -LiteralPath $ProjectRoot

$PythonLauncher = Get-Command py -ErrorAction SilentlyContinue
$HasExistingVenv = Test-Path -LiteralPath $VenvPython -PathType Leaf

$SelectedPython = $null
$SelectedVersion = $null
if ($HasExistingVenv) {
    $VenvVersion = Get-PythonVersion $VenvPython
    if ($VenvVersion -notmatch '^3\.11\.') {
        throw "Existing .venv uses Python $VenvVersion. Delete or rename .venv, then rerun this script to create a Python 3.11 environment."
    }
    $SelectedPython = $VenvPython
    $SelectedVersion = $VenvVersion
    Write-Host "Using existing virtual environment: $VenvDir (Python $VenvVersion)"
} else {
    if (-not $PythonLauncher) {
        throw "Python Launcher was not found. Install Python 3.11 with: winget install --id Python.Python.3.11 --exact"
    }
    $PreviousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $Python311 = & py -3.11 -c 'import sys; print(sys.executable)' 2>$null
    $Python311ExitCode = $LASTEXITCODE
    $ErrorActionPreference = $PreviousErrorActionPreference
    if ($Python311ExitCode -ne 0 -or -not $Python311) {
        throw "Python 3.11 is required. Install it with: winget install --id Python.Python.3.11 --exact"
    }
    $SelectedPython = $Python311.Trim()
    $SelectedVersion = Get-PythonVersion $SelectedPython
    if ($SelectedVersion -notmatch '^3\.11\.') {
        throw "Python 3.11 is required, but py -3.11 resolved to Python $SelectedVersion. Reinstall Python 3.11."
    }
    Write-Host "Found Python $SelectedVersion at $SelectedPython"
}

$FfmpegCommand = Get-Command ffmpeg -ErrorAction SilentlyContinue
$FfmpegBin = Find-FFmpegBin
if ($FfmpegBin) {
    $env:Path = "$FfmpegBin;$env:Path"
    $FfmpegCommand = Get-Command ffmpeg -ErrorAction SilentlyContinue
}
$WingetCommand = Get-Command winget -ErrorAction SilentlyContinue

if ($CheckOnly) {
    Write-Host "Environment inspection completed."
    Write-Host "Project root: $ProjectRoot"
    Write-Host "Python: $SelectedVersion"
    Write-Host "Virtual environment exists: $HasExistingVenv"
    Write-Host "FFmpeg available: $([bool]$FfmpegCommand)"
    Write-Host "Required FFmpeg version: $FfmpegTargetVersion"
    Write-Host "winget available: $([bool]$WingetCommand)"
    if (-not $HasExistingVenv -or -not $FfmpegCommand) {
        Write-Warning "Environment is incomplete. Run this script with -InstallFFmpeg to finish setup."
        exit 2
    }
    Write-Host "Environment check passed."
    exit 0
}

if (-not $HasExistingVenv) {
    & $SelectedPython -m venv $VenvDir
    Assert-LastExitCode "Creating virtual environment"
    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        throw "Virtual environment creation completed but python.exe was not found at $VenvPython."
    }
}

& $VenvPython -m pip install --upgrade pip "setuptools>=69,<82" wheel
Assert-LastExitCode "Upgrading pip, setuptools, and wheel"

if ($InstallFFmpeg -and -not $FfmpegCommand) {
    if (-not $WingetCommand) {
        throw "winget was not found. Install FFmpeg $FfmpegTargetVersion with shared libraries manually and add its bin directory to PATH."
    }
    & winget install --id Gyan.FFmpeg.Shared --exact --version $FfmpegTargetVersion --accept-package-agreements --accept-source-agreements
    Assert-LastExitCode "Installing FFmpeg $FfmpegTargetVersion"
    $FfmpegBin = Find-FFmpegBin
    if ($FfmpegBin) {
        $env:Path = "$FfmpegBin;$env:Path"
    } else {
        Write-Warning "FFmpeg was installed. Reopen PowerShell if ffmpeg is not visible in the current terminal."
    }
}

if (-not $SkipTorch) {
    & $VenvPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    Assert-LastExitCode "Installing PyTorch and TorchVision"
    & $VenvPython -m pip install torchcodec==0.11.0
    Assert-LastExitCode "Installing TorchCodec"
}

$Extras = @("train", "dev", "publish")
if ($WithPose) {
    $Extras += "pose"
}
if ($WithVideoMAEV2) {
    $Extras += "videomaev2"
}
$ExtrasArgument = ".[$($Extras -join ',')]"
& $VenvPython -m pip install -e $ExtrasArgument
Assert-LastExitCode "Installing project dependencies"

& $VenvPython -c 'import fastapi,multipart,uvicorn,websockets; from assembly_motion.web.app import create_app; print(create_app().title)'
Assert-LastExitCode "Checking web workbench dependencies"

& $VenvPython -c 'import torchcodec; print(torchcodec.__version__)'
Assert-LastExitCode "Checking TorchCodec and FFmpeg Shared libraries"

Write-Host ""
Write-Host "Installation completed."
Write-Host "Activate the environment with:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "Then verify with:"
Write-Host "  assembly-motion --help"
Write-Host "  assembly-motion web"
Write-Host "  python scripts\probe_cameras.py --max-index 5"
