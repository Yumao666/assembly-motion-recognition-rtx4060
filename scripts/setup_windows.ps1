[CmdletBinding()]
param(
    [switch]$InstallFFmpeg,
    [switch]$SkipTorch,
    [switch]$WithPose,
    [switch]$WithVideoMAEV2
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "未找到 Python Launcher (py.exe)。请先安装 64 位 Python 3.11，并勾选 Python Launcher。"
}

$Python311 = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
if (-not $Python311) {
    throw "未找到 Python 3.11。请从 python.org 安装后重试。"
}

$VenvDir = Join-Path $ProjectRoot ".venv"
if (-not (Test-Path -LiteralPath $VenvDir)) {
    & py -3.11 -m venv $VenvDir
}
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip setuptools wheel

if ($InstallFFmpeg -and -not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "未找到 winget。请手动安装带共享库的 FFmpeg 7，并把 bin 加入 PATH。"
    }
    winget install --id Gyan.FFmpeg.Shared --exact --accept-package-agreements --accept-source-agreements
    Write-Warning "FFmpeg 已安装；若当前终端仍找不到 ffmpeg，请重开 PowerShell 后继续。"
}

if (-not $SkipTorch) {
    & $VenvPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    & $VenvPython -m pip install torchcodec==0.11.0
}

$Extras = @("train", "dev")
if ($WithPose) { $Extras += "pose" }
if ($WithVideoMAEV2) { $Extras += "videomaev2" }
$ExtrasArgument = ".[$($Extras -join ',')]"
& $VenvPython -m pip install -e $ExtrasArgument

Write-Host ""
Write-Host "环境安装完成。激活命令："
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "检查命令："
Write-Host "  assembly-motion --help"
Write-Host "  python scripts\probe_cameras.py --max-index 5"
