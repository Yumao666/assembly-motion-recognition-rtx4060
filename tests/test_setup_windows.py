from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_setup_windows_is_ascii_for_powershell_51_compatibility():
    script = (ROOT / "scripts" / "setup_windows.ps1").read_bytes()
    script.decode("ascii")
    text = script.decode("ascii")
    assert "[switch]$CheckOnly" in text
    assert "-ExecutionPolicy" not in text
    assert "Assert-LastExitCode" in text
    assert "Python.Python.3.11" in text
    assert "Existing .venv uses Python" in text
    assert "$SelectedPython = $VenvPython" in text
    assert "Environment is incomplete" in text
    assert "$FfmpegTargetVersion = \"7.1.1\"" in text
    assert "--version $FfmpegTargetVersion" in text
    assert "import fastapi,multipart,uvicorn,websockets" in text
    assert '"setuptools>=69,<82"' in text
    assert 'Write-Host "  assembly-motion web"' in text
    assert "Find-FFmpegBin" in text
    assert "import torchcodec" in text
