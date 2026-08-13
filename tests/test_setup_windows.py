from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_setup_windows_is_ascii_for_powershell_51_compatibility():
    script = (ROOT / "scripts" / "setup_windows.ps1").read_bytes()
    script.decode("ascii")
    text = script.decode("ascii")
    assert "[switch]$CheckOnly" in text
    assert "-ExecutionPolicy" not in text
    assert "Assert-LastExitCode" in text
