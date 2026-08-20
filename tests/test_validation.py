import csv
from pathlib import Path

import pytest

from assembly_motion.data.io import find_program, probe_video
from assembly_motion.data.validate import validate_dataset

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_subject_leakage_is_rejected(tmp_path):
    video = tmp_path / "placeholder.mp4"
    video.write_bytes(b"placeholder")
    videos = tmp_path / "videos.csv"
    segments = tmp_path / "segments.csv"
    splits = tmp_path / "splits.csv"
    write_csv(
        videos,
        ["video_id", "path", "subject_id", "session_id", "take_id", "camera_id", "view", "lighting", "occlusion", "fps", "width", "height", "duration_s", "sha256"],
        [{"video_id": "v1", "path": str(video), "subject_id": "s1", "session_id": "a", "take_id": "1", "camera_id": "c", "view": "front", "lighting": "normal", "occlusion": "none", "fps": 30, "width": 320, "height": 240, "duration_s": 2, "sha256": ""}],
    )
    write_csv(
        segments,
        ["video_id", "start_s", "end_s", "label", "hand", "object", "tool", "quality"],
        [{"video_id": "v1", "start_s": 0, "end_s": 1, "label": "background", "hand": "none", "object": "none", "tool": "none", "quality": "ok"}],
    )
    write_csv(splits, ["subject_id", "split"], [{"subject_id": "s1", "split": "train"}, {"subject_id": "s1", "split": "test"}])
    report = validate_dataset(videos, segments, splits, ROOT / "configs" / "labels.yaml", tmp_path, probe_videos=False)
    assert not report.ok
    assert any("主体泄漏" in error for error in report.errors)


def test_corrupt_video_probe_raises_a_clean_value_error(tmp_path: Path):
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="视频"):
        probe_video(path)


def test_ffmpeg_can_be_found_in_winget_package_without_refreshed_path(
    tmp_path: Path, monkeypatch
):
    package = (
        tmp_path
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "Gyan.FFmpeg.Shared_test"
        / "bin"
    )
    package.mkdir(parents=True)
    executable = package / "ffmpeg.exe"
    executable.write_bytes(b"")
    monkeypatch.setattr("assembly_motion.data.io.shutil.which", lambda _name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    find_program.cache_clear()
    try:
        assert find_program("ffmpeg") == str(executable)
    finally:
        find_program.cache_clear()
