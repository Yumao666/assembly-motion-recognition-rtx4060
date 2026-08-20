from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

VIDEO_FIELDS = [
    "video_id",
    "path",
    "subject_id",
    "session_id",
    "take_id",
    "camera_id",
    "view",
    "lighting",
    "occlusion",
    "fps",
    "width",
    "height",
    "duration_s",
    "sha256",
]
SEGMENT_FIELDS = ["video_id", "start_s", "end_s", "label", "hand", "object", "tool", "quality"]
SPLIT_FIELDS = ["subject_id", "split"]
CLIP_FIELDS = [
    "clip_id",
    "video_id",
    "path",
    "subject_id",
    "split",
    "start_s",
    "end_s",
    "label",
    "label_id",
    "sample_source",
]


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    duration_s: float
    frame_count: int
    codec: str = "unknown"


def read_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: str | Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: str | Path, row: dict, fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def sha256_file(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=8)
def find_program(name: str) -> str | None:
    discovered = shutil.which(name)
    if discovered:
        return discovered
    if os.name == "nt" and name.lower() in {"ffmpeg", "ffprobe"}:
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            packages = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            executable = f"{name.lower()}.exe"
            candidates = sorted(packages.glob(f"Gyan.FFmpeg.Shared_*/**/{executable}"))
            if candidates:
                return str(candidates[0])
    return None


def probe_video(path: str | Path) -> VideoInfo:
    path = Path(path)
    ffprobe = find_program("ffprobe")
    if ffprobe:
        command = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,width,height,nb_frames,codec_name,duration:format=duration",
            "-of",
            "json",
            str(path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode:
            detail = completed.stderr.strip().splitlines()
            message = detail[-1] if detail else f"ffprobe退出码 {completed.returncode}"
            raise ValueError(f"无法探测视频 {path}：{message}")
        try:
            data = json.loads(completed.stdout)
            streams = data.get("streams", [])
            if not streams:
                raise ValueError("文件中没有视频流")
            stream = streams[0]
            rate = str(stream.get("avg_frame_rate", "0/1"))
            if "/" in rate:
                numerator, denominator = (float(value) for value in rate.split("/", 1))
                fps = numerator / denominator if denominator else 0.0
            else:
                fps = float(rate)
            raw_duration = data.get("format", {}).get("duration") or stream.get("duration")
            duration = float(raw_duration or 0.0)
            raw_frames = stream.get("nb_frames")
            frames = (
                int(raw_frames)
                if raw_frames not in {None, "", "N/A"}
                else round(duration * fps)
            )
            width, height = int(stream["width"]), int(stream["height"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"ffprobe返回了无效视频信息：{path} ({exc})") from exc
        return VideoInfo(
            fps=fps,
            width=width,
            height=height,
            duration_s=duration,
            frame_count=frames,
            codec=str(stream.get("codec_name", "unknown")),
        )

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("需要 FFmpeg/ffprobe 或 opencv-python 才能探测视频") from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_value >> (8 * index)) & 0xFF) for index in range(4)).strip()
        duration = frames / fps if fps > 0 else 0.0
        return VideoInfo(fps, width, height, duration, frames, codec or "unknown")
    finally:
        capture.release()


def video_info_dict(info: VideoInfo) -> dict:
    return asdict(info)
