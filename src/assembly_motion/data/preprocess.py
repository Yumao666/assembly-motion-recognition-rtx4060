from __future__ import annotations

import subprocess
from pathlib import Path

from ..labels import LabelMap
from .io import CLIP_FIELDS, find_program, probe_video, read_csv, write_csv


def transcode_cfr(
    source: str | Path,
    destination: str | Path,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
) -> None:
    ffmpeg = find_program("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg。请先运行 scripts/setup_windows.ps1 -InstallFFmpeg")
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scale = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vf",
        scale,
        "-r",
        str(fps),
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(destination),
    ]
    subprocess.run(command, check=True)


def build_clip_index(
    videos_csv: str | Path,
    segments_csv: str | Path,
    splits_csv: str | Path,
    labels_path: str | Path,
    output_csv: str | Path,
    data_root: str | Path,
    processed_video_dir: str | Path | None = None,
    transcode: bool = True,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
) -> list[dict]:
    labels = LabelMap.from_file(labels_path)
    videos = read_csv(videos_csv)
    segments = read_csv(segments_csv)
    split_rows = read_csv(splits_csv)
    split_map = {row["subject_id"]: row["split"] for row in split_rows}
    root = Path(data_root)
    processed_dir = Path(processed_video_dir) if processed_video_dir else root / "processed" / "videos"
    by_id: dict[str, dict] = {}
    for video in videos:
        source = Path(video["path"])
        source = source if source.is_absolute() else root / source
        selected_path = source
        if transcode:
            selected_path = processed_dir / f"{video['video_id']}.mp4"
            if not selected_path.exists():
                transcode_cfr(source, selected_path, fps=fps, width=width, height=height)
            info = probe_video(selected_path)
            if abs(info.fps - fps) > 0.1:
                raise RuntimeError(f"恒帧率转码校验失败：{selected_path} 的 fps={info.fps}")
        by_id[video["video_id"]] = {**video, "selected_path": str(selected_path.resolve())}

    rows: list[dict] = []
    for index, segment in enumerate(segments):
        video = by_id[segment["video_id"]]
        subject = video["subject_id"]
        rows.append(
            {
                "clip_id": f"{segment['video_id']}_{index:06d}",
                "video_id": segment["video_id"],
                "path": video["selected_path"],
                "subject_id": subject,
                "split": split_map[subject],
                "start_s": f"{float(segment['start_s']):.6f}",
                "end_s": f"{float(segment['end_s']):.6f}",
                "label": segment["label"],
                "label_id": labels.id_for(segment["label"]),
            }
        )
    write_csv(output_csv, rows, CLIP_FIELDS)
    return rows
