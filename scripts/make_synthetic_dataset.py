from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

LABELS = [
    "background",
    "pick_part",
    "align_and_join_part",
    "route_flexible_part",
    "place_part",
    "confirm_ready",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def draw_frame(
    label_id: int,
    phase: float,
    width: int,
    height: int,
    subject_index: int,
    subject_name: str,
) -> np.ndarray:
    frame = np.full((height, width, 3), 28 + subject_index * 4, dtype=np.uint8)
    colors = [
        (110, 110, 110),
        (50, 170, 255),
        (80, 210, 80),
        (210, 120, 60),
        (180, 80, 220),
        (220, 200, 40),
        (60, 80, 230),
        (230, 80, 170),
        (80, 210, 210),
    ]
    color = colors[label_id]
    center_x = int(width * (0.15 + 0.7 * phase))
    center_y = int(
        height
        * (
            0.48
            + subject_index * 0.02
            + 0.18 * math.sin((phase + subject_index * 0.03) * math.tau * (label_id + 1))
        )
    )
    if label_id % 3 == 0:
        cv2.circle(frame, (center_x, center_y), 24 + label_id, color, -1)
    elif label_id % 3 == 1:
        cv2.rectangle(frame, (center_x - 28, center_y - 22), (center_x + 28, center_y + 22), color, -1)
    else:
        points = np.array(
            [[center_x, center_y - 32], [center_x - 30, center_y + 25], [center_x + 30, center_y + 25]],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [points], color)
    cv2.line(frame, (20, height - 45), (width - 20, height - 45), (100, 100, 100), 2)
    cv2.putText(frame, f"SYNTHETIC / {LABELS[label_id]}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 2)
    cv2.putText(
        frame,
        subject_name,
        (width - 145, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
    )
    return frame


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成不含真人信息的微型动作测试视频")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--segment-seconds", type=float, default=1.2)
    parser.add_argument("--background-seconds", type=float, default=3.0)
    args = parser.parse_args()
    root = Path(args.data_root).resolve()
    video_dir = root / "synthetic"
    metadata_dir = root / "metadata_synthetic"
    video_dir.mkdir(parents=True, exist_ok=True)
    videos, segments, splits = [], [], []
    total_frames_per_segment = round(args.segment_seconds * args.fps)
    background_frames = round(args.background_seconds * args.fps)
    for subject_index, (split, subject) in enumerate(
        (("train", "synth_train"), ("val", "synth_val"), ("test", "synth_test"))
    ):
        video_id = f"synthetic_{split}"
        video_path = video_dir / f"{video_id}.mp4"
        writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"无法创建合成视频：{video_path}")
        for frame_index in range(background_frames):
            writer.write(draw_frame(0, frame_index / max(1, background_frames - 1), args.width, args.height, subject_index, subject))
        for action_index, label in enumerate(LABELS[1:]):
            label_id = action_index + 1
            start_s = args.background_seconds + action_index * args.segment_seconds
            for frame_index in range(total_frames_per_segment):
                phase = frame_index / max(1, total_frames_per_segment - 1)
                writer.write(
                    draw_frame(
                        label_id,
                        phase,
                        args.width,
                        args.height,
                        subject_index,
                        subject,
                    )
                )
            segments.append(
                {
                    "video_id": video_id,
                    "start_s": f"{start_s:.6f}",
                    "end_s": f"{start_s + args.segment_seconds:.6f}",
                    "label": label,
                    "hand": "none",
                    "object": "synthetic_shape",
                    "tool": "none",
                    "quality": "synthetic_test_only",
                }
            )
        for frame_index in range(background_frames):
            writer.write(draw_frame(0, frame_index / max(1, background_frames - 1), args.width, args.height, subject_index, subject))
        writer.release()
        duration = 2 * args.background_seconds + (len(LABELS) - 1) * args.segment_seconds
        videos.append(
            {
                "video_id": video_id,
                "path": str(video_path),
                "subject_id": subject,
                "session_id": f"session_{split}",
                "take_id": "take01",
                "camera_id": "virtual_cam",
                "view": "synthetic",
                "lighting": "synthetic",
                "occlusion": "none",
                "fps": args.fps,
                "width": args.width,
                "height": args.height,
                "duration_s": f"{duration:.6f}",
                "sha256": sha256(video_path),
            }
        )
        splits.append({"subject_id": subject, "split": split})
    write_csv(
        metadata_dir / "videos.csv",
        ["video_id", "path", "subject_id", "session_id", "take_id", "camera_id", "view", "lighting", "occlusion", "fps", "width", "height", "duration_s", "sha256"],
        videos,
    )
    write_csv(
        metadata_dir / "segments.csv",
        ["video_id", "start_s", "end_s", "label", "hand", "object", "tool", "quality"],
        segments,
    )
    write_csv(metadata_dir / "splits.csv", ["subject_id", "split"], splits)
    print(f"已生成：{metadata_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
