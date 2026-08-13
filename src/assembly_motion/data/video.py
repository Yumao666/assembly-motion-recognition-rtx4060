from __future__ import annotations

from pathlib import Path

import numpy as np

from .io import probe_video
from .sampling import timestamps_to_indices


def decode_frames_opencv(path: str | Path, timestamps: np.ndarray) -> list[np.ndarray]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("缺少 opencv-python") from exc
    info = probe_video(path)
    indices = timestamps_to_indices(timestamps, info.fps, info.frame_count)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{path}")
    frames: list[np.ndarray] = []
    try:
        current = -1
        for target in indices:
            target = int(target)
            if target != current + 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = capture.read()
            if not ok:
                if not frames:
                    raise ValueError(f"无法读取视频帧 {target}：{path}")
                frame = frames[-1].copy()
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            current = target
    finally:
        capture.release()
    return frames


def decode_frames_torchcodec(path: str | Path, timestamps: np.ndarray) -> list[np.ndarray]:
    try:
        from torchcodec.decoders import VideoDecoder
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("TorchCodec 不可用") from exc
    decoder = VideoDecoder(str(path), device="cpu")
    batch = decoder.get_frames_played_at(seconds=timestamps.tolist()).data
    array = batch.permute(0, 2, 3, 1).cpu().numpy()
    return [frame for frame in array]


def decode_frames(
    path: str | Path,
    timestamps: np.ndarray,
    backend: str = "auto",
) -> list[np.ndarray]:
    if backend not in {"auto", "torchcodec", "opencv"}:
        raise ValueError(f"未知视频解码后端：{backend}")
    if backend in {"auto", "torchcodec"}:
        try:
            return decode_frames_torchcodec(path, timestamps)
        except (RuntimeError, ValueError):
            if backend == "torchcodec":
                raise
    return decode_frames_opencv(path, timestamps)
