from __future__ import annotations

import numpy as np


def uniform_timestamps(start_s: float, end_s: float, num_frames: int) -> np.ndarray:
    """Return sample times at bin centers, avoiding the exact end timestamp."""
    if num_frames <= 0:
        raise ValueError("num_frames 必须大于 0")
    if end_s <= start_s:
        raise ValueError("end_s 必须大于 start_s")
    step = (end_s - start_s) / num_frames
    return start_s + (np.arange(num_frames, dtype=np.float64) + 0.5) * step


def timestamps_to_indices(timestamps: np.ndarray, fps: float, frame_count: int) -> np.ndarray:
    if fps <= 0 or frame_count <= 0:
        raise ValueError("fps 和 frame_count 必须大于 0")
    indices = np.rint(np.asarray(timestamps) * fps).astype(np.int64)
    return np.clip(indices, 0, frame_count - 1)


def centered_window(
    segment_start_s: float,
    segment_end_s: float,
    video_duration_s: float,
    window_s: float,
    center_shift_s: float = 0.0,
    speed: float = 1.0,
) -> tuple[float, float]:
    if segment_end_s <= segment_start_s:
        raise ValueError("动作片段结束时间必须晚于开始时间")
    if video_duration_s <= 0 or window_s <= 0 or speed <= 0:
        raise ValueError("视频时长、窗口时长和速度必须大于 0")
    span = window_s / speed
    center = (segment_start_s + segment_end_s) / 2 + center_shift_s
    start, end = center - span / 2, center + span / 2
    if start < 0:
        end -= start
        start = 0.0
    if end > video_duration_s:
        start -= end - video_duration_s
        end = video_duration_s
    return max(0.0, start), max(min(video_duration_s, end), min(video_duration_s, start) + 1e-6)


def fill_short_pose_gaps(
    coordinates: np.ndarray,
    valid_mask: np.ndarray,
    max_gap: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Only interpolate gaps bounded by valid detections and no longer than max_gap.

    The returned observed mask deliberately stays False on interpolated frames so models can
    distinguish measured points from imputed ones.
    """
    values = np.asarray(coordinates, dtype=np.float32).copy()
    observed = np.asarray(valid_mask, dtype=bool).copy()
    if values.shape[:2] != observed.shape:
        raise ValueError("coordinates 前两维必须与 valid_mask 一致")
    time_steps, landmarks = observed.shape
    for landmark in range(landmarks):
        index = 0
        while index < time_steps:
            if observed[index, landmark]:
                index += 1
                continue
            gap_start = index
            while index < time_steps and not observed[index, landmark]:
                index += 1
            gap_end = index
            gap_length = gap_end - gap_start
            left = gap_start - 1
            right = gap_end
            if gap_length <= max_gap and left >= 0 and right < time_steps:
                for offset, frame_index in enumerate(range(gap_start, gap_end), start=1):
                    ratio = offset / (gap_length + 1)
                    values[frame_index, landmark] = (
                        values[left, landmark] * (1.0 - ratio) + values[right, landmark] * ratio
                    )
    return values, observed
