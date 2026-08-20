from __future__ import annotations

import math

import numpy as np


def background_gap_candidates(
    duration_s: float,
    action_intervals: list[tuple[float, float]],
    window_s: float = 2.0,
    guard_s: float = 0.25,
    stride_s: float = 1.0,
) -> tuple[list[dict], list[dict]]:
    """Return candidate windows and every safe gap outside guarded actions."""
    values = (duration_s, window_s, guard_s, stride_s)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("时长、窗口、保护区和步长必须是有限数值")
    if duration_s <= 0 or window_s <= 0 or guard_s < 0 or stride_s <= 0:
        raise ValueError("时长、窗口和步长必须大于0，背景保护区不能小于0")
    guarded: list[tuple[float, float]] = []
    for start_s, end_s in sorted(action_intervals):
        if start_s < 0 or end_s <= start_s:
            raise ValueError("动作区间无效")
        start_s, end_s = max(0.0, start_s - guard_s), min(duration_s, end_s + guard_s)
        if guarded and start_s <= guarded[-1][1] + 1e-9:
            guarded[-1] = (guarded[-1][0], max(guarded[-1][1], end_s))
        else:
            guarded.append((start_s, end_s))

    free: list[tuple[float, float]] = []
    cursor = 0.0
    for start_s, end_s in guarded:
        if start_s > cursor:
            free.append((cursor, start_s))
        cursor = max(cursor, end_s)
    if cursor < duration_s:
        free.append((cursor, duration_s))

    result: list[dict] = []
    gap_rows: list[dict] = []
    for gap_index, (start_s, end_s) in enumerate(free):
        if start_s <= 1e-9 and end_s >= duration_s - 1e-9:
            gap_type = "all_video"
        elif start_s <= 1e-9:
            gap_type = "video_start"
        elif end_s >= duration_s - 1e-9:
            gap_type = "video_end"
        else:
            gap_type = "inter_action"
        gap_id = f"gap_{gap_index:04d}"
        last_start = end_s - window_s
        gap_rows.append(
            {
                "gap_id": gap_id,
                "gap_type": gap_type,
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": end_s - start_s,
                "eligible": last_start >= start_s - 1e-9,
            }
        )
        if last_start < start_s - 1e-9:
            continue
        gap_starts: list[float] = []
        value = start_s
        while value <= last_start + 1e-9:
            gap_starts.append(value)
            value += stride_s
        if gap_starts and last_start - gap_starts[-1] > 1e-6:
            gap_starts.append(last_start)
        for candidate_start in gap_starts:
            result.append(
                {
                    "gap_id": gap_id,
                    "gap_type": gap_type,
                    "start_s": candidate_start,
                    "end_s": candidate_start + window_s,
                }
            )
    return result, gap_rows


def background_window_candidates(
    duration_s: float,
    action_intervals: list[tuple[float, float]],
    window_s: float = 2.0,
    guard_s: float = 0.25,
    stride_s: float = 1.0,
) -> list[tuple[float, float]]:
    """Return deterministic full windows outside guarded action intervals."""
    candidates, _ = background_gap_candidates(
        duration_s,
        action_intervals,
        window_s=window_s,
        guard_s=guard_s,
        stride_s=stride_s,
    )
    result = [(float(item["start_s"]), float(item["end_s"])) for item in candidates]
    return result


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
