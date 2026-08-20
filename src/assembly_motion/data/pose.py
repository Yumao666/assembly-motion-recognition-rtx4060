from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .io import probe_video, read_csv
from .sampling import centered_window, fill_short_pose_gaps, uniform_timestamps
from .video import decode_frames

POSE_LANDMARKS = 33 + 21 + 21


def _pose_cache_signature(row: dict[str, str], num_frames: int, window_s: float) -> str:
    source = Path(row["path"]).resolve()
    stat = source.stat()
    payload = {
        "path": str(source),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "start_s": float(row["start_s"]),
        "end_s": float(row["end_s"]),
        "num_frames": int(num_frames),
        "window_s": float(window_s),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _pose_cache_matches(path: Path, signature: str) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            return "signature" in data and str(data["signature"].item()) == signature
    except (OSError, ValueError, KeyError):
        return False


def _landmark_array(landmarks, count: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((count, 4), dtype=np.float32)
    valid = np.zeros(count, dtype=bool)
    if landmarks is None:
        return values, valid
    for index, landmark in enumerate(landmarks.landmark[:count]):
        visibility = float(getattr(landmark, "visibility", 1.0))
        values[index] = [landmark.x, landmark.y, landmark.z, visibility]
        valid[index] = visibility >= 0.3
    return values, valid


def extract_pose_clip(frames_rgb: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("姿态缓存需要 pip install -e .[pose]") from exc
    features = np.zeros((len(frames_rgb), POSE_LANDMARKS, 4), dtype=np.float32)
    mask = np.zeros((len(frames_rgb), POSE_LANDMARKS), dtype=bool)
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        for frame_index, frame in enumerate(frames_rgb):
            result = holistic.process(frame)
            pose, pose_mask = _landmark_array(result.pose_landmarks, 33)
            left, left_mask = _landmark_array(result.left_hand_landmarks, 21)
            right, right_mask = _landmark_array(result.right_hand_landmarks, 21)
            features[frame_index] = np.concatenate([pose, left, right], axis=0)
            mask[frame_index] = np.concatenate([pose_mask, left_mask, right_mask], axis=0)
    features, observed = fill_short_pose_gaps(features, mask, max_gap=3)
    return features, observed


def build_pose_cache(
    clips_csv: str | Path,
    output_dir: str | Path,
    num_frames: int = 60,
    window_s: float = 2.0,
    backend: str = "auto",
) -> int:
    rows = read_csv(clips_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    for row in rows:
        destination = output_dir / f"{row['clip_id']}.npz"
        signature = _pose_cache_signature(row, num_frames, window_s)
        if destination.exists() and _pose_cache_matches(destination, signature):
            continue
        duration = probe_video(row["path"]).duration_s
        start_s, end_s = centered_window(
            float(row["start_s"]),
            float(row["end_s"]),
            duration,
            window_s,
        )
        times = uniform_timestamps(start_s, end_s, num_frames)
        frames = decode_frames(row["path"], times, backend=backend)
        features, observed = extract_pose_clip(frames)
        np.savez_compressed(
            destination,
            pose=features,
            observed=observed,
            signature=np.asarray(signature),
        )
        created += 1
    return created
