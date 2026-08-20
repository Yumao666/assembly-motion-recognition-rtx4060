from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from .io import probe_video, read_csv
from .sampling import centered_window, uniform_timestamps
from .transforms import KINETICS_MC3, KINETICS_MVIT, video_to_tensor
from .video import decode_frames


def _torch_dataset_base():
    try:
        from torch.utils.data import Dataset
    except ImportError as exc:
        raise RuntimeError("训练数据集需要安装 PyTorch") from exc
    return Dataset


class VideoClipDataset(_torch_dataset_base()):
    def __init__(
        self,
        clips_csv: str | Path,
        split: str,
        model_name: str,
        num_frames: int,
        image_size: int,
        window_s: float = 2.0,
        augmentation: dict | None = None,
        temporal_jitter_s: float = 0.0,
        backend: str = "auto",
        input_config: dict | None = None,
    ) -> None:
        self.rows = [row for row in read_csv(clips_csv) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"clips.csv 中没有 {split} 数据")
        self.split = split
        self.model_name = model_name
        self.num_frames = num_frames
        self.image_size = image_size
        self.window_s = window_s
        self.augmentation = augmentation or {}
        self.temporal_jitter_s = temporal_jitter_s
        self.backend = backend
        self.input_config = input_config or {}
        self.video_durations = {
            path: probe_video(path).duration_s for path in {row["path"] for row in self.rows}
        }

    def __len__(self) -> int:
        return len(self.rows)

    def _sample_interval(self, row: dict[str, str]) -> tuple[float, float]:
        segment_start, segment_end = float(row["start_s"]), float(row["end_s"])
        # Auto/explicit background rows are already full safe windows. Applying the
        # action speed and center jitter here can extend them through the guard area
        # and leak action frames into the background class.
        if row["label"] == "background":
            return centered_window(
                segment_start,
                segment_end,
                self.video_durations[row["path"]],
                self.window_s,
            )
        shift = 0.0
        if self.split == "train" and self.temporal_jitter_s > 0:
            shift = random.uniform(-self.temporal_jitter_s, self.temporal_jitter_s)
        speed = 1.0
        if self.split == "train":
            low, high = self.augmentation.get("speed_range", [1.0, 1.0])
            speed = random.uniform(float(low), float(high))
        duration = self.video_durations[row["path"]]
        return centered_window(
            segment_start,
            segment_end,
            duration,
            self.window_s,
            center_shift_s=shift,
            speed=speed,
        )

    def __getitem__(self, index: int):
        row = self.rows[index]
        start, end = self._sample_interval(row)
        timestamps = uniform_timestamps(start, end, self.num_frames)
        frames = decode_frames(row["path"], timestamps, backend=self.backend)
        normalization = KINETICS_MC3 if self.model_name == "mc3_18" else KINETICS_MVIT
        tensor = video_to_tensor(
            frames,
            image_size=self.image_size,
            normalization=normalization,
            training=self.split == "train",
            augmentation=self.augmentation,
            input_config=self.input_config,
        )
        return tensor, int(row["label_id"]), row["clip_id"]


class PoseClipDataset(_torch_dataset_base()):
    def __init__(self, clips_csv: str | Path, pose_cache_dir: str | Path, split: str) -> None:
        self.rows = [row for row in read_csv(clips_csv) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"clips.csv 中没有 {split} 数据")
        self.pose_cache_dir = Path(pose_cache_dir)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import torch

        row = self.rows[index]
        cache_path = self.pose_cache_dir / f"{row['clip_id']}.npz"
        if not cache_path.exists():
            raise FileNotFoundError(f"缺少姿态缓存：{cache_path}，请先执行 preprocess --pose")
        with np.load(cache_path) as data:
            pose = data["pose"].astype(np.float32)
            observed = data["observed"].astype(np.float32)[..., None]
        features = np.concatenate([pose, observed], axis=-1)
        return torch.from_numpy(features), int(row["label_id"]), row["clip_id"]
