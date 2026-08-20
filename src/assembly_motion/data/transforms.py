from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


KINETICS_MC3 = Normalization(
    mean=(0.43216, 0.394666, 0.37645),
    std=(0.22803, 0.22145, 0.216989),
)
KINETICS_MVIT = Normalization(mean=(0.45, 0.45, 0.45), std=(0.225, 0.225, 0.225))


def validate_workzone_roi(roi) -> tuple[float, float, float, float]:
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        raise ValueError("input.workzone_roi 必须是 [x, y, width, height]")
    x, y, width, height = (float(value) for value in roi)
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError("工位ROI坐标必须是有限数值")
    if min(x, y, width, height) < 0 or width <= 0 or height <= 0:
        raise ValueError("工位ROI坐标不能为负，宽高必须大于0")
    if x + width > 1.000001 or y + height > 1.000001:
        raise ValueError("工位ROI必须完整位于画面内")
    return x, y, width, height


def crop_workzone_frames(
    frames_rgb: list[np.ndarray], crop_mode: str = "full", workzone_roi=None
) -> list[np.ndarray]:
    if crop_mode == "full":
        return frames_rgb
    if crop_mode != "workzone":
        raise ValueError("input.crop_mode 只能是 full 或 workzone")
    x, y, width, height = validate_workzone_roi(workzone_roi)
    cropped = []
    for frame in frames_rgb:
        frame_height, frame_width = frame.shape[:2]
        x1 = min(frame_width - 1, max(0, round(x * frame_width)))
        y1 = min(frame_height - 1, max(0, round(y * frame_height)))
        x2 = min(frame_width, max(x1 + 1, round((x + width) * frame_width)))
        y2 = min(frame_height, max(y1 + 1, round((y + height) * frame_height)))
        cropped.append(frame[y1:y2, x1:x2])
    return cropped


def _resize_shorter_side(video, shorter: int):
    from torch.nn import functional

    _, _, height, width = video.shape
    if height <= width:
        output_h = shorter
        output_w = max(shorter, round(width * shorter / height))
    else:
        output_w = shorter
        output_h = max(shorter, round(height * shorter / width))
    return functional.interpolate(video, size=(output_h, output_w), mode="bilinear", align_corners=False)


def video_to_tensor(
    frames_rgb: list[np.ndarray],
    image_size: int,
    normalization: Normalization,
    training: bool = False,
    augmentation: dict | None = None,
    input_config: dict | None = None,
):
    import torch

    if not frames_rgb:
        raise ValueError("视频片段不包含帧")
    augmentation = augmentation or {}
    input_config = input_config or {}
    frames_rgb = crop_workzone_frames(
        frames_rgb,
        crop_mode=str(input_config.get("crop_mode", "full")),
        workzone_roi=input_config.get("workzone_roi", [0.0, 0.0, 1.0, 1.0]),
    )
    array = np.stack(frames_rgb).copy()
    video = torch.from_numpy(array).permute(0, 3, 1, 2).float().div_(255.0)
    if image_size == 112:
        resize_size = 128
    elif image_size == 224:
        resize_size = 256
    else:
        resize_size = image_size + max(8, round(image_size * 0.08))
    video = _resize_shorter_side(video, resize_size)
    _, _, height, width = video.shape
    if training:
        max_y, max_x = height - image_size, width - image_size
        jitter = float(augmentation.get("roi_jitter", 0.04))
        center_y, center_x = max_y // 2, max_x // 2
        y = int(np.clip(center_y + random.uniform(-jitter, jitter) * height, 0, max_y))
        x = int(np.clip(center_x + random.uniform(-jitter, jitter) * width, 0, max_x))
    else:
        y, x = (height - image_size) // 2, (width - image_size) // 2
    video = video[:, :, y : y + image_size, x : x + image_size]

    if training:
        brightness = float(augmentation.get("brightness", 0.0))
        contrast = float(augmentation.get("contrast", 0.0))
        saturation = float(augmentation.get("saturation", 0.0))
        if brightness:
            video = video * random.uniform(1.0 - brightness, 1.0 + brightness)
        if contrast:
            mean = video.mean(dim=(-2, -1), keepdim=True)
            video = (video - mean) * random.uniform(1.0 - contrast, 1.0 + contrast) + mean
        if saturation:
            gray = video.mean(dim=1, keepdim=True)
            video = (video - gray) * random.uniform(1.0 - saturation, 1.0 + saturation) + gray
        if random.random() < float(augmentation.get("blur_probability", 0.0)):
            from torch.nn import functional

            video = functional.avg_pool2d(video, kernel_size=3, stride=1, padding=1)
        if random.random() < float(augmentation.get("occlusion_probability", 0.0)):
            patch = max(8, round(image_size * random.uniform(0.08, 0.18)))
            patch_y = random.randint(0, image_size - patch)
            patch_x = random.randint(0, image_size - patch)
            video[:, :, patch_y : patch_y + patch, patch_x : patch_x + patch] = 0.5
        if augmentation.get("horizontal_flip", False) and random.random() < 0.5:
            video = video.flip(-1)

    video = video.clamp_(0.0, 1.0)
    mean = torch.tensor(normalization.mean, dtype=video.dtype).view(1, 3, 1, 1)
    std = torch.tensor(normalization.std, dtype=video.dtype).view(1, 3, 1, 1)
    video = (video - mean) / std
    return video.permute(1, 0, 2, 3).contiguous()
