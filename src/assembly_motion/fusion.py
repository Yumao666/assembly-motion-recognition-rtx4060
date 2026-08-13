from __future__ import annotations

import numpy as np

from .metrics import classification_metrics


def calibrated_probabilities(logits, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("温度必须大于 0；融合前需要分别完成温度校准")
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exponentials = np.exp(scaled)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def search_late_fusion_weight(
    rgb_logits,
    pose_logits,
    targets,
    rgb_temperature: float,
    pose_temperature: float,
) -> dict:
    rgb = calibrated_probabilities(rgb_logits, rgb_temperature)
    pose = calibrated_probabilities(pose_logits, pose_temperature)
    if rgb.shape != pose.shape:
        raise ValueError("RGB 与姿态输出形状必须一致且样本顺序必须对齐")
    targets = np.asarray(targets, dtype=np.int64)
    best = {"rgb_weight": 1.0, "pose_weight": 0.0, "macro_f1": -1.0}
    for rgb_weight in np.linspace(0.0, 1.0, 21):
        fused = rgb_weight * rgb + (1.0 - rgb_weight) * pose
        score = classification_metrics(targets, fused.argmax(axis=1), rgb.shape[1])["macro_f1"]
        if score > best["macro_f1"]:
            best = {
                "rgb_weight": float(rgb_weight),
                "pose_weight": float(1.0 - rgb_weight),
                "macro_f1": float(score),
            }
    return best


def fuse_probabilities(rgb_logits, pose_logits, calibration: dict) -> np.ndarray:
    required = {"rgb_temperature", "pose_temperature", "rgb_weight", "pose_weight"}
    missing = required - calibration.keys()
    if missing:
        raise ValueError(f"融合缺少校准字段：{', '.join(sorted(missing))}")
    rgb = calibrated_probabilities(rgb_logits, float(calibration["rgb_temperature"]))
    pose = calibrated_probabilities(pose_logits, float(calibration["pose_temperature"]))
    if rgb.shape != pose.shape:
        raise ValueError("RGB 与姿态输出形状必须一致")
    rgb_weight, pose_weight = float(calibration["rgb_weight"]), float(
        calibration["pose_weight"]
    )
    if abs(rgb_weight + pose_weight - 1.0) > 1e-6 or min(rgb_weight, pose_weight) < 0:
        raise ValueError("融合权重必须非负且和为 1")
    return rgb_weight * rgb + pose_weight * pose
