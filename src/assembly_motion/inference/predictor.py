from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..checkpoint import load_checkpoint
from ..data.pose import extract_pose_clip
from ..data.transforms import KINETICS_MC3, KINETICS_MVIT, video_to_tensor
from ..labels import LabelMap
from ..models.registry import build_model


class ActionPredictor:
    def __init__(self, config: dict, labels_path: str | Path, checkpoint_path: str | Path) -> None:
        import torch

        self.torch = torch
        self.labels = LabelMap.from_file(labels_path)
        self.label_keys = [label.key for label in self.labels.labels]
        self.bundle = build_model(config, len(self.labels), load_pretrained=False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bundle.model.to(self.device).eval()
        checkpoint = load_checkpoint(checkpoint_path, self.bundle.model, device=self.device)
        if checkpoint.get("model_name") != self.bundle.name:
            raise ValueError(
                f"检查点模型为 {checkpoint.get('model_name')}，当前配置为 {self.bundle.name}"
            )
        inference = config["inference"]
        calibration = checkpoint.get("calibration", {})
        self.temperature = float(calibration.get("temperature", inference.get("temperature", 1.0)))
        self.threshold = float(calibration.get("threshold", inference["threshold"]))
        self.amp = bool(config["train"].get("amp", True)) and self.device.type == "cuda"
        self.augmentation = config.get("augmentation", {})

    def prepare(self, frames_rgb: list[np.ndarray]):
        torch = self.torch
        if self.bundle.modality == "pose":
            pose, observed = extract_pose_clip(frames_rgb)
            features = np.concatenate([pose, observed.astype(np.float32)[..., None]], axis=-1)
            return torch.from_numpy(features).unsqueeze(0)
        normalization = KINETICS_MC3 if self.bundle.name == "mc3_18" else KINETICS_MVIT
        tensor = video_to_tensor(
            frames_rgb,
            image_size=self.bundle.image_size,
            normalization=normalization,
            training=False,
        )
        return tensor.unsqueeze(0)

    def predict(self, frames_rgb: list[np.ndarray]) -> tuple[np.ndarray, float]:
        torch = self.torch
        inputs = self.prepare(frames_rgb).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=self.amp
        ):
            logits = self.bundle.model(inputs) / self.temperature
            probabilities = logits.softmax(dim=-1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - started) * 1000
        return probabilities.float().cpu().numpy(), latency_ms
