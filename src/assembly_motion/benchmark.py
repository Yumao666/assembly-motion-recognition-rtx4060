from __future__ import annotations

import json
import time
from pathlib import Path

from .models.registry import build_model


def benchmark_model(config: dict, num_classes: int, output_path: str | Path, backward: bool = True, warmup: int = 10, iterations: int = 30) -> dict:
    import torch

    if warmup < 0 or iterations < 1:
        raise ValueError("warmup不能小于0，iterations必须大于等于1")
    bundle = build_model(config, num_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = bundle.model.to(device)
    batch_size = int(config["train"]["batch_size"])
    if bundle.modality == "pose":
        model_cfg = config["model"]
        inputs = torch.randn(
            batch_size,
            bundle.num_frames,
            int(model_cfg.get("pose_landmarks", 75)),
            int(model_cfg.get("pose_features", 5)),
            device=device,
        )
    else:
        inputs = torch.randn(
            batch_size, 3, bundle.num_frames, bundle.image_size, bundle.image_size, device=device
        )
    amp = bool(config["train"].get("amp", True)) and device.type == "cuda"
    model.train(backward)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(warmup):
            with torch.set_grad_enabled(backward), torch.amp.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp
            ):
                output = model(inputs)
                loss = output.mean()
            if backward:
                loss.backward()
                model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(iterations):
            with torch.set_grad_enabled(backward), torch.amp.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp
            ):
                output = model(inputs)
                loss = output.mean()
            if backward:
                loss.backward()
                model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
    except torch.OutOfMemoryError as exc:
        raise RuntimeError(
            f"{bundle.name} 在 batch_size={batch_size} 时显存不足；请显式减小 batch_size。"
        ) from exc
    result = {
        "model": bundle.name,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "batch_size": batch_size,
        "num_frames": bundle.num_frames,
        "image_size": bundle.image_size,
        "amp": amp,
        "backward": backward,
        "iterations": iterations,
        "mean_batch_latency_ms": elapsed * 1000 / iterations,
        "mean_window_latency_ms": elapsed * 1000 / (iterations * batch_size),
        "windows_per_second": iterations * batch_size / elapsed,
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
        ),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
