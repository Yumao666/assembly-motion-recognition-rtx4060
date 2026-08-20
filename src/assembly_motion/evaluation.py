from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .checkpoint import load_checkpoint, validate_checkpoint_compatibility
from .data.dataset import PoseClipDataset, VideoClipDataset
from .data.io import read_csv
from .labels import LabelMap
from .metrics import classification_metrics, save_metrics, segment_metrics
from .models.registry import build_model


def evaluate_checkpoint(config: dict, labels_path: str | Path, checkpoint_path: str | Path, split: str, output_dir: str | Path) -> dict:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    labels = LabelMap.from_file(labels_path)
    bundle = build_model(config, len(labels), load_pretrained=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle.model.to(device)
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    validate_checkpoint_compatibility(checkpoint, bundle.name, labels.to_dict(), config)
    bundle.model.load_state_dict(checkpoint["model_state"])
    if bundle.modality == "pose":
        dataset = PoseClipDataset(config["data"]["clips_csv"], config["data"]["pose_cache_dir"], split)
    else:
        dataset = VideoClipDataset(
            config["data"]["clips_csv"],
            split,
            bundle.name,
            bundle.num_frames,
            bundle.image_size,
            window_s=float(config["data"].get("window_s", 2.0)),
            input_config=config.get("input", {}),
        )
    loader = DataLoader(
        dataset,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 2)),
        pin_memory=device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss()
    bundle.model.eval()
    logits_list, target_list, total_loss, elapsed = [], [], 0.0, 0.0
    amp = bool(config["train"].get("amp", True)) and device.type == "cuda"
    with torch.inference_mode():
        for inputs, targets, _ in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = bundle.model(inputs)
                loss = criterion(logits, targets)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - started
            total_loss += float(loss) * targets.shape[0]
            logits_list.append(logits.float().cpu())
            target_list.append(targets.cpu())
    logits = torch.cat(logits_list).numpy()
    targets = torch.cat(target_list).numpy()
    metrics = classification_metrics(
        targets, logits.argmax(axis=1), len(labels), [item.key for item in labels.labels]
    )
    metrics.update(
        {
            "loss": total_loss / len(dataset),
            "split": split,
            "checkpoint": str(Path(checkpoint_path).resolve()),
            "windows_per_second": len(dataset) / elapsed if elapsed else None,
            "mean_window_latency_ms": elapsed * 1000 / len(dataset) if dataset else None,
            "calibration": checkpoint.get("calibration", {}),
        }
    )
    save_metrics(metrics, output_dir, f"{split}_metrics")
    return metrics


def _frame_labels(
    segments: list[dict],
    duration_s: float,
    sample_fps: float,
    labels: LabelMap,
    default_label: str,
) -> np.ndarray:
    frame_count = max(1, int(np.ceil(duration_s * sample_fps)))
    timestamps = (np.arange(frame_count) + 0.5) / sample_fps
    default_id = len(labels) if default_label == "unknown" else labels.id_for(default_label)
    result = np.full(frame_count, default_id, dtype=np.int64)
    for segment in segments:
        key = segment["label"]
        label_id = len(labels) if key == "unknown" else labels.id_for(key)
        selected = (timestamps >= float(segment["start_s"])) & (
            timestamps < float(segment["end_s"])
        )
        result[selected] = label_id
    return result


def evaluate_timeline(
    labels_path: str | Path,
    segments_csv: str | Path,
    video_id: str,
    timeline_json: str | Path,
    output_dir: str | Path,
    sample_fps: float = 30.0,
) -> dict:
    labels = LabelMap.from_file(labels_path)
    payload = json.loads(Path(timeline_json).read_text(encoding="utf-8"))
    predictions = payload.get("segments", [])
    ground_truth = [row for row in read_csv(segments_csv) if row["video_id"] == video_id]
    if not ground_truth:
        raise ValueError(f"segments.csv 中没有 video_id={video_id} 的标注")
    duration_s = float(payload["duration_s"])
    truth_frames = _frame_labels(ground_truth, duration_s, sample_fps, labels, "background")
    predicted_frames = _frame_labels(predictions, duration_s, sample_fps, labels, "unknown")
    frame_metrics = classification_metrics(
        truth_frames,
        predicted_frames,
        len(labels) + 1,
        [item.key for item in labels.labels] + ["unknown"],
    )
    truth_actions = [row for row in ground_truth if row["label"] != "background"]
    predicted_actions = [
        row for row in predictions if row["label"] not in {"background", "unknown"}
    ]
    result = {
        "video_id": video_id,
        "sample_fps": sample_fps,
        "frame_macro_f1": frame_metrics["macro_f1"],
        "frame_balanced_accuracy": frame_metrics["balanced_accuracy"],
        "frame_metrics": frame_metrics,
        **segment_metrics(
            truth_actions,
            predicted_actions,
            iou_threshold=0.5,
            duration_s=duration_s,
        ),
    }
    output_dir = Path(output_dir)
    save_metrics(result, output_dir, "timeline_metrics")
    return result
