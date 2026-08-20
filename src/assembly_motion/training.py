from __future__ import annotations

import json
import math
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .calibration import fit_temperature
from .checkpoint import load_checkpoint, save_checkpoint, validate_checkpoint_compatibility
from .config import dump_yaml
from .data.dataset import PoseClipDataset, VideoClipDataset
from .data.io import find_program
from .labels import LabelMap
from .metrics import classification_metrics, save_metrics
from .models.registry import build_model, set_backbone_trainable, split_parameter_groups


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _environment() -> dict:
    result = {"python": sys.version, "platform": platform.platform()}
    try:
        import torch
        import torchvision

        result.update(
            {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except ImportError:
        result["torch"] = None
    try:
        import cv2

        result["opencv"] = cv2.__version__
    except ImportError:
        result["opencv"] = None
    try:
        import torchcodec

        result["torchcodec"] = getattr(torchcodec, "__version__", "installed")
    except (ImportError, RuntimeError):
        result["torchcodec"] = None
    ffmpeg = find_program("ffmpeg")
    if ffmpeg:
        completed = subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True, timeout=5, check=False
        )
        result["ffmpeg"] = completed.stdout.splitlines()[0] if completed.stdout else "unknown"
    else:
        result["ffmpeg"] = None
    return result


def build_dataset(config: dict, split: str, modality: str):
    data = config["data"]
    model = config["model"]
    if modality == "pose":
        return PoseClipDataset(data["clips_csv"], data["pose_cache_dir"], split)
    return VideoClipDataset(
        clips_csv=data["clips_csv"],
        split=split,
        model_name=model["name"],
        num_frames=int(model["num_frames"]),
        image_size=int(model["image_size"]),
        window_s=float(data.get("window_s", 2.0)),
        augmentation=config.get("augmentation", {}),
        temporal_jitter_s=float(data.get("train_temporal_jitter_s", 0.0)),
        input_config=config.get("input", {}),
    )


def _autocast(device, enabled: bool):
    import torch

    return torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def _set_fully_frozen_modules_to_eval(model) -> None:
    """Keep running statistics and dropout fixed inside a frozen backbone."""
    for module in model.modules():
        parameters = list(module.parameters())
        if parameters and not any(parameter.requires_grad for parameter in parameters):
            module.eval()


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, accumulation: int = 1, amp: bool = False):
    import torch

    if accumulation < 1:
        raise ValueError("gradient_accumulation 必须大于等于1")
    training = optimizer is not None
    model.train(training)
    if training:
        _set_fully_frozen_modules_to_eval(model)
    all_logits, all_targets = [], []
    total_loss = 0.0
    if training:
        optimizer.zero_grad(set_to_none=True)
    for batch_index, (inputs, targets, _) in enumerate(loader):
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        try:
            with torch.set_grad_enabled(training), _autocast(device, amp):
                logits = model(inputs)
                loss = criterion(logits, targets)
                group_start = (batch_index // accumulation) * accumulation
                group_size = min(accumulation, len(loader) - group_start)
                scaled_loss = loss / group_size
            if training:
                assert scaler is not None
                scaler.scale(scaled_loss).backward()
                should_step = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(loader)
                if should_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
        except torch.OutOfMemoryError as exc:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "显存不足：请显式减小 train.batch_size；工程不会静默降低分辨率或帧数。"
            ) from exc
        total_loss += float(loss.detach()) * targets.shape[0]
        all_logits.append(logits.detach().float().cpu())
        all_targets.append(targets.detach().cpu())
    return (
        total_loss / len(loader.dataset),
        torch.cat(all_logits).numpy(),
        torch.cat(all_targets).numpy(),
    )


def train_project(config: dict, labels_path: str | Path, run_name: str | None = None) -> Path:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    seed_everything(int(config["project"].get("seed", 2026)))
    labels = LabelMap.from_file(labels_path)
    bundle = build_model(config, len(labels))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle.model.to(device)
    train_set = build_dataset(config, "train", bundle.modality)
    val_set = build_dataset(config, "val", bundle.modality)
    train_cfg = config["train"]
    if int(train_cfg["epochs"]) < 1:
        raise ValueError("train.epochs 必须大于等于1")
    if int(train_cfg["batch_size"]) < 1:
        raise ValueError("train.batch_size 必须大于等于1")
    loader_kwargs = {
        "batch_size": int(train_cfg["batch_size"]),
        "num_workers": int(config["data"].get("num_workers", 2)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_set, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_kwargs)

    freeze_epochs = int(train_cfg.get("freeze_backbone_epochs", 0))
    set_backbone_trainable(bundle, freeze_epochs == 0)
    backbone, head = split_parameter_groups(bundle)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": float(train_cfg["backbone_lr"])},
            {"params": head, "lr": float(train_cfg["head_lr"])},
        ],
        weight_decay=float(train_cfg["weight_decay"]),
    )
    epochs, warmup = int(train_cfg["epochs"]), int(train_cfg.get("warmup_epochs", 0))

    def learning_rate_factor(epoch: int) -> float:
        if warmup and epoch < warmup:
            return max(1e-3, (epoch + 1) / warmup)
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(train_cfg.get("label_smoothing", 0.0)))
    amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    run_name = run_name or f"{bundle.name}_{timestamp}"
    output_dir = Path(config["project"]["output_dir"]) / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    dump_yaml({key: value for key, value in config.items() if not key.startswith("_")}, output_dir / "config.yaml")
    dump_yaml(labels.to_dict(), output_dir / "labels.yaml")
    (output_dir / "environment.json").write_text(
        json.dumps(_environment(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(output_dir / "tensorboard")
    except ImportError:
        writer = None

    start_epoch, best_metric, patience = 0, -1.0, 0
    resume = str(train_cfg.get("resume", "")).strip()
    if resume:
        checkpoint = load_checkpoint(resume, device=device)
        validate_checkpoint_compatibility(checkpoint, bundle.name, labels.to_dict(), config)
        bundle.model.load_state_dict(checkpoint["model_state"])
        if checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scheduler_state"):
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint["best_metric"])
        if start_epoch >= epochs:
            raise ValueError(
                f"断点已完成到第 {start_epoch} 轮，但 train.epochs={epochs}；"
                "请增大总轮数后再恢复训练"
            )
        set_backbone_trainable(bundle, start_epoch >= freeze_epochs)

    history = []
    latest_val = None
    for epoch in range(start_epoch, epochs):
        if epoch == freeze_epochs:
            set_backbone_trainable(bundle, True)
        train_loss, _train_logits, _train_targets = run_epoch(
            bundle.model,
            train_loader,
            device,
            criterion,
            optimizer=optimizer,
            scaler=scaler,
            accumulation=int(train_cfg.get("gradient_accumulation", 1)),
            amp=amp,
        )
        val_loss, val_logits, val_targets = run_epoch(
            bundle.model, val_loader, device, criterion, amp=amp
        )
        val_predictions = val_logits.argmax(axis=1)
        val_metrics = classification_metrics(
            val_targets, val_predictions, len(labels), [item.key for item in labels.labels]
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_metrics["macro_f1"],
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if writer:
            for key, value in row.items():
                if key != "epoch":
                    writer.add_scalar(key, value, epoch)
        latest_val = (val_logits, val_targets)
        scheduler.step()
        improved = val_metrics["macro_f1"] > best_metric
        if improved:
            best_metric = val_metrics["macro_f1"]
            patience = 0
            save_checkpoint(
                output_dir / "best.pt",
                bundle.model,
                optimizer,
                scheduler,
                epoch,
                best_metric,
                config,
                labels.to_dict(),
            )
            save_metrics(val_metrics, output_dir, "best_val_metrics")
        else:
            patience += 1
        save_checkpoint(
            output_dir / "last.pt",
            bundle.model,
            optimizer,
            scheduler,
            epoch,
            best_metric,
            config,
            labels.to_dict(),
        )
        if patience >= int(train_cfg.get("early_stopping_patience", 10)):
            print(f"早停：验证集 Macro-F1 连续 {patience} 轮未提升")
            break

    if writer:
        writer.close()
    (output_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if latest_val is not None:
        best = load_checkpoint(output_dir / "best.pt", bundle.model, device=device)
        _, val_logits, val_targets = run_epoch(bundle.model, val_loader, device, criterion, amp=amp)
        min_per_class = int(train_cfg.get("calibration_min_samples_per_class", 20))
        validation_counts = np.bincount(val_targets, minlength=len(labels))
        if len(validation_counts) == len(labels) and np.all(validation_counts >= min_per_class):
            temperature = fit_temperature(val_logits, val_targets)
            calibration = {
                "temperature": temperature,
                "threshold": float(config["inference"].get("threshold", 0.55)),
                "source": "validation_temperature",
                "status": "calibrated",
                "samples_per_class": validation_counts.tolist(),
            }
        else:
            calibration = {
                "temperature": 1.0,
                "threshold": float(config["inference"].get("threshold", 0.55)),
                "source": "config",
                "status": "skipped_insufficient_validation",
                "minimum_samples_per_class": min_per_class,
                "samples_per_class": validation_counts.tolist(),
            }
        best["calibration"] = calibration
        torch.save(best, output_dir / "best.pt")
        (output_dir / "calibration.json").write_text(
            json.dumps(calibration, indent=2), encoding="utf-8"
        )
    return output_dir
