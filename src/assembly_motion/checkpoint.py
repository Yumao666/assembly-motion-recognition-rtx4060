from __future__ import annotations

from pathlib import Path


def save_checkpoint(path, model, optimizer, scheduler, epoch: int, best_metric: float, config: dict, labels: dict, calibration: dict | None = None) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_name": config["model"]["name"],
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "epoch": int(epoch),
            "best_metric": float(best_metric),
            "config": config,
            "labels": labels,
            "calibration": calibration or {},
        },
        path,
    )


def load_checkpoint(path, model=None, optimizer=None, scheduler=None, device="cpu") -> dict:
    import torch

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if model is not None:
        model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state"):
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and checkpoint.get("scheduler_state"):
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    return checkpoint
