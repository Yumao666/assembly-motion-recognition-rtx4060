from __future__ import annotations

from pathlib import Path


def _label_keys(labels: dict) -> list[str]:
    return [str(item["key"]) for item in labels.get("labels", [])]


def _input_spec(config: dict) -> dict:
    section = config.get("input", {})
    model = config.get("model", {})
    data = config.get("data", {})
    crop_mode = str(section.get("crop_mode", "full"))
    return {
        "crop_mode": crop_mode,
        "workzone_roi": [
            float(value)
            for value in (
                section.get("workzone_roi", [0.0, 0.0, 1.0, 1.0])
                if crop_mode == "workzone"
                else [0.0, 0.0, 1.0, 1.0]
            )
        ],
        "window_s": float(data.get("window_s", 2.0)),
        "num_frames": int(model.get("num_frames", 0)),
        "image_size": int(model.get("image_size", 0)),
        "pose_landmarks": int(model.get("pose_landmarks", 0)),
        "pose_features": int(model.get("pose_features", 0)),
    }


def validate_checkpoint_compatibility(
    checkpoint: dict, model_name: str, labels: dict, config: dict
) -> None:
    if checkpoint.get("model_name") != model_name:
        raise ValueError(
            f"检查点模型为 {checkpoint.get('model_name')}，当前配置为 {model_name}"
        )
    saved_labels = checkpoint.get("labels", {})
    if int(saved_labels.get("version", 0)) != int(labels.get("version", 0)) or _label_keys(
        saved_labels
    ) != _label_keys(labels):
        raise ValueError("检查点标签协议与当前 labels.yaml 不兼容；请按当前标签协议重新训练")
    saved_config = checkpoint.get("config", {})
    if _input_spec(saved_config) != _input_spec(config):
        raise ValueError("检查点与当前配置的ROI/帧数/尺寸/窗口输入规范不一致")


def save_checkpoint(path, model, optimizer, scheduler, epoch: int, best_metric: float, config: dict, labels: dict, calibration: dict | None = None) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 2,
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

    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError("加载公开权重需要 safetensors") from exc
        from .config import load_yaml

        directory = path.parent
        manifest = load_yaml(directory / "manifest.json")
        checkpoint = {
            "format_version": 3,
            "model_name": manifest["model_name"],
            "model_state": load_file(str(path), device=str(device)),
            "optimizer_state": None,
            "scheduler_state": None,
            "config": load_yaml(directory / "config.yaml"),
            "labels": load_yaml(directory / "labels.yaml"),
            "calibration": manifest.get("calibration", {}),
        }
    else:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    if model is not None:
        model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state"):
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and checkpoint.get("scheduler_state"):
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    return checkpoint
