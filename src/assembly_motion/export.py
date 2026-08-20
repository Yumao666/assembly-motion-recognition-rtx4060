from __future__ import annotations

from pathlib import Path

from .checkpoint import load_checkpoint, validate_checkpoint_compatibility
from .labels import LabelMap
from .models.registry import build_model


def export_onnx(config: dict, num_classes: int, checkpoint_path: str | Path, output_path: str | Path) -> Path:
    import torch

    name = config["model"]["name"]
    if name not in {"mc3_18", "pose_tcn"}:
        raise ValueError("仅 mc3_18 与 pose_tcn 作为默认 ONNX 导出目标；Transformer 保留 PyTorch FP16 推理")
    labels = LabelMap.from_file(config["data"]["labels"])
    if len(labels) != num_classes:
        raise ValueError("导出类别数与labels.yaml不一致")
    bundle = build_model(config, num_classes, load_pretrained=False)
    checkpoint = load_checkpoint(checkpoint_path)
    validate_checkpoint_compatibility(checkpoint, bundle.name, labels.to_dict(), config)
    bundle.model.load_state_dict(checkpoint["model_state"])
    bundle.model.eval()
    if bundle.modality == "pose":
        example = torch.randn(
            1,
            bundle.num_frames,
            int(config["model"].get("pose_landmarks", 75)),
            int(config["model"].get("pose_features", 5)),
        )
        dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}
    else:
        example = torch.randn(1, 3, bundle.num_frames, bundle.image_size, bundle.image_size)
        dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        bundle.model,
        example,
        output_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=18,
        dynamo=False,
    )
    return output_path
