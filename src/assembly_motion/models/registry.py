from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ModelBundle:
    model: Any
    name: str
    modality: str
    num_frames: int
    image_size: int
    head_prefixes: tuple[str, ...]


def list_models() -> tuple[str, ...]:
    return ("pose_tcn", "mc3_18", "mvit_v2_s", "videomaev2_small")


def build_model(config: dict, num_classes: int, load_pretrained: bool = True) -> ModelBundle:
    try:
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("模型构建需要安装 PyTorch") from exc
    model_config = config["model"]
    name = model_config["name"]
    num_frames = int(model_config["num_frames"])
    image_size = int(model_config.get("image_size", 224))
    dropout = float(model_config.get("dropout", 0.2))
    pretrained = bool(model_config.get("pretrained", True)) and load_pretrained

    if name == "pose_tcn":
        from .pose_tcn import build_pose_tcn

        model = build_pose_tcn(
            num_classes,
            landmarks=int(model_config.get("pose_landmarks", 75)),
            features=int(model_config.get("pose_features", 5)),
            dropout=dropout,
        )
        return ModelBundle(model, name, "pose", num_frames, 0, ("head",))

    if name == "mc3_18":
        from torchvision.models.video import MC3_18_Weights, mc3_18

        weights = MC3_18_Weights.DEFAULT if pretrained else None
        model = mc3_18(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        return ModelBundle(model, name, "rgb", num_frames, image_size, ("fc",))

    if name == "mvit_v2_s":
        from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s

        weights = MViT_V2_S_Weights.DEFAULT if pretrained else None
        model = mvit_v2_s(weights=weights)
        in_features = model.head[1].in_features
        model.head[0] = nn.Dropout(dropout)
        model.head[1] = nn.Linear(in_features, num_classes)
        return ModelBundle(model, name, "rgb", num_frames, image_size, ("head",))

    if name == "videomaev2_small":
        from .videomaev2 import build_videomaev2_small

        model = build_videomaev2_small(
            num_classes=num_classes,
            num_frames=num_frames,
            repo_path=model_config["videomaev2_repo"],
            checkpoint_path=model_config.get("videomaev2_checkpoint") if pretrained else None,
            gradient_checkpointing=bool(model_config.get("gradient_checkpointing", True)),
            require_checkpoint=pretrained,
        )
        return ModelBundle(model, name, "rgb", num_frames, image_size, ("head",))

    raise ValueError(f"未知模型 {name}；可用模型：{', '.join(list_models())}")


def split_parameter_groups(bundle: ModelBundle) -> tuple[list, list]:
    backbone, head = [], []
    for parameter_name, parameter in bundle.model.named_parameters():
        if any(parameter_name == prefix or parameter_name.startswith(prefix + ".") for prefix in bundle.head_prefixes):
            head.append(parameter)
        else:
            backbone.append(parameter)
    return backbone, head


def set_backbone_trainable(bundle: ModelBundle, trainable: bool) -> None:
    backbone, _ = split_parameter_groups(bundle)
    for parameter in backbone:
        parameter.requires_grad = trainable
