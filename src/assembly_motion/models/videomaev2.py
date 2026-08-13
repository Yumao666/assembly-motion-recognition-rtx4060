from __future__ import annotations

import importlib
import sys
from pathlib import Path


def build_videomaev2_small(
    num_classes: int,
    num_frames: int,
    repo_path: str | Path,
    checkpoint_path: str | Path | None,
    gradient_checkpointing: bool = True,
    require_checkpoint: bool = True,
):
    """Build the official VideoMAE V2 Small model from a local OpenGVLab checkout.

    The upstream repository registers its architectures with timm when
    ``models.modeling_finetune`` is imported. Keeping this optional avoids imposing research-code
    dependencies on the default TorchVision stack.
    """
    import torch

    try:
        import timm
    except ImportError as exc:
        raise RuntimeError("VideoMAE V2 需要 pip install -e .[videomaev2]") from exc
    repo_path = Path(repo_path).resolve()
    module_path = repo_path / "models" / "modeling_finetune.py"
    if not module_path.exists():
        raise FileNotFoundError(
            f"未找到官方 VideoMAE V2 源码：{module_path}。请按 README 克隆 OpenGVLab/VideoMAEv2。"
        )
    sys.path.insert(0, str(repo_path))
    try:
        importlib.import_module("models.modeling_finetune")
        model = timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            num_classes=num_classes,
            all_frames=num_frames,
            tubelet_size=2,
            use_checkpoint=gradient_checkpointing,
            use_mean_pooling=True,
        )
    finally:
        if sys.path[0] == str(repo_path):
            sys.path.pop(0)

    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint.get("module", checkpoint))
        cleaned = {}
        for key, value in state.items():
            key = key.removeprefix("module.").removeprefix("backbone.")
            if key.startswith("head.") and value.shape[0] != num_classes:
                continue
            cleaned[key] = value
        model.load_state_dict(cleaned, strict=False)
    elif require_checkpoint:
        raise ValueError("videomaev2_small 必须提供 model.videomaev2_checkpoint，不默认随机初始化研究模型")
    return model
