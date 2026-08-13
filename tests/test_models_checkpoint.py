
import pytest

torch = pytest.importorskip("torch")

from assembly_motion.checkpoint import load_checkpoint, save_checkpoint
from assembly_motion.models.registry import build_model


@pytest.mark.parametrize(
    "name,input_shape,extra",
    [
        ("pose_tcn", (2, 12, 75, 5), {"num_frames": 12, "image_size": 0, "pose_landmarks": 75, "pose_features": 5}),
        ("mc3_18", (1, 3, 4, 64, 64), {"num_frames": 4, "image_size": 64}),
    ],
)
def test_model_output_dimension(name, input_shape, extra):
    pytest.importorskip("torchvision") if name == "mc3_18" else None
    config = {"model": {"name": name, "pretrained": False, "dropout": 0.1, **extra}}
    bundle = build_model(config, num_classes=9)
    output = bundle.model(torch.randn(*input_shape))
    assert output.shape == (input_shape[0], 9)


def test_checkpoint_restores_model_and_epoch(tmp_path):
    config = {"model": {"name": "pose_tcn", "pretrained": False, "num_frames": 8, "image_size": 0, "pose_landmarks": 75, "pose_features": 5}}
    bundle = build_model(config, 9)
    optimizer = torch.optim.AdamW(bundle.model.parameters())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, bundle.model, optimizer, None, 3, 0.42, config, {"labels": []})
    restored = build_model(config, 9)
    checkpoint = load_checkpoint(path, restored.model)
    assert checkpoint["epoch"] == 3
    assert checkpoint["best_metric"] == 0.42
