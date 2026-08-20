from __future__ import annotations

import json
from pathlib import Path

import pytest

from assembly_motion.checkpoint import load_checkpoint, save_checkpoint
from assembly_motion.config import load_yaml
from assembly_motion.weights import package_weights, verify_weight_package


def test_public_weight_package_strips_training_state_and_paths(tmp_path: Path):
    pytest.importorskip("safetensors")
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    labels = load_yaml(Path(__file__).resolve().parents[1] / "configs" / "labels.yaml")
    config = {
        "project": {"name": "assembly_motion", "output_dir": str(tmp_path / "runs")},
        "data": {
            "root": str(tmp_path / "private_data"),
            "labels": "labels.yaml",
            "window_s": 2.0,
            "inference_stride_s": 0.5,
        },
        "input": {"crop_mode": "full", "workzone_roi": [0, 0, 1, 1]},
        "model": {"name": "mc3_18", "num_frames": 16, "image_size": 112},
        "inference": {"threshold": 0.55, "temperature": 1.0},
    }
    checkpoint_path = tmp_path / "best.pt"
    save_checkpoint(checkpoint_path, model, optimizer, None, 1, 0.5, config, labels)
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        json.dumps({"macro_f1": 0.5, "checkpoint": str(checkpoint_path)}),
        encoding="utf-8",
    )
    output = tmp_path / "package"
    package_weights(checkpoint_path, output, "v0-test", metrics_path)
    manifest = verify_weight_package(output)
    assert manifest["model_name"] == "mc3_18"
    assert not (output / "optimizer.pt").exists()
    assert str(tmp_path) not in (output / "config.yaml").read_text(encoding="utf-8")
    assert "checkpoint" not in json.loads(
        (output / "metrics.json").read_text(encoding="utf-8")
    )
    loaded = load_checkpoint(output / "model.safetensors")
    assert set(loaded["model_state"]) == set(model.state_dict())
