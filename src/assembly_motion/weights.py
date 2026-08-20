from __future__ import annotations

import json
from pathlib import Path

from .checkpoint import load_checkpoint
from .config import dump_yaml
from .data.io import sha256_file


def _public_config(config: dict) -> dict:
    data = config.get("data", {})
    model = dict(config.get("model", {}))
    model.pop("videomaev2_repo", None)
    model.pop("videomaev2_checkpoint", None)
    return {
        "project": {"name": config.get("project", {}).get("name", "assembly_motion")},
        "data": {
            "labels": "labels.yaml",
            "window_s": float(data.get("window_s", 2.0)),
            "inference_stride_s": float(data.get("inference_stride_s", 0.5)),
            "target_fps": int(data.get("target_fps", 30)),
            "target_width": int(data.get("target_width", 1920)),
            "target_height": int(data.get("target_height", 1080)),
        },
        "input": config.get("input", {}),
        "model": model,
        "inference": config.get("inference", {}),
    }


def _public_metrics(path: str | Path | None) -> dict | None:
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("checkpoint", "input_video", "output_video", "events"):
        payload.pop(key, None)
    return payload


def package_weights(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    version: str,
    metrics_path: str | Path | None = None,
) -> dict:
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("权重打包需要 safetensors；请重新运行Windows安装脚本") from exc
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path, device="cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.safetensors"
    state = {
        key: value.detach().cpu().contiguous()
        for key, value in checkpoint["model_state"].items()
    }
    save_file(
        state,
        str(model_path),
        metadata={
            "format": "assembly-motion",
            "model_name": str(checkpoint["model_name"]),
            "version": version,
        },
    )
    config = _public_config(checkpoint["config"])
    dump_yaml(config, output_dir / "config.yaml")
    dump_yaml(checkpoint["labels"], output_dir / "labels.yaml")
    metrics = _public_metrics(metrics_path)
    if metrics is not None:
        (output_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    manifest = {
        "schema_version": 1,
        "package_version": version,
        "model_name": checkpoint["model_name"],
        "checkpoint_format": "safetensors",
        "checkpoint_source_sha256": sha256_file(checkpoint_path),
        "label_version": checkpoint.get("labels", {}).get("version"),
        "calibration": checkpoint.get("calibration", {}),
        "files": {},
    }
    model_card = f"""---
library_name: pytorch
pipeline_tag: video-classification
---

# Assembly Motion {checkpoint['model_name']} ({version})

固定单人装配工位、单路RGB、版本{manifest['label_version']}六类动作识别模型。

使用前必须阅读项目README，保持相机视角、工位ROI、标签协议和输入规范与`config.yaml`一致。
模型输出不能直接控制危险机器人运动；必须经过安全控制器、互锁和工作区检测。

`metrics.json`仅在随包提供时代表对应公开测试结果。没有真实测试指标时不得据此声称精度。
"""
    (output_dir / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.name not in {"manifest.json", "SHA256SUMS"}:
            manifest["files"][path.name] = sha256_file(path)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    checksum_lines = [
        f"{sha256_file(path)}  {path.name}"
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (output_dir / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return {"output": str(output_dir.resolve()), "manifest": manifest}


def verify_weight_package(directory: str | Path) -> dict:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.get("files", {}).items():
        path = directory / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"权重包校验失败：{name}")
    return manifest


def download_weights(
    repo_id: str,
    revision: str,
    output_dir: str | Path,
) -> dict:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("下载公开权重需要 huggingface_hub；请重新运行Windows安装脚本") from exc
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=output_dir,
        allow_patterns=[
            "model.safetensors",
            "config.yaml",
            "labels.yaml",
            "manifest.json",
            "metrics.json",
            "MODEL_CARD.md",
            "SHA256SUMS",
        ],
    )
    manifest = verify_weight_package(output_dir)
    return {"output": str(output_dir.resolve()), "manifest": manifest}
