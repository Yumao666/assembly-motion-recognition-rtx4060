from __future__ import annotations

from pathlib import Path

from assembly_motion import cli

ROOT = Path(__file__).resolve().parents[1]


def test_infer_video_cli_does_not_forward_camera_options(monkeypatch, tmp_path: Path):
    from assembly_motion.inference import video

    captured = {}

    def fake_infer_video(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"output_video": str(tmp_path / "annotated.mp4")}

    monkeypatch.setattr(video, "infer_video", fake_infer_video)
    result = cli.main(
        [
            "infer-video",
            "--config",
            str(ROOT / "configs" / "synthetic_smoke.yaml"),
            "--checkpoint",
            "checkpoint.pt",
            "--input",
            "input.mp4",
            "--output",
            str(tmp_path),
            "--events-output",
            str(tmp_path / "events.jsonl"),
        ]
    )

    assert result == 0
    assert captured["kwargs"] == {
        "save_windows": False,
        "events_output": str(tmp_path / "events.jsonl"),
    }


def test_infer_camera_cli_forwards_device_options(monkeypatch):
    from assembly_motion.inference import camera

    captured = {}

    def fake_infer_camera(*args, **kwargs):
        captured["kwargs"] = kwargs
        return {"frames": 1, "candidate": {}, "stable": {}}

    monkeypatch.setattr(camera, "infer_camera", fake_infer_camera)
    result = cli.main(
        [
            "infer-camera",
            "--config",
            str(ROOT / "configs" / "synthetic_smoke.yaml"),
            "--checkpoint",
            "checkpoint.pt",
            "--camera",
            "2",
            "--backend",
            "dshow",
            "--fourcc",
            "MJPG",
            "--width",
            "1280",
            "--height",
            "720",
            "--fps",
            "25",
        ]
    )

    assert result == 0
    assert captured["kwargs"]["camera_index"] == 2
    assert captured["kwargs"]["camera_backend"] == "dshow"
    assert captured["kwargs"]["camera_fourcc"] == "MJPG"
    assert captured["kwargs"]["camera_width"] == 1280
    assert captured["kwargs"]["camera_height"] == 720
    assert captured["kwargs"]["camera_fps"] == 25.0


def test_non_model_command_does_not_load_project_config(monkeypatch, tmp_path: Path):
    from assembly_motion import hrc

    def fail_if_loaded(*_args, **_kwargs):
        raise AssertionError("non-model command unexpectedly loaded configs/base.yaml")

    monkeypatch.setattr(cli, "_load", fail_if_loaded)
    monkeypatch.setattr(hrc, "simulate_robot", lambda *_args, **_kwargs: {"events_read": 0})

    result = cli.main(
        [
            "robot-sim",
            "--events",
            str(tmp_path / "events.jsonl"),
            "--workflow",
            str(ROOT / "configs" / "hrc_workflow.yaml"),
            "--output",
            str(tmp_path / "requests.jsonl"),
        ]
    )

    assert result == 0
    args = cli.build_parser().parse_args(
        [
            "download-weights",
            "--repo-id",
            "account/model",
            "--revision",
            "v1.0.0",
            "--output",
            str(tmp_path / "weights"),
        ]
    )
    assert not hasattr(args, "config")
