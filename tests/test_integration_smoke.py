import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


def test_validate_preprocess_train_evaluate_infer(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    from assembly_motion.config import load_config
    from assembly_motion.data.preprocess import build_clip_index
    from assembly_motion.data.validate import validate_dataset
    from assembly_motion.evaluation import evaluate_checkpoint
    from assembly_motion.hrc import simulate_robot
    from assembly_motion.inference.camera import infer_camera
    from assembly_motion.inference.video import infer_video
    from assembly_motion.training import train_project

    data_root = tmp_path / "data"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make_synthetic_dataset.py"),
            "--data-root",
            str(data_root),
        ],
        check=True,
        cwd=ROOT,
    )
    config = load_config(ROOT / "configs" / "synthetic_smoke.yaml")
    config["project"]["output_dir"] = str(tmp_path / "runs")
    config["data"]["root"] = str(data_root)
    config["data"]["videos_csv"] = str(data_root / "metadata_synthetic" / "videos.csv")
    config["data"]["segments_csv"] = str(data_root / "metadata_synthetic" / "segments.csv")
    config["data"]["splits_csv"] = str(data_root / "metadata_synthetic" / "splits.csv")
    config["data"]["clips_csv"] = str(tmp_path / "clips.csv")
    labels = config["data"]["labels"]
    report = validate_dataset(
        config["data"]["videos_csv"], config["data"]["segments_csv"], config["data"]["splits_csv"], labels, config["data"]["root"]
    )
    assert report.ok, report.errors
    build_clip_index(
        config["data"]["videos_csv"], config["data"]["segments_csv"], config["data"]["splits_csv"], labels, config["data"]["clips_csv"], config["data"]["root"], transcode=False
    )
    run_dir = train_project(config, labels, "integration")
    checkpoint = run_dir / "best.pt"
    for artifact in (
        "best.pt",
        "last.pt",
        "config.yaml",
        "labels.yaml",
        "environment.json",
        "history.json",
    ):
        assert (run_dir / artifact).is_file()
    from assembly_motion.checkpoint import load_checkpoint

    trained_checkpoint = load_checkpoint(checkpoint)
    assert trained_checkpoint["calibration"]["temperature"] == 1.0
    assert trained_checkpoint["calibration"]["status"] == "skipped_insufficient_validation"
    metrics = evaluate_checkpoint(config, labels, checkpoint, "test", tmp_path / "evaluation")
    assert metrics["samples"] == 6
    for artifact in (
        "test_metrics.json",
        "test_metrics_confusion.csv",
        "test_metrics_confusion.png",
    ):
        assert (tmp_path / "evaluation" / artifact).is_file()
    input_video = data_root / "synthetic" / "synthetic_test.mp4"
    payload = infer_video(config, labels, checkpoint, input_video, tmp_path / "inference", save_windows=True)
    assert Path(payload["output_video"]).is_file()
    assert Path(payload["window_predictions_csv"]).is_file()
    import cv2

    capture = cv2.VideoCapture(payload["output_video"])
    assert capture.isOpened()
    ok, frame = capture.read()
    capture.release()
    assert ok and frame is not None
    segments_path = tmp_path / "inference" / "synthetic_test_segments.csv"
    timeline_path = tmp_path / "inference" / "synthetic_test_timeline.json"
    events_path = tmp_path / "inference" / "synthetic_test_events.jsonl"
    with segments_path.open("r", encoding="utf-8-sig", newline="") as handle:
        assert list(csv.DictReader(handle))
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    assert timeline["model"] == "mc3_18"
    assert isinstance(timeline["segments"], list)
    assert events_path.is_file()
    for line in events_path.read_text(encoding="utf-8").splitlines():
        json.loads(line)
    robot_output = tmp_path / "inference" / "robot_sim.jsonl"
    simulation = simulate_robot(events_path, ROOT / "configs" / "hrc_workflow.yaml", robot_output)
    assert simulation["events_read"] == timeline["event_count"]
    assert robot_output.is_file()
    live_events = tmp_path / "inference" / "camera_events.jsonl"
    camera_result = infer_camera(
        config,
        labels,
        checkpoint,
        video_source=input_video,
        headless=True,
        max_seconds=3.0,
        events_output=live_events,
    )
    assert camera_result["frames"] > 0
    assert camera_result["label"] != "warming_up"
    assert set(camera_result) >= {"candidate", "stable"}
    assert live_events.is_file()
