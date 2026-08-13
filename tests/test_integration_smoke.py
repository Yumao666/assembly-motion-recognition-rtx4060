import csv
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data" / "metadata_synthetic" / "videos.csv").exists(), reason="先运行 scripts/make_synthetic_dataset.py")
def test_validate_preprocess_train_evaluate_infer(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    from assembly_motion.config import load_config
    from assembly_motion.data.preprocess import build_clip_index
    from assembly_motion.data.validate import validate_dataset
    from assembly_motion.evaluation import evaluate_checkpoint
    from assembly_motion.inference.camera import infer_camera
    from assembly_motion.inference.video import infer_video
    from assembly_motion.training import train_project

    config = load_config(ROOT / "configs" / "synthetic_smoke.yaml")
    config["project"]["output_dir"] = str(tmp_path / "runs")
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
    metrics = evaluate_checkpoint(config, labels, checkpoint, "test", tmp_path / "evaluation")
    assert metrics["samples"] == 9
    input_video = ROOT / "data" / "synthetic" / "synthetic_test.mp4"
    payload = infer_video(config, labels, checkpoint, input_video, tmp_path / "inference", save_windows=True)
    assert Path(payload["output_video"]).is_file()
    import cv2

    capture = cv2.VideoCapture(payload["output_video"])
    assert capture.isOpened()
    ok, frame = capture.read()
    capture.release()
    assert ok and frame is not None
    segments_path = tmp_path / "inference" / "synthetic_test_segments.csv"
    timeline_path = tmp_path / "inference" / "synthetic_test_timeline.json"
    with segments_path.open("r", encoding="utf-8-sig", newline="") as handle:
        assert list(csv.DictReader(handle))
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    assert timeline["model"] == "mc3_18"
    assert isinstance(timeline["segments"], list)
    camera_result = infer_camera(
        config,
        labels,
        checkpoint,
        video_source=input_video,
        headless=True,
        max_seconds=3.0,
    )
    assert camera_result["frames"] > 0
    assert camera_result["label"] != "warming_up"
